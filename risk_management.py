"""Risk-aware leverage planning for SOL futures.

This module is deliberately calculation-only: it never changes account leverage
or submits orders. Exchange limits must come from the live Toobit risk-limit API.
"""
import math


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_risk_limits(payload):
    """Parse Toobit's public futures riskLimits response without guessing."""
    rows = payload
    if isinstance(payload, dict):
        rows = payload.get("data", payload.get("riskLimits"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Toobit risk-limit response is empty or invalid")

    valid = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        max_lev = _finite(row.get("maxLeverage", row.get("max_leverage")))
        quantity = _finite(row.get("quantity"))
        mmr = _finite(
            row.get("maintainMargin",
                    row.get("maintainMarginRate",
                            row.get("maintenanceMargin")))
        )
        if max_lev is None or max_lev < 1:
            continue
        valid.append({
            "max_leverage": int(math.floor(max_lev)),
            "quantity": quantity,
            "maintenance_margin_rate": mmr,
            "level": row.get("level"),
        })
    if not valid:
        raise ValueError("No valid maxLeverage tiers in Toobit response")

    # The public endpoint documents multiple quantity tiers but does not
    # define a universally safe tier lookup for every account. Until the live
    # order quantity can be mapped to a documented tier, use the lowest
    # published maxLeverage as a conservative ceiling (never the largest tier).
    public_max_tier = max(item["max_leverage"] for item in valid)
    exchange_max = min(item["max_leverage"] for item in valid)
    margin_rates = [
        item["maintenance_margin_rate"] for item in valid
        if item["maintenance_margin_rate"] is not None
        and 0 <= item["maintenance_margin_rate"] < 1
    ]
    return {
        "status": "OK",
        "exchange_max_leverage": exchange_max,
        "public_max_tier_leverage": public_max_tier,
        "risk_limit_scope": "PUBLIC_NON_WHITELIST_RISK_TABLE",
        "tier_limit_method": "CONSERVATIVE_LOWEST_PUBLIC_TIER_CEILING",
        "conservative_maintenance_margin_rate": max(margin_rates) if margin_rates else None,
        "tiers_count": len(valid),
        "tiers": valid,
    }


def recommend_leverage(
    *,
    direction,
    price,
    atr,
    long_score,
    short_score,
    adx_5m,
    adx_15m,
    btc_context,
    risk_limits,
    target_asset="SOL",
    equity_usdt=None,
    risk_budget_pct=0.5,
    stop_atr_multiple=1.5,
    stop_buffer_multiple=1.5,
    execution_buffer_pct=0.20,
):
    """Return a transparent leverage/size plan; never modifies a live account."""
    direction = str(direction or "").upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "NO_DIRECTION", "direction": direction}

    price_value = _finite(price)
    atr_value = _finite(atr)
    if price_value is None or atr_value is None or price_value <= 0 or atr_value <= 0:
        return {"status": "INVALID_MARKET_DATA", "direction": direction}

    if not isinstance(risk_limits, dict) or risk_limits.get("status") != "OK":
        return {"status": "EXCHANGE_LIMITS_UNAVAILABLE", "direction": direction}

    exchange_max = _finite(risk_limits.get("exchange_max_leverage"))
    if exchange_max is None or exchange_max < 1:
        return {"status": "EXCHANGE_LIMITS_UNAVAILABLE", "direction": direction}

    stop_distance = atr_value * float(stop_atr_multiple)
    stop_pct = stop_distance / price_value
    if not math.isfinite(stop_pct) or stop_pct <= 0 or stop_pct >= 1:
        return {"status": "INVALID_STOP_DISTANCE", "direction": direction}

    mmr = _finite(risk_limits.get("conservative_maintenance_margin_rate"))
    mmr = max(0.0, mmr or 0.0)
    fee_buffer = max(0.0, float(execution_buffer_pct)) / 100.0
    buffer_multiple = max(1.0, float(stop_buffer_multiple))

    # Planning ceiling only. It is not an exchange liquidation-price formula.
    risk_denominator = stop_pct * buffer_multiple + mmr + fee_buffer
    volatility_ceiling = max(1, int(math.floor(1.0 / risk_denominator)))

    score = max(float(long_score or 0), float(short_score or 0))
    score_factor = 1.0 if score >= 5 else 0.90 if score >= 4 else 0.75
    adx_values = [_finite(adx_5m), _finite(adx_15m)]
    if any(value is None for value in adx_values):
        trend_factor = 0.85
    elif min(adx_values) >= 30:
        trend_factor = 1.0
    elif min(adx_values) >= 18:
        trend_factor = 0.90
    else:
        trend_factor = 0.75

    btc_context = btc_context if isinstance(btc_context, dict) else {}
    if str(target_asset or "").upper() == "BTC":
        alignment = "BTC_PRIMARY_ASSET"
        btc_factor = 1.0
    else:
        alignment = btc_context.get("sol_alignment", "BTC_MIXED")
        if alignment == "BTC_CONFLICTS_WITH_SOL":
            btc_factor = 0.75
        elif alignment == "BTC_SUPPORTS_SOL":
            btc_factor = 1.0
        else:
            btc_factor = 0.85

    raw_target = min(float(exchange_max), float(volatility_ceiling))
    context_target = raw_target * score_factor * trend_factor * btc_factor
    recommended = max(1, min(int(exchange_max), int(math.floor(context_target))))

    result = {
        "status": "CALCULATED",
        "direction": direction,
        "exchange_max_leverage": int(exchange_max),
        "recommended_leverage": recommended,
        "volatility_leverage_ceiling": volatility_ceiling,
        "stop_distance_price": stop_distance,
        "stop_distance_pct": stop_pct * 100.0,
        "maintenance_margin_rate_used": mmr,
        "score_factor": score_factor,
        "trend_factor": trend_factor,
        "btc_factor": btc_factor,
        "btc_alignment": alignment,
        "target_asset": str(target_asset or "SOL").upper(),
        "equity_usdt": None,
        "risk_budget_usdt": None,
        "position_notional_usdt": None,
        "initial_margin_estimate_usdt": None,
        "sizing_status": "EQUITY_NOT_CONFIGURED",
        "execution_enabled": False,
    }

    equity = _finite(equity_usdt)
    risk_pct = _finite(risk_budget_pct)
    if equity is not None and equity > 0 and risk_pct is not None and 0 < risk_pct <= 5:
        risk_budget = equity * risk_pct / 100.0
        notional = risk_budget / stop_pct
        result.update({
            "equity_usdt": equity,
            "risk_budget_usdt": risk_budget,
            "position_notional_usdt": notional,
            "initial_margin_estimate_usdt": notional / recommended,
            "sizing_status": "ESTIMATED_FROM_CONFIGURED_EQUITY",
        })
    elif equity is not None and equity > 0:
        result["sizing_status"] = "INVALID_RISK_BUDGET_SETTING"

    return result


def format_leverage_plan(plan):
    """Render a concise Persian explanation for Telegram."""
    if not isinstance(plan, dict) or plan.get("status") != "CALCULATED":
        return "⚙️ برنامه اهرم: هنوز قابل محاسبه نیست؛ جهت معتبر و محدودیت زنده Toobit لازم است.\n"

    lines = [
        "⚙️ برنامه اهرم پویا (محاسباتی؛ بدون تغییر حساب)",
        f"• جهت: {plan['direction']}",
        f"• سقف محافظه‌کارانه جدول عمومی ریسک Toobit: {plan['exchange_max_leverage']}x",
        f"• اهرم پیشنهادی مدل: {plan['recommended_leverage']}x",
        f"• فاصله حدضرر مبتنی بر ATR: {plan['stop_distance_pct']:.3f}%",
        f"• هم‌راستایی BTC: {plan['btc_alignment']}",
    ]
    if plan.get("sizing_status") == "ESTIMATED_FROM_CONFIGURED_EQUITY":
        lines.extend([
            f"• بودجه ریسک محاسباتی: {plan['risk_budget_usdt']:.2f} USDT",
            f"• ارزش موقعیت تخمینی: {plan['position_notional_usdt']:.2f} USDT",
            f"• مارجین اولیه تخمینی: {plan['initial_margin_estimate_usdt']:.2f} USDT",
        ])
    else:
        lines.append("• اندازه موقعیت: تا زمان تعریف Equity در تنظیمات محاسبه نمی‌شود.")
    lines.append("ℹ️ سقف بالا از جدول عمومیِ غیر-whitelist و به روش محافظه‌کارانه محاسبه شده؛ ممکن است حد حساب اختصاصی متفاوت باشد.")
    lines.append("⚠️ این اهرم هنوز روی حساب اعمال نمی‌شود؛ قیمت لیکوییدیشن واقعی باید از داده حساب/صرافی تأیید شود.")
    return "\n".join(lines) + "\n"
