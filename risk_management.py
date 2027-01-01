"""Risk-aware position planning for supported USDT-M futures assets.

This module is deliberately calculation-only: it never changes account leverage
or submits orders. Exchange limits must come from the live Toobit risk-limit API.
"""
import math
from decimal import Decimal, ROUND_DOWN, InvalidOperation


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



def _floor_contract_quantity(value, step):
    try:
        quantity = Decimal(str(value))
        increment = Decimal(str(step))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not quantity.is_finite() or not increment.is_finite() or quantity <= 0 or increment <= 0:
        return None
    units = (quantity / increment).to_integral_value(rounding=ROUND_DOWN)
    return float(units * increment)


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
    available_margin_usdt=None,
    equity_source=None,
    risk_budget_pct=0.5,
    max_margin_usage_pct=30.0,
    contract_multiplier=None,
    contract_quantity_step=None,
    min_contracts=None,
    max_contracts=None,
    taker_fee_rate=0.0008,
    stop_atr_multiple=1.5,
    stop_buffer_multiple=1.5,
    execution_buffer_pct=0.20,
):
    """Build a transparent, risk-first position plan; never changes the account."""
    direction = str(direction or "").upper()
    target_asset = str(target_asset or "SOL").upper()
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
    risk_denominator = stop_pct * buffer_multiple + mmr + fee_buffer
    volatility_ceiling = max(1, int(math.floor(1.0 / risk_denominator)))

    # Quality must be evaluated using the candidate side only. A high score
    # on the opposite side must never increase the selected trade's leverage.
    candidate_score = (
        _finite(long_score) if direction == "LONG" else _finite(short_score)
    )
    if candidate_score is None:
        candidate_score = 0.0
    score_factor = (
        1.0 if candidate_score >= 5
        else 0.90 if candidate_score >= 4
        else 0.75
    )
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
    if target_asset == "BTC":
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

    raw_ceiling = min(float(exchange_max), float(volatility_ceiling))
    context_ceiling = max(
        1,
        min(
            int(exchange_max),
            int(math.floor(raw_ceiling * score_factor * trend_factor * btc_factor)),
        ),
    )

    equity = _finite(equity_usdt)
    available = _finite(available_margin_usdt)
    risk_pct = _finite(risk_budget_pct)
    margin_usage_pct = _finite(max_margin_usage_pct)
    multiplier = _finite(contract_multiplier)
    min_qty = _finite(min_contracts)
    max_qty = _finite(max_contracts)
    quantity_step = _finite(contract_quantity_step)
    fee_rate = _finite(taker_fee_rate)

    result = {
        "status": "CALCULATED",
        "direction": direction,
        "target_asset": target_asset,
        "entry_price": price_value,
        "exchange_max_leverage": int(exchange_max),
        "volatility_leverage_ceiling": volatility_ceiling,
        "quality_leverage_ceiling": context_ceiling,
        "recommended_leverage": context_ceiling,
        "required_leverage_for_risk_budget": None,
        "stop_distance_price": stop_distance,
        "stop_distance_pct": stop_pct * 100.0,
        "stop_loss_price": price_value - stop_distance if direction == "LONG" else price_value + stop_distance,
        "tp1_price": price_value + stop_distance if direction == "LONG" else price_value - stop_distance,
        "tp2_price": price_value + 2.0 * stop_distance if direction == "LONG" else price_value - 2.0 * stop_distance,
        "tp3_price": price_value + 3.0 * stop_distance if direction == "LONG" else price_value - 3.0 * stop_distance,
        "maintenance_margin_rate_used": mmr,
        "score_factor": score_factor,
        "trend_factor": trend_factor,
        "btc_factor": btc_factor,
        "btc_alignment": alignment,
        "equity_usdt": equity,
        "equity_source": equity_source or ("CONFIGURED" if equity is not None else "UNAVAILABLE"),
        "available_margin_usdt": available,
        "risk_budget_usdt": None,
        "max_margin_budget_usdt": None,
        "position_notional_usdt": None,
        "unrounded_position_notional_usdt": None,
        "position_quantity_base": None,
        "contract_quantity": None,
        "contract_multiplier": multiplier,
        "exchange_min_contracts": min_qty,
        "exchange_max_contracts": max_qty,
        "exchange_quantity_limit_applied": False,
        "initial_margin_estimate_usdt": None,
        "actual_stop_loss_risk_usdt": None,
        "estimated_round_trip_taker_fee_usdt": None,
        "execution_buffer_pct": None,
        "execution_buffer_reserve_usdt": None,
        "estimated_max_loss_including_taker_fees_usdt": None,
        "estimated_max_loss_including_fees_and_buffer_usdt": None,
        "gross_tp1_profit_usdt": None,
        "gross_tp2_profit_usdt": None,
        "gross_tp3_profit_usdt": None,
        "net_tp1_after_taker_fees_usdt": None,
        "net_tp2_after_taker_fees_usdt": None,
        "net_tp3_after_taker_fees_usdt": None,
        "funding_fee_estimate_usdt": None,
        "slippage_estimate_usdt": None,
        "sizing_status": "EQUITY_NOT_CONFIGURED",
        "fee_basis": "ESTIMATED_TAKER_BOTH_SIDES",
        "funding_and_slippage_included": False,
        "execution_enabled": False,
    }

    if (
        equity is None or equity <= 0
        or risk_pct is None or not 0 < risk_pct <= 5
    ):
        if equity is not None and equity > 0:
            result["sizing_status"] = "INVALID_RISK_BUDGET_SETTING"
        return result

    if available is None:
        if str(equity_source or "").startswith("TOOBIT"):
            result["sizing_status"] = "AVAILABLE_MARGIN_UNAVAILABLE"
            return result
        available = equity
        result["available_margin_usdt"] = available
        result["available_margin_basis"] = "CONFIGURED_EQUITY_FALLBACK"
    if available <= 0:
        result["sizing_status"] = "NO_AVAILABLE_MARGIN"
        return result
    # Never use more available margin than the realized wallet balance.
    available = min(available, equity)
    result["available_margin_usdt"] = available

    if margin_usage_pct is None or not 1 <= margin_usage_pct <= 100:
        result["sizing_status"] = "INVALID_MARGIN_USAGE_SETTING"
        return result

    if fee_rate is None or not 0 <= fee_rate < 0.01:
        result["sizing_status"] = "INVALID_TAKER_FEE_SETTING"
        return result

    execution_reserve_pct = _finite(execution_buffer_pct)
    if execution_reserve_pct is None or not 0 <= execution_reserve_pct <= 2:
        result["sizing_status"] = "INVALID_EXECUTION_BUFFER_SETTING"
        return result

    # Position sizing reserves capacity for the stop distance, both taker fees,
    # and a modest execution buffer. This keeps the modeled loss at or below
    # the configured risk budget before funding costs (which remain excluded).
    total_risk_cost_pct = stop_pct + (2.0 * fee_rate) + (execution_reserve_pct / 100.0)
    if not math.isfinite(total_risk_cost_pct) or total_risk_cost_pct <= 0:
        result["sizing_status"] = "INVALID_RISK_COST"
        return result

    risk_budget = equity * risk_pct / 100.0
    margin_budget = available * margin_usage_pct / 100.0
    risk_sized_notional = risk_budget / total_risk_cost_pct
    required_leverage = max(1, int(math.ceil(risk_sized_notional / margin_budget)))
    recommended = min(context_ceiling, required_leverage)
    margin_limited_notional = margin_budget * recommended
    planned_notional = min(risk_sized_notional, margin_limited_notional)

    if not all(math.isfinite(x) and x > 0 for x in (
        risk_budget, margin_budget, risk_sized_notional, planned_notional
    )):
        result["sizing_status"] = "INVALID_POSITION_SIZE"
        return result

    result.update({
        "recommended_leverage": recommended,
        "required_leverage_for_risk_budget": required_leverage,
        "risk_budget_usdt": risk_budget,
        "max_margin_budget_usdt": margin_budget,
        "unrounded_position_notional_usdt": planned_notional,
        "initial_margin_estimate_usdt": planned_notional / recommended,
    })

    planned_quantity_base = planned_notional / price_value
    planned_contracts = None
    # A quantity estimate is not trustworthy without every live contract rule.
    if (
        multiplier is None or multiplier <= 0
        or quantity_step is None or quantity_step <= 0
        or min_qty is None or min_qty <= 0
        or max_qty is None or max_qty < min_qty
    ):
        result["sizing_status"] = "CONTRACT_SPEC_UNAVAILABLE"
        return result

    raw_contracts = planned_quantity_base / multiplier
    planned_contracts = _floor_contract_quantity(raw_contracts, quantity_step)
    if planned_contracts is None or planned_contracts <= 0:
        result["sizing_status"] = "INVALID_CONTRACT_QUANTITY"
        return result

    if planned_contracts > max_qty:
        planned_contracts = _floor_contract_quantity(max_qty, quantity_step)
        result["exchange_quantity_limit_applied"] = True
    if planned_contracts is None or planned_contracts <= 0:
        result["sizing_status"] = "INVALID_CONTRACT_QUANTITY"
        return result

    if planned_contracts < min_qty:
        result.update({
            "contract_quantity": planned_contracts,
            "position_quantity_base": planned_contracts * multiplier,
            "sizing_status": "BELOW_MINIMUM_CONTRACT",
        })
        return result

    # Convert the exchange-valid contract count back to underlying units,
    # including all precision rounding, before calculating risk and fees.
    planned_quantity_base = planned_contracts * multiplier

    actual_notional = planned_quantity_base * price_value
    actual_risk = actual_notional * stop_pct
    round_trip_fees = actual_notional * fee_rate * 2.0
    execution_buffer_reserve = actual_notional * execution_reserve_pct / 100.0
    total_modeled_loss = actual_risk + round_trip_fees + execution_buffer_reserve
    gross_tp1 = actual_risk
    gross_tp2 = 2.0 * actual_risk
    gross_tp3 = 3.0 * actual_risk

    result.update({
        "position_notional_usdt": actual_notional,
        "position_quantity_base": planned_quantity_base,
        "contract_quantity": planned_contracts,
        "initial_margin_estimate_usdt": actual_notional / recommended,
        "actual_stop_loss_risk_usdt": actual_risk,
        "estimated_round_trip_taker_fee_usdt": round_trip_fees,
        "execution_buffer_pct": execution_reserve_pct,
        "execution_buffer_reserve_usdt": execution_buffer_reserve,
        "estimated_max_loss_including_taker_fees_usdt": actual_risk + round_trip_fees,
        "estimated_max_loss_including_fees_and_buffer_usdt": total_modeled_loss,
        "gross_tp1_profit_usdt": gross_tp1,
        "gross_tp2_profit_usdt": gross_tp2,
        "gross_tp3_profit_usdt": gross_tp3,
        "net_tp1_after_taker_fees_usdt": gross_tp1 - round_trip_fees,
        "net_tp2_after_taker_fees_usdt": gross_tp2 - round_trip_fees,
        "net_tp3_after_taker_fees_usdt": gross_tp3 - round_trip_fees,
        "sizing_status": (
            "ESTIMATED_FROM_LIVE_EQUITY"
            if str(equity_source or "").startswith("TOOBIT")
            else "ESTIMATED_FROM_CONFIGURED_EQUITY"
        ),
    })
    return result


def format_leverage_plan(plan):
    """Render a concise Persian explanation for Telegram."""
    if not isinstance(plan, dict) or plan.get("status") != "CALCULATED":
        return (
            "⚙️ برنامه ورود/اهرم: هنوز قابل محاسبه نیست؛ جهت معتبر، "
            "محدودیت زنده قرارداد و سرمایه معتبر لازم است.\n"
        )

    lines = [
        "⚙️ برنامه محاسباتی معامله (بدون اجرای سفارش)",
        f"• دارایی و جهت: {plan.get('target_asset')} / {plan.get('direction')}",
        f"• ورود مرجع: {plan['entry_price']:.4f} USDT",
        f"• حد ضرر: {plan['stop_loss_price']:.4f} USDT "
        f"({plan['stop_distance_pct']:.3f}%)",
        f"• اهداف: TP1 {plan['tp1_price']:.4f} | "
        f"TP2 {plan['tp2_price']:.4f} | TP3 {plan['tp3_price']:.4f}",
        f"• اهرم محاسبه‌شده: {plan['recommended_leverage']}x "
        f"(سقف محافظه‌کارانه از جدول عمومی: {plan['exchange_max_leverage']}x)",
    ]

    if plan.get("exchange_quantity_limit_applied"):
        lines.append(
            f"• حجم به سقف حداکثر مجاز صرافی محدود شد: "
            f"{plan['exchange_max_contracts']:.4f} قرارداد"
        )

    if plan.get("sizing_status") in {
        "ESTIMATED_FROM_LIVE_EQUITY",
        "ESTIMATED_FROM_CONFIGURED_EQUITY",
    }:
        lines.extend([
            f"• مبنای سرمایه: {plan['equity_usdt']:.2f} USDT "
            f"({plan.get('equity_source')})",
            *(
                ["⚠️ سرمایه از مقدار ثابت تنظیمات خوانده شده؛ تا اتصال API فقط‌خواندنی، سود واقعی خودکار به Equity اضافه نمی‌شود."]
                if plan.get("equity_source") == "CONFIGURED_INITIAL_EQUITY"
                else []
            ),
            f"• بودجه ریسک هدف: {plan['risk_budget_usdt']:.3f} USDT",
            f"• ریسک قیمت تا SL پس از گردکردن حجم: "
            f"{plan['actual_stop_loss_risk_usdt']:.3f} USDT",
            f"• ارزش موقعیت: {plan['position_notional_usdt']:.2f} USDT",
            f"• مارجین اولیه تخمینی: {plan['initial_margin_estimate_usdt']:.2f} USDT "
            f"(حد مصرف برنامه‌ریزی‌شده: {plan['max_margin_budget_usdt']:.2f})",
        ])
        if plan.get("contract_quantity") is not None:
            lines.append(
                f"• حجم قرارداد: {plan['contract_quantity']:.4f} قرارداد "
                f"≈ {plan['position_quantity_base']:.8f} {plan['target_asset']}"
            )
        else:
            lines.append(
                f"• مقدار پایه تخمینی: {plan['position_quantity_base']:.8f} "
                f"{plan['target_asset']}"
            )
        lines.extend([
            f"• کارمزد رفت‌وبرگشت تخمینی با نرخ Taker: "
            f"{plan['estimated_round_trip_taker_fee_usdt']:.3f} USDT",
            f"• ذخیرهٔ اجرایی اندازه‌گذاری ({plan['execution_buffer_pct']:.2f}%): "
            f"{plan['execution_buffer_reserve_usdt']:.3f} USDT",
            f"• زیان مدل‌شده تا SL با کارمزد و ذخیرهٔ اجرا: "
            f"{plan['estimated_max_loss_including_fees_and_buffer_usdt']:.3f} USDT",
            f"• سود خالص تخمینی TP1/TP2/TP3 پس از کارمزد: "
            f"{plan['net_tp1_after_taker_fees_usdt']:.3f} / "
            f"{plan['net_tp2_after_taker_fees_usdt']:.3f} / "
            f"{plan['net_tp3_after_taker_fees_usdt']:.3f} USDT",
        ])
    else:
        lines.append(
            f"• اندازه موقعیت محاسبه نشد: {plan.get('sizing_status')}"
        )

    lines.extend([
        "ℹ️ فاندینگ و لغزش قیمت در سود/زیان تخمینی لحاظ نشده‌اند؛ نرخ کارمزد باید با سطح حساب کاربر تطبیق داده شود.",
        "⚠️ اهرم فقط پیشنهاد محاسباتی است؛ بدون تغییر حساب و بدون ارسال سفارش.",
    ])
    return "\n".join(lines) + "\n"
