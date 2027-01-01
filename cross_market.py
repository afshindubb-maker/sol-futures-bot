"""Cross-market context for SOL signals using Bitcoin futures data.

This module is descriptive only: BTC context never changes the SOL entry decision.
"""
import math

import pandas as pd


def _frame(value):
    if isinstance(value, pd.DataFrame):
        frame = value.copy()
    elif isinstance(value, (list, tuple)):
        frame = pd.DataFrame(value)
    else:
        return pd.DataFrame(columns=["time", "close"])
    if "time" not in frame.columns or "close" not in frame.columns:
        return pd.DataFrame(columns=["time", "close"])
    frame["time"] = pd.to_numeric(frame["time"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["time", "close"])
    frame = frame[(frame["time"] >= 0) & (frame["close"] > 0)]
    return frame.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def _trend(value):
    frame = _frame(value)
    if len(frame) < 50:
        return {"bias": "INSUFFICIENT_DATA", "close": None, "ema20": None, "ema50": None}
    close = frame["close"]
    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    latest = float(close.iloc[-1])
    if ema20 > ema50 and latest > ema20:
        bias = "BULLISH"
    elif ema20 < ema50 and latest < ema20:
        bias = "BEARISH"
    else:
        bias = "MIXED"
    return {
        "bias": bias,
        "close": latest,
        "ema20": float(ema20),
        "ema50": float(ema50),
    }


def _return_pct(value, bars):
    frame = _frame(value)
    if len(frame) <= bars:
        return None
    start = float(frame["close"].iloc[-bars - 1])
    end = float(frame["close"].iloc[-1])
    if start <= 0 or not math.isfinite(start) or not math.isfinite(end):
        return None
    return (end / start - 1.0) * 100.0


def _number_or_none(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _correlation_and_beta(sol_candles, btc_candles, lookback=72):
    sol = _frame(sol_candles)[["time", "close"]].rename(columns={"close": "sol"})
    btc = _frame(btc_candles)[["time", "close"]].rename(columns={"close": "btc"})
    joined = sol.merge(btc, on="time", how="inner").sort_values("time")
    if len(joined) < 50:
        return {"correlation": None, "beta": None, "samples": max(0, len(joined) - 1)}
    returns = joined[["sol", "btc"]].pct_change()
    returns = returns.replace([float("inf"), -float("inf")], float("nan")).dropna().tail(lookback)
    if len(returns) < 20:
        return {"correlation": None, "beta": None, "samples": len(returns)}
    btc_variance = float(returns["btc"].var())
    correlation = _number_or_none(returns["sol"].corr(returns["btc"]))
    beta = None
    if math.isfinite(btc_variance) and btc_variance > 0:
        beta = _number_or_none(returns["sol"].cov(returns["btc"]) / btc_variance)
    return {
        "correlation": correlation,
        "beta": beta,
        "samples": int(len(returns)),
    }


def summarize_bitcoin_context(
    sol_5m,
    btc_frames,
    sol_direction="NO TRADE",
    btc_price=None,
    btc_oi=None,
    btc_cvd=None,
):
    """Summarize BTC trend, returns and SOL/BTC co-movement without gating trades."""
    btc_frames = btc_frames if isinstance(btc_frames, dict) else {}
    trends = {
        timeframe: _trend(btc_frames.get(timeframe))
        for timeframe in ("5m", "15m", "1h")
    }
    higher = (trends["15m"]["bias"], trends["1h"]["bias"])
    if higher == ("BULLISH", "BULLISH"):
        btc_bias = "BULLISH"
    elif higher == ("BEARISH", "BEARISH"):
        btc_bias = "BEARISH"
    elif "INSUFFICIENT_DATA" in higher:
        btc_bias = "UNAVAILABLE"
    else:
        btc_bias = "MIXED"

    relation = "NO_SOL_DIRECTION"
    if sol_direction == "LONG":
        relation = "BTC_SUPPORTS_SOL" if btc_bias == "BULLISH" else (
            "BTC_CONFLICTS_WITH_SOL" if btc_bias == "BEARISH" else "BTC_MIXED"
        )
    elif sol_direction == "SHORT":
        relation = "BTC_SUPPORTS_SOL" if btc_bias == "BEARISH" else (
            "BTC_CONFLICTS_WITH_SOL" if btc_bias == "BULLISH" else "BTC_MIXED"
        )

    paired = _correlation_and_beta(sol_5m, btc_frames.get("5m"))
    oi = btc_oi if isinstance(btc_oi, dict) else {}
    cvd = btc_cvd if isinstance(btc_cvd, dict) else {}
    return {
        "status": "OK" if all(
            trends[key]["bias"] != "INSUFFICIENT_DATA"
            for key in ("5m", "15m", "1h")
        ) else "PARTIAL",
        "source_symbol": "BTC-SWAP-USDT",
        "openmarket_symbol": "BTCUSDT",
        "price": _number_or_none(btc_price) or trends["5m"]["close"],
        "bias": btc_bias,
        "trend_5m": trends["5m"]["bias"],
        "trend_15m": trends["15m"]["bias"],
        "trend_1h": trends["1h"]["bias"],
        "return_15m_pct": _return_pct(btc_frames.get("5m"), 3),
        "return_1h_pct": _return_pct(btc_frames.get("15m"), 4),
        "return_4h_pct": _return_pct(btc_frames.get("1h"), 4),
        "sol_btc_correlation_6h": paired["correlation"],
        "sol_btc_beta_6h": paired["beta"],
        "correlation_samples": paired["samples"],
        "sol_alignment": relation,
        "oi": {
            "available": bool(oi),
            "change_pct": _number_or_none(oi.get("change_oi_raw_pct", oi.get("change_oi_sol_pct"))),
            "interval_bias": oi.get("interval_bias"),
            "rising_intervals": oi.get("rising_intervals"),
            "falling_intervals": oi.get("falling_intervals"),
        },
        "cvd": {
            "available": bool(cvd),
            "net_delta_pct": _number_or_none(cvd.get("net_delta_pct")),
            "direction": cvd.get("direction"),
            "positive_intervals": cvd.get("positive_intervals"),
            "negative_intervals": cvd.get("negative_intervals"),
        },
        "research_only": True,
        "signal_direction_unchanged": sol_direction,
        "note": "زمینه بیت‌کوین اطلاعاتی/پژوهشی است و در منطق ورود فعلی SOL دخالت نمی‌کند.",
    }




def summarize_primary_bitcoin_context(frames, primary_price=None, oi=None, cvd=None):
    """Describe BTC as the traded asset without treating it as its own cross-market vote."""
    frames = frames if isinstance(frames, dict) else {}
    trends = {
        timeframe: _trend(frames.get(timeframe))
        for timeframe in ("5m", "15m", "1h")
    }
    higher = (trends["15m"]["bias"], trends["1h"]["bias"])
    if higher == ("BULLISH", "BULLISH"):
        bias = "BULLISH"
    elif higher == ("BEARISH", "BEARISH"):
        bias = "BEARISH"
    elif "INSUFFICIENT_DATA" in higher:
        bias = "UNAVAILABLE"
    else:
        bias = "MIXED"

    oi = oi if isinstance(oi, dict) else {}
    cvd = cvd if isinstance(cvd, dict) else {}
    return {
        "status": "PRIMARY_ASSET",
        "source_symbol": "BTC-SWAP-USDT",
        "openmarket_symbol": "BTCUSDT",
        "price": _number_or_none(primary_price) or trends["5m"]["close"],
        "bias": bias,
        "trend_5m": trends["5m"]["bias"],
        "trend_15m": trends["15m"]["bias"],
        "trend_1h": trends["1h"]["bias"],
        "return_15m_pct": _return_pct(frames.get("5m"), 3),
        "return_1h_pct": _return_pct(frames.get("15m"), 4),
        "return_4h_pct": _return_pct(frames.get("1h"), 4),
        "sol_btc_correlation_6h": None,
        "sol_btc_beta_6h": None,
        "correlation_samples": 0,
        "sol_alignment": "BTC_PRIMARY_ASSET",
        "oi": {
            "available": bool(oi),
            "change_pct": _number_or_none(
                oi.get("change_oi_base_pct", oi.get("change_oi_sol_pct"))
            ),
            "interval_bias": oi.get("interval_bias"),
            "rising_intervals": oi.get("rising_intervals"),
            "falling_intervals": oi.get("falling_intervals"),
        },
        "cvd": {
            "available": bool(cvd),
            "net_delta_pct": _number_or_none(cvd.get("net_delta_pct")),
            "direction": cvd.get("direction"),
            "positive_intervals": cvd.get("positive_intervals"),
            "negative_intervals": cvd.get("negative_intervals"),
        },
        "research_only": True,
        "signal_direction_unchanged": "PRIMARY_BTC_ANALYSIS",
        "note": "بیت‌کوین دارایی اصلی تحلیل است؛ همبستگی با خودش محاسبه یا به‌عنوان تأیید مستقل دوباره‌شماری نمی‌شود.",
    }


def format_bitcoin_context(context):
    if not isinstance(context, dict) or context.get("status") == "UNAVAILABLE":
        return "₿ زمینه بیت‌کوین: داده در دسترس نیست.\n"
    if context.get("status") == "PRIMARY_ASSET":
        bias_labels = {
            "BULLISH": "صعودی",
            "BEARISH": "نزولی",
            "MIXED": "ترکیبی",
            "UNAVAILABLE": "ناموجود",
        }
        oi = context.get("oi") or {}
        cvd = context.get("cvd") or {}
        return "\n".join([
            "₿ بیت‌کوین دارایی اصلی تحلیل است",
            "روند 5m/15m/1h: "
            + "/".join(
                bias_labels.get(context.get("trend_" + tf), "ناموجود")
                for tf in ("5m", "15m", "1h")
            ),
            "تمایل تایم‌فریم‌های بالاتر: "
            + bias_labels.get(context.get("bias"), "ناموجود"),
            "OI بیت‌کوین: "
            + (
                f"{oi['change_pct']:+.3f}% / {oi.get('interval_bias', 'نامشخص')}"
                if oi.get("available") and isinstance(oi.get("change_pct"), (int, float))
                else "ناموجود"
            ),
            "CVD بیت‌کوین: "
            + (
                f"{cvd['net_delta_pct']:+.3f}% / {cvd.get('direction', 'نامشخص')}"
                if cvd.get("available") and isinstance(cvd.get("net_delta_pct"), (int, float))
                else "ناموجود"
            ),
            "همبستگی با خود BTC محاسبه نمی‌شود و رأی مستقل تکراری ندارد.",
        ]) + "\n"
    bias_labels = {
        "BULLISH": "صعودی",
        "BEARISH": "نزولی",
        "MIXED": "ترکیبی",
        "UNAVAILABLE": "ناموجود",
    }
    relation_labels = {
        "BTC_SUPPORTS_SOL": "همسو با جهت SOL",
        "BTC_CONFLICTS_WITH_SOL": "در تعارض با جهت SOL",
        "BTC_MIXED": "جهت BTC ترکیبی است",
        "NO_SOL_DIRECTION": "جهت SOL هنوز مشخص نیست",
    }
    corr = context.get("sol_btc_correlation_6h")
    beta = context.get("sol_btc_beta_6h")
    oi = context.get("oi") or {}
    cvd = context.get("cvd") or {}
    parts = [
        "₿ زمینه بیت‌کوین (BTC-SWAP-USDT)",
        "روند 5m/15m/1h: "
        + "/".join(bias_labels.get(context.get("trend_" + tf), "ناموجود") for tf in ("5m", "15m", "1h")),
        "جهت بالاتر: " + bias_labels.get(context.get("bias"), "ناموجود")
        + " | " + relation_labels.get(context.get("sol_alignment"), "نامشخص"),
        "بازده BTC: "
        + "15m " + (f"{context['return_15m_pct']:+.3f}%" if isinstance(context.get("return_15m_pct"), (int, float)) else "ناموجود")
        + " | 1h " + (f"{context['return_1h_pct']:+.3f}%" if isinstance(context.get("return_1h_pct"), (int, float)) else "ناموجود")
        + " | 4h " + (f"{context['return_4h_pct']:+.3f}%" if isinstance(context.get("return_4h_pct"), (int, float)) else "ناموجود"),
        "همبستگی 6h SOL/BTC: "
        + (f"{corr:+.2f}" if isinstance(corr, (int, float)) else "ناموجود")
        + " | بتا: " + (f"{beta:+.2f}" if isinstance(beta, (int, float)) else "ناموجود"),
        "OI BTC: " + (f"{oi['change_pct']:+.3f}% / {oi.get('interval_bias', 'نامشخص')}" if oi.get("available") and isinstance(oi.get("change_pct"), (int, float)) else "ناموجود")
        + " | CVD BTC: " + (f"{cvd['net_delta_pct']:+.3f}% / {cvd.get('direction', 'نامشخص')}" if cvd.get("available") and isinstance(cvd.get("net_delta_pct"), (int, float)) else "ناموجود"),
        "⚠️ زمینه پژوهشی BTC فعلاً فیلترهای اصلی SOL را تغییر نمی‌دهد.",
    ]
    return "\n".join(parts) + "\n"
