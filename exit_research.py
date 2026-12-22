"""Conservative first-touch research for ATR-based Shadow exits."""

from __future__ import annotations

import math


def _finite_positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def classify_first_sl_tp1_touch(direction, entry_price, atr, candles):
    """Classify the first 1.5-ATR SL/TP1 touch using chronological 5m OHLC bars.

    Returns (status, candle_open_ms). If both barriers occur inside one candle,
    the result is AMBIGUOUS_SAME_CANDLE; OHLC data cannot establish intrabar order.
    """
    direction = str(direction or "").strip().upper()
    if direction not in {"LONG", "SHORT"}:
        return "INVALID_DIRECTION", None

    entry = _finite_positive(entry_price)
    atr_value = _finite_positive(atr)
    if entry is None or atr_value is None:
        return "DATA_UNAVAILABLE", None

    distance = 1.5 * atr_value
    if direction == "LONG":
        stop_price = entry - distance
        target_price = entry + distance
    else:
        stop_price = entry + distance
        target_price = entry - distance

    if stop_price <= 0 or target_price <= 0:
        return "INVALID_LEVELS", None

    parsed = []
    for candle in candles or []:
        try:
            open_ms = int(float(candle.get("time")))
            high = float(candle.get("high"))
            low = float(candle.get("low"))
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if not (math.isfinite(high) and math.isfinite(low)) or high < low:
            continue
        parsed.append((open_ms, high, low))

    parsed.sort(key=lambda item: item[0])

    for open_ms, high, low in parsed:
        if direction == "LONG":
            stop_hit = low <= stop_price
            target_hit = high >= target_price
        else:
            stop_hit = high >= stop_price
            target_hit = low <= target_price

        if stop_hit and target_hit:
            return "AMBIGUOUS_SAME_CANDLE", open_ms
        if stop_hit:
            return "STOP_LOSS_FIRST", open_ms
        if target_hit:
            return "TAKE_PROFIT_1_FIRST", open_ms

    return "NO_BARRIER_HIT", None
