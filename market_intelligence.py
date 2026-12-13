"""Research-only SOL market intelligence.

This module never emits or changes a trading signal. It computes descriptive
features from closed candles and public Toobit market-data snapshots.
"""
import csv
import json
import math
import os
import threading
from datetime import datetime, timezone


_WRITE_LOCK = threading.RLock()


def _number(value, default=None):
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except (TypeError, ValueError, OverflowError):
        pass
    return default


def _as_records(candles):
    if candles is None:
        return []
    if hasattr(candles, "to_dict"):
        try:
            candles = candles.to_dict("records")
        except TypeError:
            pass
    if not isinstance(candles, (list, tuple)):
        return []
    records = []
    for row in candles:
        if not isinstance(row, dict):
            continue
        normalized = {}
        for key in ("time", "open", "high", "low", "close", "volume"):
            normalized[key] = _number(row.get(key))
        if all(normalized.get(key) is not None for key in ("open", "high", "low", "close", "volume")):
            records.append(normalized)
    return records


def _level_equal(first, second, tolerance_pct=0.10):
    if first is None or second is None:
        return False
    denominator = (abs(first) + abs(second)) / 2.0
    return denominator > 0 and abs(first - second) / denominator * 100.0 <= tolerance_pct


def analyze_price_action(candles, pivot_left=2, pivot_right=2):
    """Heuristic market structure; pivots are only used after right-side confirmation."""
    rows = _as_records(candles)
    empty = {
        "status": "INSUFFICIENT_DATA",
        "structure_bias": "UNKNOWN",
        "bos": "NONE",
        "choch": "NONE",
        "sweep": "NONE",
        "equal_highs": False,
        "equal_lows": False,
        "fvg": "NONE",
        "fvg_size_pct": None,
        "order_block": None,
        "inducement_hint": "NONE",
        "last_swing_high": None,
        "last_swing_low": None,
        "close": rows[-1]["close"] if rows else None,
        "method_note": "الگوها heuristic هستند و تأیید قطعی ICT/SMC محسوب نمی‌شوند.",
    }
    if len(rows) < max(12, pivot_left + pivot_right + 5):
        return empty

    highs = []
    lows = []
    last_confirmed_index = len(rows) - pivot_right - 1
    for index in range(pivot_left, last_confirmed_index + 1):
        high = rows[index]["high"]
        low = rows[index]["low"]
        left_highs = [rows[j]["high"] for j in range(index - pivot_left, index)]
        right_highs = [rows[j]["high"] for j in range(index + 1, index + pivot_right + 1)]
        left_lows = [rows[j]["low"] for j in range(index - pivot_left, index)]
        right_lows = [rows[j]["low"] for j in range(index + 1, index + pivot_right + 1)]
        if all(high > item for item in left_highs + right_highs):
            highs.append({"index": index, "price": high})
        if all(low < item for item in left_lows + right_lows):
            lows.append({"index": index, "price": low})

    result = dict(empty)
    result["status"] = "OK"
    result["last_swing_high"] = highs[-1]["price"] if highs else None
    result["last_swing_low"] = lows[-1]["price"] if lows else None

    higher_highs = len(highs) >= 2 and highs[-1]["price"] > highs[-2]["price"]
    higher_lows = len(lows) >= 2 and lows[-1]["price"] > lows[-2]["price"]
    lower_highs = len(highs) >= 2 and highs[-1]["price"] < highs[-2]["price"]
    lower_lows = len(lows) >= 2 and lows[-1]["price"] < lows[-2]["price"]
    if higher_highs and higher_lows:
        result["structure_bias"] = "BULLISH"
    elif lower_highs and lower_lows:
        result["structure_bias"] = "BEARISH"

    current = rows[-1]
    previous_candle = rows[-2]
    previous_high = highs[-1]["price"] if highs else None
    previous_low = lows[-1]["price"] if lows else None
    if (
        previous_high is not None
        and previous_candle["close"] <= previous_high
        and current["close"] > previous_high
    ):
        result["bos"] = "BULLISH"
    elif (
        previous_low is not None
        and previous_candle["close"] >= previous_low
        and current["close"] < previous_low
    ):
        result["bos"] = "BEARISH"

    if result["structure_bias"] == "BEARISH" and result["bos"] == "BULLISH":
        result["choch"] = "BULLISH"
    elif result["structure_bias"] == "BULLISH" and result["bos"] == "BEARISH":
        result["choch"] = "BEARISH"

    if previous_high is not None and current["high"] > previous_high and current["close"] < previous_high:
        result["sweep"] = "HIGH_SWEEP"
    elif previous_low is not None and current["low"] < previous_low and current["close"] > previous_low:
        result["sweep"] = "LOW_SWEEP"

    result["equal_highs"] = any(
        _level_equal(highs[i]["price"], highs[j]["price"])
        for i in range(max(0, len(highs) - 4), len(highs))
        for j in range(i + 1, len(highs))
    )
    result["equal_lows"] = any(
        _level_equal(lows[i]["price"], lows[j]["price"])
        for i in range(max(0, len(lows) - 4), len(lows))
        for j in range(i + 1, len(lows))
    )

    if len(rows) >= 3:
        two_back = rows[-3]
        if current["low"] > two_back["high"]:
            result["fvg"] = "BULLISH"
            result["fvg_size_pct"] = round((current["low"] - two_back["high"]) / current["close"] * 100.0, 5)
        elif current["high"] < two_back["low"]:
            result["fvg"] = "BEARISH"
            result["fvg_size_pct"] = round((two_back["low"] - current["high"]) / current["close"] * 100.0, 5)

    # A simple last-opposite-candle zone after a confirmed close beyond a swing.
    if result["bos"] == "BULLISH":
        for row in reversed(rows[-8:-1]):
            if row["close"] < row["open"]:
                result["order_block"] = {"type": "BULLISH_CANDIDATE", "low": row["low"], "high": row["high"]}
                break
    elif result["bos"] == "BEARISH":
        for row in reversed(rows[-8:-1]):
            if row["close"] > row["open"]:
                result["order_block"] = {"type": "BEARISH_CANDIDATE", "low": row["low"], "high": row["high"]}
                break

    if result["sweep"] == "HIGH_SWEEP" and result["equal_highs"]:
        result["inducement_hint"] = "POSSIBLE_BUY_SIDE_LIQUIDITY_TRAP"
    elif result["sweep"] == "LOW_SWEEP" and result["equal_lows"]:
        result["inducement_hint"] = "POSSIBLE_SELL_SIDE_LIQUIDITY_TRAP"
    elif result["equal_highs"]:
        result["inducement_hint"] = "EQUAL_HIGHS_LIQUIDITY_POOL"
    elif result["equal_lows"]:
        result["inducement_hint"] = "EQUAL_LOWS_LIQUIDITY_POOL"

    return result


def analyze_volume_pressure(candles, lookback=20):
    """Volume/VSA-style descriptive readings, not deterministic pattern labels."""
    rows = _as_records(candles)
    result = {
        "status": "INSUFFICIENT_DATA",
        "volume_ratio": None,
        "range_ratio": None,
        "relative_volume": "UNKNOWN",
        "wide_range_high_volume": False,
        "near_recent_resistance": False,
        "near_recent_support": False,
        "no_demand_heuristic": False,
        "no_supply_heuristic": False,
        "note": "NDS/VSA برچسبی احتمالی است؛ حجم، دامنه و محل قیمت باید هم‌زمان دیده شوند و این به‌تنهایی سیگنال نیست.",
    }
    if len(rows) < lookback + 1:
        return result

    current = rows[-1]
    previous = rows[-lookback - 1:-1]
    average_volume = sum(item["volume"] for item in previous) / len(previous)
    ranges = [max(0.0, item["high"] - item["low"]) for item in previous]
    average_range = sum(ranges) / len(ranges) if ranges else 0.0
    current_range = max(0.0, current["high"] - current["low"])
    volume_ratio = current["volume"] / average_volume if average_volume > 0 else None
    range_ratio = current_range / average_range if average_range > 0 else None

    result.update({
        "status": "OK",
        "volume_ratio": round(volume_ratio, 3) if volume_ratio is not None else None,
        "range_ratio": round(range_ratio, 3) if range_ratio is not None else None,
        "relative_volume": (
            "HIGH" if volume_ratio is not None and volume_ratio >= 1.5
            else "LOW" if volume_ratio is not None and volume_ratio <= 0.70
            else "NORMAL" if volume_ratio is not None else "UNKNOWN"
        ),
        "wide_range_high_volume": bool(
            volume_ratio is not None and range_ratio is not None
            and volume_ratio >= 1.5 and range_ratio >= 1.3
        ),
    })

    last_two_volume = [item["volume"] for item in rows[-3:-1]]
    average_last_two = sum(last_two_volume) / len(last_two_volume) if last_two_volume else 0.0
    narrow_range = range_ratio is not None and range_ratio <= 0.70
    low_participation = (
        average_last_two > 0 and current["volume"] < average_last_two
        and volume_ratio is not None and volume_ratio <= 0.75
    )
    location_window = rows[-11:-1]
    recent_resistance = max(item["high"] for item in location_window)
    recent_support = min(item["low"] for item in location_window)
    near_resistance = current["high"] >= recent_resistance * 0.995
    near_support = current["low"] <= recent_support * 1.005
    up_close = current["close"] > current["open"]
    down_close = current["close"] < current["open"]
    result["near_recent_resistance"] = bool(near_resistance)
    result["near_recent_support"] = bool(near_support)
    result["no_demand_heuristic"] = bool(
        up_close and narrow_range and low_participation and near_resistance
    )
    result["no_supply_heuristic"] = bool(
        down_close and narrow_range and low_participation and near_support
    )
    return result


def _parse_levels(raw_levels, reverse=False):
    if not isinstance(raw_levels, list):
        return []
    levels = []
    for item in raw_levels:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        price = _number(item[0])
        quantity = _number(item[1])
        if price is None or quantity is None or price <= 0 or quantity <= 0:
            continue
        levels.append({"price": price, "quantity": quantity, "notional": price * quantity})
    return sorted(levels, key=lambda item: item["price"], reverse=reverse)


def _estimate_sweep(levels, notional, side, mid):
    remaining = notional
    quantity_filled = 0.0
    quote_filled = 0.0
    for level in levels:
        available = level["notional"]
        used = min(remaining, available)
        if used <= 0:
            continue
        quantity = used / level["price"]
        quantity_filled += quantity
        quote_filled += used
        remaining -= used
        if remaining <= max(1e-8, notional * 1e-10):
            break
    complete = remaining <= max(1e-8, notional * 1e-10)
    average_price = quote_filled / quantity_filled if quantity_filled > 0 else None
    slippage_bps = None
    if complete and average_price is not None and mid > 0:
        slippage_bps = ((average_price - mid) / mid * 10000.0) * (1 if side == "BUY" else -1)
    return {
        "side": side,
        "probe_notional_usdt": round(notional, 2),
        "complete": complete,
        "average_fill_price": round(average_price, 8) if average_price is not None else None,
        "estimated_slippage_bps": round(slippage_bps, 3) if slippage_bps is not None else None,
        "note": "برآورد فرضی یک‌طرفه از روی یک snapshot؛ نه لغزش واقعی اجرا و نه هزینه رفت‌وبرگشت.",
    }


def summarize_order_flow(order_book, recent_trades, probe_notional_usdt=1000.0, depth_levels=10):
    """Summarize top-of-book depth and recent aggressor-side trades."""
    result = {
        "status": "UNAVAILABLE",
        "best_bid": None,
        "best_ask": None,
        "mid_price": None,
        "spread_bps": None,
        "bid_depth_usdt": None,
        "ask_depth_usdt": None,
        "depth_imbalance_pct": None,
        "near_mid_bid_depth_usdt": None,
        "near_mid_ask_depth_usdt": None,
        "largest_bid_wall_share_pct": None,
        "largest_ask_wall_share_pct": None,
        "book_bias": "UNKNOWN",
        "buy_aggressor_usdt": None,
        "sell_aggressor_usdt": None,
        "trade_delta_usdt": None,
        "trade_delta_pct": None,
        "trade_bias": "UNKNOWN",
        "recent_trade_count": 0,
        "hypothetical_sweep": None,
    }
    if not isinstance(order_book, dict):
        return result
    bids = _parse_levels(order_book.get("b"), reverse=True)
    asks = _parse_levels(order_book.get("a"), reverse=False)
    if not bids or not asks:
        return result

    best_bid = bids[0]["price"]
    best_ask = asks[0]["price"]
    if best_ask < best_bid:
        return result
    mid = (best_bid + best_ask) / 2.0
    spread = (best_ask - best_bid) / mid * 10000.0 if mid > 0 else None
    bid_top = bids[:depth_levels]
    ask_top = asks[:depth_levels]
    bid_depth = sum(item["notional"] for item in bid_top)
    ask_depth = sum(item["notional"] for item in ask_top)
    total_depth = bid_depth + ask_depth
    imbalance = ((bid_depth - ask_depth) / total_depth * 100.0) if total_depth > 0 else None
    band = 0.0025
    near_bids = sum(item["notional"] for item in bids if item["price"] >= mid * (1.0 - band))
    near_asks = sum(item["notional"] for item in asks if item["price"] <= mid * (1.0 + band))
    largest_bid_share = max((item["notional"] for item in bid_top), default=0.0) / bid_depth * 100.0 if bid_depth > 0 else None
    largest_ask_share = max((item["notional"] for item in ask_top), default=0.0) / ask_depth * 100.0 if ask_depth > 0 else None

    probe = _number(probe_notional_usdt, 1000.0)
    if probe is None or probe <= 0:
        probe = 1000.0
    buy_total = 0.0
    sell_total = 0.0
    trade_count = 0
    if isinstance(recent_trades, list):
        for trade in recent_trades:
            if not isinstance(trade, dict):
                continue
            price = _number(trade.get("p"))
            quantity = _number(trade.get("q"))
            if price is None or quantity is None or price <= 0 or quantity <= 0:
                continue
            notional = price * quantity
            ibm = trade.get("ibm")
            buyer_is_maker = ibm is True or str(ibm).strip().lower() in {"true", "1"}
            if buyer_is_maker:
                sell_total += notional
            else:
                buy_total += notional
            trade_count += 1

    trade_total = buy_total + sell_total
    delta = buy_total - sell_total
    delta_pct = delta / trade_total * 100.0 if trade_total > 0 else None
    trade_bias = "UNKNOWN"
    if imbalance is not None and imbalance >= 15:
        book_bias = "BUY_PRESSURE"
    elif imbalance is not None and imbalance <= -15:
        book_bias = "SELL_PRESSURE"
    else:
        book_bias = "BALANCED"
    if delta_pct is not None and delta_pct >= 15:
        trade_bias = "BUY_AGGRESSOR"
    elif delta_pct is not None and delta_pct <= -15:
        trade_bias = "SELL_AGGRESSOR"
    elif delta_pct is not None:
        trade_bias = "BALANCED"

    return {
        "status": "OK",
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": round(mid, 8),
        "spread_bps": round(spread, 3) if spread is not None else None,
        "bid_depth_usdt": round(bid_depth, 2),
        "ask_depth_usdt": round(ask_depth, 2),
        "depth_imbalance_pct": round(imbalance, 2) if imbalance is not None else None,
        "near_mid_bid_depth_usdt": round(near_bids, 2),
        "near_mid_ask_depth_usdt": round(near_asks, 2),
        "largest_bid_wall_share_pct": round(largest_bid_share, 2) if largest_bid_share is not None else None,
        "largest_ask_wall_share_pct": round(largest_ask_share, 2) if largest_ask_share is not None else None,
        "book_bias": book_bias,
        "buy_aggressor_usdt": round(buy_total, 2),
        "sell_aggressor_usdt": round(sell_total, 2),
        "trade_delta_usdt": round(delta, 2),
        "trade_delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
        "trade_bias": trade_bias,
        "recent_trade_count": trade_count,
        "hypothetical_sweep": {
            "buy": _estimate_sweep(asks, probe, "BUY", mid),
            "sell": _estimate_sweep(bids, probe, "SELL", mid),
        },
    }


def _source_direction(value):
    if value in {"BULLISH", "BUY_PRESSURE", "BUY_AGGRESSOR"}:
        return "LONG"
    if value in {"BEARISH", "SELL_PRESSURE", "SELL_AGGRESSOR"}:
        return "SHORT"
    return None


def build_market_intelligence(frames, signal_direction="NO TRADE", order_book=None,
                              recent_trades=None, probe_notional_usdt=1000.0,
                              context=None):
    """Build research-only multi-layer features; never changes signal_direction."""
    context = dict(context) if isinstance(context, dict) else {}
    price_action = {}
    volume_pressure = {}
    for timeframe in ("5m", "15m", "1h"):
        candles = (frames or {}).get(timeframe)
        price_action[timeframe] = analyze_price_action(candles)
        volume_pressure[timeframe] = analyze_volume_pressure(candles)

    order_flow = summarize_order_flow(
        order_book, recent_trades, probe_notional_usdt=probe_notional_usdt
    )

    expected_side = "LONG" if signal_direction == "LONG" else "SHORT" if signal_direction == "SHORT" else None
    confirmations = []
    contradictions = []
    if expected_side:
        for timeframe, features in price_action.items():
            side = _source_direction(features.get("structure_bias"))
            if side == expected_side:
                confirmations.append("STRUCTURE_" + timeframe)
            elif side:
                contradictions.append("STRUCTURE_" + timeframe)
        for name, value in (("ORDER_BOOK", order_flow.get("book_bias")),
                            ("RECENT_TRADES", order_flow.get("trade_bias"))):
            side = _source_direction(value)
            if side == expected_side:
                confirmations.append(name)
            elif side:
                contradictions.append(name)

        vwap_position = context.get("vwap_position")
        if (expected_side == "LONG" and vwap_position == "ABOVE") or (
            expected_side == "SHORT" and vwap_position == "BELOW"
        ):
            confirmations.append("DAILY_VWAP")
        elif (expected_side == "LONG" and vwap_position == "BELOW") or (
            expected_side == "SHORT" and vwap_position == "ABOVE"
        ):
            contradictions.append("DAILY_VWAP")

        if context.get("long_confirmation") is True and expected_side == "LONG":
            confirmations.append("EXISTING_OI_CVD")
        elif context.get("short_confirmation") is True and expected_side == "SHORT":
            confirmations.append("EXISTING_OI_CVD")
        elif (
            context.get("long_confirmation") is True and expected_side == "SHORT"
        ) or (
            context.get("short_confirmation") is True and expected_side == "LONG"
        ):
            contradictions.append("EXISTING_OI_CVD")

        verified_news_bias = context.get("news_verified_bias")
        if verified_news_bias == "BULLISH" and expected_side == "LONG":
            confirmations.append("VERIFIED_NEWS")
        elif verified_news_bias == "BEARISH" and expected_side == "SHORT":
            confirmations.append("VERIFIED_NEWS")
        elif verified_news_bias == "BEARISH" and expected_side == "LONG":
            contradictions.append("VERIFIED_NEWS")
        elif verified_news_bias == "BULLISH" and expected_side == "SHORT":
            contradictions.append("VERIFIED_NEWS")

        if contradictions and len(contradictions) > len(confirmations):
            consistency = "CONTRADICTORY"
        elif confirmations and not contradictions:
            consistency = "ALIGNED"
        elif confirmations and contradictions:
            consistency = "MIXED"
        else:
            consistency = "INSUFFICIENT_EVIDENCE"
    else:
        consistency = "NO_DIRECTION"

    all_times = _as_records((frames or {}).get("5m"))
    candle_time = all_times[-1].get("time") if all_times else None
    return {
        "status": "OK" if any(value.get("status") == "OK" for value in price_action.values()) else "PARTIAL",
        "research_only": True,
        "signal_direction_unchanged": signal_direction,
        "candle_time_5m": int(candle_time) if candle_time is not None else None,
        "price_action": price_action,
        "volume_pressure": volume_pressure,
        "order_flow": order_flow,
        "existing_context": {
            key: context.get(key) for key in (
                "vwap_position", "vwap_distance_pct", "oi_available",
                "oi_change_sol_pct", "oi_interval_bias", "cvd_available",
                "cvd_net_delta_pct", "cvd_direction", "long_confirmation",
                "short_confirmation", "news_fresh", "news_bias",
                "news_verified_bias", "news_highest_severity",
                "btc_market_context",
            ) if key in context
        },
        "signal_consistency": {
            "status": consistency,
            "confirmations": confirmations,
            "contradictions": contradictions,
            "note": "سازگاری پژوهشی است؛ در امتیاز، فیلتر یا وضعیت سیگنال دخالت ندارد.",
        },
        "empirical_expectancy": {
            "status": "INSUFFICIENT_INDEPENDENT_OUTCOME_DATA",
            "note": "تا جمع‌آوری نمونه‌های مستقل و نتیجه‌دار، احتمال برد یا امیدریاضی عددی گزارش نمی‌شود.",
        },
        "signal_validity": {
            "status": "NOT_YET_CALIBRATED",
            "note": "اعتبار زمانی و قواعد ابطال پایدار پس از گردآوری و آزمون نمونه‌ها کالیبره می‌شوند.",
        },
    }


def append_market_intelligence_csv(path, intelligence, symbol, bot_direction):
    """Append once per closed 5m candle; repeated manual checks do not duplicate rows."""
    if not isinstance(intelligence, dict):
        return False
    candle_time = intelligence.get("candle_time_5m")
    if candle_time is None:
        return False
    columns = [
        "recorded_at_utc", "candle_time_5m", "symbol", "bot_direction",
        "consistency", "order_book_status", "trade_count", "features_json",
    ]
    with _WRITE_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                with open(path, "r", newline="", encoding="utf-8-sig") as source:
                    last_row = None
                    for last_row in csv.DictReader(source):
                        pass
                if last_row and str(last_row.get("candle_time_5m")) == str(candle_time):
                    return False
            except (OSError, csv.Error):
                pass

        flow = intelligence.get("order_flow", {})
        consistency = intelligence.get("signal_consistency", {})
        row = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "candle_time_5m": candle_time,
            "symbol": symbol,
            "bot_direction": bot_direction,
            "consistency": consistency.get("status", "UNKNOWN"),
            "order_book_status": flow.get("status", "UNKNOWN"),
            "trade_count": flow.get("recent_trade_count", 0),
            "features_json": json.dumps(intelligence, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        }
        file_exists = os.path.exists(path) and os.path.getsize(path) > 0
        with open(path, "a", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=columns)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
            destination.flush()
        return True


def format_market_intelligence(intelligence):
    """Persian compact report for the Telegram analysis screen."""
    if not isinstance(intelligence, dict):
        return "🧠 هوشمندی بازار: داده پژوهشی در دسترس نیست.\n"
    consistency = intelligence.get("signal_consistency", {})
    status_labels = {
        "ALIGNED": "هم‌راستایی نسبی",
        "CONTRADICTORY": "تعارض بیشتر از تأییدها",
        "MIXED": "ترکیبی",
        "INSUFFICIENT_EVIDENCE": "شواهد ناکافی",
        "NO_DIRECTION": "جهت سیگنال مشخص نیست",
    }
    flow = intelligence.get("order_flow", {})
    action = intelligence.get("price_action", {}).get("5m", {})
    action_15m = intelligence.get("price_action", {}).get("15m", {})
    action_1h = intelligence.get("price_action", {}).get("1h", {})
    volume = intelligence.get("volume_pressure", {}).get("5m", {})
    spread = flow.get("spread_bps")
    imbalance = flow.get("depth_imbalance_pct")
    delta = flow.get("trade_delta_pct")
    sweep = flow.get("hypothetical_sweep") or {}
    buy_sweep = sweep.get("buy") or {}
    sell_sweep = sweep.get("sell") or {}
    buy_slippage = buy_sweep.get("estimated_slippage_bps")
    sell_slippage = sell_sweep.get("estimated_slippage_bps")
    def _slippage_label(side, estimate, item):
        if not item:
            return side + ": ناموجود"
        if not item.get("complete"):
            return side + ": عمق ناکافی"
        return side + ": " + f"{estimate:.2f} bps" if isinstance(estimate, (int, float)) else side + ": ناموجود"
    slippage_label = (
        "لغزش فرضی یک‌طرفه (سفارش آزمایشی "
        + str(buy_sweep.get("probe_notional_usdt", sell_sweep.get("probe_notional_usdt", "؟")))
        + " USDT): "
        + _slippage_label("خرید", buy_slippage, buy_sweep)
        + " | "
        + _slippage_label("فروش", sell_slippage, sell_sweep)
    )
    nds_label = (
        "احتمال No Demand" if volume.get("no_demand_heuristic")
        else "احتمال No Supply" if volume.get("no_supply_heuristic")
        else "الگوی NDS مشخص نیست"
    )
    wall_label = (
        f"سهم بزرگ‌ترین دیوار خرید/فروش: {flow['largest_bid_wall_share_pct']:.1f}%/"
        f"{flow['largest_ask_wall_share_pct']:.1f}%"
        if isinstance(flow.get("largest_bid_wall_share_pct"), (int, float))
        and isinstance(flow.get("largest_ask_wall_share_pct"), (int, float))
        else "تمرکز دیوارها ناموجود"
    )
    lines = [
        "🧠 هوشمندی بازار (پژوهشی؛ بدون اثر بر سیگنال)",
        "ساختار 5m/15m/1h: "
        + "/".join(str(item.get("structure_bias", "نامشخص")) for item in (action, action_15m, action_1h)),
        "BOS: " + str(action.get("bos", "NONE")) + " | CHoCH: " + str(action.get("choch", "NONE")),
        "Sweep: " + str(action.get("sweep", "NONE")) + " | FVG: " + str(action.get("fvg", "NONE")),
        "Inducement/LIT heuristic: " + str(action.get("inducement_hint", "NONE")),
        "نسبت حجم 5m: " + (f"{volume['volume_ratio']:.2f}x" if isinstance(volume.get("volume_ratio"), (int, float)) else "ناموجود")
        + " | NDS/VSA: " + nds_label,
        "Order Book: " + (
            f"عدم‌تعادل {imbalance:+.1f}% | Spread {spread:.1f} bps"
            if isinstance(imbalance, (int, float)) and isinstance(spread, (int, float))
            else "داده در دسترس نیست"
        ),
        "دیوارها: " + wall_label,
        "Delta معاملات اخیر: " + (f"{delta:+.1f}%" if isinstance(delta, (int, float)) else "ناموجود"),
        slippage_label,
        "سازگاری چندلایه با جهت فعلی: " + status_labels.get(consistency.get("status"), "نامشخص"),
        "این برچسب‌ها تخمینی‌اند؛ احتمال برد/امیدریاضی هنوز به‌دلیل نبود نمونه مستقل کافی محاسبه نمی‌شود.",
    ]
    return "\n".join(lines) + "\n"
