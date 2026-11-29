import os
import csv
import json
import tempfile
import asyncio
import threading
import time
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, ContextTypes, MessageHandler, filters
)
from telegram.error import InvalidToken

load_dotenv()
TOKEN = os.getenv("BOT_TOKEN")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s event=%(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

# Telegram's HTTP client normally logs full request URLs at INFO level.
# Those URLs contain the bot token, so suppress request-detail logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

TELEGRAM_API_URL_RE = re.compile(
    r"(?i)(https?://api\.telegram\.org/bot)[^/\s\"']+"
)
TELEGRAM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d{6,}:[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
)


class SecretRedactingFormatter(logging.Formatter):
    """Redact Telegram bot tokens from messages and formatted tracebacks."""

    def format(self, record):
        rendered = super().format(record)
        if TOKEN:
            rendered = rendered.replace(TOKEN, "[REDACTED_TELEGRAM_TOKEN]")
        rendered = TELEGRAM_API_URL_RE.sub(
            r"\1[REDACTED_TELEGRAM_TOKEN]", rendered
        )
        rendered = TELEGRAM_TOKEN_RE.sub("[REDACTED_TELEGRAM_TOKEN]", rendered)
        return rendered


logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
)
for _handler in logging.getLogger().handlers:
    _handler.setFormatter(
        SecretRedactingFormatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    )

logger = logging.getLogger("sol_futures_bot")

BASE = "https://api.toobit.com"
SYMBOL = "SOL-SWAP-USDT"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE_DIR, "signals.csv")
STATE_FILE = os.path.join(BASE_DIR, "bot_state.json")

CSV_FIELDS = [
    "time", "price", "direction", "bias",
    "long", "short", "rsi", "volume",
    "atr", "sl", "tp1", "tp2", "tp3"
]
CHAT_IDS = set()
LAST_ALERT_STATUS = {}

# Protects CSV and small state-file writes.
HISTORY_LOCK = threading.Lock()
STATE_LOCK = threading.RLock()

# Toobit kline interval lengths in milliseconds.
INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
}

RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


def request_json(url, params=None, timeout=15, max_attempts=3):
    """GET JSON with bounded retries for transient network/API failures."""
    if max_attempts < 1:
        raise ValueError("max_attempts باید حداقل ۱ باشد")

    last_error = None
    for attempt in range(1, max_attempts + 1):
        response = None
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as error:
            last_error = error
            status = error.response.status_code if error.response is not None else None
            if status not in RETRYABLE_HTTP_STATUSES:
                raise
        except (requests.Timeout, requests.ConnectionError) as error:
            last_error = error
            status = None

        if attempt >= max_attempts:
            break

        retry_after = None
        if response is not None and response.status_code == 429:
            try:
                retry_after = float(response.headers.get("Retry-After", ""))
            except (TypeError, ValueError):
                retry_after = None

        delay = min(5.0, max(0.0, retry_after)) if retry_after is not None else (
            0.5 * (2 ** (attempt - 1)) + random.uniform(0.0, 0.2)
        )
        logger.warning(
            "http_retry attempt=%d max_attempts=%d delay_s=%.2f status=%s error_type=%s",
            attempt, max_attempts, delay, status, type(last_error).__name__
        )
        time.sleep(delay)

    logger.error(
        "http_request_failed attempts=%d status=%s error_type=%s",
        max_attempts,
        getattr(getattr(last_error, "response", None), "status_code", None),
        type(last_error).__name__ if last_error else "unknown",
    )
    if last_error is not None:
        raise last_error
    raise RuntimeError("درخواست HTTP ناموفق بود")


MAIN_MENU = ReplyKeyboardMarkup(
    [
        ["📊 تحلیل بازار SOL"],
        ["💰 قیمت لحظه‌ای", "📜 پنج تحلیل آخر"],
        ["ℹ️ راهنما"]
    ],
    resize_keyboard=True,
    is_persistent=True
)


def _write_state_locked():
    """Atomically persist registered chats and last alert states."""
    payload = {
        "version": 1,
        "chat_ids": sorted(int(chat_id) for chat_id in CHAT_IDS),
        "last_alert_status": {
            str(int(chat_id)): str(status)
            for chat_id, status in LAST_ALERT_STATUS.items()
        },
    }

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=".bot_state_",
            suffix=".tmp",
            dir=BASE_DIR,
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            json.dump(payload, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, STATE_FILE)
    except Exception:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise


def save_state():
    """Save state without allowing a disk error to crash the bot."""
    with STATE_LOCK:
        try:
            _write_state_locked()
        except Exception as error:
            logger.exception("state_save_failed")


def load_state():
    """Restore registered chats and alert states after a restart/deploy."""
    if not os.path.exists(STATE_FILE):
        logger.info("state_not_found users_must_register_with_start")
        return

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as state_file:
            payload = json.load(state_file)

        if not isinstance(payload, dict):
            raise ValueError("Saved bot state must be a JSON object")

        loaded_chat_ids = set()
        for chat_id in payload.get("chat_ids", []):
            try:
                loaded_chat_ids.add(int(chat_id))
            except (TypeError, ValueError):
                continue

        valid_statuses = {"WAIT_LONG", "WAIT_SHORT", "LONG", "SHORT", "NO TRADE"}
        loaded_statuses = {}
        raw_statuses = payload.get("last_alert_status", {})
        if isinstance(raw_statuses, dict):
            for chat_id, status in raw_statuses.items():
                try:
                    normalized_id = int(chat_id)
                except (TypeError, ValueError):
                    continue
                if isinstance(status, str) and status in valid_statuses:
                    loaded_statuses[normalized_id] = status

        with STATE_LOCK:
            CHAT_IDS.clear()
            CHAT_IDS.update(loaded_chat_ids)
            LAST_ALERT_STATUS.clear()
            LAST_ALERT_STATUS.update(loaded_statuses)

        logger.info(
            "state_restored chat_count=%d alert_status_count=%d",
            len(CHAT_IDS), len(LAST_ALERT_STATUS),
        )
    except Exception as error:
        # Do not overwrite a damaged state file automatically; preserve it for inspection.
        logger.exception("state_load_failed starting_with_in_memory_state")


def register_chat(chat_id):
    with STATE_LOCK:
        CHAT_IDS.add(int(chat_id))
        save_state()


def set_alert_status(chat_id, status):
    with STATE_LOCK:
        LAST_ALERT_STATUS[int(chat_id)] = str(status)
        save_state()


def save_history(d):
    row = {
        "time": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "price": d["price"],
        "direction": d["direction"],
        "bias": d["bias"],
        "long": d["long"],
        "short": d["short"],
        "rsi": d["rsi"],
        "volume": d["volume"],
        "atr": d["atr"],
        "sl": d.get("sl", ""),
        "tp1": d.get("tp1", ""),
        "tp2": d.get("tp2", ""),
        "tp3": d.get("tp3", "")
    }

    with HISTORY_LOCK:
        file_exists = os.path.exists(HISTORY_FILE)
        with open(
            HISTORY_FILE,
            "a",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)

            if not file_exists or os.path.getsize(HISTORY_FILE) == 0:
                writer.writeheader()

            writer.writerow(row)


def get_candles(interval):
    """Fetch a historical window and retain only fully closed candles."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"تایم‌فریم پشتیبانی‌نشده: {interval}")

    interval_ms = INTERVAL_MS[interval]
    end_time = int(time.time() * 1000)
    # Request a little more than the required 150 bars so filtering the
    # currently-open candle still leaves enough historical data.
    start_time = end_time - interval_ms * 160

    data = request_json(
        BASE + "/quote/v1/klines",
        params={
            "symbol": SYMBOL,
            "interval": interval,
            "startTime": start_time,
            "endTime": end_time,
            "limit": 160,
        },
        timeout=15,
        max_attempts=3,
    )

    if not isinstance(data, list):
        raise ValueError("پاسخ کندل Toobit در قالب مورد انتظار نیست")

    if any(not isinstance(row, (list, tuple)) or len(row) < 11 for row in data):
        raise ValueError("ساختار اطلاعات کندل ناقص است")

    if len(data) < 61:
        raise ValueError(f"تعداد کندل‌های دریافتی برای {interval} کافی نیست: {len(data)}")

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "ignore", "quote_volume", "trades",
        "buy_volume", "buy_quote"
    ])

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "open", "high", "low", "close", "volume"])
    df = df.sort_values("time").drop_duplicates(subset=["time"])

    # Do not rely on dropping the last returned row: explicitly exclude any
    # candle whose scheduled close time is still in the future.
    now_ms = int(time.time() * 1000)
    df = df[df["time"] + interval_ms <= now_ms]

    if len(df) < 60:
        raise ValueError(
            f"پس از حذف کندل باز، دادهٔ بسته‌شدهٔ کافی برای {interval} باقی نماند: {len(df)}"
        )

    df = df.tail(150).copy().reset_index(drop=True)
    return df


def get_market_price():
    ticker = request_json(
        BASE + "/quote/v1/contract/ticker/price",
        params={"symbol": SYMBOL},
        timeout=15,
        max_attempts=3,
    )

    if isinstance(ticker, list):
        if not ticker:
            raise ValueError("قیمت بازار دریافت نشد")
        item = ticker[0]
    elif isinstance(ticker, dict):
        item = ticker
    else:
        raise ValueError("ساختار پاسخ قیمت نامعتبر است")

    price_value = item.get("p", item.get("price"))
    if price_value is None:
        raise ValueError("فیلد قیمت در پاسخ Toobit وجود ندارد")

    price = float(price_value)
    if not pd.notna(price) or price <= 0:
        raise ValueError("قیمت دریافتی نامعتبر است")
    return price
    
def check_openmarket_connection():
    api_key = os.getenv("OPENMARKET_API_KEY")

    if not api_key:
        raise RuntimeError("OPENMARKET_API_KEY تنظیم نشده است")

    headers = {
        "X-OpenMarket-Key": api_key
    }

    # Discover SOL perpetual markets on Binance Futures.
    markets_response = requests.get(
        "https://api.openmarket.xyz/v1/markets",
        params={
            "exchange": "BINANCE_FUTURES",
            "coin": "SOL",
            "category": "PERPETUAL",
            "pageSize": 10,
        },
        headers=headers,
        timeout=12,
    )
    markets_response.raise_for_status()

    
   

    
    markets_data = markets_response.json()

    if not isinstance(markets_data, dict):
        raise ValueError("ساختار پاسخ OpenMarket نامعتبر است")

    symbols = markets_data.get("symbols", [])

    if not isinstance(symbols, list):
        raise ValueError("فهرست بازارهای OpenMarket نامعتبر است")

    sol_markets = [
        {
            "exchange": item.get("exchange"),
            "rawSymbol": item.get("rawSymbol"),
            "normalizedSymbol": item.get("normalizedSymbol"),
            "category": item.get("category"),
        }
        for item in symbols
        if isinstance(item, dict)
    ]

    if not sol_markets:
        raise ValueError("SOL Perpetual در Binance Futures پیدا نشد")

    # Check API usage without consuming data-query weight.



    usage_response = requests.get(
        "https://api.openmarket.xyz/v1/usage",
        headers=headers,
        timeout=12,
    )
    usage_response.raise_for_status()

    usage = usage_response.json()

    if not isinstance(usage, dict):
        raise ValueError("ساختار سهمیه OpenMarket نامعتبر است")

    return {
        "authenticated": True,
        "sol_markets": sol_markets,
        "limit": usage.get("limit"),
        "remaining": usage.get("remaining"),
        "used": usage.get("used"),
    }
async def openmarket_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "در حال بررسی اتصال OpenMarket ..."
    )

    try:
        data = await asyncio.to_thread(check_openmarket_connection)

        markets = data["sol_markets"]

        market_text = "\n".join(
            f"• {item.get('rawSymbol')} | {item.get('category')}"
            for item in markets[:5]
        )

        message = (
            "✅ اتصال OpenMarket موفق بود\n"
            "━━━━━━━━━━━━━━\n"
            f"وضعیت احراز هویت: موفق\n"
            f"تعداد بازارهای SOL: {len(markets)}\n"
            f"بازارهای پیدا شده:\n{market_text}\n"
            "━━━━━━━━━━━━━━\n"
            f"سهمیه کل: {data['limit']}\n"
            f"سهمیه باقی‌مانده: {data['remaining']}\n"
            f"مصرف‌شده: {data['used']}\n"
        )

        await update.message.reply_text(message)

        logger.info(
            "openmarket_test_success markets=%d remaining=%s",
            len(markets),
            data["remaining"],
        )

    except requests.HTTPError as error:
        status = (
            error.response.status_code
            if error.response is not None else 0
        )

        logger.warning("openmarket_http_error status=%d", status)

        if status in (401, 403):
            message = "کلید API نامعتبر است یا دسترسی لازم را ندارد."
        elif status == 429:
            message = "محدودیت درخواست OpenMarket فعال شده است."
        else:
            message = f"خطای HTTP از OpenMarket: {status}"

        await update.message.reply_text(
            "❌ اتصال کامل نشد.\n" + message
        )

    except requests.RequestException as error:
        logger.warning(
            "openmarket_network_error type=%s",
            type(error).__name__,
        )
        await update.message.reply_text(
            "❌ ارتباط شبکه با OpenMarket برقرار نشد."
        )

    except Exception as error:
        logger.exception("openmarket_test_failed")
        await update.message.reply_text(
            f"❌ آزمایش ناموفق بود: {type(error).__name__}"
        )





def get_openmarket_open_interest():
    api_key = os.getenv("OPENMARKET_API_KEY")

    if not api_key:
        raise RuntimeError("OPENMARKET_API_KEY تنظیم نشده است")

    now_seconds = int(time.time())
    end_seconds = (now_seconds // 300) * 300
    from_seconds = end_seconds - 3600

    base_params = {
        "type": "OPEN_INTEREST_AGG",
        "exchange": "BINANCE_FUTURES",
        "rawSymbol": "SOLUSDT",
        "interval": "FIVE_MINUTES",
        "from": from_seconds,
        "period": 3600,
    }

    headers = {"X-OpenMarket-Key": api_key}
    url = "https://api.openmarket.xyz/v1/points"

    def fetch_oi(params):
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("ساختار پاسخ OpenMarket نامعتبر است")

        series = payload.get("series", [])

        if not isinstance(series, list):
            raise ValueError("ساختار سری OI نامعتبر است")

        records = {}

        for item in series:
            if not isinstance(item, dict):
                continue

            market = item.get("id", {})

            if not isinstance(market, dict):
                continue

            if (
                market.get("exchange") != "BINANCE_FUTURES"
                or market.get("rawSymbol") != "SOLUSDT"
            ):
                continue

            points = item.get("points", [])

            for entry in points:
                if not isinstance(entry, dict):
                    continue

                point = entry.get("Point", {})

                if not isinstance(point, dict):
                    continue

                timestamp = point.get("timestamp", {})

                if isinstance(timestamp, dict):
                    timestamp = timestamp.get("s")

                try:
                    timestamp = int(timestamp)
                    open_value = point.get("open")
                    close_value = float(point["close"])

                    if open_value is not None:
                        open_value = float(open_value)

                except (TypeError, ValueError, KeyError):
                    continue

                if not (
                    from_seconds <= timestamp
                    and timestamp + 300 <= end_seconds
                    and close_value > 0
                ):
                    continue

                if open_value is not None and open_value <= 0:
                    continue

                records[timestamp] = {
                    "open": open_value,
                    "close": close_value,
                }

        if not records:
            raise ValueError("داده Open Interest پیدا نشد")

        return records

    # Request 1: raw OI in SOL.
    raw_records = fetch_oi(base_params)

    # Request 2: USD-normalized OI.
    usd_params = dict(base_params)
    usd_params["transform.normalize.quote"] = "USD"
    usd_records = fetch_oi(usd_params)

    # Compare only timestamps present in both responses.
    common_times = sorted(
        set(raw_records).intersection(usd_records)
    )

    expected_times = list(range(from_seconds, end_seconds, 300))

    if common_times != expected_times:
        missing = len(set(expected_times) - set(common_times))
        raise ValueError(
            f"داده یک ساعت کامل نیست؛ "
            f"۱۲ نقطه لازم است و {len(common_times)} نقطه دریافت شد. "
            f"نقاط مفقود: {missing}"
        )

    first_time = common_times[0]
    first_time = common_times[0]
    last_time = common_times[-1]

    raw_start = raw_records[first_time]["open"]
    raw_end = raw_records[last_time]["close"]

    usd_start = usd_records[first_time]["open"]
    usd_end = usd_records[last_time]["close"]

    if any(value is None for value in [
        raw_start, raw_end, usd_start, usd_end
    ]):
        raise ValueError("مقدار باز یا بسته OI ناقص است")

    raw_change = raw_end - raw_start
    usd_change = usd_end - usd_start

    raw_change_pct = raw_change / raw_start * 100
    usd_change_pct = usd_change / usd_start * 100

    rising = 0
    falling = 0
    unchanged = 0

    for previous_time, current_time in zip(
        common_times, common_times[1:]
    ):
        previous = raw_records[previous_time]["close"]
        current = raw_records[current_time]["close"]

        if current > previous:
            rising += 1
        elif current < previous:
            falling += 1
        else:
            unchanged += 1

    if raw_change > 0:
        direction = "INCREASED"
    elif raw_change < 0:
        direction = "DECREASED"
    else:
        direction = "UNCHANGED"

    if rising > falling:
        interval_bias = "MORE_RISING"
    elif falling > rising:
        interval_bias = "MORE_FALLING"
    else:
        interval_bias = "MIXED"

    return {
        "symbol": "SOLUSDT",
        "exchange": "BINANCE_FUTURES",
        "interval": "FIVE_MINUTES",

        "start_oi_sol": raw_start,
        "end_oi_sol": raw_end,
        "change_oi_sol": raw_change,
        "change_oi_sol_pct": raw_change_pct,

        "start_oi_usd": usd_start,
        "end_oi_usd": usd_end,
        "change_oi_usd": usd_change,
        "change_oi_usd_pct": usd_change_pct,

        "change_direction": direction,
        "interval_bias": interval_bias,

        "rising_intervals": rising,
        "falling_intervals": falling,
        "unchanged_intervals": unchanged,

        "points_received": len(common_times),
        "start_timestamp": first_time,
        "end_timestamp": last_time + 300,
    }




def get_openmarket_cvd():
    api_key = os.getenv("OPENMARKET_API_KEY")

    if not api_key:
        raise RuntimeError("OPENMARKET_API_KEY تنظیم نشده است")

    end_seconds = (int(time.time()) // 300) * 300
    from_seconds = end_seconds - 3600

    response = requests.get(
        "https://api.openmarket.xyz/v1/points",
        params={
            "type": "TRADE_AGG",
            "exchange": "BINANCE_FUTURES",
            "rawSymbol": "SOLUSDT",
            "interval": "FIVE_MINUTES",
            "from": from_seconds,
            "period": 3600,
            "transform.normalize.quote": "USD",
        },
        headers={"X-OpenMarket-Key": api_key},
        timeout=15,
    )

    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, dict):
        raise ValueError("ساختار پاسخ CVD نامعتبر است")

    series = payload.get("series", [])

    if not isinstance(series, list):
        raise ValueError("فهرست سری‌های CVD نامعتبر است")

    volumes = {
        "BUY": {},
        "SELL": {},
    }

    for item in series:
        if not isinstance(item, dict):
            continue

        market = item.get("id", {})

        if not isinstance(market, dict):
            continue

        if (
            market.get("exchange") != "BINANCE_FUTURES"
            or market.get("rawSymbol") != "SOLUSDT"
        ):
            continue

        side = market.get("side")

        if side not in ("BUY", "SELL"):
            continue

        points = item.get("points", [])

        for entry in points:
            if not isinstance(entry, dict):
                continue

            point = entry.get("Point", {})

            if not isinstance(point, dict):
                continue

            timestamp = point.get("timestamp", {})

            if isinstance(timestamp, dict):
                timestamp = timestamp.get("s")

            try:
                timestamp = int(timestamp)
                volume = float(point["volume"])
            except (TypeError, ValueError, KeyError):
                continue

            if not (
                from_seconds <= timestamp
                and timestamp + 300 <= end_seconds
                and 0 <= volume < float("inf")
            ):
                continue

            volumes[side][timestamp] = volume

    expected_times = list(
        range(from_seconds, end_seconds, 300)
    )

    buy_times = set(volumes["BUY"])
    sell_times = set(volumes["SELL"])
    expected_set = set(expected_times)

    if buy_times != expected_set or sell_times != expected_set:
        raise ValueError(
            "داده خرید و فروش کامل نیست؛ "
            f"BUY: {len(buy_times)}/12، "
            f"SELL: {len(sell_times)}/12"
        )

    buy_total = sum(
        volumes["BUY"][t] for t in expected_times
    )
    sell_total = sum(
        volumes["SELL"][t] for t in expected_times
    )

    deltas = [
        volumes["BUY"][t] - volumes["SELL"][t]
        for t in expected_times
    ]

    net_delta = sum(deltas)
    total_volume = buy_total + sell_total

    if total_volume <= 0:
        raise ValueError("حجم معاملات برای محاسبه CVD کافی نیست")

    positive = sum(value > 0 for value in deltas)
    negative = sum(value < 0 for value in deltas)
    unchanged = sum(value == 0 for value in deltas)

    if net_delta > 0:
        direction = "BUY_DOMINANT"
    elif net_delta < 0:
        direction = "SELL_DOMINANT"
    else:
        direction = "BALANCED"

    return {
        "symbol": "SOLUSDT",
        "exchange": "BINANCE_FUTURES",
        "interval": "FIVE_MINUTES",
        "buy_volume_usd": buy_total,
        "sell_volume_usd": sell_total,
        "net_delta_usd": net_delta,
        "net_delta_pct": net_delta / total_volume * 100,
        "last_5m_delta_usd": deltas[-1],
        "positive_intervals": positive,
        "negative_intervals": negative,
        "unchanged_intervals": unchanged,
        "points_received": len(expected_times),
        "direction": direction,
        "start_timestamp": from_seconds,
        "end_timestamp": end_seconds,
    }


async def openmarket_cvd_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "در حال دریافت CVD یک‌ساعته از OpenMarket ..."
    )

    try:
        data = await asyncio.to_thread(get_openmarket_cvd)

        direction_labels = {
            "BUY_DOMINANT": "غلبه خریداران",
            "SELL_DOMINANT": "غلبه فروشندگان",
            "BALANCED": "تعادل خرید و فروش",
        }

        start_time = time.strftime(
            "%Y-%m-%d %H:%M UTC",
            time.gmtime(data["start_timestamp"])
        )

        end_time = time.strftime(
            "%Y-%m-%d %H:%M UTC",
            time.gmtime(data["end_timestamp"])
        )

        message = (
            "✅ تحلیل جریان سفارش SOL\n"
            "━━━━━━━━━━━━━━\n"
            f"صرافی: {data['exchange']}\n"
            f"نماد: {data['symbol']}\n"
            "بازه: یک ساعت / کندل ۵ دقیقه\n"
            "━━━━━━━━━━━━━━\n"
            "🟢 حجم خرید تهاجمی:\n"
            f"${data['buy_volume_usd']:,.2f}\n"
            "🔴 حجم فروش تهاجمی:\n"
            f"${data['sell_volume_usd']:,.2f}\n"
            "━━━━━━━━━━━━━━\n"
            f"خالص دلتا: ${data['net_delta_usd']:+,.2f}\n"
            f"درصد دلتا: {data['net_delta_pct']:+.3f}%\n"
            f"دلتا آخرین ۵ دقیقه: "
            f"${data['last_5m_delta_usd']:+,.2f}\n"
            "━━━━━━━━━━━━━━\n"
            f"جهت غالب: {direction_labels[data['direction']]}\n"
            f"بازه‌های مثبت: {data['positive_intervals']}\n"
            f"بازه‌های منفی: {data['negative_intervals']}\n"
            f"بازه‌های خنثی: {data['unchanged_intervals']}\n"
            f"تعداد نقاط: {data['points_received']}\n"
            "━━━━━━━━━━━━━━\n"
            f"شروع: {start_time}\n"
            f"پایان: {end_time}\n"
            "⚠️ این اطلاعات صرفاً آزمایشی است."
        )

        await update.message.reply_text(message)

        logger.info(
            "openmarket_cvd_test_success "
            "direction=%s delta_pct=%.4f points=%d",
            data["direction"],
            data["net_delta_pct"],
            data["points_received"],
        )

    except requests.HTTPError as error:
        status = (
            error.response.status_code
            if error.response is not None else 0
        )
        logger.warning("openmarket_cvd_http_error status=%d", status)
        await update.message.reply_text(
            f"خطای دریافت CVD. HTTP {status}"
        )

    except requests.RequestException as error:
        logger.warning(
            "openmarket_cvd_network_error type=%s",
            type(error).__name__,
        )
        await update.message.reply_text(
            "ارتباط شبکه با OpenMarket برقرار نشد."
        )

    except Exception as error:
        logger.exception("openmarket_cvd_test_failed")
        await update.message.reply_text(
            f"آزمایش CVD ناموفق بود: {type(error).__name__}"
        )

def indicators(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()
    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Handle RSI edge cases
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    df["rsi"] = rsi.mask((gain == 0) & (loss == 0), 50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()

    previous = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous).abs(),
        (low - previous).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.rolling(14).mean()

    # ADX and Directional Indicators (DMI)
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0), 0.0
    )
    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0), 0.0
    )

    atr_smooth = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    plus_dm_smooth = plus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean()

    minus_dm_smooth = minus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean()

    safe_atr = atr_smooth.replace(0, float("nan"))

    plus_di = 100 * plus_dm_smooth / safe_atr
    minus_di = 100 * minus_dm_smooth / safe_atr

    df["plus_di"] = plus_di.fillna(0)
    df["minus_di"] = minus_di.fillna(0)

    di_sum = plus_di + minus_di
    dx = (
        100 * (plus_di - minus_di).abs()
        / di_sum.replace(0, float("nan"))
    )

    dx = dx.fillna(0)

    df["adx"] = dx.ewm(
        alpha=1/14, adjust=False
    ).mean()

    return df





def analyze_market():
    # Fetch independent market-data requests concurrently.
    with ThreadPoolExecutor(max_workers=4) as executor:
        candle_futures = {
            "5m": executor.submit(get_candles, "5m"),
            "15m": executor.submit(get_candles, "15m"),
            "1h": executor.submit(get_candles, "1h"),
        }
        price_future = executor.submit(get_market_price)

        frames = {
            timeframe: indicators(future.result())
            for timeframe, future in candle_futures.items()
        }
        price = price_future.result()

    a = frames["5m"].iloc[-1]
    b = frames["15m"].iloc[-1]
    c = frames["1h"].iloc[-1]

    # Validate ADX and DMI values on all timeframes.
    for timeframe, row in [
        ("5m", a), ("15m", b), ("1h", c)
    ]:
        for column in ["adx", "plus_di", "minus_di"]:
            value = row[column]
            if pd.isna(value) or not 0 <= value <= 100:
                raise ValueError(
                    f"مقدار {column} در تایم‌فریم {timeframe} نامعتبر است"
                )

    long_score = 0
    short_score = 0

    # EMA trend across 15m and 1h.
    for x in [b, c]:
        if x["ema20"] > x["ema50"]:
            long_score += 1
        elif x["ema20"] < x["ema50"]:
            short_score += 1

    # EMA trend on 5m.
    if a["ema20"] > a["ema50"]:
        long_score += 1
    elif a["ema20"] < a["ema50"]:
        short_score += 1

    # MACD on 5m.
    if a["macd"] > a["signal"]:
        long_score += 1
    elif a["macd"] < a["signal"]:
        short_score += 1

    # RSI on 5m.
    if 50 < a["rsi"] < 70:
        long_score += 1
    elif 30 < a["rsi"] < 50:
        short_score += 1

    avg_volume = frames["5m"]["volume"].iloc[-21:-1].mean()
    volume_ok = bool(
        pd.notna(avg_volume) and a["volume"] > avg_volume * 1.2
    )

    atr = float(a["atr"])

    if atr <= 0 or pd.isna(atr):
        raise ValueError("محاسبه ATR نامعتبر است")

    if pd.isna(a["rsi"]) or pd.isna(a["ema20"]) or pd.isna(a["ema50"]):
        raise ValueError("یکی از اندیکاتورهای اصلی مقدار معتبر ندارد")

    direction = "NO TRADE"
    bias = "NEUTRAL"

    if long_score >= 4 and long_score > short_score:
        bias = "LONG"
        direction = "LONG" if volume_ok else "WAIT_VOLUME"

    elif short_score >= 4 and short_score > long_score:
        bias = "SHORT"
        direction = "SHORT" if volume_ok else "WAIT_VOLUME"

    result = {
        "price": price,
        "direction": direction,
        "bias": bias,
        "long": long_score,
        "short": short_score,
        "rsi": float(a["rsi"]),
        "atr": atr,
        "volume": volume_ok,
    }

    # Diagnostic ADX and DMI values.
    for timeframe, row in [
        ("5m", a), ("15m", b), ("1h", c)
    ]:
        result[f"adx_{timeframe}"] = float(row["adx"])
        result[f"plus_di_{timeframe}"] = float(row["plus_di"])
        result[f"minus_di_{timeframe}"] = float(row["minus_di"])

    if direction == "LONG":
        result["sl"] = price - 1.5 * atr
        result["tp1"] = price + 1.5 * atr
        result["tp2"] = price + 3 * atr
        result["tp3"] = price + 4.5 * atr

    elif direction == "SHORT":
        result["sl"] = price + 1.5 * atr
        result["tp1"] = price - 1.5 * atr
        result["tp2"] = price - 3 * atr
        result["tp3"] = price - 4.5 * atr

    logger.info(
        "analysis_complete direction=%s bias=%s "
        "long_score=%d short_score=%d volume_ok=%s "
        "adx_5m=%.2f plus_di_5m=%.2f minus_di_5m=%.2f "
        "adx_15m=%.2f plus_di_15m=%.2f minus_di_15m=%.2f "
        "adx_1h=%.2f plus_di_1h=%.2f minus_di_1h=%.2f",
        result["direction"],
        result["bias"],
        result["long"],
        result["short"],
        result["volume"],
        result["adx_5m"],
        result["plus_di_5m"],
        result["minus_di_5m"],
        result["adx_15m"],
        result["plus_di_15m"],
        result["minus_di_15m"],
        result["adx_1h"],
        result["plus_di_1h"],
        result["minus_di_1h"],
    )

    save_history(result)
    return result




async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    register_chat(update.effective_chat.id)

    await update.message.reply_text(
        "سلام! ربات تحلیل فیوچرز SOL فعال است.\n\n"
        "از دکمه‌های زیر برای استفاده از ربات انتخاب کن.\n"
        "دستورهای متنی قبلی هم همچنان فعال هستند.",
        reply_markup=MAIN_MENU
    )


async def price(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        value = await asyncio.to_thread(get_market_price)
        await update.message.reply_text(
            f"قیمت SOL Futures: {value:.4f} USDT"
        )
    except Exception as e:
        logger.exception("price_error")
        await update.message.reply_text("خطا در دریافت قیمت")


async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    register_chat(update.effective_chat.id)

    await update.message.reply_text("در حال بررسی بازار SOL ...")

    try:
        d = await asyncio.to_thread(analyze_market)

        msg = (
            "📊 تحلیل فیوچرز SOL\n"
            "━━━━━━━━━━━━━━\n"
            f"قیمت: {d['price']:.4f} USDT\n"
            "تایم‌فریم: 5m / 15m / 1h\n"
            f"RSI: {d['rsi']:.2f}\n"
            f"امتیاز لانگ: {d['long']}/5\n"
            f"امتیاز شورت: {d['short']}/5\n"
            f"تأیید حجم: {'بله' if d['volume'] else 'خیر'}\n"
            "━━━━━━━━━━━━━━\n"
        )

        if d["direction"] == "WAIT_VOLUME":
            msg += (
                f"👀 تمایل بازار: {d['bias']}\n"
                "⏳ منتظر تأیید حجم هستیم.\n"
                "فعلاً سیگنال ورود صادر نشده."
            )

        elif d["direction"] == "NO TRADE":
            msg += (
                "⏸ وضعیت: عدم ورود\n"
                "شرایط کافی برای سیگنال معتبر وجود ندارد."
            )

        else:
            msg += (
                f"🚦 سیگنال آزمایشی: {d['direction']}\n"
                f"ورود مرجع: {d['price']:.4f}\n"
                f"حد ضرر: {d['sl']:.4f}\n"
                f"هدف اول: {d['tp1']:.4f}\n"
                f"هدف دوم: {d['tp2']:.4f}\n"
                f"هدف سوم: {d['tp3']:.4f}\n"
                "━━━━━━━━━━━━━━\n"
                "⚠️ بدون اجرای سفارش واقعی"
            )

        await update.message.reply_text(msg)

    except Exception as e:
        logger.exception("analysis_error")
        await update.message.reply_text(
            "خطا در تحلیل بازار. جزئیات را در بخش Logs سرویس بررسی کن."
        )


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not os.path.exists(HISTORY_FILE):
            await update.message.reply_text(
                "هنوز تاریخچه‌ای ثبت نشده است. ابتدا /analyze را اجرا کن."
            )
            return

        with open(
            HISTORY_FILE,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            rows = list(csv.DictReader(f))

        if not rows:
            await update.message.reply_text("تاریخچه خالی است.")
            return

        msg = "📚 پنج تحلیل آخر SOL\n━━━━━━━━━━━━━━\n"

        for row in rows[-5:][::-1]:
            if row["direction"] == "LONG":
                status = "سیگنال لانگ"
            elif row["direction"] == "SHORT":
                status = "سیگنال شورت"
            elif row["direction"] == "WAIT_VOLUME":
                status = f"انتظار حجم ({row['bias']})"
            else:
                status = "عدم ورود"

            msg += (
                f"\n🕒 {row['time']}\n"
                f"قیمت: {float(row['price']):.4f}\n"
                f"وضعیت: {status}\n"
                f"لانگ: {row['long']}/5 | شورت: {row['short']}/5\n"
                f"RSI: {float(row['rsi']):.2f}\n"
                "──────────────\n"
            )

        await update.message.reply_text(msg)

    except Exception as e:
        logger.exception("history_error")
        await update.message.reply_text("خطا در خواندن تاریخچه.")


async def automatic_check(context: ContextTypes.DEFAULT_TYPE):
    # Do not query Toobit if nobody has registered for alerts.
    if not CHAT_IDS:
        return

    lock = context.application.bot_data.get("automatic_check_lock")
    if lock is None:
        lock = asyncio.Lock()
        context.application.bot_data["automatic_check_lock"] = lock

    if lock.locked():
        logger.warning("automatic_check_skipped previous_check_still_running")
        return

    async with lock:
        try:
            d = await asyncio.to_thread(analyze_market)

            if d["direction"] == "WAIT_VOLUME":
                status = "WAIT_" + d["bias"]
            elif d["direction"] in ("LONG", "SHORT"):
                status = d["direction"]
            else:
                status = "NO TRADE"

            for chat_id in list(CHAT_IDS):
                previous = LAST_ALERT_STATUS.get(chat_id)
                if status == previous:
                    continue

                # Record a transition to NO TRADE without sending a message.
                # This allows a later return to LONG/SHORT to trigger a fresh alert.
                if status == "NO TRADE":
                    set_alert_status(chat_id, status)
                    continue

                if status == "WAIT_LONG":
                    msg = (
                        "👀 هشدار پایش خودکار SOL\n"
                        "تمایل بازار: لانگ\n"
                        "⏳ منتظر تأیید حجم هستیم.\n"
                        "فعلاً ورود نکن."
                    )
                elif status == "WAIT_SHORT":
                    msg = (
                        "👀 هشدار پایش خودکار SOL\n"
                        "تمایل بازار: شورت\n"
                        "⏳ منتظر تأیید حجم هستیم.\n"
                        "فعلاً ورود نکن."
                    )
                else:
                    msg = (
                        f"🚨 سیگنال آزمایشی {status}\n"
                        f"قیمت مرجع: {d['price']:.4f}\n"
                        f"حد ضرر: {d['sl']:.4f}\n"
                        f"هدف اول: {d['tp1']:.4f}\n"
                        f"هدف دوم: {d['tp2']:.4f}\n"
                        f"هدف سوم: {d['tp3']:.4f}\n"
                        "⚠️ بدون اجرای سفارش واقعی"
                    )

                try:
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=msg
                    )
                    # Update only after Telegram confirms successful send.
                    set_alert_status(chat_id, status)
                except Exception as send_error:
                    logger.exception("alert_send_failed")

        except Exception as e:
            logger.exception("automatic_check_error")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "راهنمای ربات تحلیل فیوچرز SOL\n\n"
        "📊 تحلیل بازار SOL: بررسی چندتایم‌فریمی بازار\n"
        "💰 قیمت لحظه‌ای: دریافت قیمت SOL از Toobit\n"
        "📜 پنج تحلیل آخر: نمایش تاریخچه تحلیل‌ها\n\n"
        "دستورهای متنی: /price ، /analyze ، /history ، /help",
        reply_markup=MAIN_MENU
    )


async def menu_router(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text

    if text == "📊 تحلیل بازار SOL":
        await analyze(update, context)
    elif text == "💰 قیمت لحظه‌ای":
        await price(update, context)
    elif text == "📜 پنج تحلیل آخر":
        await history(update, context)
    elif text == "ℹ️ راهنما":
        await help_command(update, context)


def main():
    if not TOKEN:
        raise ValueError("BOT_TOKEN تنظیم نشده است")

    load_state()
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("price", price))
    app.add_handler(CommandHandler("analyze", analyze))
    app.add_handler(CommandHandler("history", history))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("openmarket_test", openmarket_test))
    app.add_handler(CommandHandler("openmarket_oi_test", openmarket_oi_test))
    app.add_handler(CommandHandler("openmarket_cvd_test", openmarket_cvd_test))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, menu_router))

    app.job_queue.run_repeating(
        automatic_check,
        interval=300,
        first=10
    )

    logger.info("bot_started")
    try:
        app.run_polling()
    except InvalidToken:
        logger.error(
            "telegram_token_rejected; update BOT_TOKEN in deployment environment"
        )


if __name__ == "__main__":
    main()
