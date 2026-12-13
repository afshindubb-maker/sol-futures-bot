"""Read-only Toobit USDT-M futures account access.

Only signed GET requests are exposed in this module. There are deliberately no
order, transfer, leverage-change, or margin-mutation methods here.
"""
import hashlib
import hmac
import math
import os
import time
from urllib.parse import urlencode

import requests


BASE_URL = "https://api.toobit.com"
RECV_WINDOW_MS = 5000
DEFAULT_TIMEOUT_SECONDS = 10


class ToobitAccountError(RuntimeError):
    """Sanitized account API failure safe to display in application logs."""


def _unwrap(payload):
    if isinstance(payload, dict) and "data" in payload:
        code = payload.get("code")
        if code not in (None, 200, "200", 0, "0"):
            raise ToobitAccountError("Toobit returned an unsuccessful account response")
        return payload["data"]
    return payload


def _as_list(payload, label):
    payload = _unwrap(payload)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("list", "rows", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ToobitAccountError(f"Unexpected {label} response shape")


def _safe_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_signed_query(params, secret):
    """Return ordered signed query pairs, preserving exact signing order."""
    if not secret:
        raise ToobitAccountError("TOOBIT_API_SECRET is not configured")
    pairs = list(params.items()) if isinstance(params, dict) else list(params)
    if any(not isinstance(key, str) or value is None for key, value in pairs):
        raise ValueError("Signed query parameters must have string keys and non-null values")
    query = urlencode(pairs, doseq=True)
    signature = hmac.new(
        str(secret).encode("utf-8"),
        query.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return pairs + [("signature", signature)]


def signed_get(path, params, *, api_key=None, api_secret=None,
               timeout=DEFAULT_TIMEOUT_SECONDS, session=None):
    """Send exactly one signed GET to a USER_DATA route."""
    key = api_key if api_key is not None else os.getenv("TOOBIT_API_KEY", "")
    secret = api_secret if api_secret is not None else os.getenv("TOOBIT_API_SECRET", "")
    if not str(key).strip():
        raise ToobitAccountError("TOOBIT_API_KEY is not configured")
    if not str(secret).strip():
        raise ToobitAccountError("TOOBIT_API_SECRET is not configured")

    timestamped = list(params.items()) if isinstance(params, dict) else list(params)
    if any(name == "timestamp" for name, _ in timestamped):
        raise ValueError("timestamp is added by signed_get and must not be supplied")
    timestamped.extend([
        ("timestamp", int(time.time() * 1000)),
        ("recvWindow", RECV_WINDOW_MS),
    ])
    signed_params = build_signed_query(timestamped, secret)
    client = session or requests
    try:
        response = client.get(
            BASE_URL + path,
            params=signed_params,
            headers={"X-BB-APIKEY": str(key)},
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        # Never include the request URL or headers in the surfaced exception.
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status:
            raise ToobitAccountError(
                f"Toobit account request failed with HTTP {status}"
            ) from None
        raise ToobitAccountError(
            f"Toobit account request failed ({type(error).__name__})"
        ) from None
    except ValueError:
        raise ToobitAccountError("Toobit account response was not valid JSON") from None


def fetch_exchange_info(timeout=DEFAULT_TIMEOUT_SECONDS, session=None):
    """Fetch public contract metadata and precision rules without credentials."""
    client = session or requests
    try:
        response = client.get(
            BASE_URL + "/api/v1/exchangeInfo",
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status:
            raise ToobitAccountError(
                f"Toobit exchange metadata request failed with HTTP {status}"
            ) from None
        raise ToobitAccountError(
            f"Toobit exchange metadata request failed ({type(error).__name__})"
        ) from None
    except ValueError:
        raise ToobitAccountError("Toobit exchange metadata response was not valid JSON") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("contracts"), list):
        raise ToobitAccountError("Toobit exchange metadata response has an invalid shape")
    return payload


def fetch_futures_balance(**auth):
    # USDT-M is the documented default; category="USDC" is only for USDC-M.
    payload = signed_get(
        "/api/v1/futures/balance",
        [],
        **auth,
    )
    return _as_list(payload, "futures balance")


def fetch_positions(symbol, **auth):
    payload = signed_get(
        "/api/v1/futures/positions",
        [("symbol", symbol)],
        **auth,
    )
    return _as_list(payload, "positions")


def fetch_account_leverage(symbol, **auth):
    payload = signed_get(
        "/api/v1/futures/accountLeverage",
        [("symbol", symbol)],
        **auth,
    )
    return _as_list(payload, "account leverage")


def fetch_open_orders(symbol, **auth):
    payload = signed_get(
        "/api/v1/futures/openOrders",
        [("symbol", symbol)],
        **auth,
    )
    return _as_list(payload, "open orders")


def fetch_open_algo_orders(symbol, stop_category, **auth):
    """Fetch active v2 plan/TP-SL orders; categories are queried separately."""
    if stop_category not in {"STOP", "STOP_PROFIT_LOSS"}:
        raise ValueError("Unsupported Toobit algo stopCategory")
    payload = signed_get(
        "/api/v2/futures/open-algo-orders",
        [
            ("symbol", symbol),
            ("stopCategory", stop_category),
            ("limit", 100),
            ("category", "USDT"),
        ],
        **auth,
    )
    return _as_list(payload, f"open algo orders ({stop_category})")


def fetch_account_snapshot(symbol, **auth):
    """Read balance, current positions, leverage and all documented open-order families."""
    balance_rows = fetch_futures_balance(**auth)
    positions = fetch_positions(symbol, **auth)
    leverage_rows = fetch_account_leverage(symbol, **auth)
    open_order_rows = fetch_open_orders(symbol, **auth)
    plan_order_rows = fetch_open_algo_orders(symbol, "STOP", **auth)
    tp_sl_order_rows = fetch_open_algo_orders(symbol, "STOP_PROFIT_LOSS", **auth)

    usdt_balance = next(
        (row for row in balance_rows
         if isinstance(row, dict) and str(row.get("coin", "")).upper() == "USDT"),
        None,
    )
    symbol_leverage = next(
        (row for row in leverage_rows
         if isinstance(row, dict)
         and str(row.get("symbolId", row.get("symbol", ""))).upper() == symbol.upper()),
        None,
    )
    current_positions = []
    for row in positions:
        if not isinstance(row, dict):
            continue
        if str(row.get("symbol", "")).upper() != symbol.upper():
            continue
        quantity = _safe_number(row.get("position"))
        if quantity is None or quantity == 0:
            continue
        current_positions.append(row)

    regular_orders = [
        dict(row) for row in open_order_rows
        if isinstance(row, dict) and str(row.get("symbol", "")).upper() == symbol.upper()
    ]
    algo_orders = []
    for category, rows in (
        ("STOP", plan_order_rows),
        ("STOP_PROFIT_LOSS", tp_sl_order_rows),
    ):
        for row in rows:
            if not isinstance(row, dict) or str(row.get("symbol", "")).upper() != symbol.upper():
                continue
            normalized = dict(row)
            normalized["source"] = "V2_ALGO"
            normalized["stopCategory"] = category
            algo_orders.append(normalized)

    # v1 openOrders and v2 open-algo-orders may report the same algo ID.
    # Keep one copy by exchange order ID, preferring the richer v2 row.
    by_order_id = {}
    unidentified = []
    for row in regular_orders:
        order_id = str(row.get("orderId") or "")
        if order_id:
            by_order_id[order_id] = row
        else:
            unidentified.append(row)
    for row in algo_orders:
        order_id = str(row.get("orderId") or "")
        if order_id:
            by_order_id[order_id] = row
        else:
            unidentified.append(row)
    combined_orders = list(by_order_id.values()) + unidentified

    return {
        "symbol": symbol,
        "balance": usdt_balance,
        "leverage": symbol_leverage,
        "positions": current_positions,
        "open_orders": combined_orders,
        "regular_open_orders": regular_orders,
        "algo_open_orders": algo_orders,
        "read_only": True,
    }


def _fmt(value, decimals=4):
    number = _safe_number(value)
    return "ناموجود" if number is None else f"{number:,.{decimals}f}"


def format_account_snapshot(snapshot):
    """Format only the requested USDT futures account summary."""
    if not isinstance(snapshot, dict) or snapshot.get("read_only") is not True:
        raise ValueError("Invalid account snapshot")
    symbol = str(snapshot.get("symbol") or "SOL-SWAP-USDT")
    balance = snapshot.get("balance")
    leverage = snapshot.get("leverage")
    positions = snapshot.get("positions") or []
    open_orders = snapshot.get("open_orders") or []

    lines = [
        "🔐 وضعیت حساب فیوچرز Toobit",
        f"قرارداد: {symbol}",
        "━━━━━━━━━━━━━━",
    ]
    if balance:
        lines.extend([
            f"موجودی USDT: {_fmt(balance.get('balance'), 4)}",
            f"موجودی قابل استفاده: {_fmt(balance.get('availableBalance'), 4)}",
            f"مارجین موقعیت‌ها: {_fmt(balance.get('positionMargin'), 4)}",
            f"مارجین سفارش‌ها: {_fmt(balance.get('orderMargin'), 4)}",
            f"سود/زیان شناور کراس: {_fmt(balance.get('crossUnRealizedPnl'), 4)}",
        ])
    else:
        lines.append("ردیف موجودی USDT در پاسخ حساب پیدا نشد.")

    if leverage:
        lines.extend([
            "━━━━━━━━━━━━━━",
            f"اهرم تنظیم‌شده حساب: {_fmt(leverage.get('leverage'), 0)}x",
            f"نوع مارجین حساب: {leverage.get('marginType', 'نامشخص')}",
        ])

    lines.extend([
        "━━━━━━━━━━━━━━",
        f"موقعیت باز {len(positions)} مورد:",
        f"سفارش باز/شرطی {len(open_orders)} مورد:",
    ])
    if not positions:
        lines.append("در حال حاضر برای این قرارداد موقعیت بازی گزارش نشده است.")
    if not open_orders:
        lines.append("سفارش باز یا شرطیِ فعالی برای این قرارداد گزارش نشده است.")
    for order in open_orders[:8]:
        source_label = (
            "شرطی/TP-SL" if order.get("source") == "V2_ALGO"
            else "سفارش باز"
        )
        trigger = order.get("stopPrice")
        trigger_text = f" | قیمت ماشه {trigger}" if trigger not in (None, "", "0") else ""
        lines.append(
            f"• {source_label}: {order.get('type', 'نامشخص')} | "
            f"{order.get('side', 'نامشخص')} | وضعیت {order.get('status', 'نامشخص')} | "
            f"شناسه {order.get('orderId', 'نامشخص')}{trigger_text}"
        )
    for row in positions:
        lines.extend([
            f"• جهت: {row.get('side', 'نامشخص')} | تعداد قرارداد: {_fmt(row.get('position'), 6)}",
            f"  قیمت ورود میانگین: {_fmt(row.get('avgPrice'), 4)} | قیمت مارک: {_fmt(row.get('markPrice'), 4)}",
            f"  اهرم: {_fmt(row.get('leverage'), 0)}x | مارجین: {_fmt(row.get('margin'), 4)} USDT",
            f"  قیمت لیکوییدیشن گزارش‌شده: {_fmt(row.get('flp'), 4)}",
            f"  سود/زیان شناور: {_fmt(row.get('unrealizedPnL'), 4)} USDT",
        ])
    lines.extend([
        "━━━━━━━━━━━━━━",
        "ℹ️ این گزارش فقط‌خواندنی است؛ هیچ سفارش، انتقال وجه یا تغییری در اهرم انجام نشده است.",
    ])
    return "\n".join(lines)
