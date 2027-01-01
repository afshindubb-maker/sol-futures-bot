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


def parse_usdt_futures_equity(balance_rows):
    """Extract realized-wallet equity and free margin from a read-only balance response.

    Unrealized PnL is reported separately and is deliberately not added to the
    compounding equity figure. Realized PnL and fees already reflected in the
    wallet balance are therefore carried into the next position-sizing cycle.
    """
    rows = _as_list(balance_rows, "futures balance")
    balance = next(
        (
            row for row in rows
            if isinstance(row, dict)
            and str(row.get("coin", "")).upper() == "USDT"
        ),
        None,
    )
    if balance is None:
        raise ToobitAccountError("USDT futures balance row is unavailable")

    wallet_balance = _safe_number(balance.get("balance"))
    available_balance = _safe_number(balance.get("availableBalance"))
    unrealized_pnl = _safe_number(balance.get("crossUnRealizedPnl"))
    if wallet_balance is None or wallet_balance <= 0:
        raise ToobitAccountError("USDT futures wallet balance is missing or invalid")

    return {
        "status": "OK",
        "equity_usdt": wallet_balance,
        "wallet_balance_usdt": wallet_balance,
        "available_margin_usdt": available_balance,
        "unrealized_pnl_usdt": unrealized_pnl,
        "equity_basis": "REALIZED_WALLET_BALANCE_EXCLUDES_UNREALIZED_PNL",
        "source": "TOOBIT_READ_ONLY_FUTURES_BALANCE",
    }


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


def _as_dict(payload, label):
    payload = _unwrap(payload)
    if isinstance(payload, dict):
        return payload
    raise ToobitAccountError(f"Unexpected {label} response shape")


def fetch_regular_order(order_id=None, orig_client_order_id=None,
                        order_type=None, **auth):
    """Read one regular/triggered execution order; supports LIMIT or STOP."""
    if bool(order_id) == bool(orig_client_order_id):
        raise ValueError("Provide exactly one order_id or orig_client_order_id")
    if order_type not in {None, "LIMIT", "STOP"}:
        raise ValueError("Unsupported regular order type")

    params = []
    if order_id is not None:
        params.append(("orderId", str(order_id)))
    else:
        params.append(("origClientOrderId", str(orig_client_order_id)))
    if order_type is not None:
        params.append(("type", order_type))
    params.append(("category", "USDT"))
    payload = signed_get("/api/v1/futures/order", params, **auth)
    return _as_dict(payload, "regular order")


def fetch_regular_order_v2(order_id=None, orig_client_order_id=None, **auth):
    """Read an actual v2 regular order by exchange or client order ID."""
    if bool(order_id) == bool(orig_client_order_id):
        raise ValueError("Provide exactly one order_id or orig_client_order_id")
    params = []
    if order_id is not None:
        params.append(("orderId", str(order_id)))
    else:
        params.append(("origClientOrderId", str(orig_client_order_id)))
    params.append(("category", "USDT"))
    payload = signed_get("/api/v2/futures/order", params, **auth)
    return _as_dict(payload, "v2 regular order")


def fetch_algo_order_detail(order_id=None, orig_client_order_id=None, **auth):
    """Read one v2 plan/TP-SL order by exchange or client order ID."""
    if bool(order_id) == bool(orig_client_order_id):
        raise ValueError("Provide exactly one order_id or orig_client_order_id")
    params = []
    if order_id is not None:
        params.append(("orderId", str(order_id)))
    else:
        params.append(("origClientOrderId", str(orig_client_order_id)))
    params.append(("category", "USDT"))
    payload = signed_get("/api/v2/futures/algo-order", params, **auth)
    return _as_dict(payload, "algo order")


def fetch_trigger_execution_details(symbol, algo_order_id, **auth):
    """Trace a triggered algo order to its actual execution and remaining position.

    This is read-only. An algo status of ORDER_FILLED means its trigger fired;
    the regular execution order's executedQty determines what actually filled.
    """
    if not str(algo_order_id).strip():
        raise ValueError("algo_order_id is required")

    algo = fetch_algo_order_detail(order_id=algo_order_id, **auth)
    if str(algo.get("symbol", "")).upper() != str(symbol).upper():
        raise ToobitAccountError("Algo order symbol does not match the requested contract")

    legacy = fetch_regular_order(
        order_id=algo_order_id,
        order_type="STOP",
        **auth,
    )
    if str(legacy.get("symbol", "")).upper() != str(symbol).upper():
        raise ToobitAccountError("Legacy algo lookup returned a different contract")

    executed_order_id = str(legacy.get("executedOrderId") or "0")
    if executed_order_id in {"", "0"}:
        algo_status = str(algo.get("status", legacy.get("status", "UNKNOWN"))).upper()
        status = (
            "ALGO_STILL_ACTIVE" if algo_status == "ORDER_NEW"
            else "TRIGGERED_WITHOUT_EXECUTION_ID" if algo_status == "ORDER_FILLED"
            else "NO_EXECUTION_ID"
        )
        return {
            "status": status,
            "symbol": symbol,
            "algo_order": algo,
            "legacy_algo_lookup": legacy,
            "read_only": True,
        }

    execution = fetch_regular_order_v2(
        order_id=executed_order_id,
        **auth,
    )
    if str(execution.get("symbol", "")).upper() != str(symbol).upper():
        raise ToobitAccountError("Execution order symbol does not match the requested contract")

    position_side = str(algo.get("positionSide") or "").upper()
    positions = fetch_positions(symbol, **auth)
    remaining = []
    for row in positions:
        if not isinstance(row, dict):
            continue
        row_side = str(row.get("side") or row.get("positionSide") or "").upper()
        quantity = _safe_number(row.get("position"))
        if (
            str(row.get("symbol", "")).upper() == str(symbol).upper()
            and (not position_side or row_side == position_side)
            and quantity is not None and quantity != 0
        ):
            remaining.append(row)

    return {
        "status": "EXECUTION_ORDER_FOUND",
        "symbol": symbol,
        "algo_order": algo,
        "legacy_algo_lookup": legacy,
        "executed_order_id": executed_order_id,
        "execution_order": execution,
        "remaining_positions": remaining,
        "read_only": True,
        "execution_complete": (
            str(execution.get("status", "")).upper() == "FILLED"
            and _safe_number(execution.get("executedQty")) is not None
            and _safe_number(execution.get("origQty")) is not None
            and _safe_number(execution.get("executedQty"))
                >= _safe_number(execution.get("origQty"))
        ),
    }


def format_trigger_execution_report(result):
    """Format the actual executed quantity, never infer fills from trigger status."""
    if not isinstance(result, dict) or result.get("read_only") is not True:
        return "🔎 بررسی سفارش: داده معتبر دریافت نشد."

    status = result.get("status")
    if status == "ALGO_STILL_ACTIVE":
        order = result.get("algo_order") or {}
        return (
            "🔎 وضعیت سفارش شرطی Toobit\n"
            f"وضعیت: هنوز فعال است ({order.get('status', 'ORDER_NEW')})\n"
            f"قیمت ماشه: {order.get('stopPrice', 'نامشخص')}\n"
            "هنوز شناسه اجرای واقعی ثبت نشده است؛ هیچ اقدامی انجام نشده."
        )
    if status == "TRIGGERED_WITHOUT_EXECUTION_ID":
        return (
            "⚠️ سفارش شرطی ماشه را فعال کرده، اما شناسه اجرای واقعی هنوز در پاسخ قابل‌خواندن نیست.\n"
            "این به معنی بسته‌شدن کامل موقعیت نیست؛ بررسی دوباره لازم است."
        )
    if status == "NO_EXECUTION_ID":
        order = result.get("algo_order") or {}
        return (
            "🔎 سفارش شرطی شناسه اجرای واقعی ندارد.\n"
            f"وضعیت ثبت‌شده: {order.get('status', 'نامشخص')}\n"
            "بدون شناسه اجرا، مقدار بسته‌شدن قابل تأیید نیست."
        )
    if status != "EXECUTION_ORDER_FOUND":
        return "🔎 بررسی سفارش کامل نشد؛ وضعیت حساب و شناسه سفارش را دوباره بررسی کن."

    algo = result.get("algo_order") or {}
    execution = result.get("execution_order") or {}
    orig_qty = _safe_number(execution.get("origQty"))
    executed_qty = _safe_number(execution.get("executedQty"))
    avg_price = _safe_number(execution.get("avgPrice"))
    execution_status = str(execution.get("status", "UNKNOWN")).upper()
    remaining = result.get("remaining_positions") or []

    lines = [
        "🔎 گزارش اجرای واقعی سفارش شرطی Toobit",
        f"قرارداد: {result.get('symbol', 'نامشخص')} | جهت موقعیت: {algo.get('positionSide', 'نامشخص')}",
        f"وضعیت ماشه: {algo.get('status', 'نامشخص')}",
        f"وضعیت سفارش اجرایی: {execution_status}",
        f"مقدار کل سفارش اجرایی: {_fmt(execution.get('origQty'), 6)} قرارداد",
        f"مقدار واقعاً اجراشده: {_fmt(execution.get('executedQty'), 6)} قرارداد",
        f"میانگین قیمت اجرای واقعی: {_fmt(execution.get('avgPrice'), 4)}",
    ]
    if orig_qty is not None and executed_qty is not None and executed_qty < orig_qty:
        lines.append("⚠️ اجرای سفارش کامل نشده است؛ مقدار اجراشده از مقدار کل کمتر است.")
    elif result.get("execution_complete"):
        lines.append("✅ سفارش اجرایی طبق وضعیت و executedQty کامل شده است.")
    else:
        lines.append("⚠️ تکمیل کامل سفارش از داده فعلی قابل تأیید نیست.")
    if remaining:
        for position in remaining:
            lines.append(
                f"موقعیت باقی‌مانده {position.get('side', position.get('positionSide', 'نامشخص'))}: "
                f"{_fmt(position.get('position'), 6)} قرارداد"
            )
    else:
        lines.append("برای این سمت، موقعیت بازی در پاسخ فعلی گزارش نشده است.")
    lines.append(
        "این گزارش فقط‌خواندنی است؛ وضعیت ORDER_FILLED به‌تنهایی به معنی اجرای کامل نیست."
    )
    return "\n".join(lines)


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
