"""Paper-only order preflight, contract sizing, and durable idempotency ledger.

This module has no HTTP client and cannot place, amend, or cancel an order.
It prepares a validated order preview for later, separately authorized execution.
"""
import json
import math
import os
import tempfile
import threading
import hashlib
from decimal import Decimal, InvalidOperation, ROUND_DOWN


def _decimal(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def parse_contract_spec(exchange_info, symbol):
    """Parse live USDT-M contract metadata; no precision is hard-coded."""
    if not isinstance(exchange_info, dict):
        raise ValueError("Invalid exchangeInfo response")
    contracts = exchange_info.get("contracts")
    if not isinstance(contracts, list):
        raise ValueError("exchangeInfo has no contracts list")
    contract = next(
        (row for row in contracts
         if isinstance(row, dict) and row.get("symbol") == symbol),
        None,
    )
    if contract is None:
        raise ValueError(f"Contract specification unavailable for {symbol}")
    if str(contract.get("status", "")).upper() != "TRADING":
        raise ValueError("Contract is not in TRADING status")
    if contract.get("inverse") is True:
        raise ValueError("Inverse contracts are not supported by this sizing module")

    multiplier = _decimal(contract.get("contractMultiplier"))
    if multiplier is None or multiplier <= 0:
        raise ValueError("Contract multiplier is missing or invalid")

    filters = contract.get("filters")
    if not isinstance(filters, list):
        raise ValueError("Contract filters are unavailable")
    by_type = {
        row.get("filterType"): row for row in filters if isinstance(row, dict)
    }
    lot = by_type.get("LOT_SIZE")
    price_filter = by_type.get("PRICE_FILTER")
    notional_filter = by_type.get("MIN_NOTIONAL", {})

    if not isinstance(lot, dict) or not isinstance(price_filter, dict):
        raise ValueError("LOT_SIZE or PRICE_FILTER is missing")

    # Toobit documentation defines futures LOT_SIZE quantities in underlying
    # asset units (not contract counts). Convert all bounds/steps to contracts.
    min_underlying = _decimal(lot.get("minQty"))
    max_underlying = _decimal(lot.get("maxQty"))
    step_underlying = _decimal(lot.get("stepSize"))
    tick_size = _decimal(price_filter.get("tickSize"))
    min_notional = _decimal(notional_filter.get("minNotional", "0")) or Decimal("0")
    # Toobit requires a valid contract-quantity precision (for example 0.1).
    precision_step = _decimal(contract.get("minTradePrecision"))
    if precision_step is None or precision_step <= 0:
        raise ValueError("Contract quantity precision is missing or invalid")
    if (
        min_underlying is None or max_underlying is None
        or step_underlying is None or tick_size is None
        or min_underlying <= 0 or max_underlying < min_underlying
        or step_underlying <= 0 or tick_size <= 0
        or min_notional < 0
    ):
        raise ValueError("Contract precision filters are invalid")

    return {
        "symbol": symbol,
        "status": "TRADING",
        "inverse": False,
        "contract_multiplier": multiplier,
        "min_contracts": min_underlying / multiplier,
        "max_contracts": max_underlying / multiplier,
        "step_contracts": step_underlying / multiplier,
        "min_trade_precision": precision_step,
        "tick_size": tick_size,
        "min_notional_usdt": min_notional,
        "source": "TOOBIT_EXCHANGE_INFO",
    }


def _floor_step(value, step):
    if value <= 0 or step <= 0:
        return Decimal("0")
    units = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return units * step


def _ceil_step(value, step):
    if value <= 0 or step <= 0:
        return Decimal("0")
    units = (value / step).to_integral_value(rounding="ROUND_UP")
    return units * step


def _round_price(price, tick_size, round_up):
    if price <= 0 or tick_size <= 0:
        raise ValueError("Price and tick size must be positive")
    return _ceil_step(price, tick_size) if round_up else _floor_step(price, tick_size)


def _common_quantity_step(first, second):
    """Find the smallest exact increment satisfying both decimal constraints."""
    first = _decimal(first)
    second = _decimal(second)
    if first is None or first <= 0:
        raise ValueError("LOT_SIZE step must be positive")
    if second is None or second <= 0:
        return first

    places = max(
        0,
        -first.as_tuple().exponent,
        -second.as_tuple().exponent,
    )
    scale = Decimal(10) ** places
    first_int = int(first * scale)
    second_int = int(second * scale)
    if first_int <= 0 or second_int <= 0:
        raise ValueError("Quantity precision steps are invalid")
    return Decimal(math.lcm(first_int, second_int)) / scale


def contract_quantity_step(contract_spec):
    """Return the common exchange-valid step for quantities expressed in contracts."""
    if not isinstance(contract_spec, dict):
        raise ValueError("Contract specification is unavailable")
    return _common_quantity_step(
        contract_spec.get("step_contracts"),
        contract_spec.get("min_trade_precision"),
    )


def _fmt_decimal(value):
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def build_paper_order_plan(
    *,
    analysis,
    account_snapshot,
    contract_spec,
    leverage_plan,
    risk_budget_pct=0.5,
    max_margin_usage_pct=30.0,
):
    """Build a market-entry preview with a full-size SL and TP1 attachment.

    TP2/TP3 are retained in the plan as later scale-out targets. Exit allocation
    is intentionally not invented; it must be specified before staged exits.
    """
    if not isinstance(analysis, dict):
        return {"status": "INVALID_ANALYSIS"}
    direction = str(analysis.get("direction", "")).upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "NO_VALID_ENTRY_SIGNAL", "direction": direction}
    if analysis.get("news_block_entry") or analysis.get("news_block_entries"):
        return {"status": "NEWS_BLOCKED", "direction": direction}
    if not analysis.get("confirmation_available"):
        return {"status": "OI_CVD_CONFIRMATION_UNAVAILABLE"}
    confirmation_key = "long_confirmation" if direction == "LONG" else "short_confirmation"
    if not analysis.get(confirmation_key):
        return {"status": "OI_CVD_CONFIRMATION_FAILED", "direction": direction}

    if not isinstance(account_snapshot, dict) or account_snapshot.get("read_only") is not True:
        return {"status": "ACCOUNT_SNAPSHOT_UNAVAILABLE"}
    balance = account_snapshot.get("balance")
    available = _decimal(balance.get("availableBalance")) if isinstance(balance, dict) else None
    if available is None or available <= 0:
        return {"status": "INSUFFICIENT_AVAILABLE_BALANCE"}
    if account_snapshot.get("positions"):
        return {"status": "POSITION_ALREADY_OPEN", "open_positions": len(account_snapshot["positions"])}
    if account_snapshot.get("open_orders"):
        return {"status": "OPEN_ORDERS_ALREADY_EXIST", "open_orders": len(account_snapshot["open_orders"])}

    if not isinstance(contract_spec, dict) or contract_spec.get("status") != "TRADING":
        return {"status": "CONTRACT_SPEC_UNAVAILABLE"}
    if not isinstance(leverage_plan, dict) or leverage_plan.get("status") != "CALCULATED":
        return {"status": "LEVERAGE_PLAN_UNAVAILABLE"}

    recommended_leverage = _decimal(leverage_plan.get("recommended_leverage"))
    exchange_max = _decimal(leverage_plan.get("exchange_max_leverage"))
    account_leverage_row = account_snapshot.get("leverage")
    account_leverage = (
        _decimal(account_leverage_row.get("leverage"))
        if isinstance(account_leverage_row, dict) else None
    )
    if (
        recommended_leverage is None or exchange_max is None
        or recommended_leverage < 1 or recommended_leverage > exchange_max
    ):
        return {"status": "INVALID_LEVERAGE_PLAN"}
    if account_leverage is None or account_leverage < 1:
        return {"status": "ACCOUNT_LEVERAGE_UNAVAILABLE"}
    if account_leverage > recommended_leverage:
        return {
            "status": "ACCOUNT_LEVERAGE_ABOVE_MODEL_LIMIT",
            "account_leverage": str(account_leverage),
            "recommended_leverage": str(recommended_leverage),
        }
    # The preflight uses the account's already configured leverage. It never
    # assumes a leverage change can happen as part of this preview.
    leverage = account_leverage

    risk_pct = _decimal(risk_budget_pct)
    margin_usage_pct = _decimal(max_margin_usage_pct)
    if (
        risk_pct is None or risk_pct <= 0 or risk_pct > 5
        or margin_usage_pct is None or margin_usage_pct <= 0
        or margin_usage_pct > 50
    ):
        return {"status": "INVALID_RISK_SETTINGS"}

    entry = _decimal(analysis.get("price"))
    stop = _decimal(analysis.get("sl"))
    tp1 = _decimal(analysis.get("tp1"))
    tp2 = _decimal(analysis.get("tp2"))
    tp3 = _decimal(analysis.get("tp3"))
    if any(value is None or value <= 0 for value in (entry, stop, tp1, tp2, tp3)):
        return {"status": "INVALID_PROTECTIVE_PRICES"}
    if direction == "LONG":
        valid_protection = stop < entry < tp1 < tp2 < tp3
        side = "BUY_OPEN"
    else:
        valid_protection = stop > entry > tp1 > tp2 > tp3
        side = "SELL_OPEN"
    if not valid_protection:
        return {"status": "INVALID_PROTECTIVE_PRICE_ORDER"}

    multiplier = _decimal(contract_spec.get("contract_multiplier"))
    min_contracts = _decimal(contract_spec.get("min_contracts"))
    max_contracts = _decimal(contract_spec.get("max_contracts"))
    step_contracts = _decimal(contract_spec.get("step_contracts"))
    min_trade_precision = _decimal(contract_spec.get("min_trade_precision", 0))
    min_notional = _decimal(contract_spec.get("min_notional_usdt", 0))
    if (
        multiplier is None or multiplier <= 0
        or min_contracts is None or max_contracts is None
        or step_contracts is None or step_contracts <= 0
        or min_trade_precision is None or min_trade_precision < 0
        or min_notional is None
    ):
        return {"status": "INVALID_CONTRACT_SPEC"}

    tick_size = _decimal(contract_spec.get("tick_size"))
    precision_step = _decimal(contract_spec.get("min_trade_precision", 0))
    if tick_size is None or tick_size <= 0 or precision_step is None or precision_step < 0:
        return {"status": "INVALID_CONTRACT_SPEC"}

    if direction == "LONG":
        stop = _round_price(stop, tick_size, round_up=False)
        tp1 = _round_price(tp1, tick_size, round_up=True)
        tp2 = _round_price(tp2, tick_size, round_up=True)
        tp3 = _round_price(tp3, tick_size, round_up=True)
    else:
        stop = _round_price(stop, tick_size, round_up=True)
        tp1 = _round_price(tp1, tick_size, round_up=False)
        tp2 = _round_price(tp2, tick_size, round_up=False)
        tp3 = _round_price(tp3, tick_size, round_up=False)

    if direction == "LONG":
        valid_protection = stop < entry < tp1 < tp2 < tp3
    else:
        valid_protection = stop > entry > tp1 > tp2 > tp3
    if not valid_protection:
        return {"status": "INVALID_PROTECTIVE_PRICE_ORDER_AFTER_TICK_ROUNDING"}

    stop_fraction = abs(entry - stop) / entry
    if stop_fraction <= 0 or stop_fraction >= 1:
        return {"status": "INVALID_STOP_DISTANCE"}

    risk_budget = available * risk_pct / Decimal("100")
    risk_based_notional = risk_budget / stop_fraction
    margin_cap_notional = (
        available * leverage * margin_usage_pct / Decimal("100")
    )
    target_notional = min(risk_based_notional, margin_cap_notional)
    desired_underlying = target_notional / entry
    desired_contracts = desired_underlying / multiplier
    try:
        quantity_step = _common_quantity_step(step_contracts, min_trade_precision)
    except ValueError:
        return {"status": "INVALID_CONTRACT_SPEC"}
    contracts = _floor_step(desired_contracts, quantity_step)

    if contracts < min_contracts:
        return {
            "status": "BELOW_MINIMUM_ORDER",
            "desired_contracts": _fmt_decimal(desired_contracts),
            "minimum_contracts": _fmt_decimal(min_contracts),
            "minimum_notional_usdt": _fmt_decimal(min_notional),
        }
    if contracts > max_contracts:
        contracts = _floor_step(max_contracts, quantity_step)
    underlying_qty = contracts * multiplier
    notional = underlying_qty * entry
    # This preview submits contract quantity, not valueQuantity. Toobit's
    # MIN_NOTIONAL filter applies to valueQuantity; quantity orders are checked
    # against LOT_SIZE and minTradePrecision above.
    required_margin = notional / leverage
    if required_margin > available * margin_usage_pct / Decimal("100"):
        return {"status": "MARGIN_CAP_EXCEEDED"}

    actual_risk = notional * stop_fraction
    if actual_risk > risk_budget:
        # Rounding and caps should not increase risk, but fail closed if they do.
        return {"status": "RISK_BUDGET_EXCEEDED"}

    candle_id = str(analysis.get("candle_close_time_utc") or analysis.get("candle_id") or "")
    if not candle_id:
        # Do not generate IDs from wall-clock time; the same closed candle must
        # retain the same idempotency key across repeated analyses/restarts.
        return {"status": "CANDLE_ID_REQUIRED"}
    identity = f"{contract_spec['symbol']}|{direction}|{candle_id}"
    client_id = "solbot-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]

    return {
        "status": "PAPER_READY",
        "execution_mode": "PAPER_ONLY",
        "symbol": contract_spec["symbol"],
        "direction": direction,
        "entry_side": side,
        "entry_reference_price": _fmt_decimal(entry),
        "contracts": _fmt_decimal(contracts),
        "underlying_quantity": _fmt_decimal(underlying_qty),
        "contract_multiplier": _fmt_decimal(multiplier),
        "notional_usdt": _fmt_decimal(notional),
        "recommended_leverage": int(recommended_leverage),
        "account_leverage_used": int(leverage),
        "required_initial_margin_estimate_usdt": _fmt_decimal(required_margin),
        "available_balance_usdt": _fmt_decimal(available),
        "risk_budget_usdt": _fmt_decimal(risk_budget),
        "estimated_stop_loss_risk_usdt": _fmt_decimal(actual_risk),
        "stop_loss": _fmt_decimal(stop),
        "take_profit_1": _fmt_decimal(tp1),
        "take_profit_2": _fmt_decimal(tp2),
        "take_profit_3": _fmt_decimal(tp3),
        "idempotency_key": identity,
        "client_order_id": client_id,
        "exchange_order_preview": {
            # Matches the documented v2 regular-order shape. This is a local
            # preview only; no request is sent to Toobit.
            "symbol": contract_spec["symbol"],
            "side": "BUY" if direction == "LONG" else "SELL",
            "positionSide": direction,
            "type": "MARKET",
            "newClientOrderId": client_id,
            "quantity": _fmt_decimal(contracts),
            "takeProfit": _fmt_decimal(tp1),
            "tpTriggerBy": "MARK_PRICE",
            "tpOrderType": "MARKET",
            "stopLoss": _fmt_decimal(stop),
            "slTriggerBy": "MARK_PRICE",
            "slOrderType": "MARKET",
            "category": "USDT",
        },
        "secondary_targets_require_exit_allocation": True,
        "live_submission_allowed": False,
    }


def format_paper_order_plan(plan):
    """Render a paper-only order preview without implying execution."""
    if not isinstance(plan, dict):
        return "پیش‌نمایش سفارش ساخته نشد؛ داده‌های ورودی معتبر نیستند."

    status = plan.get("status", "UNKNOWN")
    status_messages = {
        "NO_VALID_ENTRY_SIGNAL": "سیگنال معتبر LONG/SHORT وجود ندارد.",
        "NEWS_BLOCKED": "فیلتر خبر ورود جدید را متوقف کرده است.",
        "OI_CVD_CONFIRMATION_UNAVAILABLE": "تأیید کامل OI و CVD موجود نیست.",
        "OI_CVD_CONFIRMATION_FAILED": "تأیید OI/CVD با جهت سیگنال همسو نیست.",
        "ACCOUNT_SNAPSHOT_UNAVAILABLE": "اطلاعات فقط‌خواندنی حساب موجود نیست.",
        "INSUFFICIENT_AVAILABLE_BALANCE": "موجودی قابل استفاده کافی یا معتبر نیست.",
        "POSITION_ALREADY_OPEN": "برای SOL موقعیت بازی وجود دارد؛ ورود جدید مسدود شد.",
        "OPEN_ORDERS_ALREADY_EXIST": "برای SOL سفارش باز یا شرطی وجود دارد؛ ورود جدید مسدود شد.",
        "CONTRACT_SPEC_UNAVAILABLE": "مشخصات زنده قرارداد از Toobit دریافت نشده است.",
        "LEVERAGE_PLAN_UNAVAILABLE": "برنامه اهرم معتبر موجود نیست.",
        "INVALID_LEVERAGE_PLAN": "اهرم پیشنهادی با سقف مجاز سازگار نیست.",
        "ACCOUNT_LEVERAGE_UNAVAILABLE": "اهرم واقعیِ تنظیم‌شده در حساب از Toobit دریافت نشد.",
        "ACCOUNT_LEVERAGE_ABOVE_MODEL_LIMIT": "اهرم فعلی حساب از سقف محافظه‌کارانه مدل بیشتر است؛ پیش‌نمایش مسدود شد.",
        "INVALID_PROTECTIVE_PRICE_ORDER_AFTER_TICK_ROUNDING": "پس از گردکردن قیمت‌ها با گام صرافی، ترتیب حدضرر و اهداف معتبر نیست.",
        "INVALID_RISK_SETTINGS": "تنظیمات بودجه ریسک یا مصرف مارجین نامعتبر است.",
        "INVALID_PROTECTIVE_PRICES": "قیمت ورود، حدضرر یا اهداف ناقص است.",
        "INVALID_PROTECTIVE_PRICE_ORDER": "ترتیب قیمت حدضرر و اهداف با جهت معامله سازگار نیست.",
        "INVALID_CONTRACT_SPEC": "ضریب قرارداد یا فیلترهای اندازه سفارش نامعتبرند.",
        "INVALID_STOP_DISTANCE": "فاصله حدضرر معتبر نیست.",
        "BELOW_MINIMUM_ORDER": "اندازه محاسبه‌شده از حداقل اندازه مجاز قرارداد کمتر است.",
        "BELOW_MINIMUM_NOTIONAL": "ارزش سفارش از حداقل ارزش مجاز قرارداد کمتر است.",
        "MARGIN_CAP_EXCEEDED": "مارجین موردنیاز از سقف مصرف تعیین‌شده بیشتر است.",
        "RISK_BUDGET_EXCEEDED": "ریسک محاسبه‌شده از بودجه تعیین‌شده بیشتر است.",
        "CANDLE_ID_REQUIRED": "شناسه کندل بسته‌شده برای جلوگیری از سفارش تکراری موجود نیست.",
    }
    if status != "PAPER_READY":
        return (
            "🧪 پیش‌بررسی سفارش SOL\n"
            f"وضعیت: {status}\n"
            + status_messages.get(status, "پیش‌بررسی سفارش کامل نشد.")
            + "\nهیچ سفارشی ارسال نشده است."
        )

    lines = [
        "🧪 پیش‌نمایش سفارش فیوچرز SOL (فقط آزمایشی)",
        "━━━━━━━━━━━━━━",
        f"جهت: {plan['direction']} | سمت سفارش: {plan['entry_side']}",
        f"قیمت مرجع ورود: {plan['entry_reference_price']} USDT",
        f"تعداد قرارداد: {plan['contracts']}",
        f"مقدار دارایی پایه: {plan['underlying_quantity']} SOL",
        f"ارزش اسمی موقعیت: {plan['notional_usdt']} USDT",
        f"اهرم پیشنهادی مدل: {plan['recommended_leverage']}x",
        f"اهرم فعلی استفاده‌شده در محاسبه مارجین: {plan['account_leverage_used']}x",
        f"مارجین اولیه تخمینی: {plan['required_initial_margin_estimate_usdt']} USDT",
        "━━━━━━━━━━━━━━",
        f"بودجه ریسک: {plan['risk_budget_usdt']} USDT",
        f"زیان تخمینی تا حدضرر: {plan['estimated_stop_loss_risk_usdt']} USDT",
        f"حدضرر: {plan['stop_loss']}",
        f"هدف اول: {plan['take_profit_1']}",
        f"هدف دوم: {plan['take_profit_2']}",
        f"هدف سوم: {plan['take_profit_3']}",
        "━━━━━━━━━━━━━━",
        f"شناسه ضدتکرار: {plan['client_order_id']}",
        "⚠️ این فقط پیش‌نمایش است؛ هیچ سفارش واقعی یا تنظیم اهرمی اجرا نشده است.",
        "برای هدف‌های دوم و سوم، نسبت تقسیم حجم خروج باید جداگانه تعیین شود؛ فعلاً فقط هدف اول در پیش‌نمایش سفارش صرافی قرار دارد.",
    ]
    return "\n".join(lines)


class OrderLedger:
    """Atomic JSON ledger that prevents repeat processing of one candle signal."""

    TERMINAL_STATUSES = {"REJECTED", "CANCELED", "CLOSED"}
    ALLOWED_TRANSITIONS = {
        "PREPARED": {"SUBMITTING", "REJECTED", "CANCELED"},
        "SUBMITTING": {"UNKNOWN", "ACCEPTED", "PARTIALLY_FILLED", "FILLED", "REJECTED"},
        "UNKNOWN": {"ACCEPTED", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELED"},
        "ACCEPTED": {"PARTIALLY_FILLED", "FILLED", "CANCELED", "REJECTED"},
        "PARTIALLY_FILLED": {"FILLED", "CANCELED", "PROTECTED", "REJECTED"},
        "FILLED": {"PROTECTED", "CLOSED"},
        "PROTECTED": {"CLOSED"},
        "REJECTED": set(),
        "CANCELED": set(),
        "CLOSED": set(),
    }

    def __init__(self, path):
        self.path = os.fspath(path)
        self._lock = threading.RLock()

    def _read(self):
        if not os.path.exists(self.path):
            return {"version": 1, "orders": {}}
        with open(self.path, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("orders"), dict):
            raise ValueError("Order ledger file is malformed")
        return data

    def _write_atomic(self, data):
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n",
                prefix=".order_ledger_", suffix=".tmp",
                dir=directory, delete=False,
            ) as file_obj:
                temp_path = file_obj.name
                json.dump(data, file_obj, ensure_ascii=False, indent=2)
                file_obj.write("\n")
                file_obj.flush()
                os.fsync(file_obj.fileno())
            os.replace(temp_path, self.path)
        except Exception:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            raise

    def reserve(self, idempotency_key, client_order_id, plan):
        if not idempotency_key or not client_order_id:
            raise ValueError("Idempotency key and client order ID are required")
        with self._lock:
            data = self._read()
            if idempotency_key in data["orders"]:
                return False
            data["orders"][idempotency_key] = {
                "client_order_id": client_order_id,
                "status": "PREPARED",
                "plan": plan,
            }
            self._write_atomic(data)
            return True

    def transition(self, idempotency_key, new_status, **metadata):
        new_status = str(new_status).upper()
        with self._lock:
            data = self._read()
            row = data["orders"].get(idempotency_key)
            if row is None:
                raise KeyError("Unknown order idempotency key")
            current = row.get("status")
            allowed = self.ALLOWED_TRANSITIONS.get(current, set())
            if new_status not in allowed:
                raise ValueError(f"Invalid order state transition: {current} -> {new_status}")
            row["status"] = new_status
            if metadata:
                row.update(metadata)
            self._write_atomic(data)
            return dict(row)

    def get(self, idempotency_key):
        with self._lock:
            row = self._read()["orders"].get(idempotency_key)
            return dict(row) if row else None



def assess_stop_loss_coverage(account_snapshot):
    """Assess observable active stop-loss quantities without claiming linkage.

    Toobit does not expose a position ID on algo TP/SL orders. Results are
    aggregate comparisons by symbol + positionSide, not proof that a specific
    stop protects a specific position or will fully execute after triggering.
    """
    if not isinstance(account_snapshot, dict) or account_snapshot.get("read_only") is not True:
        return {"status": "ACCOUNT_SNAPSHOT_UNAVAILABLE", "positions": []}

    positions = account_snapshot.get("positions")
    if not isinstance(positions, list):
        return {"status": "POSITION_DATA_UNAVAILABLE", "positions": []}

    orders = account_snapshot.get("algo_open_orders")
    if not isinstance(orders, list):
        orders = [
            row for row in (account_snapshot.get("open_orders") or [])
            if isinstance(row, dict) and row.get("source") == "V2_ALGO"
        ]

    results = []
    for position in positions:
        if not isinstance(position, dict):
            continue
        symbol = str(position.get("symbol") or account_snapshot.get("symbol") or "").upper()
        side = str(position.get("side") or position.get("positionSide") or "").upper()
        quantity = _decimal(position.get("position"))
        if side not in {"LONG", "SHORT"} or quantity is None or quantity <= 0:
            results.append({
                "symbol": symbol,
                "position_side": side or "UNKNOWN",
                "position_quantity": str(position.get("position", "")),
                "status": "POSITION_DATA_INVALID",
            })
            continue

        closing_side = "SELL" if side == "LONG" else "BUY"
        matching = []
        for order in orders:
            if not isinstance(order, dict):
                continue
            if str(order.get("symbol", "")).upper() != symbol:
                continue
            if str(order.get("positionSide", "")).upper() != side:
                continue
            if str(order.get("side", "")).upper() != closing_side:
                continue
            if str(order.get("status", "")).upper() != "ORDER_NEW":
                continue
            if str(order.get("stopOrderType", "")).upper() not in {"STOP_LOSS", "TAKE_PROFIT"}:
                continue
            matching.append(order)

        stop_loss_orders = [
            order for order in matching
            if str(order.get("stopOrderType", "")).upper() == "STOP_LOSS"
        ]
        take_profit_orders = [
            order for order in matching
            if str(order.get("stopOrderType", "")).upper() == "TAKE_PROFIT"
        ]
        full_position_orders = [
            order for order in stop_loss_orders
            if _decimal(order.get("origQty")) == 0
            and str(order.get("stopType", "FIXED_STOP")).upper() == "FIXED_STOP"
        ]
        fixed_sized_orders = [
            order for order in stop_loss_orders
            if (_decimal(order.get("origQty")) is not None
            and _decimal(order.get("origQty")) > 0)
            and str(order.get("stopType", "FIXED_STOP")).upper() == "FIXED_STOP"
        ]
        trailing_orders = [
            order for order in stop_loss_orders
            if str(order.get("stopType", "")).upper() == "TRAILING_STOP"
        ]
        configured_fixed_qty = sum(
            (_decimal(order.get("origQty")) or Decimal("0"))
            for order in fixed_sized_orders
        )

        if full_position_orders:
            status = "FULL_POSITION_STOP_PRESENT"
        elif configured_fixed_qty == quantity:
            status = "FIXED_STOP_QTY_MATCHES_POSITION"
        elif configured_fixed_qty > quantity:
            status = "FIXED_STOP_QTY_EXCEEDS_POSITION"
        elif configured_fixed_qty > 0:
            status = "FIXED_STOP_QTY_BELOW_POSITION"
        elif trailing_orders:
            status = "TRAILING_STOP_PRESENT_REVIEW_REQUIRED"
        else:
            status = "NO_ACTIVE_STOP_LOSS_FOUND"

        results.append({
            "symbol": symbol,
            "position_side": side,
            "position_quantity": str(quantity),
            "closing_side": closing_side,
            "active_fixed_stop_loss_quantity": str(configured_fixed_qty),
            "fixed_stop_loss_orders": len(fixed_sized_orders),
            "full_position_stop_orders": len(full_position_orders),
            "trailing_stop_orders": len(trailing_orders),
            "active_take_profit_orders": len(take_profit_orders),
            "active_take_profit_quantity": str(sum(
                (_decimal(order.get("origQty")) or Decimal("0"))
                for order in take_profit_orders
                if _decimal(order.get("origQty")) is not None
            )),
            "full_position_take_profit_orders": sum(
                _decimal(order.get("origQty")) == 0 for order in take_profit_orders
            ),
            "status": status,
            "stop_order_ids": [
                str(order.get("orderId")) for order in stop_loss_orders
                if order.get("orderId") is not None
            ],
            "take_profit_order_ids": [
                str(order.get("orderId")) for order in take_profit_orders
                if order.get("orderId") is not None
            ],
        })

    return {
        "status": "NO_OPEN_POSITION" if not results else "ASSESSED",
        "positions": results,
        "read_only": True,
        "not_a_protection_guarantee": True,
    }


def format_stop_loss_coverage(assessment):
    """Display stop-loss observations without overstating exchange guarantees."""
    if not isinstance(assessment, dict):
        return "⛑ بررسی حدضرر: اطلاعات معتبر دریافت نشد."

    status = assessment.get("status")
    if status == "ACCOUNT_SNAPSHOT_UNAVAILABLE":
        return "⛑ بررسی حدضرر: تصویر فقط‌خواندنی حساب موجود نیست."
    if status == "POSITION_DATA_UNAVAILABLE":
        return "⛑ بررسی حدضرر: داده موقعیت‌ها نامعتبر یا ناقص است."
    if status == "NO_OPEN_POSITION":
        return "⛑ بررسی حدضرر: در لحظه دریافت داده، موقعیت بازی برای SOL گزارش نشده است."

    labels = {
        "POSITION_DATA_INVALID": "داده جهت یا مقدار موقعیت نامعتبر است؛ پوشش قابل ارزیابی نیست.",
        "FULL_POSITION_STOP_PRESENT": "سفارش حدضرر تمام‌موقعیت (origQty=0) فعال دیده شد؛ مقدار قابل‌بستن در لحظه ماشه به وضعیت حساب بستگی دارد.",
        "FIXED_STOP_QTY_MATCHES_POSITION": "مجموع مقدار حدضررهای ثابت فعال با مقدار موقعیت برابر است؛ این فقط تطابق عددی است، نه تضمین اجرا.",
        "FIXED_STOP_QTY_EXCEEDS_POSITION": "مقدار حدضررهای ثابت فعال از مقدار موقعیت بیشتر است؛ احتمال سفارش‌های هم‌پوشان وجود دارد.",
        "FIXED_STOP_QTY_BELOW_POSITION": "مقدار حدضررهای ثابت فعال از مقدار موقعیت کمتر است؛ بخشی از موقعیت ممکن است پوشش نداشته باشد.",
        "TRAILING_STOP_PRESENT_REVIEW_REQUIRED": "فقط حدضرر دنبال‌کننده دیده شد؛ پارامترهای فعال‌سازی و callback باید جداگانه بررسی شوند.",
        "NO_ACTIVE_STOP_LOSS_FOUND": "حدضرر فعالِ قابل‌شناسایی در فهرست سفارش‌های شرطی دیده نشد.",
    }
    lines = ["⛑ بررسی مشاهده‌ای حدضرر SOL"]
    for row in assessment.get("positions", []):
        side = row.get("position_side", "UNKNOWN")
        lines.append(
            f"• {side}: مقدار موقعیت {row.get('position_quantity', 'نامشخص')} قرارداد"
        )
        lines.append("  " + labels.get(row.get("status"), "وضعیت حدضرر نامشخص است."))
        if row.get("status") != "POSITION_DATA_INVALID":
            if row.get("status") != "NO_ACTIVE_STOP_LOSS_FOUND":
                lines.append(
                    f"  حدضرر ثابت فعال: {row.get('active_fixed_stop_loss_quantity', '0')} قرارداد"
                    f" | سفارش تمام‌موقعیت: {row.get('full_position_stop_orders', 0)}"
                    f" | دنبال‌کننده: {row.get('trailing_stop_orders', 0)}"
                )
            lines.append(
                f"  حدسودهای فعال: {row.get('active_take_profit_orders', 0)} سفارش"
                f" | مقدار مشخص‌شده: {row.get('active_take_profit_quantity', '0')} قرارداد"
                f" | تمام‌موقعیت: {row.get('full_position_take_profit_orders', 0)}"
            )
    lines.extend([
        "⚠️ Toobit سفارش شرطی را به شناسه یک موقعیت خاص متصل نمی‌کند؛ تطبیق فقط بر اساس نماد و سمت موقعیت است.",
        "پس از فعال‌شدن حدضرر، وضعیت سفارش اجرایی، executedQty و مقدار باقی‌مانده موقعیت باید دوباره خوانده شود.",
        "این گزارش فقط‌خواندنی است و هیچ سفارشی را ایجاد، اصلاح یا لغو نمی‌کند.",
    ])
    return "\n".join(lines)



def assess_attached_order_protection(plan, account_snapshot, executed_qty):
    """Match active attached TP/SL fields to a just-filled order preview.

    Toobit does not expose a parent-order ID on attached TP/SL entries. This
    therefore verifies only symbol, positionSide, closing side, order type,
    trigger price, active state and quantity. It is not proof of linkage.
    """
    if not isinstance(plan, dict) or plan.get("status") != "PAPER_READY":
        return {"status": "INVALID_ORDER_PLAN", "read_only": True}
    if not isinstance(account_snapshot, dict) or account_snapshot.get("read_only") is not True:
        return {"status": "ACCOUNT_SNAPSHOT_UNAVAILABLE", "read_only": True}

    try:
        filled = _decimal(executed_qty)
        expected_stop = _decimal(plan.get("stop_loss"))
        expected_tp = _decimal(plan.get("take_profit_1"))
    except Exception:
        filled = expected_stop = expected_tp = None
    if filled is None or filled <= 0:
        return {"status": "ENTRY_NOT_FILLED", "executed_qty": str(executed_qty), "read_only": True}
    if expected_stop is None or expected_tp is None or expected_stop <= 0 or expected_tp <= 0:
        return {"status": "INVALID_PROTECTIVE_PRICES", "read_only": True}

    symbol = str(plan.get("symbol", "")).upper()
    direction = str(plan.get("direction", "")).upper()
    if not symbol or direction not in {"LONG", "SHORT"}:
        return {"status": "INVALID_ORDER_IDENTITY", "read_only": True}
    position_side = direction
    closing_side = "SELL" if direction == "LONG" else "BUY"

    orders = account_snapshot.get("algo_open_orders")
    if not isinstance(orders, list):
        orders = [
            row for row in (account_snapshot.get("open_orders") or [])
            if isinstance(row, dict) and row.get("source") == "V2_ALGO"
        ]

    relevant = []
    for order in orders:
        if not isinstance(order, dict):
            continue
        if str(order.get("symbol", "")).upper() != symbol:
            continue
        if str(order.get("positionSide", "")).upper() != position_side:
            continue
        if str(order.get("side", "")).upper() != closing_side:
            continue
        if str(order.get("status", "")).upper() != "ORDER_NEW":
            continue
        if str(order.get("stopType", "FIXED_STOP")).upper() != "FIXED_STOP":
            continue
        relevant.append(order)

    def evaluate(order_kind, trigger, expected_qty):
        same_kind = [
            row for row in relevant
            if str(row.get("stopOrderType", "")).upper() == order_kind
        ]
        price_matches = [
            row for row in same_kind
            if _decimal(row.get("stopPrice")) == trigger
        ]
        quantity_matches = [
            row for row in price_matches
            if (
                _decimal(row.get("origQty")) == 0
                or _decimal(row.get("origQty")) == expected_qty
            )
        ]
        return {
            "status": (
                "MATCHED" if len(quantity_matches) == 1
                else "AMBIGUOUS" if len(quantity_matches) > 1
                else "QUANTITY_MISMATCH" if price_matches
                else "MISSING"
            ),
            "active_candidates": len(same_kind),
            "price_matches": len(price_matches),
            "matching_orders": len(quantity_matches),
            "order_ids": [
                str(row.get("orderId")) for row in quantity_matches
                if row.get("orderId") is not None
            ],
            "observed_quantities": [
                str(row.get("origQty")) for row in price_matches
            ],
            "expected_trigger_price": str(trigger),
            "expected_executed_quantity": str(expected_qty),
        }

    stop = evaluate("STOP_LOSS", expected_stop, filled)
    take_profit = evaluate("TAKE_PROFIT", expected_tp, filled)
    if stop["status"] == "MATCHED" and take_profit["status"] == "MATCHED":
        overall = "BOTH_ATTACHED_ORDERS_OBSERVED"
    elif stop["status"] == "MATCHED":
        overall = "STOP_LOSS_MATCHED_TAKE_PROFIT_UNCONFIRMED"
    elif take_profit["status"] == "MATCHED":
        overall = "TAKE_PROFIT_MATCHED_STOP_LOSS_UNCONFIRMED"
    else:
        overall = "PROTECTIVE_ORDERS_UNCONFIRMED"

    return {
        "status": overall,
        "symbol": symbol,
        "position_side": position_side,
        "executed_quantity": str(filled),
        "stop_loss": stop,
        "take_profit": take_profit,
        "read_only": True,
        "not_a_protection_guarantee": True,
        "parent_order_link_available": False,
    }


def format_attached_order_protection(assessment):
    """Present observed attached orders without claiming guaranteed protection."""
    if not isinstance(assessment, dict) or assessment.get("read_only") is not True:
        status = assessment.get("status") if isinstance(assessment, dict) else "INVALID"
        messages = {
            "ENTRY_NOT_FILLED": "سفارش ورود هنوز مقدار اجرای مثبت ندارد؛ انتظار تأیید TP/SL زود است.",
            "ACCOUNT_SNAPSHOT_UNAVAILABLE": "تصویر فقط‌خواندنی سفارش‌های شرطی موجود نیست.",
            "INVALID_ORDER_PLAN": "پیش‌نمایش سفارش معتبر نیست.",
            "INVALID_PROTECTIVE_PRICES": "قیمت حدضرر یا هدف اول معتبر نیست.",
        }
        return "⛑ تأیید TP/SL پس از ورود\n" + messages.get(status, "تأیید سفارش‌های حفاظتی ممکن نشد.")

    def line(label, detail):
        labels = {
            "MATCHED": "فعال و با قیمت و مقدار مورد انتظار هم‌خوان",
            "MISSING": "سفارش فعال منطبق پیدا نشد",
            "QUANTITY_MISMATCH": "قیمت ماشه منطبق است اما مقدار سفارش با اجرای واقعی برابر نیست",
            "AMBIGUOUS": "چند سفارش فعال منطبق پیدا شد؛ ارتباط یکتا مشخص نیست",
        }
        return (
            f"• {label}: {labels.get(detail.get('status'), 'تأیید نشده')}\n"
            f"  قیمت ماشه مورد انتظار: {detail.get('expected_trigger_price', 'نامشخص')}\n"
            f"  مقدار اجرای ورودی: {detail.get('expected_executed_quantity', 'نامشخص')} قرارداد\n"
            f"  شناسه‌های منطبق: {', '.join(detail.get('order_ids', [])) or 'ندارد'}"
        )

    lines = [
        "⛑ بررسی TP/SL ضمیمه‌شده پس از اجرای ورود",
        f"قرارداد: {assessment.get('symbol', 'نامشخص')} | جهت: {assessment.get('position_side', 'نامشخص')}",
        f"مقدار ورود واقعاً اجراشده: {assessment.get('executed_quantity', 'نامشخص')} قرارداد",
        line("حدضرر", assessment.get("stop_loss") or {}),
        line("هدف اول", assessment.get("take_profit") or {}),
    ]
    if assessment.get("status") == "BOTH_ATTACHED_ORDERS_OBSERVED":
        lines.append("✅ هر دو سفارش شرطی فعال با قیمت و مقدار مورد انتظار مشاهده شدند.")
    else:
        lines.append("⚠️ حداقل یکی از سفارش‌های حفاظتی هنوز تأیید نشده است؛ ورود را محافظت‌شده فرض نکن.")
    lines.extend([
        "⚠️ Toobit شناسه سفارش والد را در سفارش TP/SL ارائه نمی‌کند؛ تطبیق بالا فقط بر اساس مشخصات سفارش است، نه پیوند قطعی.",
        "این گزارش فقط‌خواندنی است و سفارش جایگزین یا اصلاحی ارسال نمی‌کند.",
    ])
    return "\n".join(lines)
