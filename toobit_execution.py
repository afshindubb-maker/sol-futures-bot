"""Dormant, explicitly gated Toobit trading driver.

No bot handler imports or invokes this module. All trade-changing methods are
disabled unless three independent gates are supplied:
1) live_authorized=True by a future, explicitly confirmed caller;
2) TOOBIT_LIVE_TRADING_ENABLED=true in the service environment;
3) TOOBIT_LIVE_TRADING_CONFIRMATION=I_ACKNOWLEDGE_LIVE_TOOBIT_ORDERS.

Trade credentials must be separate TOOBIT_TRADE_API_KEY / SECRET values.
POST requests are never automatically retried; ambiguous outcomes become UNKNOWN.
"""
import hashlib
import hmac
import json
import os
import time
from urllib.parse import urlencode

import requests


BASE_URL = "https://api.toobit.com"
RECV_WINDOW_MS = 5000
DEFAULT_TIMEOUT_SECONDS = 10
LIVE_CONFIRMATION_PHRASE = "I_ACKNOWLEDGE_LIVE_TOOBIT_ORDERS"


class ToobitExecutionError(RuntimeError):
    """Sanitized trade-driver failure."""


class LiveTradingDisabled(ToobitExecutionError):
    """Raised when an explicit live-trading gate is missing."""


class SubmissionRejected(ToobitExecutionError):
    """The exchange explicitly rejected a trade-changing request."""


class SubmissionOutcomeUnknown(ToobitExecutionError):
    """The request may have reached Toobit; never resubmit automatically."""


def _safe_json(response):
    try:
        payload = response.json()
    except ValueError:
        raise SubmissionOutcomeUnknown(
            "Toobit returned an unreadable response; execution outcome is unknown"
        ) from None
    if not isinstance(payload, dict):
        raise SubmissionOutcomeUnknown(
            "Toobit returned an unexpected response; execution outcome is unknown"
        )
    code = payload.get("code")
    if code not in (None, 200, "200", 0, "0"):
        raise SubmissionRejected(f"Toobit rejected the request (code {code})")
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise SubmissionOutcomeUnknown(
            "Toobit response does not contain an order object"
        )
    return data


def _signed_pairs(params, secret):
    pairs = list(params.items()) if isinstance(params, dict) else list(params)
    if any(not isinstance(key, str) or value is None for key, value in pairs):
        raise ValueError("Signed parameters must have string keys and non-null values")
    query = urlencode(pairs, doseq=True)
    signature = hmac.new(
        str(secret).encode("utf-8"),
        query.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return pairs + [("signature", signature)]


def _signed_v2_json_parts(body, secret, *, timestamp=None, recv_window=RECV_WINDOW_MS):
    """Return exact compact body and signed query params for a v2 JSON POST."""
    if not isinstance(body, dict) or not body:
        raise ValueError("v2 order body must be a non-empty JSON object")
    if not secret:
        raise LiveTradingDisabled("Trade API secret is not configured")
    compact_body = json.dumps(
        body,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    query_pairs = [
        ("timestamp", int(timestamp if timestamp is not None else time.time() * 1000)),
        ("recvWindow", int(recv_window)),
    ]
    query_string = urlencode(query_pairs)
    signature = hmac.new(
        str(secret).encode("utf-8"),
        (query_string + compact_body).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return compact_body, query_pairs + [("signature", signature)]


class ToobitExecutionClient:
    """Small opt-in client for leverage changes and one SOL market order."""

    def __init__(
        self,
        *,
        api_key=None,
        api_secret=None,
        session=None,
        base_url=BASE_URL,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    ):
        self.api_key = (
            api_key if api_key is not None
            else os.getenv("TOOBIT_TRADE_API_KEY", "")
        )
        self.api_secret = (
            api_secret if api_secret is not None
            else os.getenv("TOOBIT_TRADE_API_SECRET", "")
        )
        self.session = session or requests
        self.base_url = str(base_url).rstrip("/")
        self.timeout = max(1, int(timeout))

    def _require_live_authorization(self, live_authorized):
        if live_authorized is not True:
            raise LiveTradingDisabled("Explicit live authorization was not supplied")
        if os.getenv("TOOBIT_LIVE_TRADING_ENABLED", "").strip().lower() != "true":
            raise LiveTradingDisabled("TOOBIT_LIVE_TRADING_ENABLED is not true")
        if os.getenv("TOOBIT_LIVE_TRADING_CONFIRMATION", "") != LIVE_CONFIRMATION_PHRASE:
            raise LiveTradingDisabled("The separate live-trading confirmation is missing")
        if not str(self.api_key).strip() or not str(self.api_secret).strip():
            raise LiveTradingDisabled("Separate trade API credentials are not configured")

    def _post_form(self, path, params):
        timestamped = list(params.items()) if isinstance(params, dict) else list(params)
        if any(name in {"timestamp", "signature"} for name, _ in timestamped):
            raise ValueError("timestamp/signature are managed by the client")
        timestamped.extend([
            ("timestamp", int(time.time() * 1000)),
            ("recvWindow", RECV_WINDOW_MS),
        ])
        signed = _signed_pairs(timestamped, self.api_secret)
        try:
            response = self.session.post(
                self.base_url + path,
                data=signed,
                headers={"X-BB-APIKEY": str(self.api_key)},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500:
                raise SubmissionRejected(
                    f"Toobit rejected the request (HTTP {status})"
                ) from None
            raise SubmissionOutcomeUnknown(
                "Toobit form request returned an uncertain HTTP result; do not retry"
            ) from None
        except requests.RequestException as error:
            raise SubmissionOutcomeUnknown(
                f"Toobit form request outcome is unknown ({type(error).__name__}); do not retry"
            ) from None
        return _safe_json(response)

    def _post_v2_json(self, path, body):
        compact_body, signed_query = _signed_v2_json_parts(
            body, self.api_secret
        )
        try:
            response = self.session.post(
                self.base_url + path,
                params=signed_query,
                data=compact_body.encode("utf-8"),
                headers={
                    "X-BB-APIKEY": str(self.api_key),
                    "Content-Type": "application/json",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500:
                raise SubmissionRejected(
                    f"Toobit rejected the order (HTTP {status})"
                ) from None
            raise SubmissionOutcomeUnknown(
                "Toobit order request returned an uncertain HTTP result; do not retry"
            ) from None
        except requests.RequestException as error:
            raise SubmissionOutcomeUnknown(
                f"Toobit order outcome is unknown ({type(error).__name__}); do not retry"
            ) from None
        return _safe_json(response)

    def apply_recommended_leverage(
        self,
        *,
        symbol,
        leverage_plan,
        account_snapshot,
        live_authorized=False,
    ):
        """Apply the exact model-recommended leverage only, before a new entry."""
        self._require_live_authorization(live_authorized)
        if not isinstance(leverage_plan, dict) or leverage_plan.get("status") != "CALCULATED":
            raise ValueError("A valid calculated leverage plan is required")
        if str(symbol).upper() != "SOL-SWAP-USDT":
            raise ValueError("This execution client is restricted to SOL-SWAP-USDT")
        if not isinstance(account_snapshot, dict) or account_snapshot.get("read_only") is not True:
            raise ValueError("A fresh read-only account snapshot is required")
        if account_snapshot.get("positions") or account_snapshot.get("open_orders"):
            raise ValueError("Leverage cannot be changed while SOL positions/orders are open")

        recommended = int(leverage_plan.get("recommended_leverage", 0))
        exchange_ceiling = int(leverage_plan.get("exchange_max_leverage", 0))
        if recommended < 1 or exchange_ceiling < 1 or recommended > exchange_ceiling:
            raise ValueError("Recommended leverage is outside the current conservative ceiling")
        current_leverage_row = account_snapshot.get("leverage")
        try:
            current_leverage = int(float(current_leverage_row.get("leverage")))
        except (AttributeError, TypeError, ValueError):
            raise ValueError("Current SOL account leverage is unavailable") from None
        if current_leverage == recommended:
            return {
                "status": "LEVERAGE_ALREADY_CONFIGURED",
                "symbol": symbol,
                "leverage": current_leverage,
                "exchange_request_sent": False,
                "read_back_required": False,
            }

        try:
            data = self._post_form(
                "/api/v1/futures/leverage",
                [
                    ("symbol", symbol),
                    ("leverage", recommended),
                    ("category", "USDT"),
                ],
            )
        except SubmissionOutcomeUnknown:
            # Do not retry. The accountLeverage USER_DATA endpoint must be read
            # again before any further action.
            raise

        actual_symbol = str(data.get("symbolId", data.get("symbol", ""))).upper()
        actual_leverage = data.get("leverage")
        try:
            actual_leverage = int(float(actual_leverage))
        except (TypeError, ValueError):
            actual_leverage = None
        if actual_symbol != symbol.upper() or actual_leverage != recommended:
            raise SubmissionOutcomeUnknown(
                "Leverage response did not confirm the requested setting; verify accountLeverage before proceeding"
            )
        return {
            "status": "LEVERAGE_CHANGE_CONFIRMED_BY_RESPONSE",
            "symbol": symbol,
            "leverage": actual_leverage,
            "read_back_required": True,
        }

    def submit_market_order(
        self,
        *,
        plan,
        account_snapshot,
        ledger,
        live_authorized=False,
    ):
        """Submit one preflighted SOL market order once; never retry a POST."""
        self._require_live_authorization(live_authorized)
        if not isinstance(plan, dict) or plan.get("status") != "PAPER_READY":
            raise ValueError("A PAPER_READY order preflight is required")
        if plan.get("symbol") != "SOL-SWAP-USDT":
            raise ValueError("This execution client is restricted to SOL-SWAP-USDT")
        if not isinstance(account_snapshot, dict) or account_snapshot.get("read_only") is not True:
            raise ValueError("A fresh read-only account snapshot is required")
        if account_snapshot.get("positions") or account_snapshot.get("open_orders"):
            raise ValueError("Open positions or orders block a new SOL entry")

        leverage_row = account_snapshot.get("leverage")
        try:
            current_leverage = int(float(leverage_row.get("leverage")))
            planned_leverage = int(plan.get("account_leverage_used"))
        except (AttributeError, TypeError, ValueError):
            raise ValueError("Current SOL account leverage is unavailable") from None
        if current_leverage != planned_leverage:
            raise ValueError("Account leverage changed after preflight; rebuild the plan")

        body = plan.get("exchange_order_preview")
        if not isinstance(body, dict):
            raise ValueError("Exchange order preview is missing")
        body = dict(body)
        required = {
            "symbol": "SOL-SWAP-USDT",
            "side": "BUY" if plan.get("direction") == "LONG" else "SELL",
            "positionSide": plan.get("direction"),
            "type": "MARKET",
            "newClientOrderId": plan.get("client_order_id"),
            "quantity": plan.get("contracts"),
            "stopLoss": plan.get("stop_loss"),
            "takeProfit": plan.get("take_profit_1"),
            "category": "USDT",
        }
        for key, expected in required.items():
            if expected in (None, "") or str(body.get(key)) != str(expected):
                raise ValueError(f"Order preview failed validation for {key}")
        if body.get("slOrderType") != "MARKET" or body.get("tpOrderType") != "MARKET":
            raise ValueError("Only market-triggered protective orders are allowed")

        key = plan.get("idempotency_key")
        client_id = str(plan.get("client_order_id") or "")
        if not key or not client_id or ledger is None:
            raise ValueError("Persistent idempotency ledger and client order ID are required")

        existing = ledger.get(key)
        if existing is None:
            if not ledger.reserve(key, client_id, plan):
                raise ValueError("Order reservation failed; refusing to submit")
            existing = ledger.get(key)
        if (
            not existing
            or existing.get("status") != "PREPARED"
            or existing.get("client_order_id") != client_id
        ):
            return {
                "status": "DUPLICATE_OR_NON_PREPARED",
                "ledger_status": existing.get("status") if existing else None,
                "order_submitted": False,
            }

        ledger.transition(key, "SUBMITTING")
        try:
            order = self._post_v2_json("/api/v2/futures/order", body)
        except SubmissionRejected:
            ledger.transition(key, "REJECTED", reason="EXCHANGE_REJECTED")
            raise
        except SubmissionOutcomeUnknown as error:
            ledger.transition(
                key, "UNKNOWN",
                reason="SUBMISSION_OUTCOME_UNKNOWN",
                detail=str(error),
            )
            raise
        except Exception:
            ledger.transition(
                key, "UNKNOWN",
                reason="UNEXPECTED_SUBMISSION_ERROR",
            )
            raise SubmissionOutcomeUnknown(
                "Unexpected error after submission began; inspect the order by client ID, do not resubmit"
            ) from None

        order_id = order.get("orderId")
        returned_client_id = str(order.get("clientOrderId") or "")
        if not order_id or returned_client_id != client_id:
            ledger.transition(
                key, "UNKNOWN",
                reason="ORDER_RESPONSE_IDENTITY_UNCONFIRMED",
            )
            raise SubmissionOutcomeUnknown(
                "Order response did not confirm the exchange/client order IDs; verify by client ID, do not resubmit"
            )

        exchange_status = str(order.get("status", "")).upper()
        status_map = {
            "NEW": "ACCEPTED",
            "ACCEPTED": "ACCEPTED",
            "PARTIALLY_FILLED": "PARTIALLY_FILLED",
            "FILLED": "FILLED",
            "REJECTED": "REJECTED",
        }
        ledger_status = status_map.get(exchange_status)
        if ledger_status is None:
            ledger.transition(
                key, "UNKNOWN",
                order_id=str(order_id),
                reason="UNRECOGNIZED_EXCHANGE_ORDER_STATUS",
            )
            raise SubmissionOutcomeUnknown(
                "Exchange order status was not recognized; verify order state before any further action"
            )
        ledger.transition(
            key, ledger_status,
            order_id=str(order_id),
            exchange_status=exchange_status,
            executed_qty=str(order.get("executedQty", "0")),
        )
        return {
            "status": ledger_status,
            "order_id": str(order_id),
            "client_order_id": client_id,
            "exchange_status": exchange_status,
            "executed_qty": str(order.get("executedQty", "0")),
            "average_price": str(order.get("avgPrice", "0")),
            "read_after_submit_required": True,
            "attached_protection_must_be_verified": True,
            "order_submitted": True,
        }
