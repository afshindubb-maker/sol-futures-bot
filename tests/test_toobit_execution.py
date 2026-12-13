import hashlib
import hmac
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import requests

from order_safety import OrderLedger
from toobit_execution import (
    LIVE_CONFIRMATION_PHRASE,
    LiveTradingDisabled,
    SubmissionOutcomeUnknown,
    SubmissionRejected,
    ToobitExecutionClient,
    _signed_v2_json_parts,
)


class ToobitExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.ledger = OrderLedger(os.path.join(self.temp_dir.name, "live-orders.json"))
        self.session = Mock()
        self.client = ToobitExecutionClient(
            api_key="trade-key",
            api_secret="trade-secret",
            session=self.session,
            timeout=3,
        )
        self.account = {
            "read_only": True,
            "symbol": "SOL-SWAP-USDT",
            "balance": {"availableBalance": "1000"},
            "leverage": {"symbolId": "SOL-SWAP-USDT", "leverage": "5"},
            "positions": [],
            "open_orders": [],
        }
        self.plan = {
            "status": "PAPER_READY",
            "symbol": "SOL-SWAP-USDT",
            "direction": "LONG",
            "account_leverage_used": 5,
            "recommended_leverage": 8,
            "idempotency_key": "SOL-SWAP-USDT|LONG|2026-12-13T10:00:00Z",
            "client_order_id": "solbot-client-1",
            "contracts": "2",
            "stop_loss": "98",
            "take_profit_1": "102",
            "exchange_order_preview": {
                "symbol": "SOL-SWAP-USDT",
                "side": "BUY",
                "positionSide": "LONG",
                "type": "MARKET",
                "newClientOrderId": "solbot-client-1",
                "quantity": "2",
                "stopLoss": "98",
                "slTriggerBy": "MARK_PRICE",
                "slOrderType": "MARKET",
                "takeProfit": "102",
                "tpTriggerBy": "MARK_PRICE",
                "tpOrderType": "MARKET",
                "category": "USDT",
            },
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def _enable_live_gates(self):
        return patch.dict(os.environ, {
            "TOOBIT_LIVE_TRADING_ENABLED": "true",
            "TOOBIT_LIVE_TRADING_CONFIRMATION": LIVE_CONFIRMATION_PHRASE,
        })

    def _response(self, data):
        response = Mock()
        response.json.return_value = {"code": 200, "msg": "success", "data": data}
        return response

    def test_v2_json_signature_is_query_string_plus_exact_compact_body(self):
        body = {"symbol": "SOL-SWAP-USDT", "side": "BUY", "quantity": "1"}
        compact, signed_query = _signed_v2_json_parts(
            body, "trade-secret", timestamp=123456, recv_window=5000
        )
        self.assertEqual(compact, '{"symbol":"SOL-SWAP-USDT","side":"BUY","quantity":"1"}')
        query = urlencode(signed_query[:-1])
        expected = hmac.new(
            b"trade-secret",
            (query + compact).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        self.assertEqual(signed_query[-1], ("signature", expected))

    def test_live_trade_requires_all_three_independent_gates(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LiveTradingDisabled):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=self.account,
                    ledger=self.ledger,
                    live_authorized=True,
                )
        with self._enable_live_gates():
            with self.assertRaises(LiveTradingDisabled):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=self.account,
                    ledger=self.ledger,
                    live_authorized=False,
                )
        self.session.post.assert_not_called()

    def test_market_order_uses_v2_json_body_and_persists_accepted_state(self):
        self.session.post.return_value = self._response({
            "orderId": "9001",
            "clientOrderId": "solbot-client-1",
            "symbol": "SOL-SWAP-USDT",
            "status": "NEW",
            "executedQty": "0",
            "avgPrice": "0",
        })
        self.ledger.reserve(
            self.plan["idempotency_key"],
            self.plan["client_order_id"],
            self.plan,
        )

        with self._enable_live_gates():
            result = self.client.submit_market_order(
                plan=self.plan,
                account_snapshot=self.account,
                ledger=self.ledger,
                live_authorized=True,
            )

        self.assertEqual(result["status"], "ACCEPTED")
        self.assertEqual(result["order_id"], "9001")
        self.assertTrue(result["attached_protection_must_be_verified"])
        self.assertEqual(self.ledger.get(self.plan["idempotency_key"])["status"], "ACCEPTED")
        self.session.post.assert_called_once()
        args, kwargs = self.session.post.call_args
        self.assertEqual(args[0], "https://api.toobit.com/api/v2/futures/order")
        self.assertEqual(kwargs["headers"]["X-BB-APIKEY"], "trade-key")
        body = kwargs["data"].decode("utf-8")
        self.assertEqual(body, json.dumps(self.plan["exchange_order_preview"], separators=(",", ":")))
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/json")
        signed_query = kwargs["params"]
        query = urlencode(signed_query[:-1])
        expected_signature = hmac.new(
            b"trade-secret",
            (query + body).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        self.assertEqual(signed_query[-1], ("signature", expected_signature))

    def test_duplicate_or_non_prepared_ledger_never_submits(self):
        self.ledger.reserve(
            self.plan["idempotency_key"],
            self.plan["client_order_id"],
            self.plan,
        )
        self.ledger.transition(self.plan["idempotency_key"], "SUBMITTING")
        self.ledger.transition(self.plan["idempotency_key"], "UNKNOWN", reason="previous_timeout")

        with self._enable_live_gates():
            result = self.client.submit_market_order(
                plan=self.plan,
                account_snapshot=self.account,
                ledger=self.ledger,
                live_authorized=True,
            )

        self.assertEqual(result["status"], "DUPLICATE_OR_NON_PREPARED")
        self.assertFalse(result["order_submitted"])
        self.session.post.assert_not_called()

    def test_timeout_marks_unknown_and_never_retries(self):
        self.session.post.side_effect = requests.Timeout("mock timeout")
        with self._enable_live_gates():
            with self.assertRaises(SubmissionOutcomeUnknown):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=self.account,
                    ledger=self.ledger,
                    live_authorized=True,
                )

        self.assertEqual(self.session.post.call_count, 1)
        self.assertEqual(self.ledger.get(self.plan["idempotency_key"])["status"], "UNKNOWN")

    def test_exchange_4xx_marks_order_rejected(self):
        response = Mock()
        response.status_code = 400
        response.raise_for_status.side_effect = requests.HTTPError(
            "sensitive endpoint details", response=response
        )
        self.session.post.return_value = response
        with self._enable_live_gates():
            with self.assertRaises(SubmissionRejected):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=self.account,
                    ledger=self.ledger,
                    live_authorized=True,
                )

        self.assertEqual(self.ledger.get(self.plan["idempotency_key"])["status"], "REJECTED")
        self.session.post.assert_called_once()

    def test_open_position_or_order_blocks_before_post(self):
        with self._enable_live_gates():
            with self.assertRaises(ValueError):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=dict(self.account, positions=[{"position": "1"}]),
                    ledger=self.ledger,
                    live_authorized=True,
                )
            with self.assertRaises(ValueError):
                self.client.submit_market_order(
                    plan=self.plan,
                    account_snapshot=dict(self.account, open_orders=[{"orderId": "1"}]),
                    ledger=self.ledger,
                    live_authorized=True,
                )
        self.session.post.assert_not_called()

    def test_leverage_change_only_uses_exact_model_recommendation(self):
        self.session.post.return_value = self._response({
            "symbolId": "SOL-SWAP-USDT",
            "leverage": "8",
        })
        leverage_plan = {
            "status": "CALCULATED",
            "recommended_leverage": 8,
            "exchange_max_leverage": 20,
        }
        with self._enable_live_gates():
            result = self.client.apply_recommended_leverage(
                symbol="SOL-SWAP-USDT",
                leverage_plan=leverage_plan,
                account_snapshot=self.account,
                live_authorized=True,
            )

        self.assertEqual(result["leverage"], 8)
        self.assertTrue(result["read_back_required"])
        self.session.post.assert_called_once()
        args, kwargs = self.session.post.call_args
        self.assertEqual(args[0], "https://api.toobit.com/api/v1/futures/leverage")
        self.assertIn(("symbol", "SOL-SWAP-USDT"), kwargs["data"])
        self.assertIn(("leverage", 8), kwargs["data"])
        self.assertIn(("category", "USDT"), kwargs["data"])

    def test_leverage_change_is_noop_when_already_configured(self):
        snapshot = dict(
            self.account,
            leverage={"symbolId": "SOL-SWAP-USDT", "leverage": "8"},
        )
        with self._enable_live_gates():
            result = self.client.apply_recommended_leverage(
                symbol="SOL-SWAP-USDT",
                leverage_plan={
                    "status": "CALCULATED",
                    "recommended_leverage": 8,
                    "exchange_max_leverage": 20,
                },
                account_snapshot=snapshot,
                live_authorized=True,
            )
        self.assertEqual(result["status"], "LEVERAGE_ALREADY_CONFIGURED")
        self.assertFalse(result["exchange_request_sent"])
        self.session.post.assert_not_called()

    def test_leverage_change_blocked_when_account_has_position(self):
        with self._enable_live_gates():
            with self.assertRaises(ValueError):
                self.client.apply_recommended_leverage(
                    symbol="SOL-SWAP-USDT",
                    leverage_plan={
                        "status": "CALCULATED",
                        "recommended_leverage": 8,
                        "exchange_max_leverage": 20,
                    },
                    account_snapshot=dict(self.account, positions=[{"position": "1"}]),
                    live_authorized=True,
                )
        self.session.post.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
