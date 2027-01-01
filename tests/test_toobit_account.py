import hashlib
import hmac
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import requests

from toobit_account import (
    ToobitAccountError,
    build_signed_query,
    fetch_account_snapshot,
    fetch_algo_order_detail,
    fetch_regular_order,
    fetch_regular_order_v2,
    fetch_trigger_execution_details,
    format_account_snapshot,
    parse_usdt_futures_equity,
    format_trigger_execution_report,
    signed_get,
)


class ToobitAccountTests(unittest.TestCase):
    def test_signature_is_lowercase_hmac_sha256_over_ordered_query(self):
        params = [("symbol", "SOL-SWAP-USDT"), ("timestamp", 123456), ("recvWindow", 5000)]
        result = build_signed_query(params, "test-secret")
        raw = urlencode(params)
        expected = hmac.new(
            b"test-secret", raw.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        self.assertEqual(result[:-1], params)
        self.assertEqual(result[-1], ("signature", expected))
        self.assertEqual(result[-1][1], result[-1][1].lower())

    def test_signed_get_uses_api_key_header_and_timestamped_signature(self):
        response = Mock()
        response.json.return_value = [{"coin": "USDT", "balance": "42"}]
        client = Mock()
        client.get.return_value = response

        payload = signed_get(
            "/api/v1/futures/balance",
            [("category", "USDT")],
            api_key="read-key",
            api_secret="read-secret",
            session=client,
        )
        self.assertEqual(payload[0]["balance"], "42")
        args, kwargs = client.get.call_args
        self.assertTrue(args[0].endswith("/api/v1/futures/balance"))
        self.assertEqual(kwargs["headers"], {"X-BB-APIKEY": "read-key"})
        self.assertEqual(kwargs["params"][0], ("category", "USDT"))
        self.assertEqual(kwargs["params"][-1][0], "signature")
        response.raise_for_status.assert_called_once()

    def test_missing_credentials_fail_closed(self):
        with self.assertRaises(ToobitAccountError):
            signed_get("/api/v1/futures/balance", [], api_key="", api_secret="x")
        with self.assertRaises(ToobitAccountError):
            signed_get("/api/v1/futures/balance", [], api_key="x", api_secret="")

    def test_http_errors_do_not_surface_signed_url_or_credentials(self):
        response = Mock()
        response.status_code = 401
        error = requests.HTTPError("sensitive full URL", response=response)
        client = Mock()
        client.get.return_value.raise_for_status.side_effect = error
        with self.assertRaises(ToobitAccountError) as caught:
            signed_get(
                "/api/v1/futures/balance", [],
                api_key="KEY_SHOULD_NOT_APPEAR",
                api_secret="SECRET_SHOULD_NOT_APPEAR",
                session=client,
            )
        self.assertNotIn("KEY_SHOULD_NOT_APPEAR", str(caught.exception))
        self.assertNotIn("SECRET_SHOULD_NOT_APPEAR", str(caught.exception))
        self.assertNotIn("sensitive full URL", str(caught.exception))

    @patch("toobit_account.signed_get")
    def test_open_algo_orders_uses_v2_signed_read_only_endpoint(self, signed_get_mock):
        from toobit_account import fetch_open_algo_orders

        signed_get_mock.return_value = {
            "code": 200,
            "msg": "success",
            "data": [{"symbol": "SOL-SWAP-USDT", "orderId": "900", "status": "ORDER_NEW"}],
        }
        rows = fetch_open_algo_orders(
            "SOL-SWAP-USDT", "STOP_PROFIT_LOSS",
            api_key="read-key", api_secret="read-secret",
        )
        self.assertEqual(len(rows), 1)
        args, kwargs = signed_get_mock.call_args
        self.assertEqual(args[0], "/api/v2/futures/open-algo-orders")
        self.assertIn(("stopCategory", "STOP_PROFIT_LOSS"), args[1])
        self.assertIn(("category", "USDT"), args[1])

    @patch("toobit_account.fetch_futures_balance")
    @patch("toobit_account.fetch_positions")
    @patch("toobit_account.fetch_account_leverage")
    @patch("toobit_account.fetch_open_orders")
    @patch("toobit_account.fetch_open_algo_orders")
    def test_snapshot_filters_other_symbols_and_zero_positions(
        self, algo_orders_mock, open_orders_mock, leverage_mock,
        positions_mock, balance_mock
    ):
        balance_mock.return_value = [
            {"coin": "USDT", "balance": "150", "availableBalance": "100"}
        ]
        positions_mock.return_value = [
            {"symbol": "SOL-SWAP-USDT", "side": "LONG", "position": "2"},
            {"symbol": "SOL-SWAP-USDT", "side": "SHORT", "position": "0"},
            {"symbol": "BTC-SWAP-USDT", "side": "LONG", "position": "9"},
        ]
        leverage_mock.return_value = [
            {"symbolId": "SOL-SWAP-USDT", "leverage": "5", "marginType": "ISOLATED"}
        ]
        open_orders_mock.return_value = [
            {"symbol": "SOL-SWAP-USDT", "orderId": "123", "side": "BUY_OPEN"},
            {"symbol": "BTC-SWAP-USDT", "orderId": "456", "side": "BUY_OPEN"},
        ]
        algo_orders_mock.side_effect = [
            [{"symbol": "SOL-SWAP-USDT", "orderId": "789", "type": "STOP_MARKET", "status": "ORDER_NEW"}],
            [{"symbol": "SOL-SWAP-USDT", "orderId": "790", "type": "STOP_PROFIT_LOSS_MARKET", "status": "ORDER_NEW"}],
        ]
        snapshot = fetch_account_snapshot("SOL-SWAP-USDT")
        self.assertEqual(len(snapshot["positions"]), 1)
        self.assertEqual(snapshot["positions"][0]["position"], "2")
        self.assertEqual(snapshot["leverage"]["leverage"], "5")
        self.assertEqual(len(snapshot["regular_open_orders"]), 1)
        self.assertEqual(len(snapshot["algo_open_orders"]), 2)
        self.assertEqual(len(snapshot["open_orders"]), 3)
        self.assertIs(snapshot["read_only"], True)

    @patch("toobit_account.signed_get")
    def test_fetch_algo_order_detail_uses_v2_get_by_order_id(self, signed_get_mock):
        signed_get_mock.return_value = {
            "code": 200,
            "msg": "success",
            "data": {
                "symbol": "SOL-SWAP-USDT",
                "orderId": "900",
                "status": "ORDER_NEW",
                "positionSide": "LONG",
            },
        }
        row = fetch_algo_order_detail(
            order_id="900", api_key="read-key", api_secret="read-secret"
        )
        self.assertEqual(row["orderId"], "900")
        args, _ = signed_get_mock.call_args
        self.assertEqual(args[0], "/api/v2/futures/algo-order")
        self.assertIn(("orderId", "900"), args[1])
        self.assertIn(("category", "USDT"), args[1])

    @patch("toobit_account.signed_get")
    def test_fetch_regular_order_uses_stop_type_for_algo_lookup(self, signed_get_mock):
        signed_get_mock.return_value = {
            "orderId": "900", "type": "STOP", "executedOrderId": "0",
        }
        row = fetch_regular_order(
            order_id="900", order_type="STOP",
            api_key="read-key", api_secret="read-secret",
        )
        self.assertEqual(row["executedOrderId"], "0")
        args, _ = signed_get_mock.call_args
        self.assertEqual(args[0], "/api/v1/futures/order")
        self.assertIn(("type", "STOP"), args[1])

    @patch("toobit_account.signed_get")
    def test_fetch_regular_order_v2_uses_order_id_without_forcing_limit_type(self, signed_get_mock):
        signed_get_mock.return_value = {
            "code": 200,
            "msg": "success",
            "data": {
                "symbol": "SOL-SWAP-USDT",
                "orderId": "901",
                "type": "MARKET",
                "status": "PARTIALLY_FILLED",
                "origQty": "2",
                "executedQty": "1",
            },
        }
        row = fetch_regular_order_v2(
            order_id="901", api_key="read-key", api_secret="read-secret"
        )
        self.assertEqual(row["type"], "MARKET")
        args, _ = signed_get_mock.call_args
        self.assertEqual(args[0], "/api/v2/futures/order")
        self.assertIn(("orderId", "901"), args[1])
        self.assertNotIn(("type", "LIMIT"), args[1])
        self.assertIn(("category", "USDT"), args[1])

    def test_order_lookup_requires_exactly_one_identifier(self):
        for kwargs in ({}, {"order_id": "1", "orig_client_order_id": "client"}):
            with self.assertRaises(ValueError):
                fetch_regular_order(**kwargs)
            with self.assertRaises(ValueError):
                fetch_algo_order_detail(**kwargs)

    @patch("toobit_account.fetch_positions")
    @patch("toobit_account.fetch_regular_order_v2")
    @patch("toobit_account.fetch_regular_order")
    @patch("toobit_account.fetch_algo_order_detail")
    def test_triggered_algo_reconciles_partial_fill_and_remaining_position(
        self, algo_mock, legacy_regular_mock, v2_regular_mock, positions_mock
    ):
        algo_mock.return_value = {
            "symbol": "SOL-SWAP-USDT",
            "orderId": "900",
            "status": "ORDER_FILLED",
            "positionSide": "SHORT",
            "stopPrice": "101",
            "stopOrderType": "STOP_LOSS",
        }
        legacy_regular_mock.return_value = {
            "symbol": "SOL-SWAP-USDT",
            "orderId": "900",
            "type": "STOP_PROFIT_LOSS",
            "executedOrderId": "901",
        }
        v2_regular_mock.return_value = {
            "symbol": "SOL-SWAP-USDT",
            "orderId": "901",
            "type": "MARKET",
            "status": "PARTIALLY_FILLED",
            "origQty": "2",
            "executedQty": "1",
            "avgPrice": "101.2",
        }
        positions_mock.return_value = [
            {"symbol": "SOL-SWAP-USDT", "side": "SHORT", "position": "1"},
            {"symbol": "BTC-SWAP-USDT", "side": "LONG", "position": "5"},
        ]

        result = fetch_trigger_execution_details("SOL-SWAP-USDT", "900")
        self.assertEqual(result["status"], "EXECUTION_ORDER_FOUND")
        self.assertFalse(result["execution_complete"])
        self.assertEqual(result["executed_order_id"], "901")
        self.assertEqual(result["remaining_positions"][0]["position"], "1")
        legacy_regular_mock.assert_called_once_with(
            order_id="900", order_type="STOP"
        )
        v2_regular_mock.assert_called_once_with(order_id="901")
        report = format_trigger_execution_report(result)
        self.assertIn("1.000000 قرارداد", report)
        self.assertIn("اجرای سفارش کامل نشده", report)
        self.assertNotIn("\\\\n", report)

    @patch("toobit_account.fetch_regular_order_v2")
    @patch("toobit_account.fetch_regular_order")
    @patch("toobit_account.fetch_algo_order_detail")
    def test_untriggered_algo_does_not_claim_a_fill(
        self, algo_mock, regular_mock, v2_regular_mock
    ):
        algo_mock.return_value = {
            "symbol": "SOL-SWAP-USDT",
            "orderId": "900",
            "status": "ORDER_NEW",
            "positionSide": "LONG",
        }
        regular_mock.return_value = {
            "symbol": "SOL-SWAP-USDT",
            "orderId": "900",
            "executedOrderId": "0",
            "status": "ORDER_NEW",
        }
        result = fetch_trigger_execution_details("SOL-SWAP-USDT", "900")
        self.assertEqual(result["status"], "ALGO_STILL_ACTIVE")
        self.assertNotIn("execution_order", result)
        v2_regular_mock.assert_not_called()
        self.assertIn("هنوز فعال است", format_trigger_execution_report(result))

    def test_account_report_is_read_only_and_shows_position_details(self):
        snapshot = {
            "symbol": "SOL-SWAP-USDT",
            "read_only": True,
            "balance": {
                "balance": "150",
                "availableBalance": "100",
                "positionMargin": "15",
                "orderMargin": "3",
                "crossUnRealizedPnl": "2.5",
            },
            "leverage": {"leverage": "5", "marginType": "ISOLATED"},
            "positions": [{
                "side": "LONG", "position": "2", "avgPrice": "100",
                "markPrice": "101", "leverage": "5", "margin": "40",
                "flp": "80", "unrealizedPnL": "2",
            }],
        }
        report = format_account_snapshot(snapshot)
        self.assertIn("موجودی قابل استفاده", report)
        self.assertIn("قیمت لیکوییدیشن", report)
        self.assertIn("فقط‌خواندنی", report)



    def test_equity_uses_realized_wallet_balance_and_excludes_unrealized_pnl(self):
        result = parse_usdt_futures_equity([
            {"coin": "BTC", "balance": "1.0", "availableBalance": "1.0"},
            {
                "coin": "USDT",
                "balance": "93.75",
                "availableBalance": "70.25",
                "crossUnRealizedPnl": "4.50",
            },
        ])
        self.assertEqual(result["equity_usdt"], 93.75)
        self.assertEqual(result["wallet_balance_usdt"], 93.75)
        self.assertEqual(result["available_margin_usdt"], 70.25)
        self.assertEqual(result["unrealized_pnl_usdt"], 4.50)
        self.assertEqual(
            result["equity_basis"],
            "REALIZED_WALLET_BALANCE_EXCLUDES_UNREALIZED_PNL",
        )

    def test_equity_parser_fails_closed_without_valid_usdt_wallet_balance(self):
        with self.assertRaises(ToobitAccountError):
            parse_usdt_futures_equity([{"coin": "BTC", "balance": "1"}])
        with self.assertRaises(ToobitAccountError):
            parse_usdt_futures_equity([{"coin": "USDT", "balance": "0"}])

if __name__ == "__main__":
    unittest.main(verbosity=2)
