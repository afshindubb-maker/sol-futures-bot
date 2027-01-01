import json
import os
import tempfile
import unittest
from decimal import Decimal

from order_safety import (
    OrderLedger, assess_attached_order_protection, assess_stop_loss_coverage,
    build_paper_order_plan, format_attached_order_protection,
    format_stop_loss_coverage, parse_contract_spec,
)


class OrderSafetyTests(unittest.TestCase):
    def setUp(self):
        self.exchange_info = {
            "contracts": [{
                "symbol": "SOL-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "1",
                "minTradePrecision": "0.1",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.1", "maxQty": "100000", "stepSize": "0.1"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
                ],
            }]
        }
        self.spec = parse_contract_spec(self.exchange_info, "SOL-SWAP-USDT")
        self.analysis = {
            "direction": "LONG",
            "technical_direction": "LONG",
            "news_block_entry": False,
            "confirmation_available": True,
            "long_confirmation": True,
            "short_confirmation": False,
            "price": 100,
            "sl": 98,
            "tp1": 102,
            "tp2": 104,
            "tp3": 106,
            "candle_close_time_utc": "2026-12-13T10:00:00Z",
        }
        self.account = {
            "read_only": True,
            "balance": {"availableBalance": "1000"},
            "leverage": {"symbolId": "SOL-SWAP-USDT", "leverage": "5", "marginType": "ISOLATED"},
            "positions": [],
            "open_orders": [],
        }
        self.leverage = {
            "status": "CALCULATED",
            "recommended_leverage": 10,
            "exchange_max_leverage": 50,
        }

    def test_contract_spec_converts_underlying_qty_filters_to_contracts(self):
        spec = parse_contract_spec({
            "contracts": [{
                "symbol": "SOL-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "0.1",
                "minTradePrecision": "0.1",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.01", "maxQty": "100", "stepSize": "0.01"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                ],
            }]
        }, "SOL-SWAP-USDT")
        self.assertEqual(spec["min_contracts"], Decimal("0.1"))
        self.assertEqual(spec["step_contracts"], Decimal("0.1"))
        self.assertEqual(spec["max_contracts"], Decimal("1000"))

    def test_quantity_respects_lcm_of_lot_step_and_precision(self):
        exchange_info = {
            "contracts": [{
                "symbol": "SOL-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "1",
                "minTradePrecision": "0.1",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.3", "maxQty": "100000", "stepSize": "0.15"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                ],
            }]
        }
        spec = parse_contract_spec(exchange_info, "SOL-SWAP-USDT")
        plan = build_paper_order_plan(
            analysis=self.analysis,
            account_snapshot=self.account,
            contract_spec=spec,
            leverage_plan=self.leverage,
        )
        self.assertEqual(plan["status"], "PAPER_READY")
        contracts = Decimal(plan["contracts"])
        self.assertEqual(contracts % Decimal("0.15"), Decimal("0"))
        self.assertEqual(contracts % Decimal("0.1"), Decimal("0"))
        self.assertEqual(contracts % Decimal("0.3"), Decimal("0"))

    def test_quantity_order_does_not_apply_value_quantity_min_notional_filter(self):
        # Toobit's MIN_NOTIONAL filter is not used for a quantity-based order.
        info = {
            "contracts": [{
                "symbol": "SOL-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "1",
                "minTradePrecision": "0.1",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.1", "maxQty": "100000", "stepSize": "0.1"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "5000"},
                ],
            }]
        }
        spec = parse_contract_spec(info, "SOL-SWAP-USDT")
        plan = build_paper_order_plan(
            analysis=self.analysis,
            account_snapshot=self.account,
            contract_spec=spec,
            leverage_plan=self.leverage,
        )
        self.assertEqual(plan["status"], "PAPER_READY")
        self.assertGreater(Decimal(plan["contracts"]), Decimal("0"))

    def test_rejects_inverse_or_nontrading_contract(self):
        info = {"contracts": [dict(self.exchange_info["contracts"][0], inverse=True)]}
        with self.assertRaises(ValueError):
            parse_contract_spec(info, "SOL-SWAP-USDT")
        info = {"contracts": [dict(self.exchange_info["contracts"][0], status="HALT")]}
        with self.assertRaises(ValueError):
            parse_contract_spec(info, "SOL-SWAP-USDT")

    def test_valid_plan_calculates_contract_size_and_protection(self):
        plan = build_paper_order_plan(
            analysis=self.analysis,
            account_snapshot=self.account,
            contract_spec=self.spec,
            leverage_plan=self.leverage,
        )
        self.assertEqual(plan["status"], "PAPER_READY")
        self.assertEqual(plan["entry_side"], "BUY_OPEN")
        self.assertTrue(Decimal(plan["contracts"]) > 0)
        self.assertLessEqual(
            Decimal(plan["estimated_stop_loss_risk_usdt"]),
            Decimal(plan["risk_budget_usdt"]),
        )
        preview = plan["exchange_order_preview"]
        self.assertEqual(preview["type"], "MARKET")
        self.assertEqual(preview["side"], "BUY")
        self.assertEqual(preview["positionSide"], "LONG")
        self.assertEqual(preview["quantity"], plan["contracts"])
        self.assertEqual(preview["takeProfit"], "102")
        self.assertEqual(preview["stopLoss"], "98")
        self.assertFalse(plan["live_submission_allowed"])
        self.assertTrue(plan["secondary_targets_require_exit_allocation"])

    def test_short_maps_to_sell_open_and_requires_descending_targets(self):
        analysis = dict(self.analysis)
        analysis.update({
            "direction": "SHORT",
            "technical_direction": "SHORT",
            "short_confirmation": True,
            "price": 100, "sl": 102, "tp1": 98, "tp2": 96, "tp3": 94,
        })
        plan = build_paper_order_plan(
            analysis=analysis, account_snapshot=self.account,
            contract_spec=self.spec, leverage_plan=self.leverage,
        )
        self.assertEqual(plan["entry_side"], "SELL_OPEN")
        self.assertEqual(plan["exchange_order_preview"]["type"], "MARKET")
        self.assertEqual(plan["exchange_order_preview"]["side"], "SELL")
        self.assertEqual(plan["exchange_order_preview"]["positionSide"], "SHORT")

    def test_blocks_news_signal_missing_account_or_existing_position(self):
        news_analysis = dict(self.analysis, news_block_entry=True)
        self.assertEqual(
            build_paper_order_plan(
                analysis=news_analysis, account_snapshot=self.account,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "NEWS_BLOCKED",
        )
        self.assertEqual(
            build_paper_order_plan(
                analysis=self.analysis, account_snapshot=None,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "ACCOUNT_SNAPSHOT_UNAVAILABLE",
        )
        occupied = dict(self.account, positions=[{"side": "SHORT", "position": "1"}])
        self.assertEqual(
            build_paper_order_plan(
                analysis=self.analysis, account_snapshot=occupied,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "POSITION_ALREADY_OPEN",
        )

    def test_blocks_when_open_order_exists(self):
        occupied = dict(self.account, open_orders=[{"orderId": "999"}])
        self.assertEqual(
            build_paper_order_plan(
                analysis=self.analysis, account_snapshot=occupied,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "OPEN_ORDERS_ALREADY_EXIST",
        )

    def test_blocks_invalid_stop_target_or_confirmation(self):
        wrong = dict(self.analysis, sl=101)
        self.assertEqual(
            build_paper_order_plan(
                analysis=wrong, account_snapshot=self.account,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "INVALID_PROTECTIVE_PRICE_ORDER",
        )
        no_confirmation = dict(self.analysis, long_confirmation=False)
        self.assertEqual(
            build_paper_order_plan(
                analysis=no_confirmation, account_snapshot=self.account,
                contract_spec=self.spec, leverage_plan=self.leverage,
            )["status"],
            "OI_CVD_CONFIRMATION_FAILED",
        )

    def test_stop_loss_assessment_matches_active_fixed_sl_only(self):
        snapshot = {
            "read_only": True,
            "symbol": "SOL-SWAP-USDT",
            "positions": [{"symbol": "SOL-SWAP-USDT", "side": "LONG", "position": "2"}],
            "algo_open_orders": [
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "2", "orderId": "sl-1",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopOrderType": "TAKE_PROFIT", "stopType": "FIXED_STOP",
                    "origQty": "2", "orderId": "tp-1",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_CANCELED",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "8", "orderId": "sl-canceled",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "SHORT",
                    "side": "BUY", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "9", "orderId": "short-sl",
                },
            ],
        }
        report = assess_stop_loss_coverage(snapshot)
        row = report["positions"][0]
        self.assertEqual(row["status"], "FIXED_STOP_QTY_MATCHES_POSITION")
        self.assertEqual(row["active_fixed_stop_loss_quantity"], "2")
        self.assertEqual(row["stop_order_ids"], ["sl-1"])
        self.assertEqual(row["active_take_profit_orders"], 1)
        self.assertEqual(row["active_take_profit_quantity"], "2")
        self.assertEqual(row["take_profit_order_ids"], ["tp-1"])
        self.assertTrue(report["not_a_protection_guarantee"])
        rendered = format_stop_loss_coverage(report)
        self.assertIn("تطابق عددی", rendered)
        self.assertNotIn("\\n", rendered)

    def test_stop_loss_assessment_flags_undercoverage_and_full_position_stop(self):
        snapshot = {
            "read_only": True,
            "symbol": "SOL-SWAP-USDT",
            "positions": [
                {"symbol": "SOL-SWAP-USDT", "side": "SHORT", "position": "3"},
                {"symbol": "SOL-SWAP-USDT", "side": "LONG", "position": "2"},
            ],
            "algo_open_orders": [
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "SHORT",
                    "side": "BUY", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "1",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "0",
                },
            ],
        }
        rows = assess_stop_loss_coverage(snapshot)["positions"]
        self.assertEqual(rows[0]["status"], "FIXED_STOP_QTY_BELOW_POSITION")
        self.assertEqual(rows[1]["status"], "FULL_POSITION_STOP_PRESENT")

    def test_stop_loss_assessment_does_not_count_trailing_or_wrong_side_as_fixed(self):
        snapshot = {
            "read_only": True,
            "symbol": "SOL-SWAP-USDT",
            "positions": [{"symbol": "SOL-SWAP-USDT", "side": "LONG", "position": "1"}],
            "algo_open_orders": [
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "TRAILING_STOP",
                    "origQty": "1",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "BUY", "status": "ORDER_NEW",
                    "stopOrderType": "STOP_LOSS", "stopType": "FIXED_STOP",
                    "origQty": "1",
                },
            ],
        }
        row = assess_stop_loss_coverage(snapshot)["positions"][0]
        self.assertEqual(row["status"], "TRAILING_STOP_PRESENT_REVIEW_REQUIRED")
        self.assertEqual(row["active_fixed_stop_loss_quantity"], "0")
        self.assertEqual(row["trailing_stop_orders"], 1)

    def test_missing_stop_loss_still_reports_active_take_profit(self):
        snapshot = {
            "read_only": True,
            "symbol": "SOL-SWAP-USDT",
            "positions": [{"symbol": "SOL-SWAP-USDT", "side": "LONG", "position": "1"}],
            "algo_open_orders": [{
                "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                "side": "SELL", "status": "ORDER_NEW",
                "stopOrderType": "TAKE_PROFIT", "stopType": "FIXED_STOP",
                "origQty": "1", "orderId": "tp-2",
            }],
        }
        report = format_stop_loss_coverage(assess_stop_loss_coverage(snapshot))
        self.assertIn("حدضرر فعال", report)
        self.assertIn("حدسودهای فعال: 1 سفارش", report)

    def test_attached_protection_confirms_active_sl_and_tp_by_price_and_fill_qty(self):
        plan = {
            "status": "PAPER_READY",
            "symbol": "SOL-SWAP-USDT",
            "direction": "LONG",
            "stop_loss": "98",
            "take_profit_1": "102",
        }
        snapshot = {
            "read_only": True,
            "algo_open_orders": [
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopType": "FIXED_STOP", "stopOrderType": "STOP_LOSS",
                    "stopPrice": "98", "origQty": "2", "orderId": "sl-10",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_NEW",
                    "stopType": "FIXED_STOP", "stopOrderType": "TAKE_PROFIT",
                    "stopPrice": "102", "origQty": "2", "orderId": "tp-10",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "LONG",
                    "side": "SELL", "status": "ORDER_CANCELED",
                    "stopType": "FIXED_STOP", "stopOrderType": "STOP_LOSS",
                    "stopPrice": "98", "origQty": "2", "orderId": "sl-old",
                },
            ],
        }
        result = assess_attached_order_protection(plan, snapshot, "2")
        self.assertEqual(result["status"], "BOTH_ATTACHED_ORDERS_OBSERVED")
        self.assertEqual(result["stop_loss"]["order_ids"], ["sl-10"])
        self.assertEqual(result["take_profit"]["order_ids"], ["tp-10"])
        self.assertTrue(result["not_a_protection_guarantee"])
        report = format_attached_order_protection(result)
        self.assertIn("هر دو سفارش شرطی فعال", report)
        self.assertNotIn("\\\\n", report)

    def test_attached_protection_accepts_full_position_stop_but_checks_tp_qty(self):
        plan = {
            "status": "PAPER_READY",
            "symbol": "SOL-SWAP-USDT",
            "direction": "SHORT",
            "stop_loss": "102",
            "take_profit_1": "98",
        }
        snapshot = {
            "read_only": True,
            "algo_open_orders": [
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "SHORT",
                    "side": "BUY", "status": "ORDER_NEW",
                    "stopType": "FIXED_STOP", "stopOrderType": "STOP_LOSS",
                    "stopPrice": "102", "origQty": "0", "orderId": "sl-full",
                },
                {
                    "symbol": "SOL-SWAP-USDT", "positionSide": "SHORT",
                    "side": "BUY", "status": "ORDER_NEW",
                    "stopType": "FIXED_STOP", "stopOrderType": "TAKE_PROFIT",
                    "stopPrice": "98", "origQty": "1", "orderId": "tp-under",
                },
            ],
        }
        result = assess_attached_order_protection(plan, snapshot, "2")
        self.assertEqual(result["stop_loss"]["status"], "MATCHED")
        self.assertEqual(result["take_profit"]["status"], "QUANTITY_MISMATCH")
        self.assertEqual(result["status"], "STOP_LOSS_MATCHED_TAKE_PROFIT_UNCONFIRMED")

    def test_attached_protection_requires_positive_fill_and_read_only_snapshot(self):
        plan = {
            "status": "PAPER_READY",
            "symbol": "SOL-SWAP-USDT",
            "direction": "LONG",
            "stop_loss": "98",
            "take_profit_1": "102",
        }
        snapshot = {"read_only": True, "algo_open_orders": []}
        self.assertEqual(
            assess_attached_order_protection(plan, snapshot, "0")["status"],
            "ENTRY_NOT_FILLED",
        )
        self.assertEqual(
            assess_attached_order_protection(plan, {"read_only": False}, "1")["status"],
            "ACCOUNT_SNAPSHOT_UNAVAILABLE",
        )

    def test_stop_loss_assessment_requires_trusted_read_only_snapshot(self):
        self.assertEqual(
            assess_stop_loss_coverage({"read_only": False})["status"],
            "ACCOUNT_SNAPSHOT_UNAVAILABLE",
        )
        self.assertEqual(
            assess_stop_loss_coverage({
                "read_only": True, "positions": [], "algo_open_orders": [],
            })["status"],
            "NO_OPEN_POSITION",
        )

    def test_ledger_reservation_is_persistent_and_duplicate_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "orders.json")
            ledger = OrderLedger(path)
            self.assertTrue(ledger.reserve("signal-key", "client-123", {"mode": "PAPER"}))
            self.assertFalse(ledger.reserve("signal-key", "client-123", {"mode": "PAPER"}))
            reloaded = OrderLedger(path)
            self.assertEqual(reloaded.get("signal-key")["status"], "PREPARED")
            with open(path, encoding="utf-8") as file_obj:
                self.assertEqual(json.load(file_obj)["version"], 1)

    def test_ledger_enforces_status_transitions(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = OrderLedger(os.path.join(directory, "orders.json"))
            ledger.reserve("signal-key", "client-123", {})
            ledger.transition("signal-key", "SUBMITTING")
            ledger.transition("signal-key", "UNKNOWN", reason="timeout")
            ledger.transition("signal-key", "ACCEPTED", order_id="123")
            with self.assertRaises(ValueError):
                ledger.transition("signal-key", "PREPARED")



    def test_btc_contract_spec_matches_toobit_linear_quantity_units(self):
        info = {
            "contracts": [{
                "symbol": "BTC-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "underlying": "BTC",
                "contractMultiplier": "0.001",
                "minTradePrecision": "0.1",
                "filters": [
                    {
                        "filterType": "LOT_SIZE",
                        "minQty": "0.0001",
                        "maxQty": "120",
                        "stepSize": "0.0001",
                    },
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "0"},
                ],
            }]
        }
        spec = parse_contract_spec(info, "BTC-SWAP-USDT")
        self.assertEqual(spec["contract_multiplier"], Decimal("0.001"))
        self.assertEqual(spec["min_contracts"], Decimal("0.1"))
        self.assertEqual(spec["max_contracts"], Decimal("120000"))
        self.assertEqual(spec["step_contracts"], Decimal("0.1"))
        self.assertEqual(spec["min_trade_precision"], Decimal("0.1"))
        self.assertEqual(spec["tick_size"], Decimal("0.01"))

    def test_contract_spec_rejects_missing_min_trade_precision(self):
        info = {
            "contracts": [{
                "symbol": "BTC-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "0.001",
                "filters": [
                    {"filterType": "LOT_SIZE", "minQty": "0.0001", "maxQty": "120", "stepSize": "0.0001"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                ],
            }]
        }
        with self.assertRaises(ValueError):
            parse_contract_spec(info, "BTC-SWAP-USDT")

if __name__ == "__main__":
    unittest.main(verbosity=2)
