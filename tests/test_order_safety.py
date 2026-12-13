import json
import os
import tempfile
import unittest
from decimal import Decimal

from order_safety import OrderLedger, build_paper_order_plan, parse_contract_spec


class OrderSafetyTests(unittest.TestCase):
    def setUp(self):
        self.exchange_info = {
            "contracts": [{
                "symbol": "SOL-SWAP-USDT",
                "status": "TRADING",
                "inverse": False,
                "contractMultiplier": "1",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
