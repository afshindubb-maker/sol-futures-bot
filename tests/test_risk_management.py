import unittest

from risk_management import (
    format_leverage_plan,
    parse_risk_limits,
    recommend_leverage,
)


class RiskManagementTests(unittest.TestCase):
    def setUp(self):
        self.limits = parse_risk_limits([
            {"level": 1, "quantity": "10000", "maintainMargin": "0.005", "maxLeverage": 100},
            {"level": 2, "quantity": "20000", "maintainMargin": "0.01", "maxLeverage": 50},
        ])

    def test_uses_lowest_public_tier_ceiling_without_hardcoding(self):
        self.assertEqual(self.limits["exchange_max_leverage"], 50)
        self.assertEqual(self.limits["public_max_tier_leverage"], 100)
        self.assertEqual(
            self.limits["tier_limit_method"],
            "CONSERVATIVE_LOWEST_PUBLIC_TIER_CEILING",
        )
        self.assertEqual(
            self.limits["risk_limit_scope"],
            "PUBLIC_NON_WHITELIST_RISK_TABLE",
        )
        self.assertEqual(self.limits["conservative_maintenance_margin_rate"], 0.01)

    def test_btc_conflict_reduces_recommendation_not_exchange_ceiling(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=0.5,
            long_score=5, short_score=1, adx_5m=35, adx_15m=32,
            btc_context={"sol_alignment": "BTC_CONFLICTS_WITH_SOL"},
            risk_limits=self.limits,
        )
        self.assertEqual(plan["status"], "CALCULATED")
        self.assertEqual(plan["exchange_max_leverage"], 50)
        self.assertLessEqual(plan["recommended_leverage"], 50)
        self.assertFalse(plan["execution_enabled"])

    def test_supportive_btc_and_strong_trend_keep_more_leverage_than_conflict(self):
        args = dict(
            direction="SHORT", price=100, atr=0.2,
            long_score=1, short_score=5, adx_5m=35, adx_15m=32,
            risk_limits=self.limits,
        )
        supportive = recommend_leverage(
            **args, btc_context={"sol_alignment": "BTC_SUPPORTS_SOL"}
        )
        conflict = recommend_leverage(
            **args, btc_context={"sol_alignment": "BTC_CONFLICTS_WITH_SOL"}
        )
        self.assertGreaterEqual(
            supportive["recommended_leverage"], conflict["recommended_leverage"]
        )

    def test_position_sizing_uses_configured_equity_and_risk_budget(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=1, adx_5m=30, adx_15m=28,
            btc_context={"sol_alignment": "BTC_SUPPORTS_SOL"},
            risk_limits=self.limits, equity_usdt=1000, risk_budget_pct=0.5,
            contract_multiplier=1,
            contract_quantity_step=0.01,
            min_contracts=0.01,
            max_contracts=1_000_000,
        )
        self.assertEqual(plan["risk_budget_usdt"], 5.0)
        self.assertAlmostEqual(plan["position_notional_usdt"], 268.0)
        self.assertEqual(plan["sizing_status"], "ESTIMATED_FROM_CONFIGURED_EQUITY")

    def test_missing_direction_or_limits_never_guesses(self):
        self.assertEqual(
            recommend_leverage(
                direction="NO TRADE", price=100, atr=1,
                long_score=0, short_score=0, adx_5m=20, adx_15m=20,
                btc_context={}, risk_limits=self.limits,
            )["status"],
            "NO_DIRECTION",
        )
        self.assertEqual(
            recommend_leverage(
                direction="LONG", price=100, atr=1,
                long_score=4, short_score=0, adx_5m=20, adx_15m=20,
                btc_context={}, risk_limits={"status": "UNAVAILABLE"},
            )["status"],
            "EXCHANGE_LIMITS_UNAVAILABLE",
        )

    def test_formatter_mentions_exchange_maximum_and_non_execution(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=0.5,
            long_score=5, short_score=1, adx_5m=35, adx_15m=32,
            btc_context={"sol_alignment": "BTC_SUPPORTS_SOL"},
            risk_limits=self.limits,
        )
        rendered = format_leverage_plan(plan)
        self.assertIn("سقف محافظه‌کارانه", rendered)
        self.assertIn("جدول عمومی", rendered)
        self.assertIn("بدون تغییر حساب", rendered)



    def test_btc_primary_does_not_apply_sol_cross_market_penalty(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=0.5,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={"sol_alignment": "BTC_CONFLICTS_WITH_SOL"},
            risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=80,
            risk_budget_pct=0.5,
        )
        self.assertEqual(plan["target_asset"], "BTC")
        self.assertEqual(plan["btc_alignment"], "BTC_PRIMARY_ASSET")
        self.assertEqual(plan["btc_factor"], 1.0)
        self.assertAlmostEqual(plan["risk_budget_usdt"], 0.4)



    def test_contract_quantity_margin_cap_and_net_tp_fees(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={"sol_alignment": "BTC_PRIMARY_ASSET"},
            risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=1000,
            available_margin_usdt=50,
            equity_source="TOOBIT_READ_ONLY_FUTURES_BALANCE",
            risk_budget_pct=0.5,
            max_margin_usage_pct=20,
            contract_multiplier=0.1,
            contract_quantity_step=0.1,
            min_contracts=0.1,
            max_contracts=1000,
            taker_fee_rate=0.0008,
        )
        self.assertEqual(plan["sizing_status"], "ESTIMATED_FROM_LIVE_EQUITY")
        self.assertLessEqual(plan["initial_margin_estimate_usdt"], 10.0)
        self.assertGreater(plan["contract_quantity"], 0)
        self.assertAlmostEqual(
            plan["position_quantity_base"],
            plan["contract_quantity"] * 0.1,
        )
        self.assertAlmostEqual(
            plan["position_notional_usdt"],
            plan["position_quantity_base"] * 100,
        )
        self.assertGreater(plan["estimated_round_trip_taker_fee_usdt"], 0)
        self.assertAlmostEqual(
            plan["net_tp1_after_taker_fees_usdt"],
            plan["gross_tp1_profit_usdt"] - plan["estimated_round_trip_taker_fee_usdt"],
        )
        self.assertLessEqual(
            plan["estimated_max_loss_including_fees_and_buffer_usdt"],
            plan["risk_budget_usdt"],
        )
        self.assertFalse(plan["execution_enabled"])

    def test_contract_below_exchange_minimum_fails_closed(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={}, risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=80,
            risk_budget_pct=0.5,
            contract_multiplier=0.001,
            contract_quantity_step=0.1,
            min_contracts=1000,
            max_contracts=1000000,
        )
        self.assertEqual(plan["sizing_status"], "BELOW_MINIMUM_CONTRACT")
        self.assertFalse(plan["execution_enabled"])



    def test_zero_live_available_margin_does_not_fall_back_to_wallet_equity(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={}, risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=100,
            available_margin_usdt=0,
            equity_source="TOOBIT_READ_ONLY_FUTURES_BALANCE",
            contract_multiplier=0.0001,
            contract_quantity_step=1,
            min_contracts=1,
            max_contracts=1000000,
        )
        self.assertEqual(plan["sizing_status"], "NO_AVAILABLE_MARGIN")
        self.assertIsNone(plan["position_notional_usdt"])

    def test_live_available_margin_is_capped_by_realized_wallet_balance(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={}, risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=80,
            available_margin_usdt=800,
            equity_source="TOOBIT_READ_ONLY_FUTURES_BALANCE",
            risk_budget_pct=0.5,
            max_margin_usage_pct=50,
            contract_multiplier=0.0001,
            contract_quantity_step=1,
            min_contracts=1,
            max_contracts=1000000,
        )
        self.assertEqual(plan["max_margin_budget_usdt"], 40.0)
        self.assertLessEqual(plan["initial_margin_estimate_usdt"], 40.0)

    def test_exchange_maximum_contract_quantity_caps_recommendation(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=0.01,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={}, risk_limits=self.limits,
            target_asset="BTC",
            equity_usdt=1_000_000,
            available_margin_usdt=1_000_000,
            risk_budget_pct=0.5,
            max_margin_usage_pct=50,
            contract_multiplier=0.1,
            contract_quantity_step=1,
            min_contracts=1,
            max_contracts=5,
        )
        self.assertEqual(plan["contract_quantity"], 5)
        self.assertTrue(plan["exchange_quantity_limit_applied"])
        self.assertAlmostEqual(plan["position_quantity_base"], 0.5)

    def test_missing_contract_spec_does_not_guess_base_quantity(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=1,
            long_score=5, short_score=0, adx_5m=35, adx_15m=32,
            btc_context={}, risk_limits=self.limits,
            target_asset="BTC", equity_usdt=80,
            available_margin_usdt=80,
        )
        self.assertEqual(plan["sizing_status"], "CONTRACT_SPEC_UNAVAILABLE")
        self.assertIsNone(plan["contract_quantity"])
        self.assertIsNone(plan["position_quantity_base"])


    def test_opposite_direction_score_never_increases_selected_side_leverage(self):
        plan = recommend_leverage(
            direction="LONG", price=100, atr=0.5,
            long_score=4, short_score=5, adx_5m=35, adx_15m=32,
            btc_context={"sol_alignment": "BTC_SUPPORTS_SOL"},
            risk_limits=self.limits,
        )
        self.assertEqual(plan["score_factor"], 0.90)
        self.assertLess(plan["quality_leverage_ceiling"], plan["volatility_leverage_ceiling"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
