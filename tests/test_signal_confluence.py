import unittest

from market_intelligence import (
    _ict_session_context,
    analyze_price_action,
    analyze_volume_pressure,
    evaluate_signal_confluence,
)


def valid_intelligence(direction="LONG"):
    expected = "BULLISH" if direction == "LONG" else "BEARISH"
    supportive_sweep = "LOW_SWEEP" if direction == "LONG" else "HIGH_SWEEP"
    supportive_inducement = (
        "POSSIBLE_SELL_SIDE_LIQUIDITY_TRAP"
        if direction == "LONG"
        else "POSSIBLE_BUY_SIDE_LIQUIDITY_TRAP"
    )
    premium_discount = "DISCOUNT" if direction == "LONG" else "PREMIUM"
    book_bias = "BUY_PRESSURE" if direction == "LONG" else "SELL_PRESSURE"
    trade_bias = "BUY_AGGRESSOR" if direction == "LONG" else "SELL_AGGRESSOR"
    volume_features = {
        "status": "OK",
        "no_supply_heuristic": direction == "LONG",
        "no_demand_heuristic": direction == "SHORT",
        "wide_range_high_volume": False,
        "candle_direction": expected,
    }
    return {
        "status": "OK",
        "price_action": {
            "5m": {
                "status": "OK",
                "structure_bias": expected,
                "bos": expected,
                "choch": "NONE",
                "sweep": supportive_sweep,
                "fvg": expected,
                "displacement": expected,
                "order_block": None,
                "order_block_retest": False,
                "inducement_hint": supportive_inducement,
                "premium_discount": premium_discount,
            },
            "15m": {
                "status": "OK",
                "structure_bias": expected,
                "bos": "NONE",
                "choch": "NONE",
                "sweep": "NONE",
                "fvg": "NONE",
                "displacement": "NONE",
                "order_block": None,
                "order_block_retest": False,
                "inducement_hint": "NONE",
                "premium_discount": premium_discount,
            },
            "1h": {
                "status": "OK",
                "structure_bias": expected,
            },
        },
        "volume_pressure": {
            "5m": dict(volume_features),
            "15m": {
                "status": "OK",
                "no_supply_heuristic": False,
                "no_demand_heuristic": False,
                "wide_range_high_volume": False,
                "candle_direction": expected,
            },
        },
        "order_flow": {
            "status": "OK",
            "book_bias": book_bias,
            "trade_bias": trade_bias,
            "recent_trade_count": 24,
        },
        "ict_session": {
            "status": "OK",
            "session": "NEW_YORK_AM_KILLZONE",
            "new_york_am_killzone": True,
            "london_killzone": False,
        },
        "existing_context": {
            "btc_market_context": {
                "bias": expected,
                "sol_alignment": "BTC_SUPPORTS_SOL",
            },
            "news_fresh": True,
            "news_verified_bias": expected,
        },
    }


class SignalConfluenceTests(unittest.TestCase):
    def test_primary_btc_is_not_counted_as_its_own_cross_market_confluence_vote(self):
        intelligence = valid_intelligence("LONG")
        intelligence["existing_context"]["btc_market_context"] = {
            "status": "PRIMARY_ASSET",
            "bias": "BULLISH",
            "sol_alignment": "BTC_PRIMARY_ASSET",
        }
        result = evaluate_signal_confluence(intelligence, "LONG")
        self.assertEqual(result["groups"]["BTC"]["status"], "UNKNOWN")
        self.assertEqual(result["groups"]["BTC"]["score"], 0.0)
        self.assertNotIn("BTC", result["supporting_groups"])

    def test_long_requires_and_accepts_aligned_ict_flow_and_other_groups(self):
        result = evaluate_signal_confluence(valid_intelligence("LONG"), "LONG")
        self.assertEqual(result["status"], "PASS")
        self.assertGreaterEqual(result["confluence_index"], 60.0)
        self.assertIn("ICT_SMC", result["supporting_groups"])
        self.assertIn("ORDER_FLOW", result["supporting_groups"])
        self.assertGreaterEqual(len(result["supporting_groups"]), 3)

    def test_short_interprets_high_sweep_and_sell_aggressor_correctly(self):
        result = evaluate_signal_confluence(valid_intelligence("SHORT"), "SHORT")
        self.assertEqual(result["status"], "PASS")
        self.assertIn("ICT_SMC", result["supporting_groups"])
        self.assertIn("ORDER_FLOW", result["supporting_groups"])

    def test_ict_sweep_direction_is_not_inverted(self):
        long_data = valid_intelligence("LONG")
        long_data["price_action"]["5m"]["sweep"] = "HIGH_SWEEP"
        long_data["price_action"]["5m"]["fvg"] = "NONE"
        long_data["price_action"]["5m"]["bos"] = "NONE"
        long_data["price_action"]["5m"]["displacement"] = "NONE"
        long_data["price_action"]["5m"]["inducement_hint"] = "NONE"
        long_data["price_action"]["5m"]["premium_discount"] = "EQUILIBRIUM"
        long_data["price_action"]["15m"]["sweep"] = "HIGH_SWEEP"
        long_data["price_action"]["15m"]["inducement_hint"] = "NONE"
        long_data["price_action"]["15m"]["premium_discount"] = "EQUILIBRIUM"
        result = evaluate_signal_confluence(long_data, "LONG")
        self.assertEqual(result["groups"]["ICT_SMC"]["status"], "OPPOSE")

    def test_fvg_without_confirmed_ict_confluence_is_not_enough(self):
        data = valid_intelligence("LONG")
        for timeframe in ("5m", "15m", "1h"):
            features = data["price_action"][timeframe]
            features.update({
                "structure_bias": "UNKNOWN",
                "bos": "NONE",
                "choch": "NONE",
                "sweep": "NONE",
                "displacement": "NONE",
                "order_block": None,
                "order_block_retest": False,
                "inducement_hint": "NONE",
                "premium_discount": "EQUILIBRIUM",
                "fvg": "BULLISH" if timeframe == "5m" else "NONE",
            })
        for timeframe in ("5m", "15m"):
            data["volume_pressure"][timeframe].update({
                "no_supply_heuristic": False,
                "no_demand_heuristic": False,
                "wide_range_high_volume": False,
            })
        data["order_flow"]["recent_trade_count"] = 4
        data["existing_context"]["btc_market_context"] = {
            "bias": "MIXED", "sol_alignment": "NO_SOL_DIRECTION"
        }
        data["existing_context"]["news_verified_bias"] = "NEUTRAL"

        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "WAIT")
        self.assertNotEqual(result["groups"]["ICT_SMC"]["status"], "SUPPORT")
        self.assertEqual(result["supporting_groups"], [])

    def test_one_sided_order_flow_disagreement_is_neutral_not_a_veto(self):
        data = valid_intelligence("LONG")
        data["order_flow"]["trade_bias"] = "SELL_AGGRESSOR"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["groups"]["ORDER_FLOW"]["status"], "NEUTRAL")
        self.assertEqual(result["status"], "PASS")

    def test_small_trade_sample_is_not_required_when_other_groups_confirm(self):
        data = valid_intelligence("LONG")
        data["order_flow"]["recent_trade_count"] = 4
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["groups"]["ORDER_FLOW"]["status"], "NEUTRAL")
        self.assertEqual(result["status"], "PASS")

    def test_strong_opposing_order_flow_is_a_hard_veto(self):
        data = valid_intelligence("LONG")
        data["order_flow"]["book_bias"] = "SELL_PRESSURE"
        data["order_flow"]["trade_bias"] = "SELL_AGGRESSOR"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["groups"]["ORDER_FLOW"]["status"], "OPPOSE")
        self.assertEqual(result["status"], "WAIT")
        self.assertTrue(any("فشار قوی در جهت مخالف" in reason for reason in result["reasons"]))

    def test_two_independent_groups_plus_structure_or_ict_are_sufficient(self):
        data = valid_intelligence("LONG")
        # Keep structure and directional volume as the two independent groups.
        data["price_action"]["5m"].update({
            "bos": "NONE", "choch": "NONE", "sweep": "NONE",
            "fvg": "NONE", "displacement": "NONE", "inducement_hint": "NONE",
            "premium_discount": "EQUILIBRIUM",
        })
        data["price_action"]["15m"].update({
            "structure_bias": "BULLISH", "bos": "NONE", "choch": "NONE",
            "sweep": "NONE", "fvg": "NONE", "displacement": "NONE",
            "inducement_hint": "NONE", "premium_discount": "EQUILIBRIUM",
        })
        data["price_action"]["1h"]["structure_bias"] = "BULLISH"
        data["order_flow"]["recent_trade_count"] = 4
        data["existing_context"]["btc_market_context"] = {
            "bias": "MIXED", "sol_alignment": "NO_SOL_DIRECTION"
        }
        data["existing_context"]["news_verified_bias"] = "NEUTRAL"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(set(result["supporting_groups"]), {"STRUCTURE", "VOLUME_NDS"})

        data["volume_pressure"]["5m"]["no_supply_heuristic"] = False
        data["volume_pressure"]["15m"]["no_supply_heuristic"] = False
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "WAIT")
        self.assertEqual(result["supporting_groups"], ["STRUCTURE"])


    def test_structure_and_ict_alone_do_not_count_as_two_independent_families(self):
        data = valid_intelligence("LONG")
        for timeframe in ("5m", "15m"):
            data["volume_pressure"][timeframe].update({
                "no_supply_heuristic": False,
                "no_demand_heuristic": False,
                "wide_range_high_volume": False,
            })
        data["order_flow"]["recent_trade_count"] = 4
        data["existing_context"]["btc_market_context"] = {
            "bias": "MIXED", "sol_alignment": "NO_SOL_DIRECTION"
        }
        data["existing_context"]["news_verified_bias"] = "NEUTRAL"

        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["groups"]["STRUCTURE"]["status"], "SUPPORT")
        self.assertEqual(result["groups"]["ICT_SMC"]["status"], "SUPPORT")
        self.assertEqual(result["supporting_families"], ["PRICE_ACTION"])
        self.assertEqual(result["status"], "WAIT")

    def test_price_action_family_is_counted_once_in_weighted_index(self):
        data = valid_intelligence("LONG")
        data["volume_pressure"]["5m"].update({
            "no_supply_heuristic": False, "no_demand_heuristic": False,
            "wide_range_high_volume": False,
        })
        data["volume_pressure"]["15m"].update({
            "no_supply_heuristic": False, "no_demand_heuristic": False,
            "wide_range_high_volume": False,
        })
        data["order_flow"]["recent_trade_count"] = 4
        data["existing_context"]["btc_market_context"] = {
            "bias": "MIXED", "sol_alignment": "NO_SOL_DIRECTION"
        }
        data["existing_context"]["news_verified_bias"] = "NEUTRAL"

        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["groups"]["STRUCTURE"]["status"], "SUPPORT")
        self.assertEqual(result["groups"]["ICT_SMC"]["status"], "SUPPORT")
        self.assertEqual(result["supporting_families"], ["PRICE_ACTION"])
        self.assertEqual(result["support_weight"], 3.0)
        self.assertEqual(result["status"], "WAIT")

    def test_conflicting_structure_and_ict_form_neutral_price_action_family(self):
        data = valid_intelligence("LONG")
        data["price_action"]["15m"]["structure_bias"] = "BEARISH"
        data["price_action"]["1h"]["structure_bias"] = "BEARISH"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["family_states"]["PRICE_ACTION"], "NEUTRAL")

    def test_structural_or_ict_confirmation_remains_required(self):
        data = valid_intelligence("LONG")
        for timeframe in ("5m", "15m", "1h"):
            features = data["price_action"][timeframe]
            features["structure_bias"] = "UNKNOWN"
            for field in ("bos", "choch", "sweep", "fvg", "displacement", "inducement_hint"):
                features[field] = "NONE"
            features["order_block"] = None
            features["order_block_retest"] = False
            features["premium_discount"] = "EQUILIBRIUM"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "WAIT")
        self.assertTrue(any("ساختار چندتایم‌فریمی" in reason for reason in result["reasons"]))

    def test_two_independent_opposing_groups_block_entry(self):
        data = valid_intelligence("LONG")
        data["existing_context"]["btc_market_context"] = {
            "bias": "BEARISH",
            "sol_alignment": "BTC_CONFLICTS_WITH_SOL",
        }
        data["existing_context"]["news_verified_bias"] = "BEARISH"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "WAIT")
        self.assertIn("BTC", result["opposing_groups"])
        self.assertIn("NEWS", result["opposing_groups"])

    def test_conflicting_btc_alone_is_a_penalty_not_an_absolute_veto(self):
        data = valid_intelligence("LONG")
        data["existing_context"]["btc_market_context"] = {
            "bias": "BEARISH",
            "sol_alignment": "BTC_CONFLICTS_WITH_SOL",
        }
        data["existing_context"]["news_verified_bias"] = "NEUTRAL"
        result = evaluate_signal_confluence(data, "LONG")
        self.assertEqual(result["status"], "PASS")
        self.assertIn("BTC", result["opposing_groups"])
        self.assertGreaterEqual(result["confluence_index"], 60.0)

    def test_missing_market_intelligence_fails_closed(self):
        result = evaluate_signal_confluence(None, "LONG")
        self.assertEqual(result["status"], "WAIT")
        self.assertTrue(result["reasons"])

    def test_no_direction_is_not_misclassified_as_a_signal(self):
        result = evaluate_signal_confluence(valid_intelligence("LONG"), "NO TRADE")
        self.assertEqual(result["status"], "NOT_APPLICABLE")

    def test_report_does_not_call_confluence_a_win_probability(self):
        result = evaluate_signal_confluence(valid_intelligence("LONG"), "LONG")
        self.assertIn("احتمال برد", result["note"])


class ICTFeatureTests(unittest.TestCase):
    def test_price_action_reports_premium_discount_and_ict_features(self):
        rows = []
        for index in range(30):
            base = 100.0 + index * 0.1
            rows.append({
                "time": 1_700_000_000_000 + index * 300_000,
                "open": base,
                "high": base + 0.2,
                "low": base - 0.2,
                "close": base + 0.05,
                "volume": 10.0,
            })
        result = analyze_price_action(rows)
        self.assertEqual(result["status"], "OK")
        self.assertIn(result["premium_discount"], {"PREMIUM", "DISCOUNT", "EQUILIBRIUM"})
        self.assertIn("displacement", result)
        self.assertIn("fvg_low", result)
        self.assertIn("fvg_high", result)

    def test_volume_analysis_reports_candle_direction(self):
        rows = []
        for index in range(22):
            base = 100.0 + index * 0.01
            rows.append({
                "time": 1_700_000_000_000 + index * 300_000,
                "open": base,
                "high": base + 0.1,
                "low": base - 0.1,
                "close": base + 0.02,
                "volume": 10.0,
            })
        rows[-1].update({"open": 101.0, "high": 101.5, "low": 100.9, "close": 101.4, "volume": 30.0})
        result = analyze_volume_pressure(rows)
        self.assertEqual(result["candle_direction"], "BULLISH")
        self.assertTrue(result["wide_range_high_volume"])

    def test_ict_session_windows_use_dst_aware_local_time(self):
        july_2026_11_utc_ms = 1_782_903_600_000
        result = _ict_session_context(july_2026_11_utc_ms)
        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["new_york_am_killzone"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
