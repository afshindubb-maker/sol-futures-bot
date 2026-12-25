import csv
import os
import tempfile
import unittest

from market_intelligence import (
    analyze_price_action,
    analyze_volume_pressure,
    append_market_intelligence_csv,
    format_market_intelligence,
    build_market_intelligence,
    summarize_order_flow,
)


def sample_candles(count=25):
    rows = []
    for index in range(count):
        base = 100.0 + index * 0.05
        rows.append({
            "time": 1_700_000_000_000 + index * 300_000,
            "open": base,
            "high": base + 0.12,
            "low": base - 0.12,
            "close": base + 0.04,
            "volume": 10.0,
        })
    # Create a bullish three-candle fair-value-gap candidate.
    rows[-3]["high"] = 101.0
    rows[-2]["low"] = 101.1
    rows[-1].update({
        "open": 102.0,
        "high": 103.0,
        "low": 102.0,
        "close": 102.8,
        "volume": 30.0,
    })
    return rows


class OrderFlowTests(unittest.TestCase):
    def setUp(self):
        self.book = {
            "b": [["100", "10"], ["99", "5"]],
            "a": [["101", "10"], ["102", "5"]],
        }
        self.trades = [
            {"p": "100", "q": "2", "ibm": False},
            {"p": "101", "q": "1", "ibm": True},
        ]

    def test_spread_depth_and_imbalance_are_calculated(self):
        result = summarize_order_flow(self.book, self.trades, probe_notional_usdt=300)
        self.assertEqual(result["status"], "OK")
        self.assertAlmostEqual(result["mid_price"], 100.5)
        self.assertAlmostEqual(result["spread_bps"], 99.502, places=2)
        self.assertAlmostEqual(result["bid_depth_usdt"], 1495.0)
        self.assertAlmostEqual(result["ask_depth_usdt"], 1520.0)
        self.assertLess(result["depth_imbalance_pct"], 0)

    def test_is_buyer_maker_maps_to_aggressor_side(self):
        result = summarize_order_flow(self.book, self.trades, probe_notional_usdt=300)
        self.assertAlmostEqual(result["buy_aggressor_usdt"], 200.0)
        self.assertAlmostEqual(result["sell_aggressor_usdt"], 101.0)
        self.assertAlmostEqual(result["trade_delta_usdt"], 99.0)
        self.assertEqual(result["trade_bias"], "BUY_AGGRESSOR")

    def test_sweep_estimate_is_hypothetical_and_depth_bounded(self):
        enough = summarize_order_flow(self.book, self.trades, probe_notional_usdt=300)
        buy_sweep = enough["hypothetical_sweep"]["buy"]
        self.assertTrue(buy_sweep["complete"])
        self.assertGreater(buy_sweep["estimated_slippage_bps"], 0)
        too_large = summarize_order_flow(self.book, self.trades, probe_notional_usdt=10000)
        self.assertFalse(too_large["hypothetical_sweep"]["buy"]["complete"])
        self.assertIsNone(too_large["hypothetical_sweep"]["buy"]["estimated_slippage_bps"])

    def test_invalid_or_missing_book_is_unavailable(self):
        self.assertEqual(summarize_order_flow(None, [])["status"], "UNAVAILABLE")


class PriceAndVolumeTests(unittest.TestCase):
    def test_price_action_returns_confirmed_structure_fields(self):
        result = analyze_price_action(sample_candles())
        self.assertEqual(result["status"], "OK")
        self.assertIn(result["bos"], {"NONE", "BULLISH", "BEARISH"})
        self.assertEqual(result["fvg"], "BULLISH")
        self.assertIsNotNone(result["fvg_size_pct"])
        self.assertIn("method_note", result)

    def test_volume_pressure_detects_relative_expansion(self):
        candles = sample_candles(25)
        result = analyze_volume_pressure(candles)
        self.assertEqual(result["status"], "OK")
        self.assertGreater(result["volume_ratio"], 1.5)
        self.assertTrue(result["wide_range_high_volume"])

    def test_no_demand_heuristic_is_flagged_without_becoming_a_signal(self):
        candles = sample_candles(25)
        candles[-1].update({
            "open": 101.0, "high": 101.04, "low": 100.99,
            "close": 101.02, "volume": 4.0,
        })
        result = analyze_volume_pressure(candles)
        self.assertTrue(result["no_demand_heuristic"])
        self.assertFalse(result["no_supply_heuristic"])

    def test_no_supply_heuristic_requires_support_location(self):
        candles = sample_candles(25)
        for row in candles[-11:-1]:
            row["low"] = 100.98
        candles[-1].update({
            "open": 101.03, "high": 101.05, "low": 100.99,
            "close": 101.00, "volume": 4.0,
        })
        result = analyze_volume_pressure(candles)
        self.assertTrue(result["near_recent_support"])
        self.assertTrue(result["no_supply_heuristic"])
        self.assertFalse(result["no_demand_heuristic"])

    def test_insufficient_candles_are_not_guessed(self):
        self.assertEqual(analyze_price_action(sample_candles(8))["status"], "INSUFFICIENT_DATA")
        self.assertEqual(analyze_volume_pressure(sample_candles(8))["status"], "INSUFFICIENT_DATA")


class ResearchIsolationTests(unittest.TestCase):
    def test_builder_does_not_change_signal_direction(self):
        frames = {key: sample_candles() for key in ("5m", "15m", "1h")}
        result = build_market_intelligence(
            frames,
            signal_direction="LONG",
            order_book={"b": [["100", "10"]], "a": [["101", "10"]]},
            recent_trades=[],
            context={
                "vwap_position": "ABOVE",
                "vwap_distance_pct": 0.25,
                "long_confirmation": True,
                "short_confirmation": False,
                "news_fresh": True,
                "news_bias": "BULLISH",
                "news_verified_bias": "BULLISH",
                "btc_market_context": {"bias": "BULLISH", "sol_alignment": "BTC_SUPPORTS_SOL"},
            },
        )
        self.assertTrue(result["research_only"])
        self.assertEqual(result["signal_direction_unchanged"], "LONG")
        self.assertEqual(result["existing_context"]["vwap_position"], "ABOVE")
        self.assertIn("DAILY_VWAP", result["signal_consistency"]["confirmations"])
        self.assertIn("EXISTING_OI_CVD", result["signal_consistency"]["confirmations"])
        self.assertIn("VERIFIED_NEWS", result["signal_consistency"]["confirmations"])
        self.assertIn("signal_consistency", result)
        self.assertEqual(
            result["existing_context"]["btc_market_context"]["bias"], "BULLISH"
        )
        self.assertEqual(
            result["empirical_expectancy"]["status"],
            "INSUFFICIENT_INDEPENDENT_OUTCOME_DATA",
        )
        self.assertEqual(result["signal_validity"]["status"], "NOT_YET_CALIBRATED")

    def test_csv_append_is_deduplicated_per_candle(self):
        frames = {key: sample_candles() for key in ("5m", "15m", "1h")}
        result = build_market_intelligence(frames, signal_direction="NO TRADE")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "market_intelligence.csv")
            self.assertTrue(append_market_intelligence_csv(path, result, "SOL-SWAP-USDT", "NO TRADE"))
            self.assertFalse(append_market_intelligence_csv(path, result, "SOL-SWAP-USDT", "NO TRADE"))
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["symbol"], "SOL-SWAP-USDT")

    def test_report_labels_hypothetical_slippage_not_actual(self):
        frames = {key: sample_candles() for key in ("5m", "15m", "1h")}
        result = build_market_intelligence(
            frames,
            signal_direction="NO TRADE",
            order_book={"b": [["100", "10"]], "a": [["101", "10"]]},
            recent_trades=[],
            probe_notional_usdt=100,
        )
        report = format_market_intelligence(result)
        self.assertIn("لغزش فرضی یک‌طرفه", report)
        self.assertIn("سفارش آزمایشی", report)


class NewsAndAssistantRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the actual bot classifier/routing functions so regressions
        # in news relevance and general-AI routing are covered by CI.
        import bot
        cls.bot = bot

    def test_market_dump_headline_is_not_security_incident(self):
        article = {
            "title": "Investor says he is dumping Bitcoin after market losses",
            "summary": "A market outlook discusses selling BTC.",
            "source_domain": "coindesk.com",
        }
        result = self.bot._news_classify_article(article)
        self.assertNotEqual(result["category"], "SECURITY")
        self.assertNotIn("HIGH", result["severity"])
        self.assertNotEqual(result["relevance"], "CRYPTO_SECURITY")

    def test_unrelated_company_breach_is_irrelevant_to_crypto(self):
        article = {
            "title": "Nestle confirms a data breach after unauthorized access",
            "summary": "Customer records were exposed.",
            "source_domain": "example.com",
        }
        result = self.bot._news_classify_article(article)
        self.assertEqual(result["relevance"], "IRRELEVANT")
        self.assertEqual(result["severity"], "LOW")
        self.assertEqual(result["category"], "GENERAL")

    def test_crypto_wallet_exploit_is_security_event(self):
        article = {
            "title": "Solana wallet exploit exposes private keys",
            "summary": "Users report stolen funds after the breach.",
            "source_domain": "coindesk.com",
        }
        result = self.bot._news_classify_article(article)
        self.assertEqual(result["relevance"], "CRYPTO_SECURITY")
        self.assertEqual(result["severity"], "CRITICAL")

    def test_tickers_match_as_words_not_inside_unrelated_words(self):
        unrelated = self.bot._news_classify_article({
            "title": "Whether the company reports a new data exposure",
            "summary": "A general corporate update.",
            "source_domain": "example.com",
        })
        sol_news = self.bot._news_classify_article({
            "title": "SOL network outage affects validators",
            "summary": "Solana status update.",
            "source_domain": "solana.com",
        })
        self.assertEqual(unrelated["relevance"], "IRRELEVANT")
        self.assertEqual(sol_news["relevance"], "SOL_DIRECT")

    def test_general_questions_do_not_pull_bot_market_context(self):
        self.assertFalse(self.bot._is_bot_related_question("How do I cook rice?"))
        self.assertFalse(self.bot._is_bot_related_question("What is the capital of Japan?"))
        self.assertTrue(self.bot._is_bot_related_question("تحلیل SOL و CVD الان چیست؟"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
