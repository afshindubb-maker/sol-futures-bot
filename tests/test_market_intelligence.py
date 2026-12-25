import csv
import os
import tempfile
import unittest
from unittest.mock import patch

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


    def test_year_end_crypto_roundup_is_not_a_fresh_high_severity_event(self):
        article = {
            "title": "Crypto’s 12 biggest stories of 2026: from bitcoin's bear market to the $6.3 billion Binance hack",
            "summary": "This Christmas, we look back at the biggest stories that defined the crypto industry in 2026.",
            "source_domain": "theblock.co",
        }
        result = self.bot._news_classify_article(article)
        self.assertEqual(result["category"], "RECAP")
        self.assertEqual(result["severity"], "LOW")
        self.assertEqual(result["sentiment"], "NEUTRAL")


    def test_different_headlines_for_same_exchange_security_event_are_collapsed(self):
        first = {
            "entity": "COINBASE",
            "category": "SECURITY",
            "severity": "HIGH",
            "security_terms": ["exploit"],
            "title": "Coinbase confirms exploit after security incident",
            "summary": "The exchange confirmed an exploit.",
            "source_domain": "finance.yahoo.com",
            "source_name": "Yahoo Finance",
            "published_ts": 1_798_200_000,
            "url": "https://finance.yahoo.com/story-one",
        }
        second = {
            "entity": "COINBASE",
            "category": "SECURITY",
            "severity": "HIGH",
            "security_terms": ["hacked"],
            "title": "Coinbase hacked on Christmas Day, report says",
            "summary": "A report describes the same exchange security incident.",
            "source_domain": "finance.yahoo.com",
            "source_name": "Yahoo Finance",
            "published_ts": 1_798_207_200,
            "url": "https://finance.yahoo.com/story-two",
        }
        result = self.bot._news_deduplicate([first, second])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["publisher_count"], 1)
        self.assertEqual(result[0]["verification"], "SINGLE_SOURCE")

    def test_news_digest_shows_at_most_three_credible_material_items(self):
        items = [
            {
                "severity": "HIGH", "source_trust": "PUBLISHER",
                "verification": "SINGLE_SOURCE", "relevance": "SOL_DIRECT",
                "entity": "SOLANA", "category": "NETWORK",
                "source_name": "The Block", "title": "Solana validator outage report",
                "title_fa": "گزارش اختلال در اعتبارسنج‌های سولانا",
                "summary": "First sentence with the key event. Second sentence with the impact. Third sentence that should be omitted.",
                "summary_fa": "اختلال مهمی در اعتبارسنج‌های شبکهٔ سولانا گزارش شده است.",
                "url": "https://theblock.co/story/solana-outage", "published_ts": 4,
            },
            {
                "severity": "CRITICAL", "source_trust": "PRIMARY",
                "verification": "PRIMARY_SOURCE", "relevance": "CRYPTO_SECURITY",
                "entity": "COINBASE", "category": "SECURITY",
                "source_name": "Coinbase", "title": "Official exchange security notice",
                "title_fa": "اطلاعیهٔ امنیتی رسمی صرافی",
                "summary": "The exchange published an official security notice.",
                "summary_fa": "این صرافی یک اطلاعیهٔ امنیتی رسمی منتشر کرده است.",
                "url": "https://coinbase.com/blog/security-notice", "published_ts": 3,
            },
            {
                "severity": "HIGH", "source_trust": "PUBLISHER",
                "verification": "MULTIPLE_PUBLISHERS", "relevance": "CRYPTO_MARKET",
                "entity": "BITCOIN", "category": "MARKET",
                "source_name": "Reuters", "title": "Institutional bitcoin market update",
                "title_fa": "آخرین تحولات بازار بیت‌کوین و سرمایه‌گذاران نهادی",
                "summary": "A multi-publisher report describes a material market development.",
                "summary_fa": "گزارش‌های چندمنبعی از تحول مهمی در بازار حکایت دارند.",
                "url": "https://reuters.com/markets/bitcoin-update", "published_ts": 2,
            },
            {
                "severity": "CRITICAL", "source_trust": "UNASSESSED",
                "verification": "SINGLE_SOURCE", "relevance": "CRYPTO_MARKET",
                "entity": "BITCOIN", "category": "SECURITY",
                "source_name": "Unverified Aggregator", "title": "Unverified exchange breach claim",
                "summary": "No reliable confirmation is available.",
                "url": "https://example.net/unverified", "published_ts": 5,
            },
            {
                "severity": "HIGH", "source_trust": "PUBLISHER",
                "verification": "SINGLE_SOURCE", "relevance": "CRYPTO_MARKET",
                "entity": "BINANCE", "category": "RECAP",
                "source_name": "The Block", "title": "Old annual recap",
                "summary": "A year-end look back.",
                "url": "https://theblock.co/recap", "published_ts": 6,
            },
        ]
        report = self.bot.format_news_context({
            "fresh": True,
            "bias": "MIXED",
            "verified_bias": "NEUTRAL",
            "recent_count": 25,
            "healthy_sources": 6,
            "items": items,
            "block_entries": False,
        }, max_items=8)

        self.assertIn("گزارش اختلال در اعتبارسنج‌های سولانا", report)
        self.assertNotIn("Solana validator outage report", report)
        self.assertIn("اطلاعیهٔ امنیتی رسمی صرافی", report)
        self.assertNotIn("Official exchange security notice", report)
        self.assertIn("آخرین تحولات بازار بیت‌کوین و سرمایه‌گذاران نهادی", report)
        self.assertNotIn("Institutional bitcoin market update", report)
        self.assertNotIn("The Block", report)
        self.assertNotIn("Coinbase", report)
        self.assertNotIn("Reuters", report)
        self.assertNotIn("Unverified Aggregator", report)
        self.assertNotIn("Old annual recap", report)
        self.assertNotIn("Third sentence that should be omitted", report)
        self.assertIn("اختلال مهمی در اعتبارسنج‌های شبکهٔ سولانا گزارش شده است.", report)
        self.assertNotIn("لینک:", report)
        self.assertNotIn("https://", report)
        self.assertNotIn("تأیید", report)
        self.assertEqual(report.count("• "), 3)

    def test_news_display_translation_returns_persian_fields(self):
        class FakeResponse:
            status_code = 200

            @staticmethod
            def json():
                return {
                    "output_text": (
                        '{"items":[{"id":"news-translation-test",'
                        '"title_fa":"سولانا یک ارتقای تازه را اعلام کرد",'
                        '"summary_fa":"شبکهٔ سولانا از تکمیل یک ارتقای مهم خبر داد."}]}'
                    )
                }

        items = [{
            "id": "news-translation-test",
            "title": "Solana announces a new upgrade",
            "summary": "The Solana network announced completion of a major upgrade.",
        }]
        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(self.bot.requests, "post", return_value=FakeResponse()) as mocked:
                self.bot._news_translate_for_display(items)

        self.assertEqual(items[0]["title_fa"], "سولانا یک ارتقای تازه را اعلام کرد")
        self.assertEqual(items[0]["summary_fa"], "شبکهٔ سولانا از تکمیل یک ارتقای مهم خبر داد.")
        self.assertLessEqual(mocked.call_args.kwargs["timeout"], 12)

    def test_news_digest_never_falls_back_to_english_when_translation_is_unavailable(self):
        item = {
            "id": "news-no-translation-test",
            "severity": "HIGH",
            "source_trust": "PUBLISHER",
            "verification": "MULTIPLE_PUBLISHERS",
            "relevance": "SOL_DIRECT",
            "entity": "SOLANA",
            "category": "NETWORK",
            "title": "Solana validator outage report",
            "summary": "Several validators reported an outage.",
            "url": "https://example.com/story",
            "published_ts": 10,
        }
        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": ""}):
            report = self.bot.format_news_context({
                "fresh": True,
                "items": [item],
            })

        self.assertIn("ترجمهٔ فارسی خبرهای منتخب فعلاً در دسترس نیست.", report)
        self.assertNotIn("Solana", report)
        self.assertNotIn("https://", report)

    def test_general_ai_question_is_sent_without_sol_bot_context(self):
        class FakeResponse:
            status_code = 200

            @staticmethod
            def json():
                return {"output_text": "Photosynthesis converts light energy into chemical energy."}

        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(self.bot.requests, "post", return_value=FakeResponse()) as mocked:
                answer = self.bot._call_openai_assistant(
                    -881001, "Explain photosynthesis in simple terms."
                )

        payload = mocked.call_args.kwargs["json"]
        user_content = payload["input"][-1]["content"]
        self.assertEqual(
            answer,
            "Photosynthesis converts light energy into chemical energy.",
        )
        self.assertIn("پرسش کاربر", user_content)
        self.assertNotIn("زمینه فعلی ربات", user_content)
        self.assertIn("دستیار هوشمند عمومی", payload["instructions"])

    def test_sol_question_receives_bot_context_in_ai_request(self):
        class FakeResponse:
            status_code = 200

            @staticmethod
            def json():
                return {"output_text": "SOL context received."}

        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(
                self.bot,
                "_build_ai_context",
                return_value={"latest_analysis": {"direction": "SHORT"}},
            ) as context_builder:
                with patch.object(self.bot.requests, "post", return_value=FakeResponse()) as mocked:
                    self.bot._call_openai_assistant(
                        -881002, "Explain the latest SOL CVD and signal context."
                    )

        context_builder.assert_called_once()
        user_content = mocked.call_args.kwargs["json"]["input"][-1]["content"]
        self.assertIn("زمینه فعلی ربات", user_content)
        self.assertIn('"direction": "SHORT"', user_content)


    def test_general_ai_request_uses_low_reasoning_and_short_output(self):
        class FakeResponse:
            status_code = 200

            @staticmethod
            def json():
                return {"output_text": "A concise answer."}

        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(self.bot.requests, "post", return_value=FakeResponse()) as mocked:
                self.bot._call_openai_assistant(
                    -881003, "Explain what a variable is in Python."
                )

        payload = mocked.call_args.kwargs["json"]
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(payload["max_output_tokens"], 550)
        self.assertNotIn("tools", payload)
        self.assertLessEqual(mocked.call_args.kwargs["timeout"], 30)

    def test_web_search_is_enabled_only_when_user_requests_sources_or_current_info(self):
        self.assertFalse(self.bot._user_requests_web_search("Explain photosynthesis."))
        self.assertFalse(self.bot._user_requests_web_search("What is a Python variable?"))
        self.assertTrue(self.bot._user_requests_web_search("Find the latest official OpenAI API documentation and link."))
        self.assertTrue(self.bot._user_requests_web_search("لینک منبع رسمی خبر امروز را بده."))

    def test_requested_web_search_uses_low_context_and_returns_plain_text_links(self):
        class FakeResponse:
            status_code = 200

            @staticmethod
            def json():
                return {
                    "output_text": "Official documentation: [OpenAI API docs](https://platform.openai.com/docs)."
                }

        with patch.dict(self.bot.os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch.object(self.bot.requests, "post", return_value=FakeResponse()) as mocked:
                answer = self.bot._call_openai_assistant(
                    -881004, "Find the latest official API docs and give me the link."
                )

        payload = mocked.call_args.kwargs["json"]
        self.assertEqual(
            payload["tools"],
            [{"type": "web_search", "search_context_size": "low"}],
        )
        self.assertIn("Official documentation: OpenAI API docs — https://platform.openai.com/docs", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
