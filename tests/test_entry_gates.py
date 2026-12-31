import csv
import os
import tempfile
import unittest
from unittest.mock import patch

import bot


class EntryGateTests(unittest.TestCase):
    """Regression tests for the live SOL entry-gate decision order.

    These tests exercise only the pure decision function. They do not call
    exchange APIs, alter thresholds, or submit orders.
    """

    @staticmethod
    def evaluate(**overrides):
        values = {
            "long_score": 4,
            "short_score": 2,
            "volume_ok": True,
            "vwap_position": "ABOVE",
            "adx_5m": bot.MIN_ADX_5M_FOR_ENTRY,
            "plus_di_5m": 30.0,
            "minus_di_5m": 20.0,
            "adx_15m": bot.MIN_ADX_15M_FOR_ENTRY,
            "plus_di_15m": 28.0,
            "minus_di_15m": 18.0,
            "confirmation_available": True,
            "long_confirmation": True,
            "short_confirmation": True,
        }
        values.update(overrides)
        return bot.determine_entry_state(**values)

    def test_long_requires_score_of_four_and_directional_lead(self):
        for long_score, short_score in ((3, 2), (4, 4), (3, 3)):
            with self.subTest(long_score=long_score, short_score=short_score):
                result = self.evaluate(
                    long_score=long_score,
                    short_score=short_score,
                )
                self.assertEqual(result[0], "NO TRADE")
                self.assertEqual(result[1], "NEUTRAL")

    def test_short_requires_score_of_four_and_directional_lead(self):
        result = self.evaluate(
            long_score=2,
            short_score=4,
            vwap_position="BELOW",
            plus_di_5m=20.0,
            minus_di_5m=30.0,
            plus_di_15m=18.0,
            minus_di_15m=28.0,
        )
        self.assertEqual(result[0], "SHORT")
        self.assertEqual(result[1], "SHORT")

        tied = self.evaluate(long_score=4, short_score=4, vwap_position="BELOW")
        self.assertEqual(tied[0], "NO TRADE")

    def test_volume_is_checked_before_later_long_gates(self):
        result = self.evaluate(
            volume_ok=False,
            vwap_position="BELOW",
            adx_5m=0,
            plus_di_5m=10,
            minus_di_5m=20,
            confirmation_available=False,
        )
        self.assertEqual(result[0], "WAIT_VOLUME")
        self.assertEqual(result[1], "LONG")

    def test_vwap_must_agree_with_long_direction(self):
        result = self.evaluate(vwap_position="BELOW")
        self.assertEqual(result[0], "WAIT_VWAP")

    def test_adx_must_pass_on_both_timeframes(self):
        cases = (
            {"adx_5m": bot.MIN_ADX_5M_FOR_ENTRY - 0.01},
            {"adx_15m": bot.MIN_ADX_15M_FOR_ENTRY - 0.01},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                result = self.evaluate(**overrides)
                self.assertEqual(result[0], "WAIT_ADX")

    def test_dmi_must_agree_on_both_timeframes_for_long(self):
        cases = (
            {"plus_di_5m": 20.0, "minus_di_5m": 20.0},
            {"plus_di_15m": 17.0, "minus_di_15m": 18.0},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                result = self.evaluate(**overrides)
                self.assertEqual(result[0], "WAIT_DMI")

    def test_missing_oi_or_cvd_data_blocks_long_entry(self):
        result = self.evaluate(confirmation_available=False)
        self.assertEqual(result[0], "DATA_UNAVAILABLE")

    def test_incomplete_directional_oi_cvd_confirmation_blocks_long(self):
        result = self.evaluate(long_confirmation=False)
        self.assertEqual(result[0], "WAIT_CONFIRMATION")

    def test_all_long_gates_pass(self):
        result = self.evaluate()
        self.assertEqual(result[0], "LONG")
        self.assertEqual(result[1], "LONG")
        self.assertTrue(result[2])  # combined ADX gate
        self.assertTrue(result[5])  # combined long DMI gate

    def test_vwap_must_agree_with_short_direction(self):
        result = self.evaluate(long_score=2, short_score=4, vwap_position="ABOVE")
        self.assertEqual(result[0], "WAIT_VWAP")

    def test_dmi_must_agree_on_both_timeframes_for_short(self):
        result = self.evaluate(
            long_score=2,
            short_score=4,
            vwap_position="BELOW",
            plus_di_5m=20.0,
            minus_di_5m=30.0,
            plus_di_15m=22.0,
            minus_di_15m=22.0,
        )
        self.assertEqual(result[0], "WAIT_DMI")

    def test_missing_or_incomplete_oi_cvd_blocks_short_entry(self):
        unavailable = self.evaluate(
            long_score=2,
            short_score=4,
            vwap_position="BELOW",
            confirmation_available=False,
            plus_di_5m=20.0,
            minus_di_5m=30.0,
            plus_di_15m=18.0,
            minus_di_15m=28.0,
        )
        self.assertEqual(unavailable[0], "DATA_UNAVAILABLE")

        incomplete = self.evaluate(
            long_score=2,
            short_score=4,
            vwap_position="BELOW",
            short_confirmation=False,
            plus_di_5m=20.0,
            minus_di_5m=30.0,
            plus_di_15m=18.0,
            minus_di_15m=28.0,
        )
        self.assertEqual(incomplete[0], "WAIT_CONFIRMATION")

    def test_all_short_gates_pass(self):
        result = self.evaluate(
            long_score=2,
            short_score=4,
            vwap_position="BELOW",
            plus_di_5m=20.0,
            minus_di_5m=30.0,
            plus_di_15m=18.0,
            minus_di_15m=28.0,
        )
        self.assertEqual(result[0], "SHORT")
        self.assertEqual(result[1], "SHORT")
        self.assertTrue(result[2])
        self.assertTrue(result[6])  # combined short DMI gate

    def test_unrelated_verified_exchange_security_story_is_not_global_hard_stop(self):
        self.assertFalse(bot._is_verified_sol_security_risk({
            "category": "SECURITY",
            "severity": "HIGH",
            "sentiment": "BEARISH",
            "verification": "MULTIPLE_PUBLISHERS",
            "entity": "COINBASE",
            "secret_terms": [],
        }))

    def test_direct_verified_solana_security_incident_is_hard_stop(self):
        self.assertTrue(bot._is_verified_sol_security_risk({
            "category": "SECURITY",
            "severity": "HIGH",
            "sentiment": "BEARISH",
            "verification": "PRIMARY_SOURCE",
            "entity": "SOLANA",
            "secret_terms": [],
        }))

    def test_systemic_critical_secret_exposure_is_hard_stop(self):
        self.assertTrue(bot._is_verified_sol_security_risk({
            "category": "SECURITY",
            "severity": "CRITICAL",
            "sentiment": "MIXED",
            "verification": "MULTIPLE_PUBLISHERS",
            "entity": "CRYPTO_MARKET",
            "secret_terms": ["private key"],
        }))

    def test_single_source_security_headline_never_triggers_verified_hard_stop(self):
        self.assertFalse(bot._is_verified_sol_security_risk({
            "category": "SECURITY",
            "severity": "CRITICAL",
            "sentiment": "BEARISH",
            "verification": "SINGLE_SOURCE",
            "entity": "SOLANA",
            "secret_terms": ["seed phrase"],
        }))

    def test_opposing_verified_news_is_a_vote_not_a_second_hard_veto(self):
        context = {
            "fresh": True,
            "block_entries": False,
            "verified_directional_count": 2,
            "verified_bias": "BEARISH",
        }
        self.assertFalse(bot._should_block_entry_for_news(context, "LONG"))
        self.assertFalse(bot._should_block_entry_for_news(context, "SHORT"))

    def test_stale_news_still_fails_closed_for_directional_candidates(self):
        context = {
            "fresh": False,
            "block_entries": True,
            "verified_directional_count": 0,
            "verified_bias": "NEUTRAL",
        }
        self.assertTrue(bot._should_block_entry_for_news(context, "LONG"))
        self.assertTrue(bot._should_block_entry_for_news(context, "SHORT"))
        self.assertFalse(bot._should_block_entry_for_news(context, "NO TRADE"))


class DiagnosticsCsvMigrationTests(unittest.TestCase):
    def test_save_diagnostics_migrates_legacy_header_and_mixed_rows(self):
        news_fields = {
            "news_fresh",
            "news_healthy_sources",
            "news_recent_count",
            "news_verified_bias",
            "news_verified_high_count",
            "news_verified_security_risk",
            "news_verified_security_risk_count",
            "news_block_entries",
            "news_block_entry",
            "news_block_reason",
        }
        legacy_fields = [
            field for field in bot.DIAGNOSTICS_FIELDS
            if field not in news_fields
        ]

        with tempfile.TemporaryDirectory() as directory:
            diagnostics_path = os.path.join(directory, "analysis_diagnostics.csv")
            with open(
                diagnostics_path,
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=legacy_fields)
                writer.writeheader()
                writer.writerow({
                    "time": "2026-12-29T10:00:00+00:00",
                    "direction": "WAIT_NEWS",
                    "long_score": "4",
                })

                # Simulate rows already appended by the expanded writer while
                # the persistent CSV still has its legacy header.
                csv_writer = csv.writer(csv_file)
                current_row = {
                    "time": "2026-12-30T13:42:57+00:00",
                    "direction": "NO TRADE",
                    "news_fresh": "True",
                    "news_healthy_sources": "6",
                    "news_block_entry": "False",
                    "news_block_reason": "",
                    "long_score": "2",
                }
                csv_writer.writerow([
                    current_row.get(field, "")
                    for field in bot.DIAGNOSTICS_FIELDS
                ])

            with patch.object(bot, "DIAGNOSTICS_FILE", diagnostics_path):
                bot.save_diagnostics({
                    "direction": "NO TRADE",
                    "technical_direction": "NO TRADE",
                    "signal_confluence": {"status": "NOT_APPLICABLE"},
                })

            with open(
                diagnostics_path,
                "r",
                newline="",
                encoding="utf-8-sig",
            ) as csv_file:
                reader = csv.DictReader(csv_file)
                migrated_rows = list(reader)
                self.assertEqual(reader.fieldnames, bot.DIAGNOSTICS_FIELDS)

            self.assertEqual(len(migrated_rows), 3)
            self.assertEqual(migrated_rows[0]["direction"], "WAIT_NEWS")
            self.assertEqual(migrated_rows[0]["long_score"], "4")
            self.assertEqual(migrated_rows[0]["news_fresh"], "")
            self.assertEqual(migrated_rows[1]["direction"], "NO TRADE")
            self.assertEqual(migrated_rows[1]["news_fresh"], "True")
            self.assertEqual(migrated_rows[1]["news_healthy_sources"], "6")
            self.assertEqual(migrated_rows[1]["news_block_entry"], "False")
            self.assertEqual(migrated_rows[2]["direction"], "NO TRADE")


class DirectionalCandidatePropagationTests(unittest.TestCase):
    def test_scored_direction_is_preserved_through_all_wait_states(self):
        for state in (
            "WAIT_VOLUME",
            "WAIT_VWAP",
            "WAIT_ADX",
            "WAIT_DMI",
            "WAIT_CONFIRMATION",
            "DATA_UNAVAILABLE",
        ):
            with self.subTest(state=state):
                self.assertEqual(
                    bot.resolve_technical_candidate_direction(state, "LONG"),
                    "LONG",
                )
                self.assertEqual(
                    bot.resolve_technical_candidate_direction(state, "SHORT"),
                    "SHORT",
                )

    def test_final_direction_wins_and_neutral_has_no_candidate(self):
        self.assertEqual(
            bot.resolve_technical_candidate_direction("LONG", "SHORT"),
            "LONG",
        )
        self.assertEqual(
            bot.resolve_technical_candidate_direction("NO TRADE", "NEUTRAL"),
            "NO TRADE",
        )


class AdxPreSignalTests(unittest.TestCase):
    @staticmethod
    def valid_candidate(**overrides):
        data = {
            "direction": "WAIT_ADX",
            "bias": "LONG",
            "volume": True,
            "vwap_position": "ABOVE",
            "trend_strength_5m_ok": False,
            "trend_strength_15m_ok": False,
            "long_dmi_5m_ok": True,
            "long_dmi_15m_ok": True,
            "confirmation_available": True,
            "long_confirmation": True,
            "news_fresh": True,
            "news_block_entry": False,
            "signal_confluence": {
                "status": "PASS",
                "direction": "LONG",
                "confluence_index": 100.0,
            },
        }
        data.update(overrides)
        return data

    def test_pre_signal_requires_every_non_adx_gate_and_confluence(self):
        self.assertTrue(bot.is_adx_only_pre_signal(self.valid_candidate()))

    def test_pre_signal_never_appears_when_a_quality_gate_is_missing(self):
        cases = (
            {"volume": False},
            {"vwap_position": "BELOW"},
            {"long_dmi_15m_ok": False},
            {"confirmation_available": False},
            {"long_confirmation": False},
            {"news_fresh": False},
            {"news_block_entry": True},
            {"signal_confluence": {"status": "WAIT", "direction": "LONG"}},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.assertFalse(
                    bot.is_adx_only_pre_signal(self.valid_candidate(**overrides))
                )

    def test_short_pre_signal_uses_short_specific_confirmations(self):
        candidate = self.valid_candidate(
            bias="SHORT",
            vwap_position="BELOW",
            short_dmi_5m_ok=True,
            short_dmi_15m_ok=True,
            short_confirmation=True,
            signal_confluence={
                "status": "PASS",
                "direction": "SHORT",
                "confluence_index": 100.0,
            },
        )
        self.assertTrue(bot.is_adx_only_pre_signal(candidate))


class StatusNotificationTests(unittest.TestCase):
    def test_status_change_sends_immediately(self):
        self.assertTrue(
            bot.should_send_status_update("NO TRADE", "WAIT_SHORT", 999, now=1000)
        )

    def test_unchanged_status_waits_for_periodic_interval(self):
        self.assertFalse(
            bot.should_send_status_update("NO TRADE", "NO TRADE", 1000, now=1000 + 899)
        )
        self.assertTrue(
            bot.should_send_status_update("NO TRADE", "NO TRADE", 1000, now=1000 + 900)
        )

    def test_no_trade_report_includes_context_and_says_not_an_entry(self):
        message = bot.format_no_trade_market_status_message({
            "price": 60.12,
            "long": 2,
            "short": 2,
            "bias": "NEUTRAL",
            "market_context_label": "فشار فروش کوتاه‌مدت در برابر روند صعودی بالاتر",
            "market_context_detail": "DMI و CVD فشار فروش را نشان می‌دهند.",
            "volume": True,
            "vwap_position": "BELOW",
            "adx_5m": 53.2,
            "adx_15m": 33.5,
            "short_dmi_5m_ok": True,
            "short_dmi_15m_ok": True,
            "long_confirmation": False,
            "short_confirmation": False,
            "confirmation_available": True,
        })
        self.assertIn("فشار فروش کوتاه‌مدت", message)
        self.assertIn("لانگ 2/5", message)
        self.assertIn("شورت 2/5", message)
        self.assertIn("OI/CVD", message)
        self.assertIn("نه سیگنال ورود", message)



class InstantMarketWatchNotificationTests(unittest.TestCase):
    def test_directional_market_context_is_reported_without_entry_candidate(self):
        status = bot.resolve_market_watch_status(
            {"market_context_code": "SHORT_PRESSURE_ALIGNED"},
            "NO TRADE",
        )
        self.assertEqual(status, "SHORT_PRESSURE_ALIGNED")
        self.assertTrue(bot.should_send_market_watch_update(status, None))

    def test_existing_wait_alert_channel_prevents_duplicate_watch_alert(self):
        status = bot.resolve_market_watch_status(
            {"market_context_code": "LONG_PRESSURE_ALIGNED"},
            "WAIT_LONG",
        )
        self.assertEqual(status, "ENTRY_ALERT_ACTIVE")
        self.assertFalse(bot.should_send_market_watch_update(status, None))

    def test_repeated_context_is_suppressed_but_context_change_is_sent(self):
        self.assertFalse(
            bot.should_send_market_watch_update(
                "SHORT_PRESSURE_ALIGNED",
                "SHORT_PRESSURE_ALIGNED",
            )
        )
        self.assertTrue(
            bot.should_send_market_watch_update(
                "LONG_PRESSURE_ALIGNED",
                "SHORT_PRESSURE_ALIGNED",
            )
        )

    def test_mixed_context_alerts_only_after_a_directional_context(self):
        self.assertFalse(
            bot.should_send_market_watch_update(
                "MIXED_OR_UNCONFIRMED",
                None,
            )
        )
        self.assertTrue(
            bot.should_send_market_watch_update(
                "MIXED_OR_UNCONFIRMED",
                "LONG_PRESSURE_ALIGNED",
            )
        )

    def test_immediate_watch_message_is_not_an_entry_signal(self):
        message = bot.format_immediate_market_watch_message(
            {
                "long": 2,
                "short": 3,
                "market_context_detail": "DMI و CVD فشار فروش را نشان می‌دهند.",
            },
            "SHORT_PRESSURE_ALIGNED",
        )
        self.assertIn("تمایل بازار: شورت", message)
        self.assertIn("لانگ 2/5", message)
        self.assertIn("شورت 3/5", message)
        self.assertIn("نه سیگنال ورود", message)
        self.assertIn("فعلاً وارد نشو", message)

    def test_conflicting_context_is_called_out_explicitly(self):
        message = bot.format_immediate_market_watch_message(
            {"long": 2, "short": 2},
            "SHORT_PRESSURE_VS_BULLISH_HIGHER_TF",
        )
        self.assertIn("فشار کوتاه‌مدت: شورت", message)
        self.assertIn("تعارض", message)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class AIAssistantRoutingTests(unittest.TestCase):
    """The configured assistant must answer the actual question, not a local template."""

    def setUp(self):
        self.chat_id = 987654321
        with bot.AI_HISTORY_LOCK:
            bot.AI_HISTORY.pop(self.chat_id, None)

    def tearDown(self):
        with bot.AI_HISTORY_LOCK:
            bot.AI_HISTORY.pop(self.chat_id, None)

    def test_configured_provider_receives_bot_snapshot_question(self):
        question = (
            "خودت را معرفی کن و توضیح بده در تحلیل SOL از چه داده‌هایی استفاده می‌کنی "
            "و وضعیت فعلی فیلترهای ورود ربات چیست."
        )
        context = {
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "long_score": 2,
                "short_score": 3,
            },
            "news_items": [],
        }
        model_answer = "این پاسخ اختصاصی به سؤال شماست و فقط خلاصهٔ ثابت نیست."
        provider = {
            "provider": "freeai",
            "api_key": "test-key",
            "model": "auto/chat:free",
        }

        with (
            patch.object(bot, "_build_ai_context", return_value=context),
            patch.object(bot, "get_provider_config", return_value=provider),
            patch.object(bot, "complete_ai_text", return_value=model_answer) as completion,
        ):
            answer = bot._call_openai_assistant(self.chat_id, question)

        self.assertEqual(answer, model_answer)
        completion.assert_called_once()
        messages = completion.call_args.args[1]
        self.assertIn(question, messages[-1]["content"])
        self.assertIn('"latest_analysis"', messages[-1]["content"])

    def test_local_snapshot_remains_available_without_provider_key(self):
        question = "وضعیت فعلی ربات SOL چیست؟"
        context = {
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "market_bias": "NEUTRAL",
                "long_score": 2,
                "short_score": 3,
            },
        }
        provider = {
            "provider": "freeai",
            "api_key": "",
            "model": "auto/chat:free",
        }

        with (
            patch.object(bot, "_build_ai_context", return_value=context),
            patch.object(bot, "get_provider_config", return_value=provider),
            patch.object(bot, "complete_ai_text") as completion,
        ):
            answer = bot._call_openai_assistant(self.chat_id, question)

        self.assertIn("خلاصهٔ داده‌های ثبت‌شدهٔ ربات", answer)
        completion.assert_not_called()

