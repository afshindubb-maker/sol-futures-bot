import unittest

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
