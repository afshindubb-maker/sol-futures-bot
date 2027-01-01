import os
import tempfile
import unittest

from capital_tracker import format_daily_performance, record_equity_snapshot


class CapitalTrackerTests(unittest.TestCase):
    def test_waits_until_a_full_24h_baseline_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            result = record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            self.assertEqual(result["status"], "COLLECTING_24H_BASELINE")
            self.assertIsNone(result["change_24h_usdt"])

    def test_compounds_from_realized_wallet_balance_and_tracks_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            result = record_equity_snapshot(
                path, 112, timestamp=1_800_000_000 + 86_500
            )
            self.assertEqual(result["status"], "READY")
            self.assertAlmostEqual(result["change_24h_usdt"], 32)
            self.assertTrue(result["target_reached"])
            self.assertEqual(result["remaining_to_target_usdt"], 0)
            rendered = format_daily_performance(result)
            self.assertIn("هدف ۲۴ ساعته محقق شده", rendered)

    def test_daily_loss_limit_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            result = record_equity_snapshot(
                path, 69, timestamp=1_800_000_000 + 86_500
            )
            self.assertTrue(result["loss_limit_reached"])
            self.assertIn("حد زیان ۲۴ ساعته", format_daily_performance(result))

    def test_invalid_equity_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                record_equity_snapshot(
                    os.path.join(directory, "equity.json"),
                    float("nan"),
                    timestamp=1_800_000_000,
                )



    def test_default_daily_loss_limit_is_two_percent_of_24h_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            within_limit = record_equity_snapshot(
                path, 78.5, timestamp=1_800_000_000 + 86_500
            )
            self.assertAlmostEqual(within_limit["loss_limit_usdt"], 1.6)
            self.assertFalse(within_limit["loss_limit_reached"])

            beyond_limit = record_equity_snapshot(
                path, 78.3, timestamp=1_800_000_000 + 86_600
            )
            self.assertTrue(beyond_limit["loss_limit_reached"])

    def test_explicit_fixed_daily_loss_limit_overrides_percentage_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            record_equity_snapshot(
                path, 80, timestamp=1_800_000_000, loss_limit_usdt=3
            )
            result = record_equity_snapshot(
                path, 78, timestamp=1_800_000_000 + 86_500,
                loss_limit_usdt=3,
            )
            self.assertEqual(result["loss_limit_usdt"], 3)
            self.assertFalse(result["loss_limit_reached"])
            self.assertIsNone(result["loss_limit_pct"])


    def test_stale_baseline_does_not_claim_a_24h_profit_or_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            result = record_equity_snapshot(
                path, 90, timestamp=1_800_000_000 + 26 * 60 * 60
            )
            self.assertEqual(result["status"], "BASELINE_STALE")
            self.assertIsNone(result["change_24h_usdt"])
            self.assertFalse(result["target_reached"])
            self.assertFalse(result["loss_limit_reached"])
            self.assertIn("خط مبنای موجودی قدیمی است", format_daily_performance(result))


    def test_equity_snapshots_are_persisted_at_five_minute_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "equity.json")
            first = record_equity_snapshot(path, 80, timestamp=1_800_000_000)
            second = record_equity_snapshot(
                path, 81, timestamp=1_800_000_060
            )
            self.assertEqual(first["samples"], 1)
            self.assertEqual(second["samples"], 1)
            self.assertEqual(second["current_equity_usdt"], 81)
            third = record_equity_snapshot(
                path, 82, timestamp=1_800_000_300
            )
            self.assertEqual(third["samples"], 2)

if __name__ == "__main__":
    unittest.main(verbosity=2)
