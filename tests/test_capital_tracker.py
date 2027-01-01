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


if __name__ == "__main__":
    unittest.main(verbosity=2)
