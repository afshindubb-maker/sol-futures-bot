import unittest

import bot


class DailyPerformanceGuardTests(unittest.TestCase):
    def test_profit_target_changes_final_direction_but_preserves_technical_direction(self):
        analysis = {
            "direction": "LONG",
            "technical_direction": "LONG",
            "daily_performance": {
                "status": "READY",
                "change_24h_usdt": 30.5,
                "target_reached": True,
                "loss_limit_reached": False,
            },
        }
        result = bot.apply_daily_performance_guard(analysis)
        self.assertEqual(result["direction"], "NO TRADE")
        self.assertEqual(result["technical_direction"], "LONG")
        self.assertEqual(result["technical_direction_before_daily_guard"], "LONG")
        self.assertEqual(result["daily_guard_status"], "PROFIT_TARGET_REACHED")

    def test_daily_loss_limit_changes_final_direction_to_no_trade(self):
        analysis = {
            "direction": "SHORT",
            "technical_direction": "SHORT",
            "daily_performance": {
                "status": "READY",
                "change_24h_usdt": -2.0,
                "target_reached": False,
                "loss_limit_reached": True,
            },
        }
        result = bot.apply_daily_performance_guard(analysis)
        self.assertEqual(result["direction"], "NO TRADE")
        self.assertEqual(result["technical_direction_before_daily_guard"], "SHORT")
        self.assertEqual(result["daily_guard_status"], "LOSS_LIMIT_REACHED")

    def test_collecting_or_stale_equity_does_not_apply_daily_guard(self):
        for status in ("COLLECTING_24H_BASELINE", "BASELINE_STALE", "NOT_CONFIGURED"):
            analysis = {
                "direction": "LONG",
                "technical_direction": "LONG",
                "daily_performance": {
                    "status": status,
                    "target_reached": True,
                    "loss_limit_reached": True,
                },
            }
            result = bot.apply_daily_performance_guard(analysis)
            self.assertEqual(result["direction"], "LONG")
            self.assertNotIn("daily_guard_status", result)

    def test_non_dictionary_input_is_unchanged(self):
        self.assertIsNone(bot.apply_daily_performance_guard(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
