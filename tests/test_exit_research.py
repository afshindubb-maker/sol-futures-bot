import unittest

from exit_research import classify_first_sl_tp1_touch


class FirstBarrierResearchTests(unittest.TestCase):
    def setUp(self):
        self.entry = 100.0
        self.atr = 1.0

    def candle(self, minute, high, low):
        return {"time": minute * 60_000, "high": high, "low": low}

    def test_long_target_first(self):
        status, stamp = classify_first_sl_tp1_touch(
            "LONG", self.entry, self.atr,
            [self.candle(0, 101.6, 100.2)],
        )
        self.assertEqual(status, "TAKE_PROFIT_1_FIRST")
        self.assertEqual(stamp, 0)

    def test_long_stop_first(self):
        status, stamp = classify_first_sl_tp1_touch(
            "LONG", self.entry, self.atr,
            [self.candle(0, 100.8, 98.4)],
        )
        self.assertEqual(status, "STOP_LOSS_FIRST")
        self.assertEqual(stamp, 0)

    def test_short_target_first(self):
        status, stamp = classify_first_sl_tp1_touch(
            "SHORT", self.entry, self.atr,
            [self.candle(0, 99.7, 98.4)],
        )
        self.assertEqual(status, "TAKE_PROFIT_1_FIRST")
        self.assertEqual(stamp, 0)

    def test_short_stop_first(self):
        status, stamp = classify_first_sl_tp1_touch(
            "SHORT", self.entry, self.atr,
            [self.candle(0, 101.6, 100.2)],
        )
        self.assertEqual(status, "STOP_LOSS_FIRST")
        self.assertEqual(stamp, 0)

    def test_both_barriers_in_same_candle_are_ambiguous(self):
        status, stamp = classify_first_sl_tp1_touch(
            "LONG", self.entry, self.atr,
            [self.candle(0, 101.6, 98.4)],
        )
        self.assertEqual(status, "AMBIGUOUS_SAME_CANDLE")
        self.assertEqual(stamp, 0)

    def test_first_touch_uses_chronological_order_not_input_order(self):
        later = self.candle(5, 101.8, 100.0)
        earlier = self.candle(0, 100.4, 98.4)
        status, stamp = classify_first_sl_tp1_touch(
            "LONG", self.entry, self.atr, [later, earlier]
        )
        self.assertEqual(status, "STOP_LOSS_FIRST")
        self.assertEqual(stamp, 0)

    def test_no_barrier_touch(self):
        status, stamp = classify_first_sl_tp1_touch(
            "LONG", self.entry, self.atr,
            [self.candle(0, 101.0, 99.0)],
        )
        self.assertEqual(status, "NO_BARRIER_HIT")
        self.assertIsNone(stamp)

    def test_invalid_or_missing_data_is_not_guessed(self):
        self.assertEqual(
            classify_first_sl_tp1_touch("BUY", self.entry, self.atr, []),
            ("INVALID_DIRECTION", None),
        )
        self.assertEqual(
            classify_first_sl_tp1_touch("LONG", self.entry, None, []),
            ("DATA_UNAVAILABLE", None),
        )
        self.assertEqual(
            classify_first_sl_tp1_touch("LONG", self.entry, self.atr, []),
            ("NO_BARRIER_HIT", None),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
