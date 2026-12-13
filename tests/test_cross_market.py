import unittest

import pandas as pd

from cross_market import format_bitcoin_context, summarize_bitcoin_context


def candles(start, step, count=150, reverse=False):
    rows = []
    for index in range(count):
        value = start + step * index
        if reverse:
            value = start - step * index
        rows.append({
            "time": 1_700_000_000_000 + index * 300_000,
            "open": value,
            "high": value * 1.002,
            "low": value * 0.998,
            "close": value,
            "volume": 100.0,
        })
    return pd.DataFrame(rows)


class BitcoinContextTests(unittest.TestCase):
    def test_bullish_btc_context_and_sol_alignment_are_descriptive(self):
        sol = candles(100, 0.1)
        btc = {
            "5m": candles(50_000, 20),
            "15m": candles(50_000, 60),
            "1h": candles(50_000, 120),
        }
        result = summarize_bitcoin_context(
            sol, btc, sol_direction="LONG",
            btc_oi={"change_oi_raw_pct": 1.2, "interval_bias": "MORE_RISING"},
            btc_cvd={"net_delta_pct": 4.5, "direction": "BUY_DOMINANT"},
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["bias"], "BULLISH")
        self.assertEqual(result["sol_alignment"], "BTC_SUPPORTS_SOL")
        self.assertEqual(result["oi"]["change_pct"], 1.2)
        self.assertEqual(result["cvd"]["direction"], "BUY_DOMINANT")
        self.assertEqual(result["signal_direction_unchanged"], "LONG")
        self.assertIsNotNone(result["sol_btc_correlation_6h"])
        self.assertIn("BTC-SWAP-USDT", format_bitcoin_context(result))

    def test_bearish_btc_context_flags_conflict_with_sol_long(self):
        sol = candles(100, 0.1)
        btc = {
            "5m": candles(50_000, 20, reverse=True),
            "15m": candles(50_000, 60, reverse=True),
            "1h": candles(50_000, 120, reverse=True),
        }
        result = summarize_bitcoin_context(sol, btc, sol_direction="LONG")
        self.assertEqual(result["bias"], "BEARISH")
        self.assertEqual(result["sol_alignment"], "BTC_CONFLICTS_WITH_SOL")
        self.assertEqual(result["signal_direction_unchanged"], "LONG")

    def test_insufficient_btc_data_is_marked_partial_not_guessed(self):
        sol = candles(100, 0.1)
        btc = {
            "5m": candles(50_000, 20, count=30),
            "15m": candles(50_000, 20, count=30),
            "1h": candles(50_000, 20, count=30),
        }
        result = summarize_bitcoin_context(sol, btc, sol_direction="SHORT")
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["bias"], "UNAVAILABLE")
        self.assertEqual(result["sol_alignment"], "BTC_MIXED")
        self.assertIsNone(result["sol_btc_correlation_6h"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
