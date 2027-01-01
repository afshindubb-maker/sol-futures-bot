import unittest
from unittest.mock import patch

import bot


class ToobitVwapContractMultiplierTests(unittest.TestCase):
    @patch("bot.get_toobit_contract_spec")
    @patch("bot.request_json")
    @patch("bot.time.time", return_value=600.0)
    def test_btc_vwap_converts_contract_volume_to_underlying_btc(
        self, _time, request_json, get_contract_spec
    ):
        # Two closed 5-minute candles: 3,000 contracts represent 3 BTC.
        request_json.return_value = [
            [0, "50000", "50100", "49900", "50000", "1000", "0", "50000", "10", "0", "0"],
            [300000, "50000", "50100", "49900", "50000", "2000", "0", "100000", "20", "0", "0"],
        ]
        get_contract_spec.return_value = {
            "symbol": "BTC-SWAP-USDT",
            "contract_multiplier": 0.001,
        }

        with patch.object(bot, "TOOBIT_SYMBOL", "BTC-SWAP-USDT"):
            result = bot.get_toobit_daily_vwap(current_price=50250.0)

        self.assertAlmostEqual(result["base_volume_contracts"], 3000.0)
        self.assertAlmostEqual(result["contract_multiplier"], 0.001)
        self.assertAlmostEqual(result["base_volume_base"], 3.0)
        self.assertAlmostEqual(result["quote_volume_usdt"], 150000.0)
        self.assertAlmostEqual(result["vwap"], 50000.0)
        self.assertAlmostEqual(result["distance_pct"], 0.5)
        self.assertEqual(result["position"], "ABOVE")
        get_contract_spec.assert_called_once_with("BTC-SWAP-USDT")

    @patch("bot.get_toobit_contract_spec")
    @patch("bot.request_json")
    @patch("bot.time.time", return_value=600.0)
    def test_vwap_fails_closed_when_contract_multiplier_is_missing(
        self, _time, request_json, get_contract_spec
    ):
        request_json.return_value = [
            [0, "50000", "50100", "49900", "50000", "1000", "0", "50000", "10", "0", "0"],
            [300000, "50000", "50100", "49900", "50000", "2000", "0", "100000", "20", "0", "0"],
        ]
        get_contract_spec.return_value = {"symbol": "BTC-SWAP-USDT"}

        with patch.object(bot, "TOOBIT_SYMBOL", "BTC-SWAP-USDT"):
            with self.assertRaisesRegex(ValueError, "ضریب قرارداد"):
                bot.get_toobit_daily_vwap(current_price=50250.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
