import unittest

from asset_config import get_asset_config


class AssetConfigTests(unittest.TestCase):
    def test_sol_profile_preserves_existing_default_contract(self):
        profile = get_asset_config()
        self.assertEqual(profile["asset_code"], "SOL")
        self.assertEqual(profile["toobit_symbol"], "SOL-SWAP-USDT")
        self.assertEqual(profile["openmarket_symbol"], "SOLUSDT")
        self.assertIsNone(profile["data_subdirectory"])

    def test_btc_profile_selects_btc_perpetual_and_openmarket_market(self):
        profile = get_asset_config("btc")
        self.assertEqual(profile["asset_code"], "BTC")
        self.assertEqual(profile["toobit_symbol"], "BTC-SWAP-USDT")
        self.assertEqual(profile["openmarket_symbol"], "BTCUSDT")
        self.assertEqual(profile["openmarket_coin"], "BTC")
        self.assertEqual(profile["news_entity"], "BITCOIN")
        self.assertEqual(profile["data_subdirectory"], "btc")

    def test_unknown_asset_fails_closed_instead_of_guessing(self):
        with self.assertRaises(ValueError):
            get_asset_config("ETH")

    def test_profile_is_returned_as_a_copy(self):
        profile = get_asset_config("BTC")
        profile["toobit_symbol"] = "WRONG"
        self.assertEqual(get_asset_config("BTC")["toobit_symbol"], "BTC-SWAP-USDT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
