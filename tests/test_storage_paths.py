import os
import tempfile
import unittest

from storage_paths import resolve_data_dir, resolve_asset_data_dir


class ResolveDataDirTests(unittest.TestCase):
    def test_blank_setting_preserves_base_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            resolved = resolve_data_dir(directory, "")
            self.assertEqual(resolved, os.path.abspath(directory))

    def test_configured_volume_path_is_used_and_created(self):
        with tempfile.TemporaryDirectory() as directory:
            volume = os.path.join(directory, "persistent", "data")
            self.assertFalse(os.path.exists(volume))
            resolved = resolve_data_dir(directory, volume)
            self.assertEqual(resolved, os.path.abspath(volume))
            self.assertTrue(os.path.isdir(volume))

    def test_none_setting_preserves_base_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            resolved = resolve_data_dir(directory, None)
            self.assertEqual(resolved, os.path.abspath(directory))

    def test_whitespace_setting_preserves_base_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            resolved = resolve_data_dir(directory, "   ")
            self.assertEqual(resolved, os.path.abspath(directory))



    def test_btc_data_uses_separate_subdirectory_without_moving_sol_root(self):
        with tempfile.TemporaryDirectory() as directory:
            existing_sol_file = os.path.join(directory, "shadow_testing.csv")
            with open(existing_sol_file, "w", encoding="utf-8") as handle:
                handle.write("SOL history")
            btc = resolve_asset_data_dir(
                directory,
                directory,
                {"asset_code": "BTC", "data_subdirectory": "btc"},
            )
            sol = resolve_asset_data_dir(
                directory,
                directory,
                {"asset_code": "SOL", "data_subdirectory": None},
            )
            self.assertEqual(sol, os.path.abspath(directory))
            self.assertEqual(btc, os.path.join(os.path.abspath(directory), "btc"))
            self.assertTrue(os.path.isfile(existing_sol_file))
            self.assertTrue(os.path.isdir(btc))

    def test_asset_data_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                resolve_asset_data_dir(
                    directory,
                    directory,
                    {"asset_code": "BTC", "data_subdirectory": "../outside"},
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
