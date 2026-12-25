import os
import tempfile
import unittest

from storage_paths import resolve_data_dir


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
