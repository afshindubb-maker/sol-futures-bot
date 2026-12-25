import unittest

from telegram_report_utils import split_telegram_message


class TelegramReportUtilsTests(unittest.TestCase):
    def test_short_message_is_returned_unchanged(self):
        message = "گزارش کوتاه"
        self.assertEqual(split_telegram_message(message), [message])

    def test_long_report_splits_on_newlines_and_preserves_content(self):
        message = ("خط اول\n" * 30) + "پایان گزارش"
        chunks = split_telegram_message(message, max_chars=24)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 24 for chunk in chunks))
        self.assertEqual("".join(chunks), message)

    def test_single_very_long_line_is_hard_split_without_loss(self):
        message = "X" * 101
        chunks = split_telegram_message(message, max_chars=20)

        self.assertEqual([20, 20, 20, 20, 20, 1], [len(x) for x in chunks])
        self.assertEqual("".join(chunks), message)

    def test_empty_message_returns_no_chunks(self):
        self.assertEqual(split_telegram_message(""), [])

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            split_telegram_message("test", max_chars=0)
        with self.assertRaises(ValueError):
            split_telegram_message("test", max_chars=True)

    def test_non_string_message_is_rejected(self):
        with self.assertRaises(TypeError):
            split_telegram_message(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
