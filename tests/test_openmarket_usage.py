import time
import unittest
from unittest.mock import Mock, patch

import bot


class OpenMarketUsageOptimizationTests(unittest.TestCase):
    @staticmethod
    def _payload(raw_symbol, start, end, base):
        points = []
        for index, stamp in enumerate(range(start, end, bot.OPENMARKET_INTERVAL_SECONDS)):
            points.append({
                "Point": {
                    "timestamp": {"s": stamp},
                    "open": base + index,
                    "close": base + index + 1,
                }
            })
        return {
            "series": [{
                "id": {
                    "exchange": bot.OPENMARKET_EXCHANGE,
                    "rawSymbol": raw_symbol,
                },
                "points": points,
            }]
        }

    def setUp(self):
        now = int(time.time())
        self.end = (now // bot.OPENMARKET_INTERVAL_SECONDS) * bot.OPENMARKET_INTERVAL_SECONDS
        self.start = self.end - 3600
        self.raw_payload = self._payload(
            bot.OPENMARKET_SYMBOL, self.start, self.end, 100.0
        )
        self.usd_payload = self._payload(
            bot.OPENMARKET_SYMBOL, self.start, self.end, 10_000.0
        )

    @patch("bot._openmarket_headers", return_value={"X-Kiyotaka-Key": "test-key"})
    @patch("bot.requests.get")
    def test_automatic_oi_fetch_uses_only_one_raw_request(self, mock_get, _headers):
        response = Mock()
        response.json.return_value = self.raw_payload
        mock_get.return_value = response

        result = bot._fetch_openmarket_open_interest()

        self.assertEqual(mock_get.call_count, 1)
        self.assertAlmostEqual(result["change_oi_sol"], 12.0)
        self.assertAlmostEqual(result["change_oi_sol_pct"], 12.0)
        self.assertIsNone(result["start_oi_usd"])
        self.assertIsNone(result["change_oi_usd_pct"])
        self.assertEqual(result["points_received"], 12)

    @patch("bot.time.time", return_value=1_800_000_000.0)
    def test_429_is_backed_off_instead_of_retried_each_analysis(self, _clock):
        response = Mock()
        response.status_code = 429
        response.headers = {"Retry-After": "120"}
        error = bot.requests.HTTPError("rate limited", response=response)
        fetch = Mock(side_effect=error)

        original_cache = bot.OPENMARKET_CACHE["oi"]
        original_failure = bot.OPENMARKET_FAILURE_CACHE.get("oi")
        bot.OPENMARKET_CACHE["oi"] = None
        bot.OPENMARKET_FAILURE_CACHE.pop("oi", None)
        try:
            with self.assertRaises(bot.requests.HTTPError):
                bot._get_openmarket_cached("oi", fetch)
            with self.assertRaises(bot.requests.HTTPError):
                bot._get_openmarket_cached("oi", fetch)

            self.assertEqual(fetch.call_count, 1)
            self.assertGreaterEqual(
                bot.OPENMARKET_FAILURE_CACHE["oi"]["retry_at"],
                1_800_000_120.0,
            )
        finally:
            bot.OPENMARKET_CACHE["oi"] = original_cache
            bot.OPENMARKET_FAILURE_CACHE.pop("oi", None)
            if original_failure is not None:
                bot.OPENMARKET_FAILURE_CACHE["oi"] = original_failure

    def test_optional_usd_oi_metric_does_not_break_analysis(self):
        self.assertIsNone(bot._optional_finite_float(None))
        self.assertIsNone(bot._optional_finite_float("not-a-number"))
        self.assertIsNone(bot._optional_finite_float(float("inf")))
        self.assertEqual(bot._optional_finite_float("1.25"), 1.25)

    @patch("bot._openmarket_headers", return_value={"X-Kiyotaka-Key": "test-key"})
    @patch("bot.requests.get")
    def test_explicit_diagnostic_can_still_fetch_usd_normalized_oi(self, mock_get, _headers):
        raw_response = Mock()
        raw_response.json.return_value = self.raw_payload
        usd_response = Mock()
        usd_response.json.return_value = self.usd_payload
        mock_get.side_effect = [raw_response, usd_response]

        result = bot._fetch_openmarket_open_interest(include_usd=True)

        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(
            mock_get.call_args_list[1].kwargs["params"]["transform.normalize.quote"],
            "USD",
        )
        self.assertAlmostEqual(result["start_oi_usd"], 10_000.0)
        self.assertIsNotNone(result["change_oi_usd_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
