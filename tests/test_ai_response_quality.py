import unittest

from ai_response_quality import format_ai_market_snapshot


class AIMarketSnapshotTests(unittest.TestCase):
    def test_daily_profit_guard_is_not_misreported_as_missing_technical_signal(self):
        rendered = format_ai_market_snapshot({
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "technical_direction": "LONG",
                "long_score": 5,
                "short_score": 1,
                "daily_guard_status": "PROFIT_TARGET_REACHED",
                "daily_performance": {
                    "status": "READY",
                    "change_24h_usdt": 30.5,
                    "target_usdt": 30.0,
                    "target_reached": True,
                    "loss_limit_reached": False,
                    "measurement_basis": "WALLET_BALANCE_DELTA_DEPOSITS_AND_WITHDRAWALS_AFFECT_RESULT",
                },
            }
        }, "BTC")
        self.assertIn("جهت نهایی ربات", rendered)
        self.assertIn("جهت تکنیکال", rendered)
        self.assertIn("قفل روزانه: هدف سود ۲۴ ساعته محقق شده", rendered)
        self.assertIn("تغییر موجودی کیف پول در ۲۴ ساعت: +۳۰٫۵۰ USDT", rendered)
        self.assertIn("هدف سنجش ۲۴ ساعته: ۳۰٫۰۰ USDT", rendered)

    def test_stale_equity_baseline_is_not_rendered_as_a_profit_or_loss_number(self):
        rendered = format_ai_market_snapshot({
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "daily_performance": {
                    "status": "BASELINE_STALE",
                    "change_24h_usdt": None,
                    "target_reached": False,
                    "loss_limit_reached": False,
                },
            }
        }, "BTC")
        self.assertIn("خط مبنای موجودی قدیمی است", rendered)
        self.assertNotIn("تغییر موجودی کیف پول در ۲۴ ساعت:", rendered)

    def test_missing_read_only_api_is_explained(self):
        rendered = format_ai_market_snapshot({
            "latest_analysis": {
                "daily_performance": {"status": "NOT_CONFIGURED"}
            }
        }, "BTC")
        self.assertIn("دسترسی فقط‌خواندنی موجودی Toobit تنظیم نشده", rendered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
