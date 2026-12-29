import unittest

from news_digest import (
    build_news_ai_payload,
    format_news_report,
    format_news_sources,
    select_news_items,
)


class NewsDigestTests(unittest.TestCase):
    def setUp(self):
        self.article = {
            "title": "Solana network upgrade reaches final testing stage",
            "title_fa": "ارتقای شبکه سولانا به مرحلهٔ پایانی آزمایش رسید",
            "summary": (
                "The Solana development team said the network upgrade has reached "
                "its final testing stage. Validators are reviewing performance and "
                "reliability before a wider rollout is considered."
            ),
            "summary_fa": "تیم توسعهٔ سولانا اعلام کرد ارتقای شبکه به مرحلهٔ پایانی آزمایش رسیده است.",
            "source_name": "CoinDesk",
            "source_domain": "coindesk.com",
            "source_trust": "PUBLISHER",
            "published_ts": 1798286400,
            "url": "https://www.coindesk.com/example-solana-upgrade",
            "entity": "SOLANA",
            "category": "NETWORK",
            "severity": "HIGH",
            "sentiment": "BULLISH",
            "verification": "MULTIPLE_PUBLISHERS",
            "relevance": "SOL_DIRECT",
        }
        self.context = {
            "fresh": True,
            "healthy_sources": 6,
            "bias": "BULLISH",
            "verified_bias": "BULLISH",
            "verified_high_count": 1,
            "items": [self.article],
        }

    def test_report_uses_only_validated_persian_text_and_safe_source_labels(self):
        report = format_news_report(self.context)

        self.assertIn(self.article["title_fa"], report)
        self.assertIn(self.article["summary_fa"], report)
        self.assertIn("کوین‌دسک", report)
        self.assertNotIn(self.article["title"], report)
        self.assertNotIn("The Solana development team said", report)
        self.assertNotIn("CoinDesk", report)
        self.assertIn("منبع", report)
        self.assertIn(self.article["url"], report)
        self.assertIn("متن کامل صفحه خبر را واکشی نمی‌کند", report)

    def test_report_never_falls_back_to_untranslated_english_fields(self):
        untranslated = dict(self.article)
        untranslated.pop("title_fa")
        untranslated.pop("summary_fa")
        context = dict(self.context, items=[untranslated])
        report = format_news_report(context)

        self.assertIn("ترجمهٔ فارسیِ تأییدشده برای این تیتر در دسترس نیست", report)
        self.assertIn("خلاصهٔ فارسیِ تأییدشده در فید موجود نیست", report)
        self.assertNotIn(self.article["title"], report)
        self.assertNotIn("The Solana development team said", report)

    def test_untrusted_or_recap_items_are_filtered(self):
        recap = dict(self.article, category="RECAP", title="Daily market recap")
        unrelated = dict(self.article, entity="GENERAL", title="General news")
        selected = select_news_items(
            dict(self.context, items=[recap, unrelated, self.article])
        )
        self.assertEqual(selected, [self.article])

    def test_invalid_publication_timestamp_does_not_break_sorting(self):
        malformed = dict(self.article, title="Malformed timestamp", published_ts="not-a-date")
        items = select_news_items(dict(self.context, items=[malformed, self.article]))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], self.article["title"])

    def test_ai_payload_discloses_rss_only_evidence(self):
        payload = build_news_ai_payload(self.context, [self.article])

        self.assertIn('"rss_excerpt"', payload)
        self.assertIn("full article text was not fetched", payload)
        self.assertIn(self.article["title"], payload)
        self.assertNotIn("CoinDesk", payload)
        self.assertNotIn('"verification"', payload)
        self.assertNotIn('"news_bias"', payload)

    def test_semantic_headline_guard_rejects_literal_or_mistranslated_terms(self):
        from news_digest import inspect_persian_news_headline

        lazarus_source = (
            "Who are Lazarus Group and TraderTraitor? Inside North Korea's hacking groups"
        )
        bad_lazarus = "گروه‌های سخت‌افزاری اوکوران و ترادرتایرات در کره شمالی"
        good_lazarus = "گروه لازاروس و تریدر تریتور؛ نگاهی به گروه‌های هکری کره شمالی"
        self.assertFalse(inspect_persian_news_headline(lazarus_source, bad_lazarus)["valid"])
        self.assertTrue(inspect_persian_news_headline(lazarus_source, good_lazarus)["valid"])

        aave_source = "Aave proposal seeks to accelerate $477m leveraged ETH unwind"
        bad_aave = "پیشنهاد آو وارد سریع کردن رونوشت میلیون ارث ایث"
        good_aave = "پیشنهاد آوه برای تسریع خروج از موقعیت‌های اهرمی اتریوم"
        self.assertFalse(inspect_persian_news_headline(aave_source, bad_aave)["valid"])
        self.assertTrue(inspect_persian_news_headline(aave_source, good_aave)["valid"])

    def test_report_hides_persian_but_semantically_wrong_headline(self):
        from news_digest import format_news_report

        article = dict(self.article)
        article.update({
            "title": "Aave proposal seeks to accelerate leveraged ETH unwind",
            "title_fa": "پیشنهاد آو وارد سریع کردن رونوشت ارث ایث",
        })
        report = format_news_report(dict(self.context, items=[article]))
        self.assertIn("ترجمهٔ فارسیِ تأییدشده برای این تیتر در دسترس نیست", report)
        self.assertNotIn("آو وارد", report)

    def test_source_links_only_include_https_urls_and_persian_labels(self):
        unsafe = dict(self.article, url="javascript:alert(1)")
        sources = format_news_sources([self.article, unsafe])

        self.assertIn(self.article["url"], sources)
        self.assertNotIn("javascript:", sources)
        self.assertIn("کوین‌دسک", sources)
        self.assertIn(self.article["title_fa"], sources)
        self.assertNotIn("CoinDesk", sources)
        self.assertNotIn(self.article["title"], sources)

    def test_ai_news_analysis_rejects_mixed_language_foreign_scripts_and_numbers(self):
        from news_digest import inspect_persian_news_analysis

        mixed = "بازار ممکن است تحت فشار قرار گیرد اما several factors need confirmation."
        foreign = "بازار رمزارز در حال بررسی است؛ рынок remains uncertain."
        numeric = "این خبر ممکن است بر جو عمومی بازار اثر بگذارد، اما شواهد کافی نیستند. ۱۲۳"
        self.assertFalse(inspect_persian_news_analysis(mixed)["valid"])
        self.assertFalse(inspect_persian_news_analysis(foreign)["valid"])
        self.assertFalse(inspect_persian_news_analysis(numeric)["valid"])

    def test_ai_news_analysis_accepts_persian_narrative_and_asset_tickers(self):
        from news_digest import inspect_persian_news_analysis

        answer = (
            "با توجه به گزیده‌های موجود، این رویدادها بیشتر نشان‌دهندهٔ ریسک امنیتی در بخشی "
            "از بازار رمزارز هستند و به‌تنهایی ارتباط مستقیمی با سولانا را ثابت نمی‌کنند. "
            "اثر احتمالی بر SOL می‌تواند از مسیر کاهش اعتماد و افزایش احتیاط معامله‌گران "
            "باشد، اما برای نسبت دادن فشار مشخص به این دارایی شواهد کافی در دست نیست."
        )
        self.assertTrue(inspect_persian_news_analysis(answer)["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
