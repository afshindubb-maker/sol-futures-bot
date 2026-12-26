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
            "summary": (
                "The Solana development team said the network upgrade has reached "
                "its final testing stage. Validators are reviewing performance and "
                "reliability before a wider rollout is considered."
            ),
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

    def test_report_contains_long_rss_excerpt_and_source_metadata(self):
        report = format_news_report(self.context)

        self.assertIn(self.article["title"], report)
        self.assertIn("The Solana development team said", report)
        self.assertIn("CoinDesk", report)
        self.assertIn("منبع", report)
        self.assertIn(self.article["url"], report)
        self.assertIn("متن کامل صفحه خبر را واکشی نمی‌کند", report)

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

    def test_source_links_only_include_https_urls(self):
        unsafe = dict(self.article, url="javascript:alert(1)")
        sources = format_news_sources([self.article, unsafe])

        self.assertIn(self.article["url"], sources)
        self.assertNotIn("javascript:", sources)


if __name__ == "__main__":
    unittest.main(verbosity=2)
