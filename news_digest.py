"""Persian, source-attributed news digest helpers for the SOL bot.

The fallback report intentionally distinguishes RSS excerpts from full article text.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import unescape
import json
import re
import unicodedata
from typing import Any
from urllib.parse import urlparse


_SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 0}
_VERIFICATION_RANK = {
    "PRIMARY_SOURCE": 3,
    "MULTIPLE_PUBLISHERS": 2,
    "SINGLE_SOURCE": 1,
}
_RELEVANCE_RANK = {
    "SOL_DIRECT": 3,
    "BTC_DIRECT": 3,
    "CRYPTO_SECURITY": 2,
    "CRYPTO_MARKET": 1,
}
_LABELS = {
    "entity": {
        "SOLANA": "سولانا / SOL",
        "BITCOIN": "بیت‌کوین / BTC",
        "ETHEREUM": "اتریوم / ETH",
        "BINANCE": "بایننس",
        "COINBASE": "کوین‌بیس",
        "KRAKEN": "کراکن",
        "BYBIT": "بای‌بیت",
        "OKX": "اوکی‌ایکس",
        "CRYPTO_MARKET": "بازار رمزارز",
        "AAVE": "آوه",
        "BITGET": "بیت‌گت",
        "GOPAX": "گوپکس",
        "LEDGER": "لجر",
        "METAMASK": "متامسک",
        "GENERAL": "عمومی",
    },
    "category": {
        "SECURITY": "امنیت و هک",
        "REGULATION": "قانون‌گذاری",
        "NETWORK": "شبکه و زیرساخت",
        "MARKET": "بازار",
        "INSTITUTIONAL": "سرمایه‌گذاران نهادی",
        "EXCHANGE": "صرافی",
        "ETF": "صندوق قابل معامله",
        "RECAP": "مرور بازار",
        "OTHER": "سایر",
    },
    "severity": {
        "CRITICAL": "بحرانی",
        "HIGH": "زیاد",
        "MEDIUM": "متوسط",
        "LOW": "کم",
    },
    "sentiment": {
        "BULLISH": "مثبت",
        "BEARISH": "منفی",
        "MIXED": "ترکیبی",
        "NEUTRAL": "خنثی",
    },
    "verification": {
        "PRIMARY_SOURCE": "منبع اولیه / رسمی",
        "MULTIPLE_PUBLISHERS": "پوشش چند ناشر",
        "SINGLE_SOURCE": "تک‌منبعی",
    },
    "bias": {
        "BULLISH": "مایل به مثبت",
        "BEARISH": "مایل به منفی",
        "MIXED": "ترکیبی",
        "NEUTRAL": "خنثی",
    },
}


def _clean(value: Any, limit: int = 520) -> str:
    text = unescape(str(value or ""))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    return text


_ALLOWED_LATIN_TICKERS = {
    "SOL", "BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "TON",
    "TRX", "DOT", "LTC", "AVAX", "LINK", "USDT", "USDC",
}
_PERSIAN_SCRIPT_RANGES = (
    (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF), (0xFE70, 0xFEFF),
)


def _is_persian_text(value: Any) -> bool:
    """Accept Persian/Arabic-script text and approved crypto tickers only."""
    text = _clean(value, 2000)
    if not text or not re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", text):
        return False

    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        codepoint = ord(char)
        if any(start <= codepoint <= end for start, end in _PERSIAN_SCRIPT_RANGES):
            continue
        if codepoint < 128:
            continue
        return False

    for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", text):
        if token.upper() not in _ALLOWED_LATIN_TICKERS:
            return False
    return True


def inspect_persian_news_analysis(value: Any) -> dict[str, Any]:
    """Strictly validate the AI-only narrative, not its deterministic fact sheet."""
    text = str(value or "").strip()
    persian_letters = len(re.findall(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", text))
    if persian_letters < 70:
        return {"valid": False, "reason": "too_short_or_missing_persian", "unexpected_tokens": [], "persian_letters": persian_letters}
    if len(text) > 1800:
        return {"valid": False, "reason": "too_long", "unexpected_tokens": [], "persian_letters": persian_letters}

    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        codepoint = ord(char)
        if any(start <= codepoint <= end for start, end in _PERSIAN_SCRIPT_RANGES):
            continue
        if codepoint < 128:
            continue
        return {"valid": False, "reason": "foreign_script", "unexpected_tokens": [], "persian_letters": persian_letters}

    unexpected = [
        token for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", text)
        if token.upper() not in _ALLOWED_LATIN_TICKERS
    ]
    if unexpected:
        return {"valid": False, "reason": "latin_fragments", "unexpected_tokens": sorted(set(unexpected), key=str.casefold)[:12], "persian_letters": persian_letters}
    if any(char.isdigit() for char in text):
        return {"valid": False, "reason": "unverified_numeric_claim", "unexpected_tokens": [], "persian_letters": persian_letters}
    return {"valid": True, "reason": "", "unexpected_tokens": [], "persian_letters": persian_letters}


def inspect_persian_news_headline(source_title: Any, translated_title: Any) -> dict[str, Any]:
    """Validate Persian script and key meaning anchors for high-risk crypto terms.

    This is deliberately a conservative guard for recurring proper names and
    technical phrases. It does not attempt to judge general translation style.
    """
    translated = _clean(translated_title, 220)
    if not _is_persian_text(translated):
        return {"valid": False, "reason": "invalid_persian_script", "missing_terms": []}

    source = _clean(source_title, 320).casefold()
    normalized = unicodedata.normalize("NFKC", translated)
    normalized = normalized.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    normalized = re.sub(r"\s+", " ", normalized).casefold()
    compact_source = re.sub(r"[^a-z0-9]+", " ", source).strip()
    compact_translated = re.sub(r"\s+", " ", normalized).strip()
    missing: list[str] = []

    def require(label: str, *markers: str) -> None:
        if not any(marker in compact_translated for marker in markers):
            missing.append(label)

    if "lazarus" in source:
        require("Lazarus", "لازاروس")
    if "tradertraitor" in source.replace(" ", "") or "trader traitor" in source:
        if "تریدر" not in compact_translated or not any(
            marker in compact_translated for marker in ("تریتور", "تریتر")
        ):
            missing.append("TraderTraitor")
    if re.search(r"\bhacking groups?\b", source):
        require("hacking_group", "هکر", "هکری", "هک", "نفوذگر", "نفوذ", "سایبری")
    if "north korea" in source:
        require("North_Korea", "کره شمالی")
    if re.search(r"\baave\b", source):
        require("Aave", "آوه", "آوی")
    if re.search(r"\bunwind\b", source):
        require("unwind", "خروج", "تسویه", "بستن", "کاهش", "سبک سازی", "تصفیه")
    if re.search(r"\bleveraged\b", source):
        require("leveraged", "اهرم")
    if re.search(r"\b(?:ethereum|eth)\b", source):
        has_eth_ticker = bool(re.search(r"(?<![A-Za-z])ETH(?![A-Za-z])", translated))
        if "اتریوم" not in compact_translated and not has_eth_ticker:
            missing.append("Ethereum")
    if "bitget" in source:
        require("Bitget", "بیتگت", "بیت گت")
    if re.search(r"\bwallet\b", source):
        require("wallet", "کیف پول")
    if "coinbase" in source:
        require("Coinbase", "کوین بیس", "کوین‌بیس")
    if "bitok" in source:
        require("BitOK", "بیت اوکی", "بیتاوکی")
    if re.search(r"\bhacker\b", source):
        require("hacker", "هکر", "مهاجم", "نفوذگر")
    if re.search(r"\bprobed\b", source):
        require("probed", "بررسی", "کاوش", "رصد", "زیر نظر")
    if "crypto exchanges" in source:
        require("crypto_exchanges", "صرافی")
    if re.search(r"\bfake\b", source):
        require("fake", "جعلی", "تقلبی")
    if re.search(r"\bai agents?\b", source):
        require("AI_agent", "عامل", "ایجنت")
    if re.search(r"\bbreach\b", source):
        require("breach", "نشت", "نفوذ", "رخداد امنیتی", "نقض امنیت")
    if re.search(r"\bdenies?\b", source):
        require("denies", "رد", "تکذیب")

    return {
        "valid": not missing,
        "reason": "semantic_mismatch" if missing else "",
        "missing_terms": missing,
    }


def _fa_digits(value: Any) -> str:
    return str(value).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


_PUBLISHER_LABELS = {
    "cointelegraph": "کوین‌تلگراف",
    "coindesk": "کوین‌دسک",
    "the block": "د بلاک",
    "theblock": "د بلاک",
    "decrypt": "دیکریپت",
    "google": "گوگل نیوز",
}


def _publisher_fa(item: dict[str, Any]) -> str:
    source = str(item.get("source_name") or "").casefold()
    domain = str(item.get("source_domain") or "").casefold()
    url = str(item.get("url") or "")
    host = (urlparse(url).hostname or "").casefold()
    for key, label in _PUBLISHER_LABELS.items():
        if key in source or key in domain or key in host:
            return label
    return "ناشر ثبت‌شده"


def _display_title_fa(item: dict[str, Any]) -> str:
    title = item.get("title_fa")
    if inspect_persian_news_headline(item.get("title", ""), title)["valid"]:
        return _clean(title, 220)
    return "ترجمهٔ فارسیِ تأییدشده برای این تیتر در دسترس نیست."


def _display_summary_fa(item: dict[str, Any]) -> str:
    summary = item.get("summary_fa")
    if _is_persian_text(summary):
        return _clean(summary, 520)
    return "خلاصهٔ فارسیِ تأییدشده در فید موجود نیست."


def _published_at(item: dict[str, Any]) -> str:
    raw = item.get("published_ts", 0)
    try:
        stamp = float(raw or 0)
        if stamp <= 0:
            return "زمان انتشار نامشخص"
        rendered = datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y-%m-%d، ساعت %H:%M")
        return _fa_digits(rendered) + " به وقت هماهنگ جهانی"
    except (TypeError, ValueError, OverflowError, OSError):
        return "زمان انتشار نامشخص"


def _displayable(item: dict[str, Any]) -> bool:
    if item.get("relevance") == "IRRELEVANT" or item.get("entity") == "GENERAL":
        return False
    if item.get("category") == "RECAP":
        return False
    if item.get("severity") not in {"MEDIUM", "HIGH", "CRITICAL"}:
        return False
    if item.get("source_trust") not in {"PRIMARY", "PUBLISHER"}:
        return False
    if item.get("severity") == "MEDIUM" and item.get("verification") == "SINGLE_SOURCE":
        return False
    return True


def _safe_timestamp(value: Any) -> float:
    try:
        stamp = float(value or 0)
        return stamp if stamp == stamp and abs(stamp) != float("inf") else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def select_news_items(news_context: dict[str, Any], max_items: int = 5) -> list[dict[str, Any]]:
    """Select the most material, source-trusted news stories in the current window."""
    raw_items = news_context.get("items", [])
    candidates = [
        item for item in raw_items
        if isinstance(item, dict) and _displayable(item)
    ]
    candidates.sort(
        key=lambda item: (
            _SEVERITY_RANK.get(item.get("severity"), 0),
            _VERIFICATION_RANK.get(item.get("verification"), 0),
            _RELEVANCE_RANK.get(item.get("relevance"), 0),
            _safe_timestamp(item.get("published_ts", 0)),
        ),
        reverse=True,
    )
    try:
        limit = max(0, min(5, int(max_items)))
    except (TypeError, ValueError, OverflowError):
        limit = 5
    return candidates[:limit]


def _impact_note(item: dict[str, Any], asset_display: str = "SOL") -> str:
    entity = item.get("entity")
    sentiment = item.get("sentiment")
    category = item.get("category")
    asset_display = str(asset_display or "SOL").upper()

    if entity == "SOLANA":
        target = (
            "این خبر مستقیماً به اکوسیستم سولانا مربوط است."
            if asset_display == "SOL"
            else f"این خبر درباره سولاناست؛ ارتباط مستقیم آن با BTC تأیید نشده است."
        )
    elif entity == "BITCOIN":
        target = (
            "این خبر مستقیماً به بیت‌کوین مربوط است."
            if asset_display == "BTC"
            else "این خبر درباره بیت‌کوین است و ممکن است از مسیر جو عمومی بازار بر SOL اثر غیرمستقیم بگذارد."
        )
    else:
        target = f"ارتباط مستقیم این خبر با قیمت {asset_display} از اطلاعات موجود قطعی نیست."

    if category == "SECURITY" or sentiment == "BEARISH":
        direction = "برچسب خودکار خبر منفی است؛ می‌تواند ریسک یا فشار روانی بازار را افزایش دهد."
    elif sentiment == "BULLISH":
        direction = "برچسب خودکار خبر مثبت است؛ به‌تنهایی افزایش قیمت یا تداوم روند را ثابت نمی‌کند."
    elif sentiment == "MIXED":
        direction = "خبر دارای نشانه‌های متضاد است و جهت اثر آن روشن نیست."
    else:
        direction = "طبقه‌بندی فعلی جهت مشخصی نشان نمی‌دهد."

    return target + " " + direction


def format_news_report(
    news_context: dict[str, Any],
    max_items: int = 5,
    asset_display: str = "SOL",
) -> str:
    """Build an expanded Persian report using trusted RSS titles and excerpts."""
    if not news_context.get("fresh"):
        return (
            f"📰 بولتن خبری {asset_display} و بازار رمزارز\n"
            "وضعیت منابع: خبر تازه در دسترس نیست یا آخرین دریافت قدیمی شده است.\n"
            "در این وضعیت خبرها نباید مبنای تصمیم تازه معاملاتی قرار بگیرند."
        )

    items = select_news_items(news_context, max_items=max_items)
    if not items:
        return (
            f"📰 بولتن خبری {asset_display} و بازار رمزارز\n"
            f"منابع سالم: {_fa_digits(news_context.get('healthy_sources', 0))} از {_fa_digits(6)}\n"
            "در بازه ۷۲ ساعت اخیر خبر مهم و قابل‌نمایش با معیارهای اعتبار فعلی پیدا نشد."
        )

    bias = _LABELS["bias"].get(news_context.get("verified_bias"), "نامشخص")
    general_bias = _LABELS["bias"].get(news_context.get("bias"), "نامشخص")
    lines = [
        f"📰 بولتن تحلیلی اخبار {asset_display} و بازار رمزارز",
        f"بازه بررسی: ۷۲ ساعت اخیر | ترتیب: اهمیت، اعتبار منبع و ارتباط با {asset_display}",
        f"وضعیت دریافت: تازه | منابع سالم: {_fa_digits(news_context.get('healthy_sources', 0))} از {_fa_digits(6)}",
        f"جهت‌گیری خبرهای تأییدشده: {bias} | جهت‌گیری همه خبرهای مرتبط: {general_bias}",
        f"خبرهای مهم تأییدشده: {_fa_digits(news_context.get('verified_high_count', 0))}",
        "━━━━━━━━━━━━━━",
    ]

    for index, item in enumerate(items, start=1):
        title = _display_title_fa(item)
        source = _publisher_fa(item)
        summary = _display_summary_fa(item)
        entity = _LABELS["entity"].get(item.get("entity"), "بازار رمزارز")
        category = _LABELS["category"].get(item.get("category"), "سایر")
        severity = _LABELS["severity"].get(item.get("severity"), "نامشخص")
        sentiment = _LABELS["sentiment"].get(item.get("sentiment"), "نامشخص")
        verification = _LABELS["verification"].get(item.get("verification"), "نامشخص")

        lines.extend([
            f"{_fa_digits(index)}) {title}",
            f"موضوع: {entity} | دسته: {category} | اهمیت: {severity}",
            f"برچسب احساس خبر: {sentiment} | اعتبار: {verification}",
            f"ناشر: {source} | انتشار: {_published_at(item)}",
            "خلاصهٔ خبر: " + summary,
            "برداشت محتاطانه: " + _impact_note(item, asset_display),
        ])
        url = str(item.get("url") or "").strip()
        if urlparse(url).scheme == "https" and urlparse(url).netloc:
            lines.append("لینک منبع: " + url)
        lines.append("━━━━━━━━━━━━━━")

    lines.extend([
        "محدودیت داده: این نسخه متن کامل صفحه خبر را واکشی نمی‌کند؛ خلاصه‌ها از فید RSS ناشر هستند.",
        "برچسب‌های اهمیت و جهت خبر، طبقه‌بندی خودکارند و تأیید مستقل اثر قیمتی محسوب نمی‌شوند.",
        "این بولتن به‌تنهایی سیگنال ورود/خروج نیست و هیچ شرطی از موتور معاملاتی را تغییر نمی‌دهد.",
    ])
    return "\n".join(lines)


def build_news_ai_payload(news_context: dict[str, Any], items: list[dict[str, Any]]) -> str:
    """Serialize only the relevant news evidence for a language-model synthesis."""
    payload = {
        "items": [
            {
                "reported_title": _clean(item.get("title"), 220),
                "rss_excerpt": _clean(item.get("summary"), 900),
                "asset_context": _LABELS["entity"].get(item.get("entity"), "بازار رمزارز"),
                "topic": _LABELS["category"].get(item.get("category"), "سایر"),
            }
            for item in items
        ],
        "evidence_limit": (
            "Only publisher headlines and RSS excerpts are available; the full article text was not fetched."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def format_news_sources(items: list[dict[str, Any]]) -> str:
    """Append deterministic source links so the generated summary cannot invent URLs."""
    lines = ["منابع و لینک خبرهای استفاده‌شده:"]
    for item in items:
        source = _publisher_fa(item)
        title = _display_title_fa(item)
        url = str(item.get("url") or "").strip()
        if urlparse(url).scheme == "https" and urlparse(url).netloc:
            lines.append(f"• {source} — {title}\n  {url}")
        else:
            lines.append(f"• {source} — {title}")
    return "\n".join(lines)
