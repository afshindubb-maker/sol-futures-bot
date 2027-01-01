"""Deterministic Persian rendering and language-quality checks for the AI panel.

This module is presentation-only. It never changes market calculations, scoring,
entry gates, shadow records, or order behavior.
"""
import math
import re
import unicodedata


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.'-]*")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PERSIAN_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_KNOWN_LATIN = {
    "sol", "solana", "btc", "bitcoin", "usdt", "rsi", "ema", "macd",
    "vwap", "adx", "dmi", "oi", "cvd", "ict", "smc", "lit", "nds",
    "atr", "fvg", "bos", "choch", "ob", "vsa", "ai", "freeai",
    "toobit", "tradingview", "chatgpt", "coinbase", "binance", "bybit",
    "openmarket", "weblines", "reuters", "coindesk", "cointelegraph", "theblock",
    "decrypt", "yahoo", "finance", "google", "m", "h", "true", "false",
    "null", "unknown", "none", "not", "applicable",
}
_KNOWN_FIELDS = {
    "final_direction", "technical_direction", "base_direction", "market_bias",
    "long_score", "short_score", "rsi_5m", "volume_confirmed",
    "volume_ratio_5m", "vwap_distance_pct", "vwap_position", "adx_5m",
    "adx_15m", "oi_change_base_pct", "oi_change_sol_pct", "oi_change_usd_pct", "oi_interval_bias",
    "cvd_net_delta_pct", "cvd_direction", "long_confirmation",
    "short_confirmation", "news_bias", "news_verified_bias",
    "verified_news_bias", "news_highest_severity", "news_block_entry",
    "news_block_reason", "signal_confluence", "confluence_block_entry",
    "not_applicable", "wait_volume", "no_trade",
}
_DIRECTION_LABELS = {
    "NO TRADE": "عدم ورود (NO TRADE)",
    "NO_TRADE": "عدم ورود (NO TRADE)",
    "LONG": "لانگ (LONG)",
    "SHORT": "شورت (SHORT)",
    "WAIT_VOLUME": "انتظار برای تأیید حجم (WAIT_VOLUME)",
    "WAIT_ADX": "انتظار برای تأیید قدرت روند (WAIT_ADX)",
    "WAIT_DMI": "انتظار برای تأیید جهت روند (WAIT_DMI)",
    "WAIT_OI_CVD": "انتظار برای تأیید OI و CVD (WAIT_OI_CVD)",
    "WAIT_VWAP": "انتظار برای تأیید VWAP (WAIT_VWAP)",
    "DATA_UNAVAILABLE": "دادهٔ کافی در دسترس نیست (DATA_UNAVAILABLE)",
}
_BIAS_LABELS = {
    "NEUTRAL": "خنثی (NEUTRAL)",
    "BULLISH": "مثبت (BULLISH)",
    "BEARISH": "منفی (BEARISH)",
    "LONG": "مایل به صعود (LONG)",
    "SHORT": "مایل به نزول (SHORT)",
}
_OI_LABELS = {
    "MORE_FALLING": "کاهش بیشتر (MORE_FALLING)",
    "MORE_RISING": "افزایش بیشتر (MORE_RISING)",
    "FALLING": "کاهشی (FALLING)",
    "RISING": "افزایشی (RISING)",
    "STABLE": "باثبات (STABLE)",
    "UNKNOWN": "نامشخص (UNKNOWN)",
}
_CVD_LABELS = {
    "SELL_DOMINANT": "غلبهٔ فروش (SELL_DOMINANT)",
    "BUY_DOMINANT": "غلبهٔ خرید (BUY_DOMINANT)",
    "BALANCED": "متعادل (BALANCED)",
    "UNKNOWN": "نامشخص (UNKNOWN)",
}
_SEVERITY_LABELS = {
    "LOW": "کم (LOW)",
    "MEDIUM": "متوسط (MEDIUM)",
    "HIGH": "زیاد (HIGH)",
    "CRITICAL": "بحرانی (CRITICAL)",
}


def inspect_persian_output(value):
    """Return whether a Persian answer contains foreign-script or stray English text."""
    text = str(value or "")
    if not _PERSIAN_RE.search(text):
        return {
            "is_corrupted": True,
            "foreign_script": False,
            "unexpected_tokens": [],
        }

    cleaned = _URL_RE.sub(" ", text)
    foreign_script = False
    for char in cleaned:
        if not unicodedata.category(char).startswith("L"):
            continue
        codepoint = ord(char)
        if codepoint < 128:
            continue
        if (
            0x0600 <= codepoint <= 0x06FF
            or 0x0750 <= codepoint <= 0x077F
            or 0x08A0 <= codepoint <= 0x08FF
            or 0xFB50 <= codepoint <= 0xFDFF
            or 0xFE70 <= codepoint <= 0xFEFF
        ):
            continue
        foreign_script = True
        break

    unexpected = []
    for token in _TOKEN_RE.findall(cleaned):
        folded = token.casefold()
        if (
            folded in _KNOWN_LATIN
            or folded in _KNOWN_FIELDS
            or token.isupper()
        ):
            continue
        unexpected.append(token)

    return {
        "is_corrupted": bool(foreign_script or unexpected),
        "foreign_script": foreign_script,
        "unexpected_tokens": sorted(set(unexpected), key=str.casefold),
    }


def _fa_digits(value):
    return str(value).translate(str.maketrans(
        "0123456789.-%",
        "۰۱۲۳۴۵۶۷۸۹٫−٪",
    ))


def _number(value, digits=None):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if digits is None:
        rendered = f"{number:.8f}".rstrip("0").rstrip(".")
    else:
        rendered = f"{number:.{digits}f}"
    return _fa_digits(rendered)


def _score(value):
    if value is None:
        return None
    try:
        return _fa_digits(int(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _enum(value, mapping):
    if value is None or value == "":
        return "نامشخص"
    raw = str(value).strip()
    return mapping.get(raw.upper(), raw)


def _yes_no(value):
    if value is True:
        return "بله"
    if value is False:
        return "خیر"
    return "نامشخص"


def format_ai_market_snapshot(context, asset_display="SOL"):
    """Build a factual, Persian-only market snapshot from the already-sanitized AI context."""
    if not isinstance(context, dict):
        return "📊 خلاصهٔ داده‌های ربات\nدادهٔ آخرین تحلیل در دسترس نیست."

    analysis = context.get("latest_analysis")
    if not isinstance(analysis, dict) or not analysis:
        return "📊 خلاصهٔ داده‌های ربات\nدادهٔ آخرین تحلیل در دسترس نیست."

    lines = ["📊 خلاصهٔ داده‌های ثبت‌شدهٔ ربات"]
    price = _number(analysis.get("price"), 4)
    if price is not None:
        lines.append(f"قیمت ثبت‌شده: {price} USDT")

    daily_guard_status = analysis.get("daily_guard_status")
    if daily_guard_status == "PROFIT_TARGET_REACHED":
        lines.append("قفل روزانه: هدف سود ۲۴ ساعته محقق شده و ربات ورود جدید را متوقف کرده است.")
    elif daily_guard_status == "LOSS_LIMIT_REACHED":
        lines.append("قفل روزانه: حد زیان ۲۴ ساعته رد شده و ربات ورود جدید را متوقف کرده است.")

    daily_performance = analysis.get("daily_performance")
    if isinstance(daily_performance, dict):
        daily_status = daily_performance.get("status")
        if daily_status == "READY":
            try:
                change = float(daily_performance.get("change_24h_usdt"))
                if not math.isfinite(change):
                    change = None
            except (TypeError, ValueError, OverflowError):
                change = None
            try:
                target = float(daily_performance.get("target_usdt"))
                if not math.isfinite(target):
                    target = None
            except (TypeError, ValueError, OverflowError):
                target = None
            if change is not None:
                lines.append(
                    "تغییر موجودی کیف پول در ۲۴ ساعت: "
                    + _fa_digits(f"{change:+.2f}") + " USDT"
                )
            if target is not None:
                lines.append(
                    "هدف سنجش ۲۴ ساعته: " + _fa_digits(f"{target:.2f}") + " USDT"
                )
        elif daily_status == "BASELINE_STALE":
            lines.append("سود/زیان ۲۴ ساعته: خط مبنای موجودی قدیمی است و عدد معتبر نداریم.")
        elif daily_status == "COLLECTING_24H_BASELINE":
            lines.append("سود/زیان ۲۴ ساعته: هنوز ۲۴ ساعت دادهٔ پیوسته جمع نشده است.")
        elif daily_status == "NOT_CONFIGURED":
            lines.append("مرکب‌سازی خودکار: دسترسی فقط‌خواندنی موجودی Toobit تنظیم نشده است.")
        elif daily_status == "ERROR":
            lines.append("سود/زیان ۲۴ ساعته: دریافت موجودی ناموفق بوده و محاسبه معتبر نیست.")

    for key, label in (
        ("final_direction", "جهت نهایی ربات"),
        ("technical_direction", "جهت تکنیکال"),
        ("base_direction", "جهت پایه"),
    ):
        if key in analysis:
            lines.append(f"{label}: {_enum(analysis.get(key), _DIRECTION_LABELS)}")

    if "market_bias" in analysis:
        lines.append(f"تمایل کلی بازار: {_enum(analysis.get('market_bias'), _BIAS_LABELS)}")

    long_score = _score(analysis.get("long_score"))
    short_score = _score(analysis.get("short_score"))
    if long_score is not None or short_score is not None:
        lines.append(
            "امتیازهای تکنیکال: "
            f"لانگ {long_score if long_score is not None else 'ناموجود'}، "
            f"شورت {short_score if short_score is not None else 'ناموجود'}"
        )

    rsi = _number(analysis.get("rsi_5m"), 2)
    if rsi is not None:
        lines.append(f"RSI پنج‌دقیقه: {rsi}")

    adx_5m = _number(analysis.get("adx_5m"), 2)
    adx_15m = _number(analysis.get("adx_15m"), 2)
    if adx_5m is not None or adx_15m is not None:
        lines.append(
            "ADX: "
            f"۵ دقیقه {adx_5m if adx_5m is not None else 'ناموجود'}، "
            f"۱۵ دقیقه {adx_15m if adx_15m is not None else 'ناموجود'}"
        )

    vwap = _number(analysis.get("vwap"), 4)
    vwap_distance = _number(analysis.get("vwap_distance_pct"), 3)
    vwap_position = str(analysis.get("vwap_position") or "").upper()
    if vwap is not None:
        lines.append(f"VWAP: {vwap} USDT")
    if vwap_position == "ABOVE":
        lines.append("موقعیت قیمت: قیمت بالاتر از VWAP است.")
    elif vwap_position == "BELOW":
        lines.append("موقعیت قیمت: قیمت پایین‌تر از VWAP است.")
    elif vwap_position:
        lines.append(f"موقعیت قیمت نسبت به VWAP: {vwap_position}")
    if vwap_distance is not None:
        lines.append(f"فاصله از VWAP: {vwap_distance}٪")

    volume_ratio = _number(analysis.get("volume_ratio_5m"), 2)
    if volume_ratio is not None:
        lines.append(f"نسبت حجم پنج‌دقیقه: {volume_ratio} برابر میانگین")
    if "volume_confirmed" in analysis:
        lines.append(
            f"تأیید حجم: {_yes_no(analysis.get('volume_confirmed'))}"
            + ("؛ حجم هنوز تأیید نشده است." if analysis.get("volume_confirmed") is False else "")
        )

    oi_raw = analysis.get("oi_change_base_pct", analysis.get("oi_change_sol_pct"))
    oi_change = _number(oi_raw, 3)
    try:
        oi_change_is_negative = float(oi_raw) < 0
    except (TypeError, ValueError, OverflowError):
        oi_change_is_negative = False
    if oi_change is not None:
        lines.append(f"تغییر خالص OI {asset_display} در کل بازه: {oi_change}٪")
    oi_bias = analysis.get("oi_interval_bias")
    oi_rising = _score(analysis.get("oi_rising_intervals"))
    oi_falling = _score(analysis.get("oi_falling_intervals"))
    if oi_bias is not None:
        lines.append(
            f"جهت غالب بازه‌های OI: {_enum(oi_bias, _OI_LABELS)}"
        )
    if oi_rising is not None and oi_falling is not None:
        lines.append(
            f"تعداد بازه‌های افزایشی/کاهشی OI: {oi_rising} / {oi_falling}"
        )
    if (
        oi_change is not None
        and oi_bias == "MORE_FALLING"
        and oi_rising is not None
        and oi_falling is not None
        and oi_falling > oi_rising
    ):
        lines.append(
            "توضیح OI: تغییر خالص ابتدا تا انتهای کل بازه مثبت است، "
            "اما تعداد بازه‌های کاهشی بیشتر بوده؛ این دو سنجه متفاوت‌اند و تناقض ندارند."
        )
    elif (
        oi_change is not None
        and oi_change_is_negative
        and oi_bias == "MORE_RISING"
        and oi_rising is not None
        and oi_falling is not None
        and oi_rising > oi_falling
    ):
        lines.append(
            "توضیح OI: تعداد بازه‌های افزایشی بیشتر بوده، اما تغییر خالص OI در کل بازه منفی است؛ "
            "این دو فیلد دو خلاصهٔ متفاوت از داده‌ها هستند و MORE_RISING به‌تنهایی به معنی افزایش خالص OI نیست."
        )

    cvd_change = _number(analysis.get("cvd_net_delta_pct"), 3)
    if cvd_change is not None:
        lines.append(f"تغییر خالص CVD: {cvd_change}٪")
    if analysis.get("cvd_direction") is not None:
        lines.append(
            f"جهت CVD: {_enum(analysis.get('cvd_direction'), _CVD_LABELS)}"
        )
    cvd_positive = _score(analysis.get("cvd_positive_intervals"))
    cvd_negative = _score(analysis.get("cvd_negative_intervals"))
    if cvd_positive is not None and cvd_negative is not None:
        lines.append(
            f"تعداد بازه‌های مثبت/منفی CVD: {cvd_positive} / {cvd_negative}"
        )

    if context.get("news_bias") is not None:
        lines.append(f"تمایل کلی خبرها: {_enum(context.get('news_bias'), _BIAS_LABELS)}")
    if context.get("verified_news_bias") is not None:
        lines.append(
            "تمایل خبرهای تأییدشده: "
            f"{_enum(context.get('verified_news_bias'), _BIAS_LABELS)}"
        )
    if analysis.get("news_highest_severity") is not None:
        lines.append(
            "شدت بالاترین خبر: "
            f"{_enum(analysis.get('news_highest_severity'), _SEVERITY_LABELS)}"
        )

    lines.append("")
    lines.append("فیلترها و تأییدیه‌های بررسی‌شده:")
    filter_lines = []

    long_score = _score(analysis.get("long_score"))
    short_score = _score(analysis.get("short_score"))
    min_score = _score(analysis.get("min_directional_score"))
    try:
        max_score_raw = max(
            int(analysis.get("long_score")),
            int(analysis.get("short_score")),
        )
    except (TypeError, ValueError, OverflowError):
        max_score_raw = None
    if min_score is not None and max_score_raw is not None and max_score_raw < int(analysis["min_directional_score"]):
        filter_lines.append(
            f"حد امتیاز لازم برای تشکیل جهت معاملاتی {min_score} از ۵ است؛ "
            f"بیشترین امتیاز فعلی { _fa_digits(max_score_raw) } است، پس هنوز نامزد لانگ یا شورت شکل نگرفته."
        )

    if analysis.get("volume_confirmed") is False:
        filter_lines.append("تأیید حجم انجام نشده است.")
    elif analysis.get("volume_confirmed") is True:
        filter_lines.append("تأیید حجم انجام شده است.")

    for timeframe, label in (("5m", "پنج‌دقیقه"), ("15m", "پانزده‌دقیقه")):
        status_key = f"trend_strength_{timeframe}_ok"
        adx = _number(analysis.get(f"adx_{timeframe}"), 2)
        minimum = _number(analysis.get(f"min_adx_{timeframe}"), 2)
        if analysis.get(status_key) is False:
            filter_lines.append(
                f"قدرت روند در تایم‌فریم {label} تأیید نشده است "
                f"(ADX {adx if adx is not None else 'ناموجود'}؛ حداقل لازم {minimum if minimum is not None else 'ناموجود'})."
            )
        elif analysis.get(status_key) is True:
            filter_lines.append(f"قدرت روند در تایم‌فریم {label} تأیید شده است.")

    for side, fa_label in (("long", "لانگ"), ("short", "شورت")):
        for timeframe, fa_timeframe in (("5m", "پنج‌دقیقه"), ("15m", "پانزده‌دقیقه")):
            key = f"{side}_dmi_{timeframe}_ok"
            if analysis.get(key) is False:
                filter_lines.append(
                    f"تأیید جهت DMI برای {fa_label} در تایم‌فریم {fa_timeframe} انجام نشده است."
                )
            elif analysis.get(key) is True:
                filter_lines.append(
                    f"تأیید جهت DMI برای {fa_label} در تایم‌فریم {fa_timeframe} انجام شده است."
                )

    if analysis.get("confirmation_available") is False:
        filter_lines.append("دادهٔ تأیید ترکیبی OI/CVD در دسترس نیست.")
    elif analysis.get("confirmation_available") is True:
        for side, fa_label in (("long", "لانگ"), ("short", "شورت")):
            oi_ok = analysis.get(f"{side}_oi_ok")
            cvd_ok = analysis.get(f"{side}_cvd_ok")
            combined_ok = analysis.get(f"{side}_confirmation")
            if combined_ok is False:
                reasons = []
                if oi_ok is False:
                    reasons.append("OI")
                if cvd_ok is False:
                    reasons.append("CVD")
                if reasons:
                    reason_text = " و ".join(reasons)
                    filter_lines.append(
                        f"تأیید ترکیبی OI/CVD برای {fa_label} کامل نیست؛ "
                        f"بخش تأییدنشده: {reason_text}."
                    )
                else:
                    filter_lines.append(
                        f"تأیید ترکیبی OI/CVD برای {fa_label} کامل نیست."
                    )
            elif combined_ok is True:
                filter_lines.append(
                    f"تأیید ترکیبی OI/CVD برای {fa_label} انجام شده است."
                )

    if filter_lines:
        lines.extend(f"• {item}" for item in filter_lines)
    else:
        lines.append("در فیلترهای موجود، مورد تأییدنشده‌ای ثبت نشده است.")

    lines.append("")
    lines.append("وضعیت موانع ورود:")
    blocker_fields_present = False
    if "news_block_entry" in analysis:
        blocker_fields_present = True
        if analysis.get("news_block_entry") is True:
            lines.append("• مانع خبری برای جهت تکنیکال فعلی فعال شده است.")
        elif analysis.get("news_block_entry") is False:
            lines.append(
                "• مانع خبری در مسیر ورود فعلی فعال نشده است؛ "
                "این به معنی خنثی بودن احساس کلی خبرها نیست."
            )
    if "confluence_block_entry" in analysis:
        blocker_fields_present = True
        if analysis.get("confluence_block_entry") is True:
            lines.append("• مانع هم‌گرایی فعال است.")
        elif analysis.get("confluence_block_entry") is False:
            lines.append("• مانع هم‌گرایی فعال نیست.")

    confluence = analysis.get("signal_confluence")
    if isinstance(confluence, dict):
        status = str(confluence.get("status") or "").upper()
        if status == "NOT_APPLICABLE":
            lines.append(
                "• وضعیت هم‌گرایی NOT_APPLICABLE است؛ این برچسب به‌تنهایی به معنی مانع ورود نیست."
            )
        elif status:
            lines.append(f"• وضعیت هم‌گرایی: {status}")
    if not blocker_fields_present:
        lines.append("وضعیت فیلترهای مسدودکننده در داده‌های موجود ثبت نشده است.")

    lines.append("")
    final_direction = analysis.get("final_direction")
    if final_direction:
        lines.append(
            "نتیجهٔ ثبت‌شده: "
            f"{_enum(final_direction, _DIRECTION_LABELS)}"
        )
    lines.append(
        "این متن خلاصهٔ فیلدهای ثبت‌شده است؛ هیچ فیلتر یا شرط معاملاتی را تغییر نمی‌دهد "
        "و ربات سفارش واقعی اجرا نمی‌کند."
    )
    return "\n".join(lines)
