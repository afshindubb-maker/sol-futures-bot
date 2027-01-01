"""Counterfactual, research-only comparisons for SOL Shadow CSV samples.

This module never changes the live entry rules and never submits orders.
It evaluates only the first observation in each same-direction Shadow wave.
"""
import csv
import math
import os
from datetime import datetime, timezone


WAVE_GAP_SECONDS = 10 * 60
DEFAULT_COST_PCT = 0.10
HORIZONS = (15, 30, 60)

VARIANTS = (
    {
        "key": "current",
        "name": "قواعد فعلی",
        "score_min": 4,
        "volume_mode": "flag",
        "adx_min": 18.0,
    },
    {
        "key": "score_3",
        "name": "فقط امتیاز حداقل ۳",
        "score_min": 3,
        "volume_mode": "flag",
        "adx_min": 18.0,
    },
    {
        "key": "volume_1_0",
        "name": "فقط حجم حداقل ۱٫۰ برابر میانگین",
        "score_min": 4,
        "volume_mode": "ratio",
        "adx_min": 18.0,
    },
    {
        "key": "adx_15",
        "name": "فقط ADX حداقل ۱۵",
        "score_min": 4,
        "volume_mode": "flag",
        "adx_min": 15.0,
    },
    {
        "key": "combined",
        "name": "ترکیبی: امتیاز ۳ + حجم ۱٫۰ + ADX ۱۵",
        "score_min": 3,
        "volume_mode": "ratio",
        "adx_min": 15.0,
    },
)


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _flag(value):
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {
        "1", "true", "yes", "y", "on", "ok",
    }


def _utc_timestamp(value):
    try:
        text = str(value).strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def group_shadow_waves(rows, max_gap_seconds=WAVE_GAP_SECONDS):
    """Group LONG and SHORT candidates on independent ten-minute timelines.

    An opposite-direction candidate must not split an otherwise continuous
    wave. Only the time since the previous candidate of the SAME direction
    determines whether that direction starts a new wave.
    """
    try:
        max_gap_seconds = float(max_gap_seconds)
    except (TypeError, ValueError):
        max_gap_seconds = WAVE_GAP_SECONDS
    if not math.isfinite(max_gap_seconds) or max_gap_seconds < 0:
        max_gap_seconds = WAVE_GAP_SECONDS

    ordered = []
    for index, row in enumerate(rows):
        stamp = _utc_timestamp(row.get("candle_close_time_utc"))
        direction = str(row.get("direction") or "").strip().upper()
        if stamp is None or direction not in {"LONG", "SHORT"}:
            continue
        ordered.append((stamp, index, direction, row))

    # Each direction has its own previous timestamp and active wave.
    active_by_direction = {}
    groups = []
    for stamp, _, direction, row in sorted(
        ordered, key=lambda item: (item[0], item[1])
    ):
        active = active_by_direction.get(direction)
        if active is None or stamp - active[0] > max_gap_seconds:
            group = [row]
            groups.append(group)
        else:
            group = active[1]
            group.append(row)
        active_by_direction[direction] = (stamp, group)

    return groups



def group_directional_confirmation_episodes(rows, max_gap_seconds=5 * 60):
    """Group uninterrupted same-direction runs with both DMI and CVD confirmed.

    OI is deliberately excluded: these are directional DMI+CVD pressure
    episodes, not the full OI+CVD entry confirmation. A false or unavailable
    directional check or a missing 5-minute sample closes that direction's current episode. Opposite-side
    candidates use an independent timeline and cannot split it.
    """
    try:
        max_gap_seconds = float(max_gap_seconds)
    except (TypeError, ValueError):
        max_gap_seconds = WAVE_GAP_SECONDS
    if not math.isfinite(max_gap_seconds) or max_gap_seconds < 0:
        max_gap_seconds = WAVE_GAP_SECONDS

    ordered = []
    for index, row in enumerate(rows):
        stamp = _utc_timestamp(row.get("candle_close_time_utc"))
        direction = str(row.get("direction") or "").strip().upper()
        if stamp is None or direction not in {"LONG", "SHORT"}:
            continue
        ordered.append((stamp, index, direction, row))

    active_by_direction = {}
    episodes = []
    for stamp, _, direction, row in sorted(
        ordered, key=lambda item: (item[0], item[1])
    ):
        suffix = direction.lower()
        dmi_ok = _flag(row.get(f"{suffix}_dmi_ok"))
        cvd_ok = _flag(row.get(f"{suffix}_cvd_ok"))
        if not (dmi_ok and cvd_ok):
            active_by_direction.pop(direction, None)
            continue

        active = active_by_direction.get(direction)
        if active is None or stamp - active[0] > max_gap_seconds:
            episode = [row]
            episodes.append(episode)
        else:
            episode = active[1]
            episode.append(row)
        active_by_direction[direction] = (stamp, episode)

    return episodes

def _wave_anchors(rows):
    """Return one first-sample representative for every directional wave."""
    return [group[0] for group in group_shadow_waves(rows)]


def _passes_variant(row, variant):
    direction = str(row.get("direction") or "").strip().upper()
    if direction not in {"LONG", "SHORT"}:
        return False

    long_score = _number(row.get("long_score"))
    short_score = _number(row.get("short_score"))
    if long_score is None or short_score is None:
        return False
    score, other_score = (
        (long_score, short_score) if direction == "LONG"
        else (short_score, long_score)
    )
    if score < variant["score_min"] or score <= other_score:
        return False

    if variant["volume_mode"] == "flag":
        if not _flag(row.get("volume_ok")):
            return False
    else:
        volume_ratio = _number(row.get("volume_ratio"))
        if volume_ratio is None or volume_ratio < 1.0:
            return False

    expected_vwap = "ABOVE" if direction == "LONG" else "BELOW"
    if str(row.get("vwap_position") or "").strip().upper() != expected_vwap:
        return False

    adx_5m = _number(row.get("adx_5m"))
    adx_15m = _number(row.get("adx_15m"))
    if (
        adx_5m is None
        or adx_15m is None
        or adx_5m < variant["adx_min"]
        or adx_15m < variant["adx_min"]
    ):
        return False

    dmi_key = "long_dmi_ok" if direction == "LONG" else "short_dmi_ok"
    confirmation_key = (
        "long_confirmation" if direction == "LONG" else "short_confirmation"
    )
    if not _flag(row.get(dmi_key)):
        return False
    if not _flag(row.get("confirmation_available")):
        return False
    if not _flag(row.get(confirmation_key)):
        return False

    return True


def _net_return(row, horizon, default_cost_pct):
    raw_net = _number(row.get(f"return_{horizon}m_net_pct"))
    if raw_net is not None:
        return raw_net

    gross = _number(row.get(f"return_{horizon}m_pct"))
    if gross is None:
        return None
    cost = _number(row.get("estimated_round_trip_cost_pct"))
    if cost is None:
        cost = default_cost_pct
    return gross - max(0.0, cost)


def _summarize_wave_cohort(cohort, default_cost_pct):
    """Summarize completed outcomes for an already selected set of wave anchors."""
    horizons = {}
    for horizon in HORIZONS:
        gross_values = []
        net_values = []
        for row in cohort:
            outcome = str(
                row.get(f"outcome_{horizon}m") or ""
            ).strip().upper()
            if outcome not in {"POSITIVE", "NEGATIVE", "FLAT"}:
                continue

            net_value = _net_return(row, horizon, default_cost_pct)
            if net_value is None:
                continue
            net_values.append(net_value)

            gross_value = _number(row.get(f"return_{horizon}m_pct"))
            if gross_value is not None:
                gross_values.append(gross_value)

        positive = sum(value > 0 for value in net_values)
        negative = sum(value < 0 for value in net_values)
        flat = len(net_values) - positive - negative
        horizons[f"{horizon}m"] = {
            "completed": len(net_values),
            "pending": len(cohort) - len(net_values),
            "positive": positive,
            "negative": negative,
            "flat": flat,
            "average_gross_pct": (
                sum(gross_values) / len(gross_values)
                if gross_values else None
            ),
            "average_net_pct": (
                sum(net_values) / len(net_values)
                if net_values else None
            ),
        }
    return horizons


def _analyze_blocker_cohorts(anchors, default_cost_pct):
    """Measure wave outcomes by first blocker and separately by direction."""
    cohorts = {}
    for row in anchors:
        label = str(row.get("entry_gate_blocker") or "").strip() or "نامشخص"
        cohorts.setdefault(label, []).append(row)

    reports = []
    ordered = sorted(cohorts.items(), key=lambda item: (-len(item[1]), item[0]))
    for label, cohort in ordered:
        directions = {
            "long": sum(
                str(row.get("direction") or "").strip().upper() == "LONG"
                for row in cohort
            ),
            "short": sum(
                str(row.get("direction") or "").strip().upper() == "SHORT"
                for row in cohort
            ),
        }
        by_direction = {}
        for direction in ("LONG", "SHORT"):
            directional_rows = [
                row for row in cohort
                if str(row.get("direction") or "").strip().upper() == direction
            ]
            by_direction[direction] = {
                "waves": len(directional_rows),
                "horizons": _summarize_wave_cohort(
                    directional_rows, default_cost_pct
                ),
            }

        reports.append({
            "blocker": label,
            "waves": len(cohort),
            "directions": directions,
            "horizons": _summarize_wave_cohort(cohort, default_cost_pct),
            "by_direction": by_direction,
        })
    return reports


def analyze_shadow_variants(rows, default_cost_pct=DEFAULT_COST_PCT):
    """Return a structured comparison; source rows are never modified."""
    safe_cost = _number(default_cost_pct)
    if safe_cost is None or safe_cost < 0:
        safe_cost = DEFAULT_COST_PCT

    anchors = _wave_anchors(rows)
    reports = []
    for variant in VARIANTS:
        selected = [
            row for row in anchors if _passes_variant(row, variant)
        ]
        horizons = {}
        for horizon in HORIZONS:
            returns = []
            for row in selected:
                outcome = str(row.get(f"outcome_{horizon}m") or "").strip().upper()
                if outcome not in {"POSITIVE", "NEGATIVE", "FLAT"}:
                    continue
                value = _net_return(row, horizon, safe_cost)
                if value is not None:
                    returns.append(value)

            positive = sum(value > 0 for value in returns)
            negative = sum(value < 0 for value in returns)
            flat = len(returns) - positive - negative
            horizons[f"{horizon}m"] = {
                "completed": len(returns),
                "positive": positive,
                "negative": negative,
                "flat": flat,
                "win_rate_pct": (
                    positive / len(returns) * 100.0 if returns else None
                ),
                "average_net_pct": (
                    sum(returns) / len(returns) if returns else None
                ),
            }

        reports.append({
            "key": variant["key"],
            "name": variant["name"],
            "passed_waves": len(selected),
            "horizons": horizons,
        })

    return {
        "raw_rows": len(rows),
        "independent_waves": len(anchors),
        "default_cost_pct": safe_cost,
        "variants": reports,
        "blocker_breakdown": _analyze_blocker_cohorts(anchors, safe_cost),
    }


def format_shadow_experiment_report(analysis):
    if not analysis["raw_rows"] or not analysis["independent_waves"]:
        return (
            "هنوز دادهٔ معتبر Shadow برای مقایسه وجود ندارد. "
            "ابتدا چند نمونهٔ Shadow با زمان بسته‌شدن کندل ثبت کن."
        )

    lines = [
        "🧪 مقایسهٔ آزمایشی فیلترهای Shadow",
        "━━━━━━━━━━━━━━",
        (
            f"رکورد خام: {analysis['raw_rows']} | "
            f"خوشهٔ موجی: {analysis['independent_waves']}"
        ),
        "در هر خوشه فقط اولین نامزد شمرده می‌شود؛ این خوشه‌بندی به‌تنهایی استقلال آماری کامل را تضمین نمی‌کند.",
        (
            "همهٔ نسخه‌ها به‌جز شرطی که آزمایش می‌شود، "
            "VWAP، DMI و تأیید جهت‌دار OI+CVD را حفظ می‌کنند."
        ),
        (
            f"هزینهٔ جایگزین برای رکوردهای فاقد هزینهٔ ذخیره‌شده: "
            f"{analysis['default_cost_pct']:.3f}%"
        ),
        "━━━━━━━━━━━━━━",
    ]

    for variant in analysis["variants"]:
        lines.append(
            f"🔹 {variant['name']} — عبور از فیلتر: "
            f"{variant['passed_waves']} از {analysis['independent_waves']} خوشه"
        )
        for horizon in HORIZONS:
            stats = variant["horizons"][f"{horizon}m"]
            if not stats["completed"]:
                lines.append(f"  {horizon}m: نتیجهٔ کاملِ قابل‌محاسبه ندارد.")
                continue
            average = stats["average_net_pct"]
            win_rate = stats["win_rate_pct"]
            lines.append(
                f"  {horizon}m: مثبت خالص {stats['positive']}/"
                f"{stats['completed']} ({win_rate:.1f}%) | "
                f"میانگین خالص {average:+.3f}%"
            )
        lines.append("")

    blocker_reports = analysis.get("blocker_breakdown", [])
    if blocker_reports:
        lines.extend([
            "🔎 عملکرد خوشه‌های موجی بر اساس علت رد موتور اصلی:",
            "هر خوشه فقط یک‌بار شمرده شده؛ مثبت/منفی بر اساس بازده خالص است.",
        ])
        for blocker in blocker_reports:
            directions = blocker["directions"]
            lines.append(
                f"• {blocker['blocker']}: {blocker['waves']} خوشه "
                f"(لانگ {directions['long']} | شورت {directions['short']})"
            )
            for horizon in HORIZONS:
                stats = blocker["horizons"][f"{horizon}m"]
                gross = stats["average_gross_pct"]
                net = stats["average_net_pct"]
                if stats["completed"]:
                    gross_text = (
                        f"{gross:+.3f}%" if gross is not None else "ناموجود"
                    )
                    net_text = (
                        f"{net:+.3f}%" if net is not None else "ناموجود"
                    )
                    lines.append(
                        f"  {horizon}m: تکمیل {stats['completed']} | "
                        f"مثبت/منفی/خنثی {stats['positive']}/"
                        f"{stats['negative']}/{stats['flat']} | "
                        f"خام {gross_text} | خالص {net_text} | "
                        f"در انتظار {stats['pending']}"
                    )
                else:
                    lines.append(
                        f"  {horizon}m: تکمیل 0 | در انتظار {stats['pending']}"
                    )

            for direction, direction_label in (("LONG", "لانگ"), ("SHORT", "شورت")):
                directional = blocker["by_direction"][direction]
                if not directional["waves"]:
                    continue
                lines.append(
                    f"  ↳ {direction_label}: {directional['waves']} خوشه"
                )
                for horizon in HORIZONS:
                    stats = directional["horizons"][f"{horizon}m"]
                    if stats["completed"]:
                        net = stats["average_net_pct"]
                        net_text = f"{net:+.3f}%" if net is not None else "ناموجود"
                        lines.append(
                            f"    {horizon}m: مثبت {stats['positive']}/"
                            f"{stats['completed']} | میانگین خالص {net_text} | "
                            f"در انتظار {stats['pending']}"
                        )
                    else:
                        lines.append(
                            f"    {horizon}m: تکمیل 0 | در انتظار {stats['pending']}"
                        )
        lines.append("")

    lines.extend([
        "━━━━━━━━━━━━━━",
        (
            "محدودیت مهم: این آزمون فقط روی نامزدهایی انجام می‌شود که از قبل "
            "به‌دلیل هم‌جهتی فشار DMI و CVD وارد Shadow شده‌اند؛ بنابراین "
            "نمایندهٔ تمام وضعیت‌های بازار نیست."
        ),
        (
            "نتایج خلاف‌واقع و پژوهشی‌اند؛ سودآوری، اجرای سفارش، کارمزد و "
            "لغزش واقعی را اثبات نمی‌کنند."
        ),
        (
            "هیچ فیلتر اصلی تغییر نکرده و این گزارش هیچ سفارش واقعی یا "
            "آزمایشی ارسال نمی‌کند."
        ),
    ])
    return "\n".join(lines)


def build_shadow_experiment_report(
    path, default_cost_pct=DEFAULT_COST_PCT
):
    """Load a Shadow CSV and return a Persian, research-only report."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return (
            "هنوز فایل Shadow ثبت نشده است. ابتدا چند تحلیل بازار اجرا کن."
        )
    with open(path, "r", newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))
    analysis = analyze_shadow_variants(rows, default_cost_pct)
    return format_shadow_experiment_report(analysis)
