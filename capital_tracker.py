"""Persistent rolling account-equity tracking for daily target visibility."""
import json
import math
import os


WINDOW_SECONDS = 24 * 60 * 60
RETENTION_SECONDS = 7 * WINDOW_SECONDS
MAX_BASELINE_AGE_SECONDS = WINDOW_SECONDS + 60 * 60


def record_equity_snapshot(
    path,
    equity_usdt,
    *,
    timestamp=None,
    target_usdt=30.0,
    loss_limit_usdt=None,
    loss_limit_pct=2.0,
    sample_interval_seconds=300,
):
    """Persist realized-wallet equity and calculate a rolling 24-hour balance delta."""
    try:
        equity = float(equity_usdt)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("equity_usdt must be a finite positive number") from error
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("equity_usdt must be a finite positive number")

    try:
        now = float(timestamp) if timestamp is not None else __import__("time").time()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timestamp must be finite") from error
    if not math.isfinite(now) or now <= 0:
        raise ValueError("timestamp must be finite and positive")

    target = float(target_usdt)
    loss_pct = float(loss_limit_pct)
    sample_interval = float(sample_interval_seconds)
    if not math.isfinite(sample_interval) or not 0 < sample_interval <= 3600:
        raise ValueError("sample_interval_seconds must be between 0 and 3600")
    fixed_loss_limit = None
    if loss_limit_usdt is not None:
        fixed_loss_limit = float(loss_limit_usdt)
        if not math.isfinite(fixed_loss_limit) or fixed_loss_limit <= 0:
            raise ValueError("loss_limit_usdt must be positive")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_usdt must be positive")
    if not math.isfinite(loss_pct) or not 0 < loss_pct <= 10:
        raise ValueError("loss_limit_pct must be greater than 0 and no more than 10")

    snapshots = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("snapshots"), list):
            snapshots = [
                item for item in payload["snapshots"]
                if isinstance(item, dict)
                and isinstance(item.get("timestamp"), (int, float))
                and isinstance(item.get("equity_usdt"), (int, float))
            ]
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        # A corrupt history must never turn into a guessed PnL figure.
        snapshots = []

    cutoff = now - RETENTION_SECONDS
    snapshots = [
        item for item in snapshots
        if cutoff <= float(item["timestamp"]) <= now
    ]
    snapshots.sort(key=lambda item: float(item["timestamp"]))
    should_persist = (
        not snapshots
        or now - float(snapshots[-1]["timestamp"]) >= sample_interval
    )
    if should_persist:
        snapshots.append({"timestamp": now, "equity_usdt": equity})
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "snapshots": snapshots}, handle, ensure_ascii=False)

    baseline_candidates = [
        item for item in snapshots
        if float(item["timestamp"]) <= now - WINDOW_SECONDS
    ]
    if not baseline_candidates:
        return {
            "status": "COLLECTING_24H_BASELINE",
            "current_equity_usdt": equity,
            "baseline_equity_usdt": None,
            "change_24h_usdt": None,
            "target_usdt": target,
            "remaining_to_target_usdt": None,
            "target_reached": False,
            "loss_limit_usdt": fixed_loss_limit if fixed_loss_limit is not None else equity * loss_pct / 100.0,
            "loss_limit_pct": loss_pct if fixed_loss_limit is None else None,
            "loss_limit_reached": False,
            "samples": len(snapshots),
            "measurement_basis": "WALLET_BALANCE_DELTA_DEPOSITS_AND_WITHDRAWALS_AFFECT_RESULT",
        }

    baseline = max(
        baseline_candidates,
        key=lambda item: float(item["timestamp"]),
    )
    baseline_age = now - float(baseline["timestamp"])
    if baseline_age > MAX_BASELINE_AGE_SECONDS:
        return {
            "status": "BASELINE_STALE",
            "current_equity_usdt": equity,
            "baseline_equity_usdt": float(baseline["equity_usdt"]),
            "baseline_age_seconds": baseline_age,
            "change_24h_usdt": None,
            "target_usdt": target,
            "remaining_to_target_usdt": None,
            "target_reached": False,
            "loss_limit_usdt": fixed_loss_limit if fixed_loss_limit is not None else float(baseline["equity_usdt"]) * loss_pct / 100.0,
            "loss_limit_pct": loss_pct if fixed_loss_limit is None else None,
            "loss_limit_reached": False,
            "samples": len(snapshots),
            "measurement_basis": "BASELINE_STALE_NO_24H_RESULT",
        }
    baseline_equity = float(baseline["equity_usdt"])
    change = equity - baseline_equity
    loss_limit = (
        fixed_loss_limit
        if fixed_loss_limit is not None
        else baseline_equity * loss_pct / 100.0
    )
    return {
        "status": "READY",
        "current_equity_usdt": equity,
        "baseline_equity_usdt": float(baseline["equity_usdt"]),
        "baseline_timestamp": float(baseline["timestamp"]),
        "change_24h_usdt": change,
        "target_usdt": target,
        "remaining_to_target_usdt": max(0.0, target - change),
        "target_reached": change >= target,
        "loss_limit_usdt": loss_limit,
        "loss_limit_pct": loss_pct if fixed_loss_limit is None else None,
        "loss_limit_reached": change <= -loss_limit,
        "samples": len(snapshots),
        "measurement_basis": "WALLET_BALANCE_DELTA_DEPOSITS_AND_WITHDRAWALS_AFFECT_RESULT",
    }


def format_daily_performance(report):
    """Return a cautious Persian rolling-24h wallet-balance status."""
    if not isinstance(report, dict):
        return "عملکرد ۲۴ ساعته: داده در دسترس نیست."
    if report.get("status") == "NOT_CONFIGURED":
        return (
            "عملکرد و مرکب‌شدن خودکار سرمایه فعال نیست؛ "
            "دسترسی فقط‌خواندنی موجودی USDT در تنظیمات سرویس پیکربندی نشده است."
        )
    if report.get("status") == "ERROR":
        return (
            "عملکرد ۲۴ ساعته قابل محاسبه نیست؛ خواندن موجودی Toobit ناموفق بوده است. "
            "تا رفع مشکل، اندازه موقعیت خودکار محاسبه نشود."
        )
    if report.get("status") == "BASELINE_STALE":
        return (
            "خط مبنای موجودی قدیمی است؛ تغییر سود/زیان ۲۴ ساعته محاسبه نمی‌شود. "
            "پس از جمع‌شدن دادهٔ پیوسته، گزارش دوباره معتبر خواهد شد."
        )
    if report.get("status") != "READY":
        return (
            "عملکرد ۲۴ ساعته: در حال جمع‌آوری خط مبنا؛ "
            "پس از تکمیل ۲۴ ساعت، تغییر موجودی محاسبه می‌شود."
        )
    change = float(report["change_24h_usdt"])
    remaining = float(report["remaining_to_target_usdt"])
    lines = [
        f"تغییر خالص موجودی کیف پول در ۲۴ ساعت: {change:+.2f} USDT",
        f"هدف روزانه: {report['target_usdt']:.2f} USDT",
    ]
    if report.get("target_reached"):
        lines.append("هدف ۲۴ ساعته محقق شده؛ از ورود جدید برای تعقیب سود بیشتر خودداری کن.")
    else:
        lines.append(f"باقی‌مانده تا هدف: {remaining:.2f} USDT؛ ورود اجباری نیست.")
    if report.get("loss_limit_reached"):
        lines.append(
            f"هشدار: حد زیان ۲۴ ساعته ({report['loss_limit_usdt']:.2f} USDT) رد شده؛ ورود جدید باید متوقف شود."
        )
    lines.append("مبنای سنجش، تغییر موجودی کیف پول است؛ واریز/برداشت نیز بر آن اثر می‌گذارد.")
    return "\n".join(lines)
