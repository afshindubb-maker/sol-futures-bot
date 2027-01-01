"""Persistent rolling account-equity tracking for daily target visibility."""
import json
import math
import os


WINDOW_SECONDS = 24 * 60 * 60
RETENTION_SECONDS = 7 * WINDOW_SECONDS


def record_equity_snapshot(
    path,
    equity_usdt,
    *,
    timestamp=None,
    target_usdt=30.0,
    loss_limit_usdt=10.0,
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
    loss_limit = float(loss_limit_usdt)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_usdt must be positive")
    if not math.isfinite(loss_limit) or loss_limit <= 0:
        raise ValueError("loss_limit_usdt must be positive")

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

    snapshots.append({"timestamp": now, "equity_usdt": equity})
    cutoff = now - RETENTION_SECONDS
    snapshots = [
        item for item in snapshots
        if cutoff <= float(item["timestamp"]) <= now
    ]
    snapshots.sort(key=lambda item: float(item["timestamp"]))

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
            "loss_limit_usdt": loss_limit,
            "loss_limit_reached": False,
            "samples": len(snapshots),
            "measurement_basis": "WALLET_BALANCE_DELTA_DEPOSITS_AND_WITHDRAWALS_AFFECT_RESULT",
        }

    baseline = max(
        baseline_candidates,
        key=lambda item: float(item["timestamp"]),
    )
    change = equity - float(baseline["equity_usdt"])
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
        lines.append("هشدار: حد زیان ۲۴ ساعته رد شده؛ ورود جدید باید متوقف شود.")
    lines.append("مبنای سنجش، تغییر موجودی کیف پول است؛ واریز/برداشت نیز بر آن اثر می‌گذارد.")
    return "\n".join(lines)
