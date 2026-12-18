"""Resolve a durable data directory without changing the source-code directory."""
import os


def resolve_data_dir(base_dir, configured_dir=None):
    """Return a writable absolute data directory and ensure it exists.

    If BOT_DATA_DIR is unset or blank, preserve the historical behavior and
    store files beside the application source. Deployments with a mounted
    persistent volume should set BOT_DATA_DIR to that mount path.
    """
    configured = str(configured_dir or "").strip()
    target = configured or base_dir
    target = os.path.abspath(os.path.expanduser(target))
    os.makedirs(target, exist_ok=True)
    return target
