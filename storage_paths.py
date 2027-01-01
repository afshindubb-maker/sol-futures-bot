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


def resolve_asset_data_dir(base_dir, configured_dir, asset_config):
    """Keep BTC runtime data in its own subfolder without moving SOL history."""
    root = resolve_data_dir(base_dir, configured_dir)
    profile = asset_config if isinstance(asset_config, dict) else {}
    subdirectory = str(profile.get("data_subdirectory") or "").strip()
    if not subdirectory:
        return root
    # Only a single safe path component is allowed; never permit traversal.
    if subdirectory in {".", ".."} or os.path.basename(subdirectory) != subdirectory:
        raise ValueError("Invalid asset data subdirectory")
    target = os.path.join(root, subdirectory)
    return resolve_data_dir(target, None)
