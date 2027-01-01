"""Supported primary futures markets for the multi-asset bot.

The default remains SOL for backward-compatible deployments. BTC is selected
explicitly with TRADING_ASSET=BTC after the BTC branch is validated.
"""

ASSET_PROFILES = {
    "SOL": {
        "asset_code": "SOL",
        "display_name": "SOL",
        "display_name_fa": "سولانا",
        "toobit_symbol": "SOL-SWAP-USDT",
        "openmarket_symbol": "SOLUSDT",
        "openmarket_coin": "SOL",
        "news_entity": "SOLANA",
        "direct_relevance": "SOL_DIRECT",
        "news_search_terms": "solana+OR+SOL",
        "data_subdirectory": None,
    },
    "BTC": {
        "asset_code": "BTC",
        "display_name": "BTC",
        "display_name_fa": "بیت‌کوین",
        "toobit_symbol": "BTC-SWAP-USDT",
        "openmarket_symbol": "BTCUSDT",
        "openmarket_coin": "BTC",
        "news_entity": "BITCOIN",
        "direct_relevance": "BTC_DIRECT",
        "news_search_terms": "bitcoin+OR+BTC",
        "data_subdirectory": "btc",
    },
}


def get_asset_config(value="SOL"):
    """Return a copy of the exact supported market profile; reject unknowns."""
    asset = str(value or "SOL").strip().upper()
    if asset not in ASSET_PROFILES:
        supported = ", ".join(sorted(ASSET_PROFILES))
        raise ValueError(
            f"Unsupported TRADING_ASSET {asset!r}; supported values: {supported}"
        )
    return dict(ASSET_PROFILES[asset])
