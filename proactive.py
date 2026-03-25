"""
Proactive Scheduler — Runs background tasks on a schedule.
Pre-fetches popular carrier pricing via Apify MCP (primary) or Serper (fallback).
"""

import json
import os
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler

logger = logging.getLogger("moblio.proactive")

DATA_DIR = Path(__file__).parent / "data"
CACHE_FILE = DATA_DIR / "price_cache.json"

# Carriers to pre-fetch
CARRIER_QUERIES = [
    ("verizon", "Verizon unlimited plan pricing per line 2026"),
    ("t-mobile", "T-Mobile unlimited plan pricing per line 2026"),
    ("att", "AT&T unlimited plan pricing per line 2026"),
    ("visible", "Visible wireless plan pricing 2026"),
    ("mint", "Mint Mobile plan pricing 2026"),
    ("us_mobile", "US Mobile unlimited plan pricing 2026"),
    ("cricket", "Cricket Wireless plan pricing 2026"),
    ("metro", "Metro by T-Mobile plan pricing 2026"),
]


async def _search_apify(query: str) -> str | None:
    """Search via Apify MCP (primary source for rich data)."""
    try:
        from apify_mcp import get_apify_client
        client = get_apify_client()
        result = await client.search_web(query, max_results=2)
        if result and len(result) > 100:
            # Truncate for cache storage
            return result[:4000]
        return None
    except Exception as e:
        logger.warning(f"Apify proactive search failed: {e}")
        return None


async def _search_serper(query: str) -> list[dict]:
    """Search via Serper API (fallback)."""
    api_key = os.getenv("SERPER_API_KEY", "")
    if not api_key:
        return []
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "num": 3},
            )
            resp.raise_for_status()
            data = resp.json()
        return [
            {"title": r.get("title", ""), "snippet": r.get("snippet", ""), "link": r.get("link", "")}
            for r in data.get("organic", [])[:3]
        ]
    except Exception as e:
        logger.error(f"Serper proactive search failed for '{query}': {e}")
        return []


async def refresh_price_cache():
    """Fetch latest pricing for all major carriers and cache to disk."""
    logger.info("Proactive price refresh started")
    cache = {"updated_at": datetime.now(timezone.utc).isoformat(), "carriers": {}}

    for carrier_key, query in CARRIER_QUERIES:
        # Try Apify first (richer data from actual web scraping)
        apify_result = await _search_apify(query)
        if apify_result:
            cache["carriers"][carrier_key] = {"source": "apify", "data": apify_result}
            logger.info(f"  Cached {len(apify_result)} chars for {carrier_key} (apify)")
            continue

        # Fallback to Serper
        serper_results = await _search_serper(query)
        cache["carriers"][carrier_key] = {"source": "serper", "data": serper_results}
        logger.info(f"  Cached {len(serper_results)} results for {carrier_key} (serper)")

    DATA_DIR.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2))
    logger.info(f"Price cache written to {CACHE_FILE}")

    # Also store in Redis if available
    try:
        from memory import get_memory
        mem = get_memory()
        r = await mem._get_redis()
        await r.set("moblio:price_cache", json.dumps(cache), ex=60 * 60 * 24 * 7)
        logger.info("Price cache also stored in Redis")
    except Exception as e:
        logger.debug(f"Could not store cache in Redis: {e}")


def get_cached_prices() -> dict | None:
    """Read the cached price data, if available."""
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text())
        except Exception:
            return None
    return None


def create_scheduler() -> AsyncIOScheduler:
    """Create the APScheduler instance with the proactive refresh job."""
    scheduler = AsyncIOScheduler()

    hour = int(os.getenv("PROACTIVE_SCHEDULE_HOUR", "6"))
    day_of_week = os.getenv("PROACTIVE_SCHEDULE_DAY_OF_WEEK", "mon")

    # Weekly background refresh
    scheduler.add_job(
        refresh_price_cache,
        trigger="cron",
        hour=hour,
        day_of_week=day_of_week,
        id="price_refresh",
        name="Weekly carrier price refresh",
        replace_existing=True,
    )

    # Also run once at startup
    scheduler.add_job(
        refresh_price_cache,
        trigger="date",
        run_date=None,
        id="price_refresh_startup",
        name="Startup price refresh",
    )

    return scheduler
