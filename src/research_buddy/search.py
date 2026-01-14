"""Brave Search API client with caching."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from research_buddy.config import config
from research_buddy.db import get_cache_db, init_cache_db


@dataclass
class SearchResult:
    """A single search result."""

    rank: int
    title: str
    url: str
    snippet: str


async def search_brave(
    query: str,
    max_results: int = 7,
    use_cache: bool = True,
) -> list[SearchResult]:
    """
    Search using Brave Search API.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
        use_cache: Whether to use cached results

    Returns:
        List of SearchResult objects
    """
    if not config.brave_api_key:
        raise ValueError("BRAVE_API_KEY not set")

    # Initialize cache if needed
    init_cache_db(config.cache_db_path)

    # Check cache first
    if use_cache:
        cached = _get_cached_results(query)
        if cached:
            return cached[:max_results]

    # Make API request
    async with httpx.AsyncClient(timeout=config.http_timeout) as client:
        response = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={
                "X-Subscription-Token": config.brave_api_key,
                "Accept": "application/json",
            },
            params={
                "q": query,
                "count": max_results,
            },
        )
        response.raise_for_status()
        data = response.json()

    # Parse results
    results = []
    for i, item in enumerate(data.get("web", {}).get("results", [])):
        results.append(
            SearchResult(
                rank=i + 1,
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("description", ""),
            )
        )

    # Cache results
    _cache_results(query, results)

    return results[:max_results]


def _get_query_hash(query: str) -> str:
    """Generate hash for cache key."""
    return hashlib.sha256(query.lower().strip().encode()).hexdigest()[:32]


def _get_cached_results(query: str) -> list[SearchResult] | None:
    """Get cached search results if not expired."""
    query_hash = _get_query_hash(query)

    with get_cache_db(config.cache_db_path) as conn:
        cursor = conn.execute(
            """
            SELECT response_json FROM search_cache
            WHERE query_hash = ? AND expires_at > ?
            """,
            (query_hash, datetime.now(timezone.utc).isoformat()),
        )
        row = cursor.fetchone()

        if row:
            data = json.loads(row["response_json"])
            return [SearchResult(**r) for r in data]

    return None


def _cache_results(query: str, results: list[SearchResult]) -> None:
    """Cache search results with 24hr TTL."""
    query_hash = _get_query_hash(query)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=24)

    data = [
        {"rank": r.rank, "title": r.title, "url": r.url, "snippet": r.snippet}
        for r in results
    ]

    with get_cache_db(config.cache_db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO search_cache
            (query_hash, query, response_json, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (query_hash, query, json.dumps(data), now.isoformat(), expires.isoformat()),
        )
        conn.commit()


def results_to_dict(results: list[SearchResult]) -> list[dict[str, Any]]:
    """Convert SearchResults to dicts for JSON serialization."""
    return [
        {"rank": r.rank, "title": r.title, "url": r.url, "snippet": r.snippet}
        for r in results
    ]
