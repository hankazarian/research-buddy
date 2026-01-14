"""Tiered content extraction: Trafilatura (fast) + Playwright (fallback)."""

import asyncio
import hashlib
from dataclasses import dataclass
from typing import Any

import httpx
import trafilatura
from trafilatura.settings import use_config

from research_buddy.config import config


@dataclass
class ScrapedContent:
    """Result of scraping a URL."""

    url: str
    final_url: str
    title: str
    content: str
    content_hash: str
    http_status: int
    extractor_used: str
    fetch_ms: int
    error: str | None = None


# Configure trafilatura for better extraction
TRAFILATURA_CONFIG = use_config()
TRAFILATURA_CONFIG.set("DEFAULT", "EXTRACTION_TIMEOUT", "30")


class DomainThrottler:
    """Per-domain rate limiting."""

    def __init__(self, delay_secs: float = 1.0):
        self.delay = delay_secs
        self._last_request: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def wait(self, domain: str) -> None:
        """Wait if needed to respect rate limit for domain."""
        async with self._lock:
            import time

            now = time.time()
            last = self._last_request.get(domain, 0)
            wait_time = self.delay - (now - last)

            if wait_time > 0:
                await asyncio.sleep(wait_time)

            self._last_request[domain] = time.time()


# Global throttler
_throttler = DomainThrottler(config.domain_throttle_secs)


def _get_domain(url: str) -> str:
    """Extract domain from URL."""
    from urllib.parse import urlparse

    return urlparse(url).netloc


def _content_hash(text: str) -> str:
    """Generate SHA256 hash of normalized content."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


async def scrape_url(
    url: str,
    use_playwright: bool = True,
) -> ScrapedContent:
    """
    Scrape content from URL using tiered extraction.

    1. Try Trafilatura (fast, no browser)
    2. If content too short/empty, fallback to Playwright

    Args:
        url: URL to scrape
        use_playwright: Whether to allow Playwright fallback

    Returns:
        ScrapedContent with extracted text
    """
    import time

    start = time.time()
    domain = _get_domain(url)

    # Rate limit
    await _throttler.wait(domain)

    # Try Trafilatura first
    result = await _scrape_trafilatura(url)

    # Check if fallback needed
    if _needs_fallback(result) and use_playwright and config.playwright_enabled:
        result = await _scrape_playwright(url)

    result.fetch_ms = int((time.time() - start) * 1000)
    return result


async def _scrape_trafilatura(url: str) -> ScrapedContent:
    """Scrape using Trafilatura (HTTP fetch + extraction)."""
    try:
        async with httpx.AsyncClient(
            timeout=config.http_timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=config.trafilatura_concurrency),
        ) as client:
            response = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; ResearchBuddy/0.1)",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )

            # Check content type
            content_type = response.headers.get("content-type", "")
            if "text/html" not in content_type.lower():
                return ScrapedContent(
                    url=url,
                    final_url=str(response.url),
                    title="",
                    content="",
                    content_hash="",
                    http_status=response.status_code,
                    extractor_used="trafilatura",
                    fetch_ms=0,
                    error=f"Unsupported content type: {content_type}",
                )

            # Check size
            if len(response.content) > config.max_page_size_bytes:
                return ScrapedContent(
                    url=url,
                    final_url=str(response.url),
                    title="",
                    content="",
                    content_hash="",
                    http_status=response.status_code,
                    extractor_used="trafilatura",
                    fetch_ms=0,
                    error=f"Page too large: {len(response.content)} bytes",
                )

            # Extract with Trafilatura
            html = response.text
            content = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
                config=TRAFILATURA_CONFIG,
            ) or ""

            # Get title
            title = trafilatura.extract_metadata(html)
            title_str = title.title if title and title.title else ""

            # Truncate if needed
            if len(content) > config.max_extracted_chars:
                content = content[: config.max_extracted_chars]

            return ScrapedContent(
                url=url,
                final_url=str(response.url),
                title=title_str,
                content=content,
                content_hash=_content_hash(content) if content else "",
                http_status=response.status_code,
                extractor_used="trafilatura",
                fetch_ms=0,
            )

    except httpx.TimeoutException:
        return ScrapedContent(
            url=url,
            final_url=url,
            title="",
            content="",
            content_hash="",
            http_status=0,
            extractor_used="trafilatura",
            fetch_ms=0,
            error="Timeout",
        )
    except httpx.HTTPStatusError as e:
        return ScrapedContent(
            url=url,
            final_url=url,
            title="",
            content="",
            content_hash="",
            http_status=e.response.status_code,
            extractor_used="trafilatura",
            fetch_ms=0,
            error=f"HTTP {e.response.status_code}",
        )
    except Exception as e:
        return ScrapedContent(
            url=url,
            final_url=url,
            title="",
            content="",
            content_hash="",
            http_status=0,
            extractor_used="trafilatura",
            fetch_ms=0,
            error=str(e),
        )


async def _scrape_playwright(url: str) -> ScrapedContent:
    """Scrape using Playwright (headless browser)."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (compatible; ResearchBuddy/0.1)"
            )
            page = await context.new_page()

            try:
                response = await page.goto(
                    url,
                    timeout=config.page_timeout_secs * 1000,
                    wait_until="networkidle",
                )

                if not response:
                    return ScrapedContent(
                        url=url,
                        final_url=url,
                        title="",
                        content="",
                        content_hash="",
                        http_status=0,
                        extractor_used="playwright",
                        fetch_ms=0,
                        error="No response",
                    )

                # Get rendered HTML
                html = await page.content()
                title = await page.title()
                final_url = page.url

                # Extract with Trafilatura on rendered HTML
                content = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    config=TRAFILATURA_CONFIG,
                ) or ""

                if len(content) > config.max_extracted_chars:
                    content = content[: config.max_extracted_chars]

                return ScrapedContent(
                    url=url,
                    final_url=final_url,
                    title=title,
                    content=content,
                    content_hash=_content_hash(content) if content else "",
                    http_status=response.status,
                    extractor_used="playwright",
                    fetch_ms=0,
                )

            finally:
                await context.close()
                await browser.close()

    except Exception as e:
        return ScrapedContent(
            url=url,
            final_url=url,
            title="",
            content="",
            content_hash="",
            http_status=0,
            extractor_used="playwright",
            fetch_ms=0,
            error=f"Playwright error: {str(e)}",
        )


def _needs_fallback(result: ScrapedContent) -> bool:
    """Check if Playwright fallback is needed."""
    if result.error:
        return True

    if len(result.content) < 800:
        return True

    # Check for boilerplate patterns
    boilerplate_patterns = [
        "enable javascript",
        "javascript is required",
        "please enable cookies",
        "access denied",
        "403 forbidden",
    ]
    content_lower = result.content.lower()
    for pattern in boilerplate_patterns:
        if pattern in content_lower:
            return True

    return False


async def scrape_urls(
    urls: list[str],
    use_playwright: bool = True,
    concurrency: int | None = None,
) -> list[ScrapedContent]:
    """
    Scrape multiple URLs with bounded concurrency.

    Args:
        urls: List of URLs to scrape
        use_playwright: Whether to allow Playwright fallback
        concurrency: Max concurrent requests (defaults to config)

    Returns:
        List of ScrapedContent results
    """
    concurrency = concurrency or config.trafilatura_concurrency
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_scrape(url: str) -> ScrapedContent:
        async with semaphore:
            return await scrape_url(url, use_playwright)

    tasks = [bounded_scrape(url) for url in urls]
    return await asyncio.gather(*tasks)
