"""
url_scraper.py — Article extraction from news URLs using newspaper3k.

Raises:
    ValueError: if the URL is invalid, unreachable, or yields too little text.
"""

from __future__ import annotations

import re
from typing import TypedDict

import httpx

try:
    from newspaper import Article
    NEWSPAPER_AVAILABLE = True
except ImportError:
    NEWSPAPER_AVAILABLE = False


class SourceMetadata(TypedDict):
    title: str
    authors: list[str]
    publish_date: str | None
    source_url: str
    top_image: str | None


def _is_valid_url(url: str) -> bool:
    """Basic URL validation."""
    pattern = re.compile(
        r"^https?://"
        r"(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)"
        r"+[A-Z]{2,}(?::\d+)?(?:/[^#\s]*)?(?:\?[^#\s]*)?(?:#\S*)?$",
        re.IGNORECASE,
    )
    return bool(pattern.match(url.strip()))


def scrape_article(url: str) -> tuple[str, SourceMetadata]:
    """
    Download and parse a news article from the given URL.

    Args:
        url: A valid HTTP/HTTPS news article URL.

    Returns:
        Tuple of (article_text, source_metadata).

    Raises:
        ValueError: On invalid URL, network error, or insufficient text.
    """
    url = url.strip()

    if not _is_valid_url(url):
        raise ValueError(f"Invalid URL: '{url}'. Please provide a full URL starting with http:// or https://")

    if not NEWSPAPER_AVAILABLE:
        # Fallback: use httpx to fetch raw HTML and extract text naively
        return _scrape_with_httpx(url)

    try:
        article = Article(url, fetch_images=False, request_timeout=15)
        article.download()
        article.parse()

        text = article.text.strip()
        title = article.title or ""

        # Combine title + body for richer classification signal
        full_text = f"{title}\n\n{text}".strip() if title else text

        if len(full_text) < 50:
            raise ValueError(
                "Could not extract sufficient text from this URL. "
                "The page may require JavaScript, be behind a paywall, or have no article text."
            )

        metadata: SourceMetadata = {
            "title": title,
            "authors": article.authors or [],
            "publish_date": str(article.publish_date.date()) if article.publish_date else None,
            "source_url": url,
            "top_image": article.top_image or None,
        }

        return full_text, metadata

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(
            f"Failed to fetch article from URL: {str(e)[:200]}. "
            "Please check the URL and try again, or paste the article text manually."
        )


def _scrape_with_httpx(url: str) -> tuple[str, SourceMetadata]:
    """Minimal fallback scraper if newspaper3k is not installed."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0 Safari/537.36"
            )
        }
        response = httpx.get(url, headers=headers, timeout=15, follow_redirects=True)
        response.raise_for_status()

        # Very naive text extraction: strip HTML tags
        html = response.text
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < 50:
            raise ValueError("Could not extract sufficient text from the URL.")

        metadata: SourceMetadata = {
            "title": "",
            "authors": [],
            "publish_date": None,
            "source_url": url,
            "top_image": None,
        }
        return text[:5000], metadata

    except httpx.HTTPStatusError as e:
        raise ValueError(f"URL returned HTTP {e.response.status_code}. The page may be unavailable.")
    except httpx.RequestError as e:
        raise ValueError(f"Network error fetching URL: {str(e)[:150]}")
