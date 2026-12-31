"""Polite perfume image discovery, validation, and local storage.

The pipeline deliberately avoids anti-bot workarounds and direct image-search
scraping. Providers either use configured official brand domains, public APIs,
or an explicitly configured search API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Iterable, Protocol
from urllib.parse import quote_plus, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from olfactory2vec.data import load_perfume_csv


LOGGER = logging.getLogger(__name__)
USER_AGENT = "Olfactory2VecImageFetcher/0.1 (local research; https://github.com/BenoitVitiello/olfactory2vec-retrieval)"
MANIFEST_DB_FILENAME = "image_manifest.sqlite"
MANIFEST_DB_TABLE = "perfume_images"
MANIFEST_COLUMNS = [
    "perfume_id",
    "brand",
    "name",
    "image_path",
    "thumbnail_path",
    "source_url",
    "source_domain",
    "provider",
    "license",
    "author",
    "attribution_required",
    "width",
    "height",
    "phash",
    "confidence_score",
    "status",
    "error_message",
    "fetched_at",
    "original_path",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}
RASTER_IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/avif",
}
OPENVERSE_ALLOWED_LICENSES = {"cc0", "pdm", "by", "by-sa"}
SEARCH_NOISE_TERMS = (
    "eau de parfum",
    "eau de toilette",
    "eau de cologne",
    "eau fraiche",
    "extrait de parfum",
    "parfum",
    "perfume",
    "edt",
    "edp",
    "edc",
    "for women",
    "for woman",
    "pour femme",
    "for men",
    "for man",
    "pour homme",
    "women",
    "men",
)
REUSABLE_LICENSE_MARKERS = (
    "cc0",
    "public domain",
    "publicdomain",
    "cc-by",
    "cc by",
    "cc-by-sa",
    "cc by-sa",
    "creative commons attribution",
    "sharecommercially",
    "share commercially",
    "no known copyright restrictions",
)
NON_REUSABLE_LICENSE_MARKERS = (
    "non-free",
    "non free",
    "fair use",
    "copyrighted",
    "all rights reserved",
    "editorial",
)


@dataclass(frozen=True)
class PerfumeRecord:
    """Minimal catalog row needed for image lookup."""

    perfume_id: str
    name: str
    brand: str

    @property
    def search_key(self) -> str:
        return normalize_perfume_search_name(f"{self.brand} {self.name}")


@dataclass(frozen=True)
class ImageCandidate:
    """A provider-proposed image URL with provenance metadata."""

    image_url: str
    source_url: str
    provider: str
    license: str = ""
    author: str = ""
    attribution_required: bool = False
    alt_text: str = ""
    width: int | None = None
    height: int | None = None
    confidence_hint: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_domain(self) -> str:
        parsed = urlparse(self.source_url or self.image_url)
        return parsed.netloc.lower()

    def to_cache(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_cache(cls, payload: dict[str, Any]) -> "ImageCandidate":
        data = {key: payload.get(key) for key in cls.__dataclass_fields__}
        data["metadata"] = data.get("metadata") or {}
        data["attribution_required"] = bool(data.get("attribution_required"))
        data["confidence_hint"] = float(data.get("confidence_hint") or 0.0)
        return cls(**data)


@dataclass
class ImageValidationConfig:
    """Bounds used to reject bad or unsafe image downloads."""

    min_bytes: int = 1024
    max_bytes: int = 8 * 1024 * 1024
    min_width: int = 80
    min_height: int = 80
    max_pixels: int = 25_000_000
    image_max_size: tuple[int, int] = (800, 800)
    thumbnail_size: tuple[int, int] = (256, 256)
    webp_quality: int = 88


@dataclass
class PipelineOptions:
    """Runtime options for the image fetch pipeline."""

    limit: int | None = None
    offset: int = 0
    workers: int = 1
    delay: float = 1.5
    force: bool = False
    dry_run: bool = False
    retry_failed: bool = False
    max_candidates: int = 8
    user_agent: str = ""
    clear_cache: bool = False
    skip_existing: bool = True


class ProviderTemporaryError(RuntimeError):
    """A provider failed operationally and its empty result should not be cached."""


class ImageProvider(Protocol):
    """Provider interface for candidate image discovery."""

    name: str
    priority: float

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        """Return candidate images for one perfume."""


class PoliteHttpClient:
    """Small httpx wrapper with a shared delay between outbound requests."""

    def __init__(
        self,
        delay: float = 1.5,
        timeout: float = 8.0,
        user_agent: str = USER_AGENT,
    ) -> None:
        self.delay = max(0.0, float(delay))
        self.user_agent = user_agent
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def close(self) -> None:
        self._client.close()

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self._wait(url)
        return self._client.get(url, **kwargs)

    def head(self, url: str, **kwargs: Any) -> httpx.Response:
        self._wait(url)
        return self._client.head(url, **kwargs)

    def api_headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Api-User-Agent": self.user_agent,
        }

    def _wait(self, url: str) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed_at - now)
            if sleep_for:
                time.sleep(sleep_for)
            self._next_allowed_at = time.monotonic() + self.delay
        log_event(LOGGER, "debug", "http_request", url=urlparse(url).netloc)


class RobotsPolicy:
    """robots.txt cache for official-site HTML fetching."""

    def __init__(self, client: PoliteHttpClient, user_agent: str = USER_AGENT) -> None:
        self.client = client
        self.user_agent = user_agent
        self._cache: dict[str, RobotFileParser | None] = {}
        self._lock = threading.Lock()

    def allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False
        key = f"{parsed.scheme}://{parsed.netloc}"
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._fetch_parser(key)
            parser = self._cache[key]
        if parser is None:
            return False
        return parser.can_fetch(self.user_agent, url)

    def _fetch_parser(self, origin: str) -> RobotFileParser | None:
        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            response = self.client.get(robots_url)
        except httpx.HTTPError as exc:
            log_event(LOGGER, "warning", "robots_fetch_failed", origin=origin, error=str(exc))
            return None
        if response.status_code == 404:
            parser.parse([])
            return parser
        if response.status_code != 200:
            log_event(
                LOGGER,
                "warning",
                "robots_unavailable",
                origin=origin,
                status_code=response.status_code,
            )
            return None
        parser.parse(response.text.splitlines())
        return parser


class OfficialBrandProvider:
    """Controlled official-brand lookup for explicitly configured domains."""

    name = "official_brand"
    priority = 1.0

    def __init__(
        self,
        client: PoliteHttpClient,
        brand_domains: dict[str, str] | None = None,
        robots: RobotsPolicy | None = None,
    ) -> None:
        self.client = client
        self.brand_domains = brand_domains if brand_domains is not None else load_brand_domain_config()
        self.robots = robots or RobotsPolicy(client)
        self.allow_downloads = os.environ.get("OLFACTORY2VEC_ALLOW_OFFICIAL_SITE_DOWNLOADS") == "1"

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        if not self.allow_downloads:
            return []
        domain_or_template = self._domain_for_brand(perfume.brand)
        if not domain_or_template:
            return []

        urls = self._candidate_pages(domain_or_template, perfume)
        candidates: list[ImageCandidate] = []
        for page_url in urls[:4]:
            if not self.robots.allowed(page_url):
                log_event(LOGGER, "info", "official_page_blocked_by_robots", url=page_url)
                continue
            try:
                response = self.client.get(page_url)
            except httpx.HTTPError as exc:
                log_event(LOGGER, "warning", "official_page_fetch_failed", url=page_url, error=str(exc))
                continue
            if response.status_code != 200 or "html" not in response.headers.get("content-type", ""):
                continue
            candidates.extend(self._extract_product_images(response.text, page_url, perfume))
        return sorted(candidates, key=lambda item: item.confidence_hint, reverse=True)[:8]

    def _domain_for_brand(self, brand: str) -> str:
        normalized = normalize_perfume_search_name(brand)
        for key, value in self.brand_domains.items():
            if normalize_perfume_search_name(key) == normalized:
                return value
        return ""

    def _candidate_pages(self, domain_or_template: str, perfume: PerfumeRecord) -> list[str]:
        query = quote_plus(f"{perfume.brand} {perfume.name}")
        slug = slugify(perfume.name)
        if "{query}" in domain_or_template:
            return [domain_or_template.format(query=query, slug=slug)]

        base = normalize_origin(domain_or_template)
        if not base:
            return []
        return [
            base,
            f"{base}/search?q={query}",
            f"{base}/search?query={query}",
            f"{base}/products/{slug}",
        ]

    def _extract_product_images(
        self,
        html: str,
        page_url: str,
        perfume: PerfumeRecord,
    ) -> list[ImageCandidate]:
        soup = BeautifulSoup(html, "html.parser")
        items: list[ImageCandidate] = []

        for selector, attr in (
            ('meta[property="og:image"]', "content"),
            ('meta[name="twitter:image"]', "content"),
        ):
            tag = soup.select_one(selector)
            if tag and tag.get(attr):
                items.append(
                    ImageCandidate(
                        image_url=urljoin(page_url, str(tag[attr])),
                        source_url=page_url,
                        provider=self.name,
                        license="official_site_terms",
                        alt_text=str(soup.title.string if soup.title else ""),
                        confidence_hint=0.72,
                    )
                )

        for img in soup.find_all("img"):
            raw_url = img.get("src") or img.get("data-src") or img.get("data-original")
            srcset = img.get("srcset") or img.get("data-srcset")
            if not raw_url and srcset:
                raw_url = srcset_best_url(str(srcset))
            if not raw_url:
                continue
            image_url = urljoin(page_url, str(raw_url))
            alt = " ".join(str(img.get(key) or "") for key in ("alt", "title", "aria-label"))
            if not looks_like_product_image(image_url, alt, perfume):
                continue
            items.append(
                ImageCandidate(
                    image_url=image_url,
                    source_url=page_url,
                    provider=self.name,
                    license="official_site_terms",
                    alt_text=alt,
                    confidence_hint=0.64 + text_match_score(perfume, f"{image_url} {alt}") * 0.25,
                )
            )
        return dedupe_candidates(items)


class WikimediaCommonsProvider:
    """Wikimedia Commons API provider with reusable-license filtering."""

    name = "wikimedia_commons"
    priority = 0.86
    endpoint = "https://commons.wikimedia.org/w/api.php"

    def __init__(self, client: PoliteHttpClient) -> None:
        self.client = client
        self.disabled_reason = ""

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        if self.disabled_reason:
            return []
        query = f"{perfume.brand} {perfume.name} perfume bottle"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": "10",
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "format": "json",
            "origin": "*",
            "maxlag": "5",
        }
        try:
            response = self.client.get(self.endpoint, params=params, headers=self.client.api_headers())
            if response.status_code in {403, 429}:
                self.disabled_reason = f"HTTP {response.status_code}"
                raise ProviderTemporaryError(
                    f"Wikimedia Commons disabled for this run after {response.status_code}; "
                    "set a compliant --user-agent with contact info and retry."
                )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            self.disabled_reason = "request_failed"
            raise ProviderTemporaryError(f"Wikimedia Commons request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderTemporaryError(f"Wikimedia Commons returned invalid JSON: {exc}") from exc

        if payload.get("error"):
            code = str(payload["error"].get("code") or "")
            message = str(payload["error"].get("info") or payload["error"])
            if code in {"maxlag", "ratelimited"}:
                self.disabled_reason = code
                raise ProviderTemporaryError(f"Wikimedia Commons deferred this run: {message}")
            log_event(LOGGER, "warning", "wikimedia_api_error", perfume_id=perfume.perfume_id, code=code, message=message)
            return []

        pages = (payload.get("query") or {}).get("pages") or {}
        candidates: list[ImageCandidate] = []
        for page in pages.values():
            info_rows = page.get("imageinfo") or []
            if not info_rows:
                continue
            info = info_rows[0]
            mime = str(info.get("mime") or "")
            image_url = str(info.get("url") or "")
            title = str(page.get("title") or "")
            match_text = f"{title} {image_url} {info.get('descriptionurl') or ''}"
            if mime not in RASTER_IMAGE_MIME_TYPES:
                continue
            if not has_raster_image_extension(image_url):
                continue
            if text_match_score(perfume, match_text) < 0.35:
                continue
            extmetadata = info.get("extmetadata") or {}
            license_text = metadata_value(extmetadata, "LicenseShortName") or metadata_value(
                extmetadata,
                "UsageTerms",
            )
            if not is_reusable_license(license_text):
                continue
            author = strip_html(metadata_value(extmetadata, "Artist"))
            source_url = metadata_value(extmetadata, "ObjectName") or info.get("descriptionurl") or ""
            attribution_required = not is_public_domain_license(license_text)
            candidates.append(
                ImageCandidate(
                    image_url=image_url,
                    source_url=str(info.get("descriptionurl") or source_url or info.get("url") or ""),
                    provider=self.name,
                    license=strip_html(license_text),
                    author=author,
                    attribution_required=attribution_required,
                    alt_text=title,
                    width=safe_int(info.get("width")),
                    height=safe_int(info.get("height")),
                    confidence_hint=0.62 + text_match_score(perfume, match_text) * 0.28,
                    metadata={"commons_title": title},
                )
            )
        return sorted(dedupe_candidates(candidates), key=lambda item: item.confidence_hint, reverse=True)


class OpenverseProvider:
    """Openverse image API provider for openly licensed raster images."""

    name = "openverse"
    priority = 0.76
    endpoint = "https://api.openverse.org/v1/images/"

    def __init__(self, client: PoliteHttpClient) -> None:
        self.client = client
        self.disabled_reason = ""

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        if self.disabled_reason:
            return []
        params = {
            "q": f"{perfume.brand} {perfume.name} perfume bottle",
            "page_size": "10",
            "license": ",".join(sorted(OPENVERSE_ALLOWED_LICENSES)),
            "extension": "jpg,jpeg,png,webp,gif,avif",
            "mature": "false",
        }
        try:
            response = self.client.get(self.endpoint, params=params, headers=self.client.api_headers())
            if response.status_code in {403, 429}:
                self.disabled_reason = f"HTTP {response.status_code}"
                raise ProviderTemporaryError(f"Openverse disabled for this run after {response.status_code}.")
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            self.disabled_reason = "request_failed"
            raise ProviderTemporaryError(f"Openverse request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderTemporaryError(f"Openverse returned invalid JSON: {exc}") from exc

        candidates: list[ImageCandidate] = []
        for item in payload.get("results") or []:
            image_url = str(item.get("url") or "")
            if not image_url or not has_raster_image_extension(image_url):
                continue
            license_code = str(item.get("license") or "").lower().strip()
            if license_code not in OPENVERSE_ALLOWED_LICENSES:
                continue
            title = str(item.get("title") or "")
            source_url = str(item.get("foreign_landing_url") or item.get("detail_url") or image_url)
            match_text = f"{title} {image_url} {source_url} {item.get('creator') or ''}"
            if text_match_score(perfume, match_text) < 0.35:
                continue
            license_label = openverse_license_label(license_code, str(item.get("license_version") or ""))
            candidates.append(
                ImageCandidate(
                    image_url=image_url,
                    source_url=source_url,
                    provider=self.name,
                    license=license_label,
                    author=str(item.get("creator") or ""),
                    attribution_required=license_code not in {"cc0", "pdm"},
                    alt_text=title,
                    width=safe_int(item.get("width")),
                    height=safe_int(item.get("height")),
                    confidence_hint=0.55 + text_match_score(perfume, match_text) * 0.24,
                    metadata={
                        "openverse_id": str(item.get("id") or ""),
                        "source": str(item.get("source") or item.get("provider") or ""),
                        "license_url": str(item.get("license_url") or ""),
                    },
                )
            )
        return sorted(dedupe_candidates(candidates), key=lambda item: item.confidence_hint, reverse=True)


class GoogleCustomSearchProvider:
    """Google Custom Search image API provider; does not scrape Google Images HTML."""

    name = "google_custom_search"
    priority = 0.64
    endpoint = "https://www.googleapis.com/customsearch/v1"
    reusable_rights_filter = "cc_publicdomain|cc_attribute|cc_sharealike"

    def __init__(self, client: PoliteHttpClient) -> None:
        self.client = client
        self.api_key = (
            os.environ.get("GOOGLE_CUSTOM_SEARCH_KEY")
            or os.environ.get("OLFACTORY2VEC_GOOGLE_CUSTOM_SEARCH_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        self.search_engine_id = (
            os.environ.get("GOOGLE_CUSTOM_SEARCH_CX")
            or os.environ.get("OLFACTORY2VEC_GOOGLE_CUSTOM_SEARCH_CX")
            or os.environ.get("GOOGLE_SEARCH_ENGINE_ID")
            or ""
        )
        self.endpoint = os.environ.get("GOOGLE_CUSTOM_SEARCH_ENDPOINT", self.endpoint)
        self.allow_unlicensed = os.environ.get("OLFACTORY2VEC_ALLOW_UNLICENSED_SEARCH_IMAGES") == "1"
        self.hl = clean_text(os.environ.get("GOOGLE_CUSTOM_SEARCH_HL"))
        self.gl = clean_text(os.environ.get("GOOGLE_CUSTOM_SEARCH_GL"))
        self.disabled_reason = ""
        if not self.api_key or not self.search_engine_id:
            self.disabled_reason = "missing_api_key_or_search_engine_id"
            log_event(
                LOGGER,
                "warning",
                "google_custom_search_not_configured",
                required_env="GOOGLE_CUSTOM_SEARCH_KEY and GOOGLE_CUSTOM_SEARCH_CX",
            )

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        if self.disabled_reason:
            return []

        params = {
            "key": self.api_key,
            "cx": self.search_engine_id,
            "q": f"{perfume.brand} {perfume.name} perfume bottle product image",
            "searchType": "image",
            "num": "10",
            "safe": "active",
            "imgType": "photo",
        }
        if not self.allow_unlicensed:
            params["rights"] = self.reusable_rights_filter
        if self.hl:
            params["hl"] = self.hl
        if self.gl:
            params["gl"] = self.gl

        try:
            response = self.client.get(self.endpoint, params=params)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise ProviderTemporaryError(f"Google Custom Search request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderTemporaryError(f"Google Custom Search returned invalid JSON: {exc}") from exc

        return self._candidates_from_items(perfume, payload.get("items") or [])

    def _candidates_from_items(
        self,
        perfume: PerfumeRecord,
        items: Iterable[dict[str, Any]],
    ) -> list[ImageCandidate]:
        candidates: list[ImageCandidate] = []
        for rank, item in enumerate(items):
            image_url = str(item.get("link") or "")
            image_meta = item.get("image") or {}
            mime = str(item.get("mime") or "").split(";")[0].strip().lower()
            if not image_url:
                continue
            if mime and mime not in RASTER_IMAGE_MIME_TYPES:
                continue
            if not mime and not has_raster_image_extension(image_url):
                continue

            display_link = str(item.get("displayLink") or "")
            source_url = str(image_meta.get("contextLink") or "")
            if not source_url and display_link:
                source_url = f"https://{display_link.lstrip('/')}"
            source_url = source_url or image_url
            title = strip_html(str(item.get("title") or item.get("htmlTitle") or ""))
            match_text = f"{image_url} {source_url} {title}"
            text_score = text_match_score(perfume, match_text)
            license_text = (
                "search_api_unverified"
                if self.allow_unlicensed
                else f"google_rights_filter:{self.reusable_rights_filter}"
            )
            candidates.append(
                ImageCandidate(
                    image_url=image_url,
                    source_url=source_url,
                    provider=self.name,
                    license=license_text,
                    author="",
                    attribution_required=not self.allow_unlicensed,
                    alt_text=title,
                    width=safe_int(image_meta.get("width")),
                    height=safe_int(image_meta.get("height")),
                    confidence_hint=0.5 + text_score * 0.24 + max(0.0, (10 - rank) / 10) * 0.12,
                    metadata={
                        "google_cache_id": str(item.get("cacheId") or ""),
                        "google_display_link": str(item.get("displayLink") or ""),
                    },
                )
            )
        return sorted(dedupe_candidates(candidates), key=lambda item: item.confidence_hint, reverse=True)


class SearchFallbackProvider:
    """Image-search API fallback; never scrapes Google Images directly."""

    name = "search_fallback"
    priority = 0.52

    def __init__(self, client: PoliteHttpClient) -> None:
        self.client = client
        self.bing_key = os.environ.get("BING_IMAGE_SEARCH_KEY", "")
        self.bing_endpoint = os.environ.get(
            "BING_IMAGE_SEARCH_ENDPOINT",
            "https://api.bing.microsoft.com/v7.0/images/search",
        )
        self.generic_endpoint = os.environ.get("OLFACTORY2VEC_IMAGE_SEARCH_ENDPOINT", "")
        self.generic_key = os.environ.get("OLFACTORY2VEC_IMAGE_SEARCH_KEY", "")
        self.allow_unlicensed = os.environ.get("OLFACTORY2VEC_ALLOW_UNLICENSED_SEARCH_IMAGES") == "1"

    def search(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        if self.bing_key:
            return self._search_bing(perfume)
        if self.generic_endpoint:
            return self._search_generic(perfume)
        return []

    def _search_bing(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        params = {
            "q": f"{perfume.brand} {perfume.name} perfume bottle product image",
            "count": "10",
            "safeSearch": "Strict",
            "imageType": "Photo",
            "license": "ShareCommercially",
        }
        try:
            response = self.client.get(
                self.bing_endpoint,
                params=params,
                headers={"Ocp-Apim-Subscription-Key": self.bing_key},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            log_event(LOGGER, "warning", "bing_image_search_failed", perfume_id=perfume.perfume_id, error=str(exc))
            return []
        return self._candidates_from_items(perfume, response.json().get("value") or [])

    def _search_generic(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        query = quote_plus(f"{perfume.brand} {perfume.name} perfume bottle product image")
        url = self.generic_endpoint.format(query=query)
        headers = {"Authorization": f"Bearer {self.generic_key}"} if self.generic_key else None
        try:
            response = self.client.get(url, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            log_event(LOGGER, "warning", "generic_image_search_failed", perfume_id=perfume.perfume_id, error=str(exc))
            return []
        payload = response.json()
        items = payload.get("value") or payload.get("images") or payload.get("results") or []
        return self._candidates_from_items(perfume, items)

    def _candidates_from_items(self, perfume: PerfumeRecord, items: Iterable[dict[str, Any]]) -> list[ImageCandidate]:
        candidates: list[ImageCandidate] = []
        for item in items:
            image_url = item.get("contentUrl") or item.get("image_url") or item.get("url")
            if not image_url:
                continue
            if not has_raster_image_extension(str(image_url)):
                continue
            license_text = str(item.get("license") or item.get("creativeCommons") or item.get("rights") or "")
            if not license_text and not self.allow_unlicensed:
                continue
            if license_text and not is_reusable_license(license_text):
                continue
            source_url = str(item.get("hostPageUrl") or item.get("source_url") or item.get("thumbnailUrl") or image_url)
            alt_text = str(item.get("name") or item.get("title") or "")
            candidates.append(
                ImageCandidate(
                    image_url=str(image_url),
                    source_url=source_url,
                    provider=self.name,
                    license=license_text or "search_api_unverified",
                    author=str(item.get("creator") or item.get("author") or ""),
                    attribution_required=bool(license_text and not is_public_domain_license(license_text)),
                    alt_text=alt_text,
                    width=safe_int(item.get("width")),
                    height=safe_int(item.get("height")),
                    confidence_hint=0.46 + text_match_score(perfume, f"{image_url} {source_url} {alt_text}") * 0.22,
                )
            )
        return sorted(dedupe_candidates(candidates), key=lambda item: item.confidence_hint, reverse=True)


class RequestCache:
    """Small JSON cache for provider results."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._payload: dict[str, Any] = {}
        if path.exists():
            try:
                self._payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._payload = {}

    def get(self, key: str) -> list[ImageCandidate] | None:
        with self._lock:
            row = self._payload.get(key)
        if not row:
            return None
        if not row.get("candidates") and not row.get("complete"):
            return None
        return [ImageCandidate.from_cache(item) for item in row.get("candidates", [])]

    def set(self, key: str, candidates: list[ImageCandidate], complete: bool = True) -> None:
        with self._lock:
            self._payload[key] = {
                "cached_at": utc_now(),
                "complete": bool(complete),
                "candidates": [candidate.to_cache() for candidate in candidates],
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._payload, indent=2, sort_keys=True), encoding="utf-8")

    def clear(self) -> None:
        with self._lock:
            self._payload = {}
            if self.path.exists():
                self.path.unlink()


class ImageProcessor:
    """Download and normalize one candidate into local WebP assets."""

    def __init__(self, client: PoliteHttpClient, config: ImageValidationConfig | None = None) -> None:
        self.client = client
        self.config = config or ImageValidationConfig()

    def process_candidate(
        self,
        perfume: PerfumeRecord,
        candidate: ImageCandidate,
        output_dir: Path,
        known_hashes: set[str],
        hash_lock: threading.Lock,
    ) -> dict[str, Any]:
        try:
            content, content_type = self._download(candidate)
            return self.process_bytes(perfume, candidate, content, content_type, output_dir, known_hashes, hash_lock)
        except Exception as exc:
            return manifest_row(perfume, candidate=candidate, status="error", error_message=str(exc))

    def process_bytes(
        self,
        perfume: PerfumeRecord,
        candidate: ImageCandidate,
        content: bytes,
        content_type: str,
        output_dir: Path,
        known_hashes: set[str] | None = None,
        hash_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        known_hashes = known_hashes if known_hashes is not None else set()
        hash_lock = hash_lock or threading.Lock()
        self._validate_bytes(content, content_type)
        try:
            with Image.open(io.BytesIO(content)) as opened:
                opened.load()
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"corrupt image: {exc}") from exc

        width, height = image.size
        self._validate_dimensions(width, height)
        phash = perceptual_hash(image)
        confidence = quality_score(image, candidate, perfume)

        filename = f"{safe_filename(perfume.perfume_id)}_{phash[:12]}"
        original_ext = extension_for_image(content_type, image.format)
        original_rel = Path("originals") / f"{filename}{original_ext}"
        image_rel = Path("webp") / f"{filename}.webp"
        thumb_rel = Path("thumbnails") / f"{filename}.webp"

        with hash_lock:
            if phash in known_hashes:
                return manifest_row(
                    perfume,
                    candidate=candidate,
                    status="duplicate",
                    error_message="duplicate perceptual hash",
                    width=width,
                    height=height,
                    phash=phash,
                    confidence_score=confidence,
                )
            known_hashes.add(phash)
            ensure_asset_dirs(output_dir)
            (output_dir / original_rel).write_bytes(content)
            main_image = ImageOps.contain(image, self.config.image_max_size)
            main_image.save(output_dir / image_rel, format="WEBP", quality=self.config.webp_quality, method=6)
            thumb_image = ImageOps.contain(image, self.config.thumbnail_size)
            thumb_image.save(output_dir / thumb_rel, format="WEBP", quality=self.config.webp_quality, method=6)

        return manifest_row(
            perfume,
            candidate=candidate,
            status="ok",
            image_path=image_rel.as_posix(),
            thumbnail_path=thumb_rel.as_posix(),
            original_path=original_rel.as_posix(),
            width=width,
            height=height,
            phash=phash,
            confidence_score=confidence,
        )

    def _download(self, candidate: ImageCandidate) -> tuple[bytes, str]:
        response = self.client.get(candidate.image_url)
        if response.status_code != 200:
            raise ValueError(f"HTTP status {response.status_code}")
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type not in RASTER_IMAGE_MIME_TYPES:
            raise ValueError(f"not an image content type: {content_type or 'missing'}")
        length = safe_int(response.headers.get("content-length"))
        if length and length > self.config.max_bytes:
            raise ValueError(f"image too large: {length} bytes")
        return response.content, content_type

    def _validate_bytes(self, content: bytes, content_type: str) -> None:
        if content_type not in RASTER_IMAGE_MIME_TYPES:
            raise ValueError(f"not an image content type: {content_type or 'missing'}")
        if len(content) < self.config.min_bytes:
            raise ValueError(f"image too small: {len(content)} bytes")
        if len(content) > self.config.max_bytes:
            raise ValueError(f"image too large: {len(content)} bytes")

    def _validate_dimensions(self, width: int, height: int) -> None:
        if width < self.config.min_width or height < self.config.min_height:
            raise ValueError(f"image dimensions too small: {width}x{height}")
        if width * height > self.config.max_pixels:
            raise ValueError(f"image dimensions too large: {width}x{height}")


class PerfumeImagePipeline:
    """Coordinate providers, cache, dedupe, and manifest updates."""

    def __init__(
        self,
        output_dir: Path,
        providers: list[ImageProvider],
        client: PoliteHttpClient,
        options: PipelineOptions,
        existing_manifest: pd.DataFrame | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.providers = providers
        self.client = client
        self.options = options
        self.cache = RequestCache(output_dir / "metadata" / "request_cache.json")
        if options.clear_cache:
            self.cache.clear()
        self.processor = ImageProcessor(client)
        self.provider_cache_fingerprint = provider_cache_fingerprint(providers)
        self.hash_lock = threading.Lock()
        self.existing_manifest = existing_manifest if existing_manifest is not None else empty_manifest()
        self.existing_by_id = {
            str(row.get("perfume_id")): row.to_dict()
            for _, row in self.existing_manifest.iterrows()
            if str(row.get("perfume_id") or "")
        }
        self.known_hashes = {
            str(value)
            for value in self.existing_manifest.loc[
                self.existing_manifest.get("status", pd.Series(dtype=str)).astype(str) == "ok",
                "phash",
            ].dropna()
            if str(value)
        }

    def process(self, perfume: PerfumeRecord) -> dict[str, Any]:
        existing = self.existing_by_id.get(perfume.perfume_id)
        if existing and not self.options.force and manifest_image_exists(self.output_dir, existing):
            return normalize_manifest_row(existing, perfume)
        if self.options.dry_run:
            return manifest_row(perfume, status="dry_run", error_message="dry run: no network or image download")

        candidates = self._candidates_for(perfume)
        if not candidates:
            return manifest_row(perfume, status="missing", error_message=self._missing_candidates_message())

        errors: list[str] = []
        for candidate in sorted(candidates, key=lambda item: item.confidence_hint, reverse=True)[
            : self.options.max_candidates
        ]:
            row = self.processor.process_candidate(
                perfume,
                candidate,
                self.output_dir,
                self.known_hashes,
                self.hash_lock,
            )
            if row["status"] == "ok":
                return row
            errors.append(f"{candidate.provider}:{row['status']}:{row['error_message']}")

        return manifest_row(
            perfume,
            status="error",
            error_message="; ".join(errors[:4]) or "all candidates failed validation",
        )

    def _candidates_for(self, perfume: PerfumeRecord) -> list[ImageCandidate]:
        cache_key = self._cache_key_for(perfume)
        cached = self.cache.get(cache_key)
        if cached is not None:
            log_event(LOGGER, "info", "candidate_cache_hit", perfume_id=perfume.perfume_id, count=len(cached))
            return cached

        candidates: list[ImageCandidate] = []
        provider_failed = False
        for provider in self.providers:
            if getattr(provider, "disabled_reason", ""):
                provider_failed = True
                continue
            try:
                provider_candidates = provider.search(perfume)
            except ProviderTemporaryError as exc:
                provider_failed = True
                log_event(
                    LOGGER,
                    "warning",
                    "provider_temporarily_unavailable",
                    perfume_id=perfume.perfume_id,
                    provider=provider.name,
                    error=str(exc),
                )
                continue
            except Exception as exc:
                provider_failed = True
                log_event(
                    LOGGER,
                    "warning",
                    "provider_failed",
                    perfume_id=perfume.perfume_id,
                    provider=provider.name,
                    error=str(exc),
                )
                continue
            if getattr(provider, "disabled_reason", ""):
                provider_failed = True
            candidates.extend(provider_candidates)
            if provider_candidates:
                log_event(
                    LOGGER,
                    "info",
                    "provider_candidates",
                    perfume_id=perfume.perfume_id,
                    provider=provider.name,
                    count=len(provider_candidates),
                )
        candidates = dedupe_candidates(candidates)
        if candidates or not provider_failed:
            self.cache.set(cache_key, candidates, complete=not provider_failed)
        return candidates

    def _cache_key_for(self, perfume: PerfumeRecord) -> str:
        payload = f"{self.provider_cache_fingerprint}:{perfume.search_key}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _missing_candidates_message(self) -> str:
        disabled = [
            f"{provider.name}:{getattr(provider, 'disabled_reason')}"
            for provider in self.providers
            if getattr(provider, "disabled_reason", "")
        ]
        if disabled:
            return "no provider returned usable candidates; disabled providers: " + ", ".join(disabled[:4])
        return "no provider returned usable candidates"


def run_image_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    options: PipelineOptions | None = None,
) -> pd.DataFrame:
    """Run the full image pipeline and write CSV/parquet manifests."""

    options = options or PipelineOptions()
    output = Path(output_dir)
    ensure_asset_dirs(output)
    perfumes = load_perfume_catalog(input_path)
    existing = read_manifest(output)
    selected = select_perfumes_for_run(perfumes, existing, options)
    log_event(
        LOGGER,
        "info",
        "image_pipeline_start",
        input_path=str(input_path),
        output_dir=str(output),
        selected=len(selected),
        dry_run=options.dry_run,
        workers=options.workers,
    )

    client = PoliteHttpClient(delay=options.delay, user_agent=configured_user_agent(options.user_agent))
    providers = build_providers(client)
    pipeline = PerfumeImagePipeline(output, providers, client, options, existing_manifest=existing)
    rows: list[dict[str, Any]] = []
    interrupted = False
    try:
        if options.workers <= 1 or len(selected) <= 1:
            for perfume in selected:
                rows.append(pipeline.process(perfume))
        else:
            from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

            executor = ThreadPoolExecutor(max_workers=max(1, int(options.workers)))
            pending = set()
            perfume_iter = iter(selected)
            max_in_flight = max(1, int(options.workers)) * 2
            try:
                for _ in range(max_in_flight):
                    try:
                        pending.add(executor.submit(pipeline.process, next(perfume_iter)))
                    except StopIteration:
                        break

                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        rows.append(future.result())
                        try:
                            pending.add(executor.submit(pipeline.process, next(perfume_iter)))
                        except StopIteration:
                            pass
            except KeyboardInterrupt:
                interrupted = True
                log_event(LOGGER, "warning", "image_pipeline_interrupted", completed=len(rows), selected=len(selected))
                for future in pending:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)
    except KeyboardInterrupt:
        interrupted = True
        log_event(LOGGER, "warning", "image_pipeline_interrupted", completed=len(rows), selected=len(selected))
    finally:
        client.close()

    updated = merge_manifest(existing, rows)
    write_manifest(updated, output)
    status_counts = updated["status"].value_counts(dropna=False).to_dict() if not updated.empty else {}
    event = "image_pipeline_interrupted_saved" if interrupted else "image_pipeline_complete"
    log_event(LOGGER, "info", event, rows=len(updated), statuses=status_counts)
    if interrupted:
        updated.attrs["interrupted"] = True
    return updated


def load_perfume_catalog(path: str | Path) -> list[PerfumeRecord]:
    """Load a CSV/parquet catalog and normalize core columns."""

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {data_path}")
    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        try:
            df = load_perfume_csv(data_path)
        except Exception:
            df = pd.read_csv(data_path)

    rename_candidates = {
        "name": "name",
        "perfume_name": "name",
        "Perfume": "name",
        "Brand": "brand",
    }
    df = df.rename(columns={source: target for source, target in rename_candidates.items() if source in df.columns})
    if "perfume_id" not in df.columns:
        df.insert(0, "perfume_id", make_stable_ids(df))
    required = {"perfume_id", "name", "brand"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {', '.join(missing)}")

    records: list[PerfumeRecord] = []
    for _, row in df.iterrows():
        perfume_id = clean_text(row.get("perfume_id"))
        name = clean_text(row.get("name"))
        brand = clean_text(row.get("brand"))
        if not perfume_id or not name or not brand:
            continue
        records.append(PerfumeRecord(perfume_id=perfume_id, name=name, brand=brand))
    return records


def normalize_perfume_search_name(value: str) -> str:
    """Normalize perfume/brand text for lookup only, not display."""

    text = str(value or "").lower()
    text = re.sub(r"['’`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for term in sorted(SEARCH_NOISE_TERMS, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(term)}\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_providers(client: PoliteHttpClient) -> list[ImageProvider]:
    """Build the default provider chain in priority order."""

    providers: list[ImageProvider] = [
        OfficialBrandProvider(client),
        GoogleCustomSearchProvider(client),
        OpenverseProvider(client),
        WikimediaCommonsProvider(client),
        SearchFallbackProvider(client),
    ]
    return providers


def provider_cache_fingerprint(providers: Iterable[ImageProvider]) -> str:
    """Fingerprint provider configuration so stale empty caches do not mask new APIs."""

    payload = [provider_cache_token(provider) for provider in providers]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def provider_cache_token(provider: ImageProvider) -> dict[str, Any]:
    name = clean_text(getattr(provider, "name", provider.__class__.__name__))
    token: dict[str, Any] = {
        "name": name,
        "disabled_reason": clean_text(getattr(provider, "disabled_reason", "")),
    }
    for attr in (
        "allow_downloads",
        "allow_unlicensed",
        "endpoint",
        "bing_endpoint",
        "generic_endpoint",
        "hl",
        "gl",
        "reusable_rights_filter",
    ):
        if hasattr(provider, attr):
            token[attr] = cache_safe_value(getattr(provider, attr))
    for attr in ("api_key", "search_engine_id", "bing_key", "generic_key"):
        if hasattr(provider, attr):
            value = clean_text(getattr(provider, attr))
            token[attr] = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12] if value else ""
    return token


def cache_safe_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    text = clean_text(value)
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def configured_user_agent(value: str = "") -> str:
    """Return the polite User-Agent used for API and image requests."""

    return (
        clean_text(value)
        or clean_text(os.environ.get("OLFACTORY2VEC_HTTP_USER_AGENT"))
        or USER_AGENT
    )


def select_perfumes_for_run(
    perfumes: list[PerfumeRecord],
    existing: pd.DataFrame,
    options: PipelineOptions,
) -> list[PerfumeRecord]:
    rows = perfumes[max(0, options.offset) :]
    if existing.empty or options.force:
        selected = rows
    elif options.retry_failed:
        retry_ids = set(
            existing.loc[
                existing["status"].astype(str).isin({"missing", "error", "duplicate", "dry_run"}),
                "perfume_id",
            ].astype(str)
        )
        selected = [perfume for perfume in rows if perfume.perfume_id in retry_ids]
    elif options.skip_existing:
        existing_ids = set(existing["perfume_id"].astype(str))
        selected = [perfume for perfume in rows if perfume.perfume_id not in existing_ids]
    else:
        selected = rows
    if options.limit is not None and options.limit >= 0:
        selected = selected[: int(options.limit)]
    return selected


def ensure_asset_dirs(output_dir: Path) -> None:
    for name in ("originals", "webp", "thumbnails", "metadata"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def read_manifest(output_dir: str | Path) -> pd.DataFrame:
    output = Path(output_dir)
    db_path = output / MANIFEST_DB_FILENAME
    parquet_path = output / "image_manifest.parquet"
    csv_path = output / "image_manifest.csv"
    if db_path.exists():
        try:
            return read_manifest_db(output)
        except Exception as exc:
            log_event(LOGGER, "warning", "manifest_db_read_failed", path=str(db_path), error=str(exc))
    if parquet_path.exists():
        try:
            return normalize_manifest_frame(pd.read_parquet(parquet_path))
        except Exception as exc:
            log_event(LOGGER, "warning", "manifest_parquet_read_failed", path=str(parquet_path), error=str(exc))
    if csv_path.exists():
        return normalize_manifest_frame(pd.read_csv(csv_path))
    return empty_manifest()


def write_manifest(df: pd.DataFrame, output_dir: str | Path) -> None:
    output = Path(output_dir)
    ensure_asset_dirs(output)
    normalized = normalize_manifest_frame(df)
    write_manifest_db(normalized, output)
    normalized.to_csv(output / "image_manifest.csv", index=False)
    try:
        normalized.to_parquet(output / "image_manifest.parquet", index=False)
    except Exception as exc:
        log_event(LOGGER, "warning", "manifest_parquet_write_failed", path=str(output / "image_manifest.parquet"), error=str(exc))


def read_manifest_db(output_dir: str | Path) -> pd.DataFrame:
    """Read the local SQLite image manifest."""

    db_path = Path(output_dir) / MANIFEST_DB_FILENAME
    if not db_path.exists():
        return empty_manifest()
    with sqlite3.connect(db_path) as connection:
        table_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (MANIFEST_DB_TABLE,),
        ).fetchone()
        if not table_exists:
            return empty_manifest()
        rows = pd.read_sql_query(
            f"SELECT {', '.join(MANIFEST_COLUMNS)} FROM {MANIFEST_DB_TABLE}",
            connection,
        )
    return normalize_manifest_frame(rows)


def write_manifest_db(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Write the local SQLite image manifest used by the web service."""

    output = Path(output_dir)
    ensure_asset_dirs(output)
    db_path = output / MANIFEST_DB_FILENAME
    normalized = normalize_manifest_frame(df)
    rows = [sqlite_manifest_row(row) for _, row in normalized.iterrows()]
    columns = ", ".join(MANIFEST_COLUMNS)
    placeholders = ", ".join(["?"] * len(MANIFEST_COLUMNS))
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {MANIFEST_DB_TABLE} (
                perfume_id TEXT PRIMARY KEY,
                brand TEXT NOT NULL DEFAULT '',
                name TEXT NOT NULL DEFAULT '',
                image_path TEXT NOT NULL DEFAULT '',
                thumbnail_path TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                source_domain TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL DEFAULT '',
                license TEXT NOT NULL DEFAULT '',
                author TEXT NOT NULL DEFAULT '',
                attribution_required INTEGER NOT NULL DEFAULT 0,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                phash TEXT NOT NULL DEFAULT '',
                confidence_score REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                fetched_at TEXT NOT NULL DEFAULT '',
                original_path TEXT NOT NULL DEFAULT ''
            )
            """
        )
        connection.execute(f"DELETE FROM {MANIFEST_DB_TABLE}")
        if rows:
            connection.executemany(
                f"INSERT OR REPLACE INTO {MANIFEST_DB_TABLE} ({columns}) VALUES ({placeholders})",
                rows,
            )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{MANIFEST_DB_TABLE}_status ON {MANIFEST_DB_TABLE}(status)"
        )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{MANIFEST_DB_TABLE}_source_domain ON {MANIFEST_DB_TABLE}(source_domain)"
        )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{MANIFEST_DB_TABLE}_phash ON {MANIFEST_DB_TABLE}(phash)"
        )
        connection.commit()


def empty_manifest() -> pd.DataFrame:
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def normalize_manifest_frame(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column in MANIFEST_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = "" if column not in {"width", "height", "confidence_score"} else 0
    normalized = normalized[MANIFEST_COLUMNS]
    text_columns = [
        "perfume_id",
        "brand",
        "name",
        "image_path",
        "thumbnail_path",
        "source_url",
        "source_domain",
        "provider",
        "license",
        "author",
        "phash",
        "status",
        "error_message",
        "fetched_at",
        "original_path",
    ]
    for column in text_columns:
        normalized[column] = normalized[column].fillna("").astype(str)
    normalized["attribution_required"] = normalized["attribution_required"].apply(as_bool)
    normalized["width"] = pd.to_numeric(normalized["width"], errors="coerce").fillna(0).astype(int)
    normalized["height"] = pd.to_numeric(normalized["height"], errors="coerce").fillna(0).astype(int)
    normalized["confidence_score"] = (
        pd.to_numeric(normalized["confidence_score"], errors="coerce").fillna(0.0).astype(float)
    )
    return normalized


def sqlite_manifest_row(row: pd.Series) -> tuple[Any, ...]:
    payload = normalize_manifest_row(row)
    payload["attribution_required"] = 1 if as_bool(payload.get("attribution_required")) else 0
    payload["width"] = safe_int(payload.get("width"))
    payload["height"] = safe_int(payload.get("height"))
    try:
        payload["confidence_score"] = float(payload.get("confidence_score") or 0.0)
    except (TypeError, ValueError):
        payload["confidence_score"] = 0.0
    return tuple(payload.get(column, "") for column in MANIFEST_COLUMNS)


def merge_manifest(existing: pd.DataFrame, rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return normalize_manifest_frame(existing)
    updated_by_id = {
        str(row.get("perfume_id")): normalize_manifest_row(row)
        for _, row in normalize_manifest_frame(existing).iterrows()
    }
    for row in rows:
        updated_by_id[str(row.get("perfume_id"))] = normalize_manifest_row(row)
    return normalize_manifest_frame(pd.DataFrame(updated_by_id.values()))


def manifest_row(
    perfume: PerfumeRecord,
    candidate: ImageCandidate | None = None,
    status: str = "missing",
    error_message: str = "",
    image_path: str = "",
    thumbnail_path: str = "",
    original_path: str = "",
    width: int = 0,
    height: int = 0,
    phash: str = "",
    confidence_score: float = 0.0,
) -> dict[str, Any]:
    return {
        "perfume_id": perfume.perfume_id,
        "brand": perfume.brand,
        "name": perfume.name,
        "image_path": image_path,
        "thumbnail_path": thumbnail_path,
        "source_url": candidate.source_url if candidate else "",
        "source_domain": candidate.source_domain if candidate else "",
        "provider": candidate.provider if candidate else "",
        "license": candidate.license if candidate else "",
        "author": candidate.author if candidate else "",
        "attribution_required": bool(candidate.attribution_required) if candidate else False,
        "width": int(width or 0),
        "height": int(height or 0),
        "phash": phash,
        "confidence_score": round(float(confidence_score or 0.0), 4),
        "status": status,
        "error_message": error_message,
        "fetched_at": utc_now(),
        "original_path": original_path,
    }


def normalize_manifest_row(row: dict[str, Any] | pd.Series, perfume: PerfumeRecord | None = None) -> dict[str, Any]:
    payload = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    if perfume:
        payload["perfume_id"] = perfume.perfume_id
        payload["brand"] = perfume.brand
        payload["name"] = perfume.name
    for column in MANIFEST_COLUMNS:
        payload.setdefault(column, "" if column not in {"width", "height", "confidence_score"} else 0)
    return {column: payload.get(column) for column in MANIFEST_COLUMNS}


def manifest_image_exists(output_dir: Path, row: dict[str, Any]) -> bool:
    if str(row.get("status")) != "ok":
        return False
    image_path = str(row.get("image_path") or "")
    thumb_path = str(row.get("thumbnail_path") or "")
    return bool(image_path and thumb_path and (output_dir / image_path).exists() and (output_dir / thumb_path).exists())


def perceptual_hash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a compact average perceptual hash without extra dependencies."""

    gray = ImageOps.grayscale(image)
    resized = gray.resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32)
    threshold = float(pixels.mean())
    bits = pixels > threshold
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bool(bit))
    return f"{value:0{hash_size * hash_size // 4}x}"


def quality_score(image: Image.Image, candidate: ImageCandidate, perfume: PerfumeRecord) -> float:
    width, height = image.size
    pixels = width * height
    resolution = min(1.0, pixels / float(650 * 650))
    ratio = width / max(height, 1)
    ratio_score = max(0.0, 1.0 - min(abs(ratio - 0.78) / 1.25, 1.0))
    center = center_object_score(image)
    source = {
        "official_brand": 1.0,
        "wikimedia_commons": 0.82,
        "google_custom_search": 0.58,
        "google_browser": 0.54,
        "search_fallback": 0.45,
    }.get(candidate.provider, 0.35)
    text = text_match_score(perfume, f"{candidate.image_url} {candidate.source_url} {candidate.alt_text}")
    score = 0.28 * resolution + 0.16 * ratio_score + 0.18 * center + 0.24 * source + 0.14 * text
    return max(0.0, min(1.0, score + candidate.confidence_hint * 0.08))


def center_object_score(image: Image.Image) -> float:
    small = ImageOps.grayscale(ImageOps.contain(image, (96, 96)))
    arr = np.asarray(small, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg = float(np.median(border))
    diff = np.abs(arr - bg)
    h, w = diff.shape
    center = diff[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4]
    outer = diff.copy()
    outer[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4] = 0
    center_signal = float(center.mean()) if center.size else 0.0
    outer_signal = float(outer.mean()) if outer.size else 0.0
    if center_signal <= 1e-6:
        return 0.0
    return max(0.0, min(1.0, (center_signal - outer_signal * 0.45) / 80.0))


def text_match_score(perfume: PerfumeRecord, text: str) -> float:
    haystack = normalize_perfume_search_name(text)
    if not haystack:
        return 0.0
    brand_tokens = set(normalize_perfume_search_name(perfume.brand).split())
    name_tokens = set(normalize_perfume_search_name(perfume.name).split())
    tokens = {token for token in brand_tokens | name_tokens if len(token) > 2}
    if not tokens:
        return 0.0
    hits = sum(1 for token in tokens if token in haystack)
    brand_hit = any(token in haystack for token in brand_tokens if len(token) > 2)
    return min(1.0, hits / max(len(tokens), 1) + (0.22 if brand_hit else 0.0))


def looks_like_product_image(image_url: str, alt: str, perfume: PerfumeRecord) -> bool:
    text = normalize_perfume_search_name(f"{image_url} {alt}")
    if not text:
        return False
    if any(term in text for term in ("logo", "icon", "sprite", "banner", "avatar")):
        return False
    if text_match_score(perfume, text) >= 0.25:
        return True
    suffix = Path(urlparse(image_url).path).suffix.lower()
    return suffix in IMAGE_EXTENSIONS and any(term in text for term in ("product", "bottle", "perfume", "parfum"))


def has_raster_image_extension(url: str) -> bool:
    suffix = Path(urlparse(str(url or "")).path).suffix.lower()
    return suffix in IMAGE_EXTENSIONS


def openverse_license_label(license_code: str, version: str = "") -> str:
    code = str(license_code or "").lower().strip()
    if code == "cc0":
        return f"CC0 {version}".strip()
    if code == "pdm":
        return "Public Domain Mark"
    if code == "by":
        return f"CC BY {version}".strip()
    if code == "by-sa":
        return f"CC BY-SA {version}".strip()
    return code.upper()


def is_reusable_license(value: str) -> bool:
    text = strip_html(value).lower()
    if not text:
        return False
    if any(marker in text for marker in NON_REUSABLE_LICENSE_MARKERS):
        return False
    return any(marker in text for marker in REUSABLE_LICENSE_MARKERS)


def is_public_domain_license(value: str) -> bool:
    text = strip_html(value).lower()
    return "cc0" in text or "public domain" in text or "publicdomain" in text


def load_brand_domain_config() -> dict[str, str]:
    inline = os.environ.get("OLFACTORY2VEC_OFFICIAL_BRAND_DOMAINS", "")
    if inline:
        try:
            payload = json.loads(inline)
            if isinstance(payload, dict):
                return {str(key): str(value) for key, value in payload.items()}
        except json.JSONDecodeError as exc:
            log_event(LOGGER, "warning", "brand_domain_config_invalid", error=str(exc))

    path = os.environ.get("OLFACTORY2VEC_BRAND_DOMAINS_FILE", "")
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        log_event(LOGGER, "warning", "brand_domain_config_missing", path=path)
        return {}
    if config_path.suffix.lower() == ".json":
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        return {str(key): str(value) for key, value in payload.items()}
    rows = pd.read_csv(config_path)
    if "brand" not in rows.columns or "domain" not in rows.columns:
        raise ValueError("Brand domain CSV must contain 'brand' and 'domain' columns.")
    return {str(row["brand"]): str(row["domain"]) for _, row in rows.iterrows()}


def make_stable_ids(df: pd.DataFrame) -> list[str]:
    ids: list[str] = []
    for idx, row in df.iterrows():
        raw = f"{row.get('brand', row.get('Brand', ''))}|{row.get('name', row.get('Perfume', ''))}|{idx}"
        ids.append(hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16])
    return ids


def dedupe_candidates(candidates: Iterable[ImageCandidate]) -> list[ImageCandidate]:
    seen: set[str] = set()
    deduped: list[ImageCandidate] = []
    for candidate in candidates:
        key = candidate.image_url.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def metadata_value(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key) or {}
    if isinstance(value, dict):
        return str(value.get("value") or "")
    return str(value or "")


def strip_html(value: str) -> str:
    return re.sub(r"\s+", " ", BeautifulSoup(str(value or ""), "html.parser").get_text(" ")).strip()


def extension_for_image(content_type: str, image_format: str | None) -> str:
    if content_type == "image/jpeg":
        return ".jpg"
    guessed = mimetypes.guess_extension(content_type or "")
    if guessed:
        return ".jpg" if guessed == ".jpe" else guessed
    if image_format:
        return f".{image_format.lower().replace('jpeg', 'jpg')}"
    return ".img"


def srcset_best_url(srcset: str) -> str:
    best_url = ""
    best_width = -1
    for item in srcset.split(","):
        parts = item.strip().split()
        if not parts:
            continue
        width = 0
        if len(parts) > 1 and parts[1].endswith("w"):
            width = safe_int(parts[1][:-1])
        if width >= best_width:
            best_width = width
            best_url = parts[0]
    return best_url


def normalize_origin(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    if not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


def slugify(value: str) -> str:
    normalized = normalize_perfume_search_name(value)
    return re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("._")
    return cleaned[:80] or "perfume"


def safe_int(value: Any) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "on"}


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def log_event(logger: logging.Logger, level: str, event: str, **fields: Any) -> None:
    payload = {"event": event, **fields}
    getattr(logger, level)(json.dumps(payload, ensure_ascii=False, sort_keys=True))
