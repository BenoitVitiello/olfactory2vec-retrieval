"""Small product-service boundaries for future web features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from olfactory2vec.serving.price_service import (
    BaseRetailerAdapter,
    CommodityFragrancesAdapter,
    DouglasAdapter,
    NotinoAdapter,
    PriceComparisonService,
    PriceOffer,
    PriceSnapshot,
    Retailer,
    SephoraAdapter,
    TwistedLilyAdapter,
    rank_price_offers,
)


@dataclass(frozen=True)
class Article:
    slug: str
    title: str
    category: str
    excerpt: str
    published_at: str
    read_minutes: int

    def to_api(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.title,
            "category": self.category,
            "excerpt": self.excerpt,
            "published_at": self.published_at,
            "read_minutes": self.read_minutes,
        }


class ArticleService:
    """Mock-ready article boundary for future Markdown or CMS storage."""

    def __init__(self) -> None:
        self.articles = [
            Article(
                slug="how-olfactory-similarity-works",
                title="How olfactory similarity works",
                category="guides",
                excerpt="A practical overview of note pyramids, accords, and embedding retrieval.",
                published_at="2026-05-31",
                read_minutes=5,
            ),
            Article(
                slug="citrus-vanilla-pairings",
                title="Citrus and vanilla pairings",
                category="olfactory notes",
                excerpt="Why bright citrus notes can still point toward warm gourmand perfumes.",
                published_at="2026-05-31",
                read_minutes=4,
            ),
        ]

    def list_articles(self) -> dict[str, Any]:
        return {"results": [article.to_api() for article in self.articles]}

    def get_article(self, slug: str) -> dict[str, Any]:
        for article in self.articles:
            if article.slug == slug:
                return article.to_api()
        raise KeyError(f"Article not found: {slug}")
