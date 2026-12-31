"""Local-first price comparison service.

This module is intentionally data-first. It reads local JSON or CSV exports and
does not call retailer websites or APIs. Retailer adapters are stubs for later
official APIs, affiliate product feeds, or manually exported CSV files.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRICE_DATA_PATH = PROJECT_ROOT / "data" / "price_offers_sample.json"


@dataclass(frozen=True)
class Retailer:
    """Retailer metadata for local offers and future affiliate feeds."""

    name: str
    country: str = ""
    affiliate_network: str = ""
    feed_notes: str = ""
    data_source: str = "local"

    def to_api(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "country": self.country,
            "affiliate_network": self.affiliate_network,
            "feed_notes": self.feed_notes,
            "data_source": self.data_source,
        }


@dataclass(frozen=True)
class PriceOffer:
    """One local retailer offer for a perfume."""

    perfume_id: str
    perfume_name: str
    brand: str
    retailer: str
    retailer_country: str
    product_title: str
    size_ml: int | None
    concentration: str
    price: float | None
    currency: str
    shipping_price: float
    in_stock: bool
    product_url: str
    affiliate_url: str
    last_checked_at: str
    confidence_score: float
    match_reason: str
    sample_data: bool = True
    data_source: str = "sample_json"
    coupon_badge: str = ""
    retailer_trust_badge: str = ""

    @property
    def total_price(self) -> float | None:
        if self.price is None:
            return None
        return round(float(self.price) + float(self.shipping_price or 0.0), 2)

    @property
    def price_per_ml(self) -> float | None:
        if self.price is None or not self.size_ml or self.size_ml <= 0:
            return None
        return self.price / self.size_ml

    @property
    def availability(self) -> str:
        return "In stock" if self.in_stock else "Unavailable"

    @property
    def offer_url(self) -> str:
        return self.affiliate_url or self.product_url

    @property
    def offer_id(self) -> str:
        key = "|".join(
            [
                self.perfume_id,
                self.retailer,
                self.product_title,
                str(self.size_ml or ""),
                self.currency,
                str(self.price if self.price is not None else ""),
            ]
        )
        slug = _normalize_key(key).replace(" ", "-")
        return slug[:140] or "price-offer"

    def to_api(self, is_best_value: bool = False) -> dict[str, Any]:
        price_per_ml = self.price_per_ml
        shipping_label = "Free shipping" if self.shipping_price <= 0 else (
            f"Shipping {self.shipping_price:.2f} {self.currency}"
        )
        return {
            "offer_id": self.offer_id,
            "perfume_id": self.perfume_id,
            "perfume_name": self.perfume_name,
            "brand": self.brand,
            "retailer": self.retailer,
            "vendor": self.retailer,
            "retailer_country": self.retailer_country,
            "product_title": self.product_title,
            "size_ml": self.size_ml,
            "volume_ml": self.size_ml,
            "concentration": self.concentration,
            "price": round(float(self.price), 2) if self.price is not None else None,
            "currency": self.currency,
            "shipping_price": round(float(self.shipping_price), 2),
            "shipping": shipping_label,
            "total_price": self.total_price,
            "in_stock": self.in_stock,
            "is_available": self.in_stock,
            "availability": self.availability,
            "status": self.availability,
            "product_url": self.product_url,
            "affiliate_url": self.affiliate_url,
            "url": self.offer_url,
            "last_checked_at": self.last_checked_at,
            "last_updated": self.last_checked_at[:10],
            "confidence_score": round(float(self.confidence_score), 3),
            "match_reason": self.match_reason,
            "sample_data": self.sample_data,
            "data_source": self.data_source,
            "source": self.data_source,
            "coupon_badge": self.coupon_badge,
            "retailer_trust_badge": self.retailer_trust_badge,
            "price_per_ml": round(float(price_per_ml), 4) if price_per_ml is not None else None,
            "is_best_value": is_best_value,
        }


@dataclass(frozen=True)
class PriceSnapshot:
    """Ranked local offers and aggregate price intelligence for one perfume."""

    perfume_id: str
    offers: list[PriceOffer]
    best_offer: PriceOffer | None
    summary: dict[str, Any]
    data_status: str

    def to_api(self) -> dict[str, Any]:
        best_offer_id = self.best_offer.offer_id if self.best_offer else ""
        return {
            "perfume_id": self.perfume_id,
            "offers": [
                offer.to_api(is_best_value=offer.offer_id == best_offer_id)
                for offer in self.offers
            ],
            "best_offer": self.best_offer.to_api(is_best_value=True) if self.best_offer else None,
            "summary": self.summary,
            "data_status": self.data_status,
            "source": self.data_status,
        }


class PriceComparisonService:
    """Local price boundary for sample data and future retailer feed adapters."""

    def __init__(self, data_path: str | Path | None = None, project_root: str | Path | None = None) -> None:
        root = Path(project_root) if project_root else PROJECT_ROOT
        self.data_path = Path(data_path) if data_path else root / "data" / "price_offers_sample.json"
        self.retailers: dict[str, Retailer] = {}
        self.offers: list[PriceOffer] = []
        self._by_perfume_id: dict[str, list[PriceOffer]] = {}
        self._by_name_key: dict[str, list[PriceOffer]] = {}
        self.reload()

    def reload(self) -> None:
        """Reload local offers from disk."""

        self.retailers, self.offers = load_price_data(self.data_path)
        self._by_perfume_id = {}
        self._by_name_key = {}
        for offer in self.offers:
            if offer.perfume_id:
                self._by_perfume_id.setdefault(str(offer.perfume_id), []).append(offer)
            name_key = _offer_name_key(offer.brand, offer.perfume_name)
            if name_key:
                self._by_name_key.setdefault(name_key, []).append(offer)

    def get_price_offers(self, perfume_id: str) -> list[PriceOffer]:
        """Return ranked offers that exactly match a perfume id."""

        return rank_price_offers(self._by_perfume_id.get(str(perfume_id), []))

    def get_price_snapshot(
        self,
        perfume_id: str,
        perfume_name: str = "",
        brand: str = "",
    ) -> PriceSnapshot:
        """Return ranked offers, best offer, and summary for one perfume."""

        offers = list(self._by_perfume_id.get(str(perfume_id), []))
        if not offers:
            fallback_key = _offer_name_key(brand, perfume_name)
            offers = [
                _copy_for_requested_perfume(
                    offer,
                    perfume_id=str(perfume_id),
                    perfume_name=perfume_name,
                    brand=brand,
                    match_reason="normalized brand + perfume_name fallback",
                )
                for offer in self._by_name_key.get(fallback_key, [])
            ]

        ranked = rank_price_offers(offers)
        best_offer = ranked[0] if ranked else None
        return PriceSnapshot(
            perfume_id=str(perfume_id),
            offers=ranked,
            best_offer=best_offer,
            summary=summarize_price_offers(ranked),
            data_status=_data_status(ranked),
        )

    def offers_for_perfume(
        self,
        perfume_id: str,
        perfume_name: str = "",
        brand: str = "",
    ) -> dict[str, Any]:
        """Compatibility wrapper for the FastAPI perfume service."""

        return self.get_price_snapshot(perfume_id, perfume_name=perfume_name, brand=brand).to_api()


class BaseRetailerAdapter:
    """No-network adapter interface for future retailer integrations.

    Implementations should use official APIs, affiliate product feeds such as
    Awin/CJ/Rakuten exports, or manually exported CSV files. They should not
    scrape retailer pages automatically.
    """

    retailer_name = ""
    retailer_country = ""

    def search_product(self, perfume: dict[str, Any]) -> list[dict[str, Any]]:
        """Search a configured feed or API for one perfume.

        Current stubs do not make network calls. Future implementations can read
        local feed files or call official APIs when credentials and compliance
        rules are configured.
        """

        raise NotImplementedError("Connect an official API, affiliate feed, or manual export.")

    def normalize_offer(self, raw: dict[str, Any]) -> PriceOffer:
        """Convert one raw feed row into a PriceOffer."""

        raise NotImplementedError("Map feed fields into the PriceOffer schema.")

    def build_affiliate_url(self, url: str) -> str:
        """Build a tracked affiliate URL when a program is configured."""

        return url

    def fetch_offers(self, perfume: dict[str, Any]) -> list[PriceOffer]:
        """Return offers for a perfume from a compliant configured source."""

        return []


class NotinoAdapter(BaseRetailerAdapter):
    """Stub for Notino affiliate/product feed ingestion."""

    retailer_name = "Notino"
    retailer_country = "EU"


class SephoraAdapter(BaseRetailerAdapter):
    """Stub for Sephora official API, affiliate feed, or manual export ingestion."""

    retailer_name = "Sephora"
    retailer_country = "FR/US"


class DouglasAdapter(BaseRetailerAdapter):
    """Stub for Douglas affiliate/product feed ingestion."""

    retailer_name = "Douglas"
    retailer_country = "EU"


class TwistedLilyAdapter(BaseRetailerAdapter):
    """Stub for Twisted Lily affiliate/product feed ingestion."""

    retailer_name = "Twisted Lily"
    retailer_country = "US"


class CommodityFragrancesAdapter(BaseRetailerAdapter):
    """Stub for Commodity Fragrances partner/feed ingestion."""

    retailer_name = "Commodity Fragrances"
    retailer_country = "US"


def load_price_data(path: str | Path) -> tuple[dict[str, Retailer], list[PriceOffer]]:
    """Load retailers and offers from a local JSON or CSV file."""

    data_path = Path(path)
    if not data_path.exists():
        return {}, []
    if data_path.suffix.lower() == ".json":
        return _load_json_price_data(data_path)
    if data_path.suffix.lower() == ".csv":
        return _load_csv_price_data(data_path)
    raise ValueError(f"Unsupported price data format: {data_path.suffix}")


def rank_price_offers(offers: Iterable[PriceOffer]) -> list[PriceOffer]:
    """Rank offers server-side by stock, confidence, then total price."""

    return sorted(
        list(offers),
        key=lambda offer: (
            not offer.in_stock,
            -float(offer.confidence_score or 0.0),
            _total_price_for_sort(offer),
            offer.retailer.lower(),
            offer.product_title.lower(),
        ),
    )


def summarize_price_offers(offers: Iterable[PriceOffer]) -> dict[str, Any]:
    """Summarize available local offers without cross-currency conversion."""

    ranked = list(offers)
    available = [offer for offer in ranked if offer.in_stock and offer.total_price is not None]
    currency = _primary_currency(available or ranked)
    comparable = [offer for offer in available if not currency or offer.currency == currency]
    totals = [offer.total_price for offer in comparable if offer.total_price is not None]
    last_checked_at = max((offer.last_checked_at for offer in ranked if offer.last_checked_at), default="")

    min_price = min(totals) if totals else None
    max_price = max(totals) if totals else None
    price_spread = round(max_price - min_price, 2) if min_price is not None and max_price is not None else None

    return {
        "available_count": len(available),
        "min_price": round(float(min_price), 2) if min_price is not None else None,
        "max_price": round(float(max_price), 2) if max_price is not None else None,
        "currency": currency,
        "price_spread": price_spread,
        "last_checked_at": last_checked_at,
    }


def _load_json_price_data(path: Path) -> tuple[dict[str, Retailer], list[PriceOffer]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    retailers = {
        str(retailer.name).lower(): retailer
        for retailer in (
            _retailer_from_record(record)
            for record in payload.get("retailers", [])
            if isinstance(record, dict)
        )
    }
    offers = [
        _offer_from_record(record)
        for record in payload.get("offers", [])
        if isinstance(record, dict)
    ]
    return retailers, offers


def _load_csv_price_data(path: Path) -> tuple[dict[str, Retailer], list[PriceOffer]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {}, [_offer_from_record(row) for row in rows]


def _retailer_from_record(record: dict[str, Any]) -> Retailer:
    return Retailer(
        name=_clean_text(record.get("name") or record.get("retailer")),
        country=_clean_text(record.get("country")),
        affiliate_network=_clean_text(record.get("affiliate_network")),
        feed_notes=_clean_text(record.get("feed_notes")),
        data_source=_clean_text(record.get("data_source")) or "local",
    )


def _offer_from_record(record: dict[str, Any]) -> PriceOffer:
    return PriceOffer(
        perfume_id=_clean_text(record.get("perfume_id")),
        perfume_name=_clean_text(record.get("perfume_name")),
        brand=_clean_text(record.get("brand")),
        retailer=_clean_text(record.get("retailer")),
        retailer_country=_clean_text(record.get("retailer_country")),
        product_title=_clean_text(record.get("product_title")),
        size_ml=_optional_int(record.get("size_ml") or record.get("volume_ml")),
        concentration=_clean_text(record.get("concentration")),
        price=_optional_float(record.get("price")),
        currency=(_clean_text(record.get("currency")) or "EUR").upper(),
        shipping_price=float(_optional_float(record.get("shipping_price")) or 0.0),
        in_stock=_as_bool(record.get("in_stock", record.get("is_available", True))),
        product_url=_clean_text(record.get("product_url") or record.get("url")),
        affiliate_url=_clean_text(record.get("affiliate_url")),
        last_checked_at=_clean_text(record.get("last_checked_at") or record.get("last_updated")),
        confidence_score=float(_optional_float(record.get("confidence_score")) or 0.0),
        match_reason=_clean_text(record.get("match_reason")) or "local data",
        sample_data=_as_bool(record.get("sample_data", True)),
        data_source=_clean_text(record.get("data_source")) or "sample_json",
        coupon_badge=_clean_text(record.get("coupon_badge")),
        retailer_trust_badge=_clean_text(record.get("retailer_trust_badge")),
    )


def _copy_for_requested_perfume(
    offer: PriceOffer,
    perfume_id: str,
    perfume_name: str,
    brand: str,
    match_reason: str,
) -> PriceOffer:
    return PriceOffer(
        perfume_id=perfume_id,
        perfume_name=perfume_name or offer.perfume_name,
        brand=brand or offer.brand,
        retailer=offer.retailer,
        retailer_country=offer.retailer_country,
        product_title=offer.product_title,
        size_ml=offer.size_ml,
        concentration=offer.concentration,
        price=offer.price,
        currency=offer.currency,
        shipping_price=offer.shipping_price,
        in_stock=offer.in_stock,
        product_url=offer.product_url,
        affiliate_url=offer.affiliate_url,
        last_checked_at=offer.last_checked_at,
        confidence_score=offer.confidence_score,
        match_reason=match_reason,
        sample_data=offer.sample_data,
        data_source=offer.data_source,
        coupon_badge=offer.coupon_badge,
        retailer_trust_badge=offer.retailer_trust_badge,
    )


def _data_status(offers: list[PriceOffer]) -> str:
    if not offers:
        return "none"
    if all(offer.sample_data for offer in offers):
        return "sample"
    return "live"


def _primary_currency(offers: Iterable[PriceOffer]) -> str:
    counts: dict[str, int] = {}
    for offer in offers:
        currency = offer.currency or ""
        if currency:
            counts[currency] = counts.get(currency, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def _total_price_for_sort(offer: PriceOffer) -> float:
    total_price = offer.total_price
    return total_price if total_price is not None else float("inf")


def _offer_name_key(brand: str, perfume_name: str) -> str:
    return _normalize_key(f"{brand} {perfume_name}")


def _normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    number = _optional_float(value)
    if number is None:
        return None
    return int(number)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    normalized = str(value).strip().lower()
    return normalized in {"1", "true", "yes", "y", "in stock", "available", "limited stock"}
