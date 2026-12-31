"""Reusable serving layer for perfume exploration.

This package contains catalog, filtering, and retrieval logic that can be used
by the current FastAPI web app or by a future frontend/API surface.
"""

from olfactory2vec.serving.perfume_service import DataSource, PerfumeService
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
)
from olfactory2vec.serving.product_services import ArticleService
from olfactory2vec.serving.vector_index import is_complete_embeddings_dir

__all__ = [
    "ArticleService",
    "BaseRetailerAdapter",
    "CommodityFragrancesAdapter",
    "DataSource",
    "DouglasAdapter",
    "NotinoAdapter",
    "PerfumeService",
    "PriceComparisonService",
    "PriceOffer",
    "PriceSnapshot",
    "Retailer",
    "SephoraAdapter",
    "TwistedLilyAdapter",
    "is_complete_embeddings_dir",
]
