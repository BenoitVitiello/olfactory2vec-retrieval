"""Combine independently fitted retrieval scores with fixed, saved weights."""

from dataclasses import dataclass
import numpy as np
from olfactory2vec.scoring import ScoringContext


def check_model_catalog(model, expected_ids):
    """Check IDs carried by scorers and their nested feature stores."""
    expected = list(map(str, expected_ids))
    candidates = [getattr(model, "perfume_ids", None)]
    for field in ("components", "graph", "features"):
        value = getattr(model, field, None)
        candidates.append(getattr(value, "perfume_ids", None))
        catalog = getattr(value, "catalog", None)
        if catalog is not None:
            candidates.append(catalog.perfume_id)
    context = getattr(model, "context", None)
    if context is not None:
        candidates.append(context.metadata.perfume_id)
    for ids in candidates:
        if ids is not None and list(map(str, ids)) != expected:
            raise ValueError("Model and catalog perfume ID order differ")
    for member in getattr(model, "models", []):
        check_model_catalog(member, expected)
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        check_model_catalog(base_model, expected)


def normalize_scores(values, mode="minmax", perfume_ids=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("A finite one-dimensional score vector is required")
    if mode == "minmax":
        span = np.ptp(values)
        return (values - values.min()) / span if span > 1e-12 else np.zeros_like(values)
    if mode not in {"rrf10", "rrf60"}:
        raise ValueError("Unknown ensemble score normalization")
    if perfume_ids is None or len(perfume_ids) != len(values):
        raise ValueError("Stable perfume IDs are required for rank fusion")
    ids = np.asarray(perfume_ids, dtype=str)
    order = np.lexsort((ids, -values))
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    constant = 10 if mode == "rrf10" else 60
    return (constant + 1) / (constant + ranks)


@dataclass
class MetadataReference:
    context: ScoringContext
    normalize_brand: bool = False

    @classmethod
    def from_catalog(cls, catalog, normalize_brand=False):
        frame = catalog.copy()
        if normalize_brand:
            frame["brand"] = (
                frame.get("brand_normalized", frame.brand)
                .fillna("")
                .astype(str)
                .str.casefold()
            )
            frame["gender"] = (
                frame.gender.fillna("").astype(str).str.strip().str.casefold()
            )
        # Only metadata scores are used. No old embeddings enter this reference.
        return cls(
            ScoringContext(frame, np.zeros((len(frame), 1), dtype=np.float32)),
            normalize_brand,
        )

    def score(self, index):
        return self.context.metadata_composite_scores(index)


@dataclass
class ScoreEnsemble:
    models: list
    weights: list[float]
    perfume_ids: np.ndarray
    mode: str = "minmax"
    names: tuple = ()

    def __post_init__(self):
        if len(self.models) != len(self.weights) or not self.models:
            raise ValueError("Every component needs one weight")
        weights = np.asarray(self.weights, dtype=float)
        if (
            not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1)
        ):
            raise ValueError("Ensemble weights must be nonnegative and sum to one")
        for model in self.models:
            check_model_catalog(model, self.perfume_ids)

    def score(self, index):
        result = np.zeros(len(self.perfume_ids), dtype=np.float64)
        for model, weight in zip(self.models, self.weights, strict=True):
            result += weight * normalize_scores(
                model.score(index), self.mode, self.perfume_ids
            )
        return result
