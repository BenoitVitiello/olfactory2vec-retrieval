"""Nonnegative mixtures of descriptor scores and explicit metadata features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from olfactory2vec.evaluation.baselines import (
    _accord_matrix,
    _jaccard_scores,
    _layer_weighted_matrix,
    _metadata_parts,
)
from olfactory2vec.evaluation.scientific_reset_protocol import normalize_identity_text
from olfactory2vec.experiments.content_models import (
    ContentFeatures,
    build_content_model,
)


COMPONENTS = (
    "layer_jaccard",
    "atomic_cosine",
    "bm25",
    "accord_jaccard",
    "same_brand",
    "same_gender",
    "year_proximity",
    "rating",
)
CANONICAL_WEIGHTS = np.asarray([0.50, 0, 0, 0.18, 0.12, 0.08, 0.07, 0.05])
COSINE_CONFIG = dict(family="cosine", layer_mix=0.5, accord_weight=0.5, idf_power=0.5)
BM25_CONFIG = dict(family="bm25", layer_mix=0.5, accord_weight=0.5, b=0.5, k1=1.2)


def weighted_sum(weights, component_values):
    """Use the same arithmetic order for cached and live component scores."""
    result = np.zeros(component_values.shape[1:], dtype=np.float64)
    for weight, component in zip(weights, component_values, strict=True):
        if weight != 0:
            result += weight * component
    return result


@dataclass
class HybridComponents:
    """All components have comparable [0, 1] score ranges."""

    layer_matrix: object
    layer_counts: np.ndarray
    accord_matrix: object
    accord_counts: np.ndarray
    metadata: dict[str, np.ndarray]
    cosine: object
    bm25: object
    perfume_ids: np.ndarray
    normalize_brand: bool = False
    normalize_gender: bool = False

    @classmethod
    def from_catalog(
        cls, catalog: pd.DataFrame, *, normalize_brand=False, normalize_gender=False
    ):
        features = ContentFeatures.from_catalog(catalog)
        layer_matrix, layer_counts = _layer_weighted_matrix(
            catalog, {"top": 0.25, "heart": 0.35, "base": 0.40}
        )
        accord_matrix, accord_counts = _accord_matrix(catalog)
        metadata = _metadata_parts(catalog)
        if normalize_brand:
            brands = catalog.get(
                "brand_normalized", catalog["brand"].map(normalize_identity_text)
            )
            metadata["brand"] = (
                brands.fillna("").astype(str).str.strip().str.casefold().to_numpy()
            )
        if normalize_gender:
            # The local catalogue contains only women/men/unisex/empty. Case
            # and outer spacing are normalized; no unobserved aliases are added.
            metadata["gender"] = (
                catalog["gender"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.casefold()
                .to_numpy()
            )
        return cls(
            layer_matrix,
            layer_counts,
            accord_matrix,
            accord_counts,
            metadata,
            build_content_model(catalog, COSINE_CONFIG, features=features),
            build_content_model(catalog, BM25_CONFIG, features=features),
            catalog.perfume_id.astype(str).to_numpy(),
            bool(normalize_brand),
            bool(normalize_gender),
        )

    def score_components(self, source_idx: int) -> np.ndarray:
        notes = _jaccard_scores(self.layer_matrix, self.layer_counts, source_idx)
        accords = _jaccard_scores(self.accord_matrix, self.accord_counts, source_idx)
        cosine = self.cosine.score(source_idx)
        bm25 = self.bm25.score(source_idx)
        bm25 = bm25 / max(float(bm25.max()), 1e-12)
        brand = (self.metadata["brand"] == self.metadata["brand"][source_idx]).astype(
            float
        )
        gender = (
            self.metadata["gender"] == self.metadata["gender"][source_idx]
        ).astype(float)
        years = self.metadata["year"]
        if np.isfinite(years[source_idx]):
            year = 1 - np.minimum(np.abs(years - years[source_idx]), 50) / 50
            year = np.where(np.isfinite(year), year, 0)
        else:
            year = np.zeros_like(notes)
        return np.asarray(
            [
                notes,
                cosine,
                bm25,
                accords,
                brand,
                gender,
                year,
                self.metadata["rating"],
            ],
            dtype=np.float64,
        )


@dataclass
class TransparentHybrid:
    components: HybridComponents
    weights: np.ndarray
    regime: str = "metadata"

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=np.float64)
        if (
            self.weights.shape != (len(COMPONENTS),)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("One finite weight is required per component")
        if (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("Weights must be nonnegative and have positive total mass")
        if self.regime not in {"content", "metadata"}:
            raise ValueError("Unknown hybrid regime")
        if self.regime == "content" and self.weights[4:].sum() != 0:
            raise ValueError("The content regime cannot use metadata weights")
        # Preserve already-normalized saved weights exactly. Re-normalizing a
        # float64 sum of 1 + epsilon can change otherwise tied candidate scores.
        if not np.isclose(self.weights.sum(), 1.0, rtol=0, atol=1e-12):
            self.weights = self.weights / self.weights.sum()

    def score(self, source_idx: int) -> np.ndarray:
        return weighted_sum(self.weights, self.components.score_components(source_idx))


def predefined_hybrid_grid() -> list[dict]:
    """Two fixed grids, selected on inner data; no adaptive validation search."""
    grid = []
    for regime, dimensions in (("content", 4), ("metadata", 8)):
        points = qmc.Sobol(d=dimensions, scramble=True, seed=20260906).random_base2(m=7)
        for index, point in enumerate(points):
            if regime == "metadata" and index >= 64:
                # Half of the metadata grid explores around a mixed lexical
                # reference; the other half covers the whole positive simplex.
                reference = np.asarray([0.20, 0.15, 0.15, 0.18, 0.12, 0.08, 0.07, 0.05])
                weights = reference * np.exp(np.log(5) * (2 * point - 1))
            else:
                weights = -np.log(np.maximum(point, 1e-12))
            weights = weights / weights.sum()
            if dimensions == 4:
                weights = np.pad(weights, (0, 4))
            grid.append(
                {"regime": regime, "source": "sobol", "weights": weights.tolist()}
            )
        if regime == "content":
            anchors = [np.eye(8)[index] for index in range(4)]
            anchors.append(np.asarray([0.25, 0.25, 0.25, 0.25, 0, 0, 0, 0]))
            for index in range(3):
                value = np.zeros(8)
                value[index], value[3] = 0.50, 0.18
                anchors.append(value)
        else:
            anchors = []
            for lexical in range(3):
                for metadata_scale in (0.5, 1.0, 2.0):
                    value = CANONICAL_WEIGHTS.copy()
                    value[0] = 0
                    value[lexical] = 0.50
                    value[4:] *= metadata_scale
                    anchors.append(value)
        for index, weights in enumerate(anchors):
            weights = weights / weights.sum()
            grid.append(
                {
                    "regime": regime,
                    "source": f"anchor_{index}",
                    "weights": weights.tolist(),
                }
            )
    return grid
