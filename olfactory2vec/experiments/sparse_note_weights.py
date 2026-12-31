"""Learn one coefficient per shared atomic descriptor without compression."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from olfactory2vec.evaluation.baselines import _metadata_parts
from olfactory2vec.experiments.content_models import (
    ContentFeatures,
    build_content_model,
)
from olfactory2vec.experiments.ensemble import normalize_scores


@dataclass
class NoteFeatureSpace:
    matrix: sparse.csr_matrix
    feature_names: tuple[str, ...]
    metadata: dict[str, np.ndarray]
    perfume_ids: np.ndarray

    @classmethod
    def from_catalog(cls, catalog):
        features = ContentFeatures.from_catalog(catalog)
        model = build_content_model(
            catalog,
            dict(family="cosine", layer_mix=0.5, accord_weight=0.5, idf_power=1.0),
            features=features,
        )
        names = tuple(
            [f"note:{name}" for name in features.note_names]
            + list(features.layer_names)
            + [f"accord:{name}" for name in features.accord_names]
        )
        if len(names) != model.matrix.shape[1]:
            raise ValueError("Atomic feature names do not align with the sparse matrix")
        metadata = _metadata_parts(catalog)
        metadata["brand"] = (
            catalog.get("brand_normalized", catalog.brand)
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
            .to_numpy()
        )
        metadata["gender"] = (
            catalog.gender.fillna("").astype(str).str.strip().str.casefold().to_numpy()
        )
        return cls(
            model.matrix, names, metadata, catalog.perfume_id.astype(str).to_numpy()
        )

    def metadata_pairs(self, sources, targets):
        brand, gender = self.metadata["brand"], self.metadata["gender"]
        years = self.metadata["year"]
        known = np.isfinite(years[sources]) & np.isfinite(years[targets])
        year = np.where(
            known, 1 - np.minimum(np.abs(years[sources] - years[targets]), 50) / 50, 0
        )
        return np.column_stack(
            [
                (brand[sources] == brand[targets]) & (brand[sources] != ""),
                (gender[sources] == gender[targets]) & (gender[sources] != ""),
                year,
                self.metadata["rating"][targets],
            ]
        ).astype(np.float64)

    def pairs(self, sources, targets, regime):
        products = self.matrix[sources].multiply(self.matrix[targets]).tocsr()
        if regime == "metadata":
            return sparse.hstack(
                (products, sparse.csr_matrix(self.metadata_pairs(sources, targets))),
                format="csr",
            )
        if regime != "content":
            raise ValueError("Unknown sparse note regime")
        return products

    def names(self, regime):
        return self.feature_names + (
            ("same_brand", "same_gender", "year_proximity", "target_rating")
            if regime == "metadata"
            else ()
        )


@dataclass
class SparseNoteWeights:
    features: NoteFeatureSpace
    coefficients: np.ndarray
    intercept: float
    base_model: object
    config: dict
    training_summary: dict

    @property
    def perfume_ids(self):
        return self.features.perfume_ids

    def learned_scores(self, source_idx):
        size = self.features.matrix.shape[1]
        query = self.features.matrix[source_idx].multiply(self.coefficients[:size])
        scores = (self.features.matrix @ query.T).toarray().ravel() + self.intercept
        if self.config["regime"] == "metadata":
            targets = np.arange(len(self.perfume_ids))
            source = np.full(len(targets), source_idx)
            scores += (
                self.features.metadata_pairs(source, targets) @ self.coefficients[size:]
            )
        return scores

    def score(self, source_idx):
        mix = float(self.config["mix"])
        return (1 - mix) * normalize_scores(
            self.base_model.score(source_idx)
        ) + mix * normalize_scores(self.learned_scores(source_idx))


def fit_sparse_note_weights(features, rows, base_model, config):
    sources = rows.source_idx.to_numpy(dtype=np.int64)
    targets = rows.target_idx.to_numpy(dtype=np.int64)
    x = features.pairs(sources, targets, config["regime"])
    estimator = LogisticRegression(
        C=float(config["C"]),
        solver="liblinear",
        penalty="l2",
        max_iter=2000,
        tol=1e-5,
        random_state=42,
    )
    with warnings.catch_warnings(record=True) as notices, threadpool_limits(limits=2):
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(
            x,
            rows.label.to_numpy(dtype=int),
            sample_weight=rows.weight.to_numpy(dtype=np.float64),
        )
    if any(issubclass(notice.category, ConvergenceWarning) for notice in notices):
        raise RuntimeError(
            "Sparse logistic regression did not converge within the declared iteration limit"
        )
    summary = {
        "rows": len(rows),
        "positive_rows": int(rows.label.sum()),
        "unknown_rows": int(rows.origin.eq("unobserved").sum()),
        "features": x.shape[1],
        "training_nonzero": x.nnz,
        "iterations": int(estimator.n_iter_[0]),
        "solver": "liblinear",
        "penalty": "l2",
        "seed": 42,
        "uses_names": False,
    }
    return SparseNoteWeights(
        features,
        estimator.coef_[0].copy(),
        float(estimator.intercept_[0]),
        base_model,
        dict(config),
        summary,
    )


def predefined_sparse_note_grid():
    return [
        dict(regime=regime, C=c, mix=mix)
        for regime in ("content", "metadata")
        for c in (0.1, 1.0, 10.0)
        for mix in (0.1, 0.3, 0.6)
    ]
