"""Content retrieval models with exact, atomic note labels.

These models use catalogue descriptors only. No perfume names, brands, votes,
or pre-existing learned embeddings enter the representation. Multiword notes
remain single features, so ``orange blossom`` is not split into two notes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize


LAYERS = ("top_notes", "heart_notes", "base_notes")


def _labels(value: object) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if value is None or isinstance(value, float):
        return []
    return [str(part) for part in value]


@dataclass
class ContentFeatures:
    """Reusable sparse views; feature fitting does not use relation labels."""

    notes: sparse.csr_matrix
    layers: sparse.csr_matrix
    accords: sparse.csr_matrix
    accord_ranks: sparse.csr_matrix
    note_names: tuple[str, ...]
    layer_names: tuple[str, ...]
    accord_names: tuple[str, ...]

    @classmethod
    def from_catalog(cls, catalog: pd.DataFrame) -> "ContentFeatures":
        note_rows, layer_rows, accord_rows, rank_rows = [], [], [], []
        for row in catalog.to_dict("records"):
            notes, layers = {}, {}
            for layer in LAYERS:
                for note in _labels(row.get(layer)):
                    notes[note] = 1.0
                    layers[f"{layer}:{note}"] = 1.0
            accords = list(dict.fromkeys(_labels(row.get("accords"))))
            note_rows.append(notes)
            layer_rows.append(layers)
            accord_rows.append({accord: 1.0 for accord in accords})
            rank_rows.append(
                {accord: 1.0 / (rank + 1) for rank, accord in enumerate(accords)}
            )
        vectors = [DictVectorizer(dtype=np.float64) for _ in range(3)]
        matrices = [
            v.fit_transform(rows).tocsr()
            for v, rows in zip(
                vectors, (note_rows, layer_rows, accord_rows), strict=True
            )
        ]
        return cls(
            *matrices,
            vectors[2].transform(rank_rows).tocsr(),
            *(tuple(v.get_feature_names_out()) for v in vectors),
        )


def _idf(matrix: sparse.csr_matrix, power: float) -> np.ndarray:
    document_frequency = np.asarray((matrix > 0).sum(axis=0)).ravel()
    return (1.0 + np.log((1.0 + matrix.shape[0]) / (1.0 + document_frequency))) ** power


def _weighted_views(
    features: ContentFeatures, config: dict[str, Any]
) -> sparse.csr_matrix:
    layer_mix = float(config.get("layer_mix", 0.5))
    accord_weight = float(config.get("accord_weight", 0.5))
    note_idf = float(config.get("idf_power", 1.0))
    accord_idf = float(config.get("accord_idf_power", note_idf))
    rank_power = float(config.get("accord_rank_power", 0.0))
    accords = (
        features.accords if rank_power == 0 else features.accord_ranks.power(rank_power)
    )
    components = []
    for matrix, weight, idf_power in (
        (features.notes, 1.0 - layer_mix, note_idf),
        (features.layers, layer_mix, note_idf),
        (accords, accord_weight, accord_idf),
    ):
        if weight <= 0 or matrix.shape[1] == 0:
            continue
        weighted = matrix.multiply(_idf(matrix, idf_power)).tocsr()
        # A view weight of 0.5 contributes half of its squared magnitude.
        if config.get("normalize_views", False):
            weighted = normalize(weighted, norm="l2", copy=False)
        components.append(weighted * np.sqrt(weight))
    if not components:
        raise ValueError("At least one nonempty content view must have positive weight")
    return sparse.hstack(components, format="csr")


@dataclass
class ContentModel:
    """A deterministic full-catalogue scorer in the catalogue row order."""

    config: dict[str, Any]
    matrix: sparse.csr_matrix
    mode: str = "cosine"
    query_matrix: sparse.csr_matrix | None = None
    mass: np.ndarray | None = None
    embedding: np.ndarray | None = None
    components: np.ndarray | None = None
    information: dict[str, Any] = field(default_factory=dict)

    def score(self, source_idx: int) -> np.ndarray:
        query_matrix = (
            self.query_matrix if self.query_matrix is not None else self.matrix
        )
        values = (self.matrix @ query_matrix[source_idx].T).toarray().ravel()
        if self.mode == "tversky":
            alpha = float(self.config.get("alpha", 1.0))
            beta = float(self.config.get("beta", 1.0))
            source_mass = float(self.mass[source_idx])
            denominator = (
                values + alpha * (source_mass - values) + beta * (self.mass - values)
            )
            values = values / np.maximum(denominator, 1e-12)
        if self.embedding is not None:
            mix = float(self.config.get("semantic_mix", 0.5))
            values = (1 - mix) * values + mix * (
                self.embedding @ self.embedding[source_idx]
            )
        return np.asarray(values, dtype=np.float64)


def build_content_model(
    catalog: pd.DataFrame,
    config: dict[str, Any],
    train: pd.DataFrame | None = None,
    *,
    features: ContentFeatures | None = None,
) -> ContentModel:
    """Fit one model using only catalogue descriptors; ``train`` is unused.

    ``features`` permits efficient grids over the same immutable catalogue.
    Accepted families: cosine, tversky, bm25, svd and ppmi.
    """

    del train
    features = features or ContentFeatures.from_catalog(catalog)
    family = str(config.get("family", "cosine"))
    if family not in {"cosine", "tversky", "bm25", "svd", "ppmi"}:
        raise ValueError(f"Unknown content model family: {family}")
    matrix = _weighted_views(features, config)
    info = {
        "feature_count": matrix.shape[1],
        "catalogue_size": len(catalog),
        "uses_relation_labels": False,
    }
    if family in {"cosine", "svd", "ppmi"}:
        matrix = normalize(matrix, norm="l2", copy=False).tocsr()
        model = ContentModel(dict(config), matrix, information=info)
        if family in {"svd", "ppmi"}:
            dimensions = min(
                int(config.get("dimensions", 128)),
                matrix.shape[1] - 1,
                len(catalog) - 1,
            )
            if dimensions < 1:
                raise ValueError("SVD requires at least two rows and two features")
            decomposition = TruncatedSVD(
                n_components=dimensions, n_iter=7, random_state=42
            )
            if family == "ppmi":
                # Contexts are co-occurring descriptors in the same perfume.
                # Marginal counts and all co-occurrences use catalogue inputs.
                binary = matrix.copy()
                binary.data[:] = 1
                cooccurrence = (binary.T @ binary).tocoo()
                frequencies = np.asarray(binary.sum(axis=0)).ravel()
                shift = float(config.get("ppmi_shift", 1.0))
                ratios = (
                    cooccurrence.data
                    * len(catalog)
                    / np.maximum(
                        frequencies[cooccurrence.row] * frequencies[cooccurrence.col],
                        1e-12,
                    )
                )
                cooccurrence.data = np.maximum(
                    np.log(np.maximum(ratios, 1e-12)) - np.log(shift), 0
                )
                ppmi = cooccurrence.tocsr()
                ppmi.setdiag(0)
                ppmi.eliminate_zeros()
                note_embeddings = decomposition.fit_transform(ppmi)
                # L2 normalization prevents a small number of frequent tokens
                # with large latent norms from controlling a fragrance vector.
                embedding = matrix @ normalize(note_embeddings)
                model.information["ppmi_nonzero"] = int(ppmi.nnz)
            else:
                embedding = decomposition.fit_transform(matrix)
            model.embedding = normalize(embedding).astype(np.float64)
            model.components = decomposition.components_
            model.information["explained_variance"] = float(
                decomposition.explained_variance_ratio_.sum()
            )
        return model
    if family == "tversky":
        # Features must be binary within each block. Rank-weighted accords
        # violate the weighted-set interpretation and are rejected explicitly.
        if float(config.get("accord_rank_power", 0.0)) != 0:
            raise ValueError("Tversky requires binary accord membership")
        if config.get("normalize_views", False):
            raise ValueError("Tversky uses weighted set mass, not row-normalized views")
        mass = np.asarray(matrix.power(2).sum(axis=1)).ravel()
        return ContentModel(
            dict(config), matrix, mode="tversky", mass=mass, information=info
        )
    # BM25 uses atomic terms; the descriptor block weights remain explicit.
    raw_config = dict(
        config, idf_power=0.0, accord_idf_power=0.0, normalize_views=False
    )
    raw = _weighted_views(features, raw_config)
    k1, b = float(config.get("k1", 1.2)), float(config.get("b", 0.75))
    lengths = np.asarray(raw.sum(axis=1)).ravel()
    average_length = max(float(lengths.mean()), 1e-12)
    coo = raw.tocoo()
    denominator = coo.data + k1 * (1 - b + b * lengths[coo.row] / average_length)
    coo.data = coo.data * (k1 + 1) / np.maximum(denominator, 1e-12)
    df = np.asarray((raw > 0).sum(axis=0)).ravel()
    bm25_idf = np.log1p((len(catalog) - df + 0.5) / (df + 0.5))
    document_matrix = coo.tocsr().multiply(bm25_idf).tocsr()
    return ContentModel(
        dict(config), document_matrix, mode="bm25", query_matrix=raw, information=info
    )


def predefined_content_grid() -> list[dict[str, Any]]:
    """A grid declared before official validation, selected on inner queries."""

    grid: list[dict[str, Any]] = []
    for family in ("cosine", "tversky"):
        for layer_mix in (0.0, 0.5, 1.0):
            for accord_weight in (0.0, 0.5, 1.5):
                for idf_power in (0.0, 0.5, 1.0):
                    grid.append(
                        dict(
                            family=family,
                            layer_mix=layer_mix,
                            accord_weight=accord_weight,
                            idf_power=idf_power,
                        )
                    )
    # Unequal query/candidate penalties allow a richer candidate pyramid to
    # contain a short query without receiving the full Jaccard length penalty.
    for alpha, beta in ((0.5, 1.0), (1.0, 0.5), (0.25, 1.0), (1.0, 0.25)):
        for layer_mix in (0.0, 0.5, 1.0):
            grid.append(
                dict(
                    family="tversky",
                    layer_mix=layer_mix,
                    accord_weight=0.5,
                    idf_power=0.5,
                    alpha=alpha,
                    beta=beta,
                )
            )
    for layer_mix in (0.0, 0.5, 1.0):
        for rank_power in (0.5, 1.0):
            grid.append(
                dict(
                    family="cosine",
                    layer_mix=layer_mix,
                    accord_weight=1.5,
                    idf_power=0.5,
                    accord_rank_power=rank_power,
                    normalize_views=True,
                )
            )
    for layer_mix in (0.0, 0.5, 1.0):
        for accord_weight in (0.0, 0.5, 1.5):
            for b in (0.0, 0.5, 1.0):
                grid.append(
                    dict(
                        family="bm25",
                        layer_mix=layer_mix,
                        accord_weight=accord_weight,
                        b=b,
                        k1=1.2,
                    )
                )
    for dimensions in (32, 96, 256):
        for layer_mix in (0.0, 0.5):
            for semantic_mix in (0.25, 0.75, 1.0):
                grid.append(
                    dict(
                        family="svd",
                        dimensions=dimensions,
                        layer_mix=layer_mix,
                        accord_weight=0.5,
                        idf_power=0.5,
                        semantic_mix=semantic_mix,
                    )
                )
    return grid


def predefined_ppmi_grid() -> list[dict[str, Any]]:
    """A separate, declared co-occurrence experiment; no relation supervision."""
    return [
        dict(
            family="ppmi",
            dimensions=dimensions,
            layer_mix=0.0,
            accord_weight=0.5,
            idf_power=0.5,
            ppmi_shift=shift,
            semantic_mix=mix,
        )
        for dimensions in (64, 160)
        for shift in (1.0, 5.0)
        for mix in (0.25, 0.5, 0.75)
    ]
