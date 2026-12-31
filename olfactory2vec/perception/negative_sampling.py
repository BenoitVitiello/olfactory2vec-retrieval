"""Hard-negative sampling for olfactory metric learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from olfactory2vec.perception.features import FeatureBlock


@dataclass(frozen=True)
class NegativeSamplingResult:
    """Sampled negative pairs with strategy-level summary."""

    negatives: pd.DataFrame
    summary: pd.DataFrame


def build_hard_negatives(
    df: pd.DataFrame,
    positives: pd.DataFrame,
    blocks: dict[str, FeatureBlock],
    strategies: Iterable[str] = (
        "random",
        "same_brand",
        "same_gender",
        "note_overlap",
        "accord_overlap",
        "popularity_matched",
        "metadata_similar",
    ),
    negatives_per_positive: int = 1,
    seed: int = 42,
) -> NegativeSamplingResult:
    """Sample negatives for each positive source while avoiding known positives."""

    strategies = tuple(str(strategy) for strategy in strategies)
    if positives.empty:
        empty = pd.DataFrame()
        return NegativeSamplingResult(empty, empty)

    rng = np.random.default_rng(seed)
    known_targets = _known_targets(positives)
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    genders = df.get("gender", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    popularity = _popularity_vector(df)
    note_matrix = blocks["weighted_notes"].matrix.tocsr() if "weighted_notes" in blocks else sp.csr_matrix((len(df), 0))
    accord_matrix = blocks["accords"].matrix.tocsr() if "accords" in blocks else sp.csr_matrix((len(df), 0))
    metadata_matrix = _metadata_similarity_matrix(df, note_matrix, accord_matrix)

    rows: list[dict[str, object]] = []
    source_rows = positives[["source_idx", "target_idx", "positive_weight"]].copy()
    for pos_row in source_rows.itertuples(index=False):
        source_idx = int(pos_row.source_idx)
        blocked = known_targets.get(source_idx, set()) | {source_idx}
        for strategy in strategies:
            for _ in range(max(1, int(negatives_per_positive))):
                candidate = _sample_one(
                    strategy=strategy,
                    source_idx=source_idx,
                    blocked=blocked,
                    rng=rng,
                    num_items=len(df),
                    brands=brands,
                    genders=genders,
                    popularity=popularity,
                    note_matrix=note_matrix,
                    accord_matrix=accord_matrix,
                    metadata_matrix=metadata_matrix,
                )
                if candidate is None:
                    continue
                blocked.add(candidate)
                rows.append(
                    {
                        "source_idx": source_idx,
                        "positive_idx": int(pos_row.target_idx),
                        "negative_idx": int(candidate),
                        "source_id": str(df.iloc[source_idx].get("perfume_id", "")),
                        "positive_id": str(df.iloc[int(pos_row.target_idx)].get("perfume_id", "")),
                        "negative_id": str(df.iloc[int(candidate)].get("perfume_id", "")),
                        "negative_strategy": strategy,
                        "positive_weight": float(pos_row.positive_weight),
                    }
                )

    negatives = pd.DataFrame(rows)
    if negatives.empty:
        return NegativeSamplingResult(negatives, pd.DataFrame())
    negatives = negatives.drop_duplicates(["source_idx", "positive_idx", "negative_idx"]).reset_index(drop=True)
    summary = (
        negatives.groupby("negative_strategy")
        .agg(samples=("source_idx", "count"), sources=("source_idx", "nunique"))
        .reset_index()
        .sort_values("negative_strategy")
    )
    return NegativeSamplingResult(negatives, summary)


def _sample_one(
    strategy: str,
    source_idx: int,
    blocked: set[int],
    rng: np.random.Generator,
    num_items: int,
    brands: np.ndarray,
    genders: np.ndarray,
    popularity: np.ndarray,
    note_matrix: sp.csr_matrix,
    accord_matrix: sp.csr_matrix,
    metadata_matrix: sp.csr_matrix,
) -> int | None:
    if strategy == "random":
        return _sample_from_candidates(_all_candidates(num_items, blocked), rng)
    if strategy == "same_brand":
        candidates = np.flatnonzero(brands == brands[source_idx])
        return _sample_from_candidates([idx for idx in candidates if int(idx) not in blocked], rng)
    if strategy == "same_gender":
        candidates = np.flatnonzero(genders == genders[source_idx])
        return _sample_from_candidates([idx for idx in candidates if int(idx) not in blocked], rng)
    if strategy == "note_overlap":
        return _top_sparse_neighbor(note_matrix, source_idx, blocked)
    if strategy == "accord_overlap":
        return _top_sparse_neighbor(accord_matrix, source_idx, blocked)
    if strategy == "popularity_matched":
        distances = np.abs(popularity - popularity[source_idx])
        order = np.argsort(distances)
        candidates = [int(idx) for idx in order[: max(50, min(num_items, 500))] if int(idx) not in blocked]
        return _sample_from_candidates(candidates, rng)
    if strategy == "metadata_similar":
        return _top_sparse_neighbor(metadata_matrix, source_idx, blocked)
    raise ValueError(f"Unknown negative sampling strategy: {strategy}")


def _known_targets(positives: pd.DataFrame) -> dict[int, set[int]]:
    known: dict[int, set[int]] = {}
    for row in positives.itertuples(index=False):
        known.setdefault(int(row.source_idx), set()).add(int(row.target_idx))
    return known


def _all_candidates(num_items: int, blocked: set[int]) -> list[int]:
    return [idx for idx in range(num_items) if idx not in blocked]


def _sample_from_candidates(candidates: Iterable[int], rng: np.random.Generator) -> int | None:
    values = [int(value) for value in candidates]
    if not values:
        return None
    return int(values[int(rng.integers(0, len(values)))])


def _top_sparse_neighbor(matrix: sp.csr_matrix, source_idx: int, blocked: set[int]) -> int | None:
    if matrix.shape[1] == 0 or matrix.nnz == 0:
        return None
    scores = np.asarray((matrix @ matrix[source_idx].T).toarray()).ravel()
    scores[list(blocked)] = -np.inf
    if not np.isfinite(scores).any():
        return None
    idx = int(np.argmax(scores))
    return idx if np.isfinite(scores[idx]) and scores[idx] > 0 else None


def _popularity_vector(df: pd.DataFrame) -> np.ndarray:
    rating_count = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0.0)
    return np.log1p(rating_count.to_numpy(dtype=np.float64))


def _metadata_similarity_matrix(
    df: pd.DataFrame,
    note_matrix: sp.csr_matrix,
    accord_matrix: sp.csr_matrix,
) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str)
    genders = df.get("gender", pd.Series("", index=df.index)).fillna("").astype(str)
    popularity = _popularity_vector(df)
    popularity = (popularity - popularity.min()) / max(float(popularity.max() - popularity.min()), 1e-12)

    feature_id = 0
    for series, weight in ((brands, 1.0), (genders, 0.6)):
        for _, indices in series.groupby(series).groups.items():
            for idx in indices:
                rows.append(int(idx))
                cols.append(feature_id)
                data.append(float(weight))
            feature_id += 1
    for idx, value in enumerate(popularity):
        bucket = int(np.floor(float(value) * 10))
        rows.append(idx)
        cols.append(feature_id + bucket)
        data.append(0.5)
    metadata = sp.csr_matrix((data, (rows, cols)), shape=(len(df), feature_id + 11), dtype=np.float32)
    parts = [metadata]
    if note_matrix.shape[1]:
        parts.append(note_matrix * 0.25)
    if accord_matrix.shape[1]:
        parts.append(accord_matrix * 0.25)
    return sp.hstack(parts, format="csr")
