"""Deterministic baseline scorers for perfume retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import minmax_scale


ScoreFn = Callable[[int], np.ndarray]


@dataclass(frozen=True)
class BaselineScorer:
    """A named source-index to score-vector scorer."""

    name: str
    score_for_source: ScoreFn


def build_baseline_scorers(
    df: pd.DataFrame,
    embeddings_dir: str | Path | None = None,
    seed: int = 42,
    layer_weights: dict[str, float] | None = None,
) -> list[BaselineScorer]:
    """Build all required baseline scorers for a preprocessed perfume frame."""

    layer_weights = layer_weights or {"top": 0.25, "heart": 0.35, "base": 0.40}
    num_perfumes = len(df)
    note_matrix, note_counts = _binary_feature_matrix(df, include_layers=False)
    layer_matrix, layer_counts = _layer_weighted_matrix(df, layer_weights)
    accord_matrix, accord_counts = _accord_matrix(df)
    tfidf_matrix = _tfidf_note_matrix(df)
    popularity_scores = _popularity_scores(df)
    metadata_parts = _metadata_parts(df)

    scorers = [
        BaselineScorer(
            "random",
            lambda source_idx: _random_scores(num_perfumes, seed=seed, source_idx=source_idx),
        ),
        BaselineScorer("popularity_rating", lambda source_idx: popularity_scores.copy()),
        BaselineScorer(
            "note_jaccard",
            lambda source_idx: _jaccard_scores(note_matrix, note_counts, source_idx),
        ),
        BaselineScorer(
            "layer_weighted_note_jaccard",
            lambda source_idx: _jaccard_scores(layer_matrix, layer_counts, source_idx),
        ),
        BaselineScorer(
            "tfidf_layered_notes",
            lambda source_idx: _sparse_scores(tfidf_matrix @ tfidf_matrix[source_idx].T),
        ),
        BaselineScorer(
            "accord_jaccard",
            lambda source_idx: _jaccard_scores(accord_matrix, accord_counts, source_idx),
        ),
        BaselineScorer(
            "metadata_composite",
            lambda source_idx: _metadata_scores(
                source_idx,
                layer_matrix,
                layer_counts,
                accord_matrix,
                accord_counts,
                metadata_parts,
            ),
        ),
    ]

    if embeddings_dir is not None:
        embeddings_path = Path(embeddings_dir) / "perfume_embeddings.npy"
        if embeddings_path.exists():
            embeddings = np.load(embeddings_path).astype(np.float32)
            if embeddings.shape[0] != num_perfumes:
                raise ValueError(
                    "Embedding row count does not match evaluation frame: "
                    f"{embeddings.shape[0]} != {num_perfumes}"
                )
            embeddings = embeddings / np.maximum(
                np.linalg.norm(embeddings, axis=1, keepdims=True),
                1e-12,
            )
            scorers.append(
                BaselineScorer(
                    "current_model_embeddings",
                    lambda source_idx: embeddings @ embeddings[source_idx],
                )
            )
    return scorers


def _random_scores(num_perfumes: int, seed: int, source_idx: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + int(source_idx) * 1009)
    return rng.random(num_perfumes, dtype=np.float64)


def _popularity_scores(df: pd.DataFrame) -> np.ndarray:
    rating = pd.to_numeric(df.get("rating_value", pd.Series(0, index=df.index)), errors="coerce")
    count = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce")
    rating = rating.fillna(rating.median() if rating.notna().any() else 0.0)
    count = count.fillna(0.0)
    rating_scaled = minmax_scale(rating.to_numpy(dtype=np.float64))
    count_scaled = minmax_scale(np.log1p(count.to_numpy(dtype=np.float64)))
    return (0.55 * count_scaled + 0.45 * rating_scaled).astype(np.float64)


def _binary_feature_matrix(df: pd.DataFrame, include_layers: bool) -> tuple[object, np.ndarray]:
    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for layer, column in (("top", "top_notes"), ("heart", "heart_notes"), ("base", "base_notes")):
            for note in row.get(column, []) or []:
                key = f"{layer}:{note}" if include_layers else str(note)
                features[key] = 1.0
        rows.append(features)
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(rows)
    counts = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    return matrix, counts


def _layer_weighted_matrix(
    df: pd.DataFrame,
    layer_weights: dict[str, float],
) -> tuple[object, np.ndarray]:
    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for layer, column in (("top", "top_notes"), ("heart", "heart_notes"), ("base", "base_notes")):
            weight = float(layer_weights.get(layer, 1.0))
            value = float(np.sqrt(max(weight, 0.0)))
            for note in row.get(column, []) or []:
                features[f"{layer}:{note}"] = value
        rows.append(features)
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(rows)
    counts = np.asarray(matrix.power(2).sum(axis=1)).ravel().astype(np.float64)
    return matrix, counts


def _accord_matrix(df: pd.DataFrame) -> tuple[object, np.ndarray]:
    rows = [{str(accord): 1.0 for accord in (row.get("accords", []) or [])} for _, row in df.iterrows()]
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(rows)
    counts = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    return matrix, counts


def _tfidf_note_matrix(df: pd.DataFrame):
    docs: list[str] = []
    for _, row in df.iterrows():
        tokens: list[str] = []
        for layer, column in (("top", "top_notes"), ("heart", "heart_notes"), ("base", "base_notes")):
            tokens.extend(f"{layer}:{note}" for note in row.get(column, []) or [])
        docs.append(" ".join(tokens) if tokens else "__empty__")
    vectorizer = TfidfVectorizer(analyzer=str.split, lowercase=False, norm="l2")
    return vectorizer.fit_transform(docs)


def _jaccard_scores(matrix, counts: np.ndarray, source_idx: int) -> np.ndarray:
    intersections = _sparse_scores(matrix @ matrix[source_idx].T)
    unions = counts + counts[source_idx] - intersections
    scores = np.divide(intersections, np.maximum(unions, 1e-12))
    scores[unions <= 0] = 0.0
    return scores


def _sparse_scores(values) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=np.float64).ravel()


def _metadata_parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    genders = df.get("gender", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    years = pd.to_numeric(df.get("year", pd.Series(np.nan, index=df.index)), errors="coerce")
    years_array = years.to_numpy(dtype=np.float64)
    ratings = pd.to_numeric(df.get("rating_value", pd.Series(np.nan, index=df.index)), errors="coerce")
    ratings = ratings.fillna(ratings.median() if ratings.notna().any() else 0.0)
    return {
        "brand": brands,
        "gender": genders,
        "year": years_array,
        "rating": minmax_scale(ratings.to_numpy(dtype=np.float64)),
    }


def _metadata_scores(
    source_idx: int,
    layer_matrix,
    layer_counts: np.ndarray,
    accord_matrix,
    accord_counts: np.ndarray,
    metadata_parts: dict[str, np.ndarray],
) -> np.ndarray:
    note_score = _jaccard_scores(layer_matrix, layer_counts, source_idx)
    accord_score = _jaccard_scores(accord_matrix, accord_counts, source_idx)
    same_brand = (metadata_parts["brand"] == metadata_parts["brand"][source_idx]).astype(float)
    same_gender = (metadata_parts["gender"] == metadata_parts["gender"][source_idx]).astype(float)
    year = metadata_parts["year"]
    source_year = year[source_idx]
    if np.isfinite(source_year):
        year_score = 1.0 - np.minimum(np.abs(year - source_year), 50.0) / 50.0
        year_score = np.where(np.isfinite(year_score), year_score, 0.0)
    else:
        year_score = np.zeros_like(note_score)
    rating_score = metadata_parts["rating"]
    return (
        0.50 * note_score
        + 0.18 * accord_score
        + 0.12 * same_brand
        + 0.08 * same_gender
        + 0.07 * year_score
        + 0.05 * rating_score
    )
