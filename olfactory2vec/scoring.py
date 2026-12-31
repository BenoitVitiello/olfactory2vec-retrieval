"""Deterministic retrieval scorers and pair-feature extraction.

These utilities use only the stable local export metadata and embeddings. They
are intentionally transparent so that evaluation reports and demos share the
same scoring definitions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import minmax_scale

from olfactory2vec.preprocessing import parse_note_list


NOTE_COLUMNS = ("top_notes", "heart_notes", "base_notes")
LAYER_COLUMNS = {
    "top": "top_notes",
    "heart": "heart_notes",
    "base": "base_notes",
}

SCORER_ALIASES = {
    "embedding": "embedding_cosine",
    "current_model_embeddings": "embedding_cosine",
    "embedding_cosine": "embedding_cosine",
    "note_overlap": "note_overlap",
    "note_jaccard": "note_overlap",
    "layer_weighted_note_jaccard": "note_overlap",
    "metadata": "metadata_composite",
    "metadata_composite": "metadata_composite",
    "hybrid": "hybrid",
}

SCORER_DISPLAY_NAMES = {
    "embedding_cosine": "Embedding cosine",
    "note_overlap": "Note overlap",
    "metadata_composite": "Metadata composite",
    "hybrid": "Hybrid",
}

DEFAULT_HYBRID_WEIGHTS = {
    "embedding": 0.12,
    "note": 0.36,
    "tfidf": 0.24,
    "accord": 0.08,
    "brand": 0.07,
    "gender": 0.03,
    "popularity": 0.05,
    "year": 0.05,
}

FORMULA_FEATURES = (
    "embedding_cosine",
    "layer_weighted_note_jaccard",
    "tfidf_similarity",
    "accord_jaccard",
    "same_brand",
    "same_gender",
    "candidate_popularity",
    "year_distance_norm",
)

FEATURE_GROUPS = {
    "metadata_only": (
        "same_brand",
        "same_gender",
        "year_distance",
        "year_distance_norm",
        "same_decade",
        "rating_value_diff",
        "rating_count_log_diff",
        "anchor_rating_value",
        "candidate_rating_value",
        "anchor_rating_count_log",
        "candidate_rating_count_log",
        "anchor_popularity",
        "candidate_popularity",
    ),
    "notes_only": (
        "note_jaccard",
        "top_note_jaccard",
        "heart_note_jaccard",
        "base_note_jaccard",
        "layer_weighted_note_jaccard",
        "tfidf_similarity",
        "note_count_difference",
        "shared_note_count",
        "shared_top_notes",
        "shared_heart_notes",
        "shared_base_notes",
        "accord_jaccard",
        "shared_accord_count",
    ),
    "embedding_only": (
        "embedding_cosine",
        "raw_embedding_dot",
        "embedding_rank_pct",
    ),
    "notes_metadata": (
        "note_jaccard",
        "top_note_jaccard",
        "heart_note_jaccard",
        "base_note_jaccard",
        "layer_weighted_note_jaccard",
        "tfidf_similarity",
        "note_count_difference",
        "shared_note_count",
        "shared_top_notes",
        "shared_heart_notes",
        "shared_base_notes",
        "accord_jaccard",
        "shared_accord_count",
        "same_brand",
        "same_gender",
        "year_distance",
        "year_distance_norm",
        "same_decade",
        "rating_value_diff",
        "rating_count_log_diff",
        "anchor_rating_value",
        "candidate_rating_value",
        "anchor_rating_count_log",
        "candidate_rating_count_log",
        "anchor_popularity",
        "candidate_popularity",
    ),
    "notes_metadata_embedding": (
        "note_jaccard",
        "top_note_jaccard",
        "heart_note_jaccard",
        "base_note_jaccard",
        "layer_weighted_note_jaccard",
        "tfidf_similarity",
        "note_count_difference",
        "shared_note_count",
        "shared_top_notes",
        "shared_heart_notes",
        "shared_base_notes",
        "accord_jaccard",
        "shared_accord_count",
        "same_brand",
        "same_gender",
        "year_distance",
        "year_distance_norm",
        "same_decade",
        "rating_value_diff",
        "rating_count_log_diff",
        "anchor_rating_value",
        "candidate_rating_value",
        "anchor_rating_count_log",
        "candidate_rating_count_log",
        "anchor_popularity",
        "candidate_popularity",
        "embedding_cosine",
        "raw_embedding_dot",
        "embedding_rank_pct",
    ),
    "all_features_with_graph": (
        "note_jaccard",
        "top_note_jaccard",
        "heart_note_jaccard",
        "base_note_jaccard",
        "layer_weighted_note_jaccard",
        "tfidf_similarity",
        "note_count_difference",
        "shared_note_count",
        "shared_top_notes",
        "shared_heart_notes",
        "shared_base_notes",
        "accord_jaccard",
        "shared_accord_count",
        "same_brand",
        "same_gender",
        "year_distance",
        "year_distance_norm",
        "same_decade",
        "rating_value_diff",
        "rating_count_log_diff",
        "anchor_rating_value",
        "candidate_rating_value",
        "anchor_rating_count_log",
        "candidate_rating_count_log",
        "anchor_popularity",
        "candidate_popularity",
        "embedding_cosine",
        "raw_embedding_dot",
        "embedding_rank_pct",
        "anchor_degree",
        "candidate_degree",
        "known_train_edge",
        "train_shared_neighbors",
    ),
}


@dataclass
class TrainGraph:
    """Leakage-aware graph features derived from train positives only."""

    positive_pairs: set[tuple[int, int]] = field(default_factory=set)
    neighbors: dict[int, set[int]] = field(default_factory=dict)
    degrees: np.ndarray | None = None


@dataclass
class ScoringContext:
    """Precomputed metadata and embedding features for deterministic scoring."""

    metadata: pd.DataFrame
    embeddings: np.ndarray
    raw_embeddings: np.ndarray | None = None
    layer_weights: dict[str, float] = field(
        default_factory=lambda: {"top": 0.25, "heart": 0.35, "base": 0.40}
    )
    train_edges: pd.DataFrame | None = None
    positive_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.metadata = normalize_metadata_for_scoring(self.metadata).reset_index(drop=True)
        self.embeddings = normalize_rows(np.asarray(self.embeddings, dtype=np.float32))
        if len(self.metadata) != self.embeddings.shape[0]:
            raise ValueError(
                "metadata row count does not match perfume embedding rows: "
                f"{len(self.metadata)} != {self.embeddings.shape[0]}"
            )
        if self.raw_embeddings is None:
            self.raw_embeddings = self.embeddings
        else:
            self.raw_embeddings = np.asarray(self.raw_embeddings, dtype=np.float32)
            if self.raw_embeddings.shape[0] != self.embeddings.shape[0]:
                raise ValueError("raw embedding row count does not match normalized embeddings")

        self.num_perfumes = int(len(self.metadata))
        self.layer_matrices = {
            layer: binary_feature_matrix(self.metadata, [column], include_layer=False)[0]
            for layer, column in LAYER_COLUMNS.items()
        }
        self.layer_counts = {
            layer: np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
            for layer, matrix in self.layer_matrices.items()
        }
        self.note_matrix, self.note_counts = binary_feature_matrix(
            self.metadata,
            list(NOTE_COLUMNS),
            include_layer=False,
        )
        self.layer_weighted_matrix, self.layer_weighted_counts = layer_weighted_matrix(
            self.metadata,
            self.layer_weights,
        )
        self.accord_matrix, self.accord_counts = binary_feature_matrix(
            self.metadata,
            ["accords"],
            include_layer=False,
        )
        self.tfidf_matrix = tfidf_note_matrix(self.metadata)
        self.brands = self.metadata["brand"].fillna("").astype(str).to_numpy()
        self.genders = self.metadata["gender"].fillna("").astype(str).to_numpy()
        self.years = pd.to_numeric(self.metadata["year"], errors="coerce").to_numpy(dtype=np.float64)
        self.rating_values = numeric_array(self.metadata["rating_value"])
        self.scaled_ratings = safe_minmax(self.rating_values)
        self.rating_counts = numeric_array(self.metadata["rating_count"], fill=0.0)
        self.rating_count_logs = np.log1p(np.maximum(self.rating_counts, 0.0))
        self.popularity = popularity_scores(self.rating_values, self.rating_counts)
        self.note_totals = self.note_counts.astype(np.float64)
        self.graph = build_train_graph(self.train_edges, self.num_perfumes, self.positive_threshold)
        self._embedding_rank_cache: dict[int, np.ndarray] = {}

    def score_vector(
        self,
        source_idx: int,
        scorer: str,
        hybrid_weights: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Return a score vector for one source perfume and scorer name."""

        canonical = SCORER_ALIASES.get(str(scorer), str(scorer))
        if canonical == "embedding_cosine":
            return self.embedding_scores(source_idx)
        if canonical == "note_overlap":
            return self.layer_weighted_note_scores(source_idx)
        if canonical == "metadata_composite":
            return self.metadata_composite_scores(source_idx)
        if canonical == "hybrid":
            return self.hybrid_scores(source_idx, hybrid_weights or DEFAULT_HYBRID_WEIGHTS)
        raise ValueError(f"unknown scorer: {scorer}")

    def embedding_scores(self, source_idx: int) -> np.ndarray:
        return (self.embeddings @ self.embeddings[int(source_idx)]).astype(np.float64)

    def raw_dot_scores(self, source_idx: int) -> np.ndarray:
        assert self.raw_embeddings is not None
        return (self.raw_embeddings @ self.raw_embeddings[int(source_idx)]).astype(np.float64)

    def note_scores(self, source_idx: int) -> np.ndarray:
        return jaccard_scores(self.note_matrix, self.note_counts, int(source_idx))

    def layer_weighted_note_scores(self, source_idx: int) -> np.ndarray:
        return jaccard_scores(self.layer_weighted_matrix, self.layer_weighted_counts, int(source_idx))

    def tfidf_scores(self, source_idx: int) -> np.ndarray:
        return sparse_scores(self.tfidf_matrix @ self.tfidf_matrix[int(source_idx)].T)

    def accord_scores(self, source_idx: int) -> np.ndarray:
        return jaccard_scores(self.accord_matrix, self.accord_counts, int(source_idx))

    def metadata_composite_scores(self, source_idx: int) -> np.ndarray:
        """Use the same reference formula as the v2 validation baseline.

        The last term is the candidate's average rating, scaled over the catalog.
        The historical hybrid uses popularity, which also includes vote counts.
        """
        source_idx = int(source_idx)
        same_brand = (self.brands == self.brands[source_idx]).astype(np.float64)
        same_gender = (self.genders == self.genders[source_idx]).astype(np.float64)
        year_score = 1.0 - self.year_distance_norm(source_idx)
        return (
            0.50 * self.layer_weighted_note_scores(source_idx)
            + 0.18 * self.accord_scores(source_idx)
            + 0.12 * same_brand
            + 0.08 * same_gender
            + 0.07 * year_score
            + 0.05 * self.scaled_ratings
        )

    def hybrid_scores(self, source_idx: int, weights: dict[str, float]) -> np.ndarray:
        source_idx = int(source_idx)
        same_brand = (self.brands == self.brands[source_idx]).astype(np.float64)
        same_gender = (self.genders == self.genders[source_idx]).astype(np.float64)
        normalized = normalized_hybrid_weights(weights)
        return (
            normalized["embedding"] * self.embedding_scores(source_idx)
            + normalized["note"] * self.layer_weighted_note_scores(source_idx)
            + normalized["tfidf"] * self.tfidf_scores(source_idx)
            + normalized["accord"] * self.accord_scores(source_idx)
            + normalized["brand"] * same_brand
            + normalized["gender"] * same_gender
            + normalized["popularity"] * self.popularity
            - normalized["year"] * self.year_distance_norm(source_idx)
        )

    def year_distance(self, source_idx: int) -> np.ndarray:
        source_year = self.years[int(source_idx)]
        if not np.isfinite(source_year):
            return np.full(self.num_perfumes, np.nan, dtype=np.float64)
        distance = np.abs(self.years - source_year)
        return np.where(np.isfinite(distance), distance, np.nan)

    def year_distance_norm(self, source_idx: int) -> np.ndarray:
        distance = self.year_distance(source_idx)
        normalized = np.minimum(distance, 50.0) / 50.0
        return np.where(np.isfinite(normalized), normalized, 1.0)

    def embedding_ranks(self, source_idx: int) -> np.ndarray:
        source_idx = int(source_idx)
        if source_idx not in self._embedding_rank_cache:
            scores = self.embedding_scores(source_idx)
            scores[source_idx] = -np.inf
            order = np.argsort(-scores, kind="mergesort")
            ranks = np.empty(self.num_perfumes, dtype=np.int32)
            ranks[order] = np.arange(1, self.num_perfumes + 1, dtype=np.int32)
            self._embedding_rank_cache[source_idx] = ranks
        return self._embedding_rank_cache[source_idx]

    def feature_frame_for_source(
        self,
        source_idx: int,
        candidate_indices: Iterable[int] | None = None,
        include_rank: bool = True,
    ) -> pd.DataFrame:
        """Return pair features from one source to selected candidates."""

        source_idx = int(source_idx)
        if candidate_indices is None:
            candidates = np.arange(self.num_perfumes, dtype=np.int64)
        else:
            candidates = np.asarray(list(candidate_indices), dtype=np.int64)
        top_intersections = sparse_scores(self.layer_matrices["top"] @ self.layer_matrices["top"][source_idx].T)
        heart_intersections = sparse_scores(
            self.layer_matrices["heart"] @ self.layer_matrices["heart"][source_idx].T
        )
        base_intersections = sparse_scores(
            self.layer_matrices["base"] @ self.layer_matrices["base"][source_idx].T
        )
        shared_note_count = sparse_scores(self.note_matrix @ self.note_matrix[source_idx].T)
        shared_accord_count = sparse_scores(self.accord_matrix @ self.accord_matrix[source_idx].T)
        year_distance = self.year_distance(source_idx)
        decade = np.floor(self.years / 10.0)
        source_decade = decade[source_idx]
        same_decade = np.where(
            np.isfinite(source_decade) & np.isfinite(decade),
            decade == source_decade,
            False,
        ).astype(np.float64)
        features = pd.DataFrame(
            {
                "candidate_idx": candidates,
                "embedding_cosine": self.embedding_scores(source_idx)[candidates],
                "raw_embedding_dot": self.raw_dot_scores(source_idx)[candidates],
                "note_jaccard": self.note_scores(source_idx)[candidates],
                "top_note_jaccard": jaccard_scores(
                    self.layer_matrices["top"],
                    self.layer_counts["top"],
                    source_idx,
                )[candidates],
                "heart_note_jaccard": jaccard_scores(
                    self.layer_matrices["heart"],
                    self.layer_counts["heart"],
                    source_idx,
                )[candidates],
                "base_note_jaccard": jaccard_scores(
                    self.layer_matrices["base"],
                    self.layer_counts["base"],
                    source_idx,
                )[candidates],
                "layer_weighted_note_jaccard": self.layer_weighted_note_scores(source_idx)[candidates],
                "tfidf_similarity": self.tfidf_scores(source_idx)[candidates],
                "note_count_difference": np.abs(self.note_totals[candidates] - self.note_totals[source_idx]),
                "shared_note_count": shared_note_count[candidates],
                "shared_top_notes": top_intersections[candidates],
                "shared_heart_notes": heart_intersections[candidates],
                "shared_base_notes": base_intersections[candidates],
                "accord_jaccard": self.accord_scores(source_idx)[candidates],
                "shared_accord_count": shared_accord_count[candidates],
                "same_brand": (self.brands[candidates] == self.brands[source_idx]).astype(np.float64),
                "same_gender": (self.genders[candidates] == self.genders[source_idx]).astype(np.float64),
                "year_distance": np.nan_to_num(year_distance[candidates], nan=51.0),
                "year_distance_norm": self.year_distance_norm(source_idx)[candidates],
                "same_decade": same_decade[candidates],
                "rating_value_diff": np.abs(self.rating_values[candidates] - self.rating_values[source_idx]),
                "rating_count_log_diff": np.abs(
                    self.rating_count_logs[candidates] - self.rating_count_logs[source_idx]
                ),
                "anchor_rating_value": np.full(len(candidates), self.rating_values[source_idx]),
                "candidate_rating_value": self.rating_values[candidates],
                "anchor_rating_count_log": np.full(len(candidates), self.rating_count_logs[source_idx]),
                "candidate_rating_count_log": self.rating_count_logs[candidates],
                "anchor_popularity": np.full(len(candidates), self.popularity[source_idx]),
                "candidate_popularity": self.popularity[candidates],
                "metadata_composite_score": self.metadata_composite_scores(source_idx)[candidates],
                "anchor_degree": self.graph_degree(source_idx),
                "candidate_degree": self.graph_degrees(candidates),
                "known_train_edge": self.known_train_edges(source_idx, candidates),
                "train_shared_neighbors": self.train_shared_neighbors(source_idx, candidates),
            }
        )
        if include_rank:
            ranks = self.embedding_ranks(source_idx)[candidates]
            features["embedding_rank"] = ranks
            features["embedding_rank_pct"] = ranks.astype(np.float64) / max(self.num_perfumes - 1, 1)
        else:
            features["embedding_rank"] = np.nan
            features["embedding_rank_pct"] = np.nan
        return features

    def features_for_pairs(self, edges: pd.DataFrame, include_rank: bool = True) -> pd.DataFrame:
        """Return features aligned with resolved edge rows."""

        frames: list[pd.DataFrame] = []
        if edges.empty:
            return pd.DataFrame()
        for source_idx, group in edges.groupby("source_idx", sort=False):
            edge_part = group.reset_index(drop=True)
            feature_part = self.feature_frame_for_source(
                int(source_idx),
                edge_part["target_idx"].astype(int).tolist(),
                include_rank=include_rank,
            ).reset_index(drop=True)
            feature_part = feature_part.drop(columns=["candidate_idx"])
            frames.append(pd.concat([edge_part, feature_part], axis=1))
        return pd.concat(frames, ignore_index=True)

    def graph_degree(self, idx: int) -> float:
        if self.graph.degrees is None:
            return 0.0
        return float(self.graph.degrees[int(idx)])

    def graph_degrees(self, indices: np.ndarray) -> np.ndarray:
        if self.graph.degrees is None:
            return np.zeros(len(indices), dtype=np.float64)
        return self.graph.degrees[indices].astype(np.float64)

    def known_train_edges(self, source_idx: int, candidates: np.ndarray) -> np.ndarray:
        pairs = self.graph.positive_pairs
        if not pairs:
            return np.zeros(len(candidates), dtype=np.float64)
        return np.asarray([(int(source_idx), int(candidate)) in pairs for candidate in candidates], dtype=np.float64)

    def train_shared_neighbors(self, source_idx: int, candidates: np.ndarray) -> np.ndarray:
        neighbors = self.graph.neighbors
        source_neighbors = neighbors.get(int(source_idx), set())
        if not source_neighbors:
            return np.zeros(len(candidates), dtype=np.float64)
        return np.asarray(
            [len(source_neighbors & neighbors.get(int(candidate), set())) for candidate in candidates],
            dtype=np.float64,
        )


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def normalize_metadata_for_scoring(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for column in ("perfume_id", "perfume_name", "brand", "gender", "url"):
        if column not in cleaned.columns:
            cleaned[column] = ""
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()
    for column in NOTE_COLUMNS + ("accords",):
        if column not in cleaned.columns:
            cleaned[column] = [[] for _ in range(len(cleaned))]
        cleaned[column] = cleaned[column].apply(parse_terms)
    for column in ("rating_value", "rating_count", "year"):
        if column not in cleaned.columns:
            cleaned[column] = np.nan
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    return cleaned


def parse_terms(value: object) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return []
        return parse_note_list(text)
    if isinstance(value, Iterable):
        return parse_note_list(list(value))
    return parse_note_list(value)


def numeric_array(series: pd.Series, fill: float | None = None) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    if fill is None:
        fill = float(values.median()) if values.notna().any() else 0.0
    return values.fillna(fill).to_numpy(dtype=np.float64)


def popularity_scores(rating_values: np.ndarray, rating_counts: np.ndarray) -> np.ndarray:
    rating_scaled = safe_minmax(rating_values)
    count_scaled = safe_minmax(np.log1p(np.maximum(rating_counts, 0.0)))
    return (0.55 * count_scaled + 0.45 * rating_scaled).astype(np.float64)


def safe_minmax(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    if values.size == 0 or np.isclose(values.max(), values.min()):
        return np.zeros_like(values, dtype=np.float64)
    return minmax_scale(values)


def binary_feature_matrix(
    df: pd.DataFrame,
    columns: list[str],
    include_layer: bool,
) -> tuple[object, np.ndarray]:
    rows: list[dict[str, float]] = []
    has_feature = False
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for column in columns:
            layer = column.replace("_notes", "")
            for term in row.get(column, []) or []:
                key = f"{layer}:{term}" if include_layer else str(term)
                features[key] = 1.0
                has_feature = True
        rows.append(features)
    if not has_feature:
        matrix = sparse.csr_matrix((len(df), 0), dtype=np.float64)
    else:
        vectorizer = DictVectorizer(sparse=True)
        matrix = vectorizer.fit_transform(rows)
    counts = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    return matrix, counts


def layer_weighted_matrix(
    df: pd.DataFrame,
    layer_weights: dict[str, float],
) -> tuple[object, np.ndarray]:
    rows: list[dict[str, float]] = []
    has_feature = False
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for layer, column in LAYER_COLUMNS.items():
            value = float(np.sqrt(max(float(layer_weights.get(layer, 1.0)), 0.0)))
            for term in row.get(column, []) or []:
                features[f"{layer}:{term}"] = value
                has_feature = True
        rows.append(features)
    if not has_feature:
        matrix = sparse.csr_matrix((len(df), 0), dtype=np.float64)
    else:
        vectorizer = DictVectorizer(sparse=True)
        matrix = vectorizer.fit_transform(rows)
    counts = np.asarray(matrix.power(2).sum(axis=1)).ravel().astype(np.float64)
    return matrix, counts


def tfidf_note_matrix(df: pd.DataFrame):
    docs: list[str] = []
    for _, row in df.iterrows():
        tokens: list[str] = []
        for layer, column in LAYER_COLUMNS.items():
            tokens.extend(f"{layer}:{note}" for note in row.get(column, []) or [])
        docs.append(" ".join(tokens) if tokens else "__empty__")
    return TfidfVectorizer(analyzer=str.split, lowercase=False, norm="l2").fit_transform(docs)


def jaccard_scores(matrix, counts: np.ndarray, source_idx: int) -> np.ndarray:
    intersections = sparse_scores(matrix @ matrix[int(source_idx)].T)
    unions = counts + counts[int(source_idx)] - intersections
    scores = np.divide(intersections, np.maximum(unions, 1e-12))
    scores[unions <= 0] = 0.0
    return scores.astype(np.float64)


def sparse_scores(values) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=np.float64).ravel()


def build_train_graph(
    train_edges: pd.DataFrame | None,
    num_perfumes: int,
    positive_threshold: float,
) -> TrainGraph:
    if train_edges is None or train_edges.empty or "wilson_score" not in train_edges.columns:
        return TrainGraph(degrees=np.zeros(num_perfumes, dtype=np.float64))
    positives = train_edges.loc[train_edges["wilson_score"] >= float(positive_threshold)].copy()
    pairs: set[tuple[int, int]] = set()
    neighbors: dict[int, set[int]] = {}
    degrees = np.zeros(num_perfumes, dtype=np.float64)
    for row in positives.itertuples(index=False):
        source = int(row.source_idx)
        target = int(row.target_idx)
        if source < 0 or target < 0 or source >= num_perfumes or target >= num_perfumes:
            continue
        pairs.add((source, target))
        neighbors.setdefault(source, set()).add(target)
        neighbors.setdefault(target, set()).add(source)
    for idx, values in neighbors.items():
        degrees[int(idx)] = float(len(values))
    return TrainGraph(positive_pairs=pairs, neighbors=neighbors, degrees=degrees)


def normalized_hybrid_weights(weights: dict[str, float] | None) -> dict[str, float]:
    result = dict(DEFAULT_HYBRID_WEIGHTS)
    if weights:
        for key, value in weights.items():
            if key in result:
                try:
                    result[key] = float(value)
                except (TypeError, ValueError):
                    pass
    return result


def load_hybrid_weights(path_or_dir: str | Path | None) -> dict[str, float]:
    """Load hybrid weights from a JSON file or directory, falling back to defaults."""

    if path_or_dir is None:
        return dict(DEFAULT_HYBRID_WEIGHTS)
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "hybrid_weights.json"
    if not path.exists():
        return dict(DEFAULT_HYBRID_WEIGHTS)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "weights" in payload and isinstance(payload["weights"], dict):
        return normalized_hybrid_weights(payload["weights"])
    if isinstance(payload, dict):
        return normalized_hybrid_weights(payload)
    return dict(DEFAULT_HYBRID_WEIGHTS)


def rank_order(scores: np.ndarray, top_k: int, exclude_idx: int | None = None) -> np.ndarray:
    """Return the top rows, breaking exact ties by export row order.

    Masked or invalid scores cannot be recommendations. The scientific protocol
    uses its own perfume-ID tie rule in evaluation/scientific_reset_metrics.py.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be a one-dimensional array")
    if top_k <= 0:
        return np.empty(0, dtype=int)

    candidates = np.flatnonzero(np.isfinite(values))
    if exclude_idx is not None:
        candidates = candidates[candidates != int(exclude_idx)]
    # Stable sorting also resolves ties at the top-k boundary deterministically.
    order = np.argsort(-values[candidates], kind="stable")
    return candidates[order[:int(top_k)]]


def rank_of_target(scores: np.ndarray, target_idx: int) -> int:
    values = np.asarray(scores, dtype=np.float64)
    target_score = float(values[int(target_idx)])
    greater = int((values > target_score).sum())
    tied = int(np.isclose(values, target_score, rtol=1e-12, atol=1e-12).sum())
    return greater + max(tied, 1)
