"""Feature construction for perception-oriented perfume retrieval models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from olfactory2vec.config import LAYER_COLUMNS, LAYER_WEIGHTS
from olfactory2vec.preprocessing import normalize_note


@dataclass(frozen=True)
class FeatureBlock:
    """One aligned sparse feature block."""

    name: str
    matrix: sp.csr_matrix
    feature_names: list[str]


def build_feature_blocks(
    df: pd.DataFrame,
    max_text_features: int = 4096,
    include_metadata: bool = True,
) -> dict[str, FeatureBlock]:
    """Build the feature families used by baseline and hybrid candidates."""

    blocks = {
        "note_bag": build_note_block(df, layered=False),
        "weighted_notes": build_note_block(df, layered=True),
        "accords": build_accord_block(df),
        "text": build_text_block(df, max_features=max_text_features),
    }
    if include_metadata:
        blocks["metadata"] = build_metadata_block(df)
    return blocks


def build_note_block(df: pd.DataFrame, layered: bool) -> FeatureBlock:
    """Build binary or layer-weighted note features."""

    rows: list[dict[str, float]] = []
    for _, row in df.iterrows():
        features: dict[str, float] = {}
        for layer, column in LAYER_COLUMNS.items():
            layer_weight = float(LAYER_WEIGHTS.get(layer, 1.0))
            value = float(np.sqrt(max(layer_weight, 0.0))) if layered else 1.0
            prefix = f"{layer}:" if layered else ""
            for note in row.get(column, []) or []:
                normalized = normalize_note(note)
                if normalized:
                    features[f"{prefix}{normalized}"] = value
        rows.append(features)
    return _dict_block("weighted_notes" if layered else "note_bag", rows)


def build_accord_block(df: pd.DataFrame) -> FeatureBlock:
    """Build binary main-accord features."""

    rows = [
        {
            normalize_note(accord): 1.0
            for accord in (row.get("accords", []) or [])
            if normalize_note(accord)
        }
        for _, row in df.iterrows()
    ]
    return _dict_block("accords", rows)


def build_metadata_block(df: pd.DataFrame) -> FeatureBlock:
    """Build simple categorical/numeric metadata features."""

    rows: list[dict[str, float]] = []
    rating = pd.to_numeric(df.get("rating_value", pd.Series(0, index=df.index)), errors="coerce")
    rating = rating.fillna(rating.median() if rating.notna().any() else 0.0)
    count = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0.0)
    rating_array = _scale_01(rating.to_numpy(dtype=np.float64))
    count_array = _scale_01(np.log1p(count.to_numpy(dtype=np.float64)))

    for idx, row in df.reset_index(drop=True).iterrows():
        features: dict[str, float] = {}
        brand = _safe_token(row.get("brand"))
        gender = _safe_token(row.get("gender"))
        if brand:
            features[f"brand:{brand}"] = 1.0
        if gender:
            features[f"gender:{gender}"] = 1.0
        features["rating_value_scaled"] = float(rating_array[idx])
        features["rating_count_scaled"] = float(count_array[idx])
        rows.append(features)
    return _dict_block("metadata", rows)


def build_text_block(df: pd.DataFrame, max_features: int = 4096) -> FeatureBlock:
    """Build TF-IDF over clean local text fields and structured text fallbacks."""

    documents = [perfume_text_document(row) for _, row in df.iterrows()]
    if not documents or all(document == "__empty__" for document in documents):
        return FeatureBlock("text", sp.csr_matrix((len(df), 0), dtype=np.float32), [])

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        max_features=max(1, int(max_features)),
        min_df=1,
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(documents).astype(np.float32)
    return FeatureBlock("text", matrix, list(vectorizer.get_feature_names_out()))


def perfume_text_document(row: pd.Series) -> str:
    """Return a local text document without inventing unavailable fields."""

    parts: list[str] = []
    for column in (
        "description",
        "Description",
        "review",
        "reviews",
        "main_accords",
        "Main Accords",
        "perfume_name",
        "brand",
        "gender",
    ):
        value = row.get(column)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    for column in ("top_notes", "heart_notes", "base_notes", "accords"):
        values = row.get(column, []) or []
        if isinstance(values, str):
            parts.append(values)
        else:
            parts.extend(str(value) for value in values if str(value).strip())
    return " ".join(parts) if parts else "__empty__"


def combine_blocks(
    blocks: dict[str, FeatureBlock],
    names: Iterable[str],
    weights: dict[str, float] | None = None,
) -> sp.csr_matrix:
    """Horizontally concatenate selected feature blocks with optional weights."""

    weights = weights or {}
    matrices: list[sp.csr_matrix] = []
    row_count: int | None = None
    for name in names:
        block = blocks[name]
        matrix = block.matrix.astype(np.float32)
        row_count = matrix.shape[0] if row_count is None else row_count
        if matrix.shape[0] != row_count:
            raise ValueError(f"Feature block {name} has inconsistent row count")
        weight = float(weights.get(name, 1.0))
        if weight != 1.0:
            matrix = matrix * weight
        matrices.append(matrix)
    if not matrices:
        return sp.csr_matrix((0, 0), dtype=np.float32)
    return normalize(sp.hstack(matrices, format="csr"), norm="l2", copy=False)


def _dict_block(name: str, rows: list[dict[str, float]]) -> FeatureBlock:
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(rows).astype(np.float32)
    return FeatureBlock(name, matrix, list(vectorizer.get_feature_names_out()))


def _scale_01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float64)
    lo = float(np.nanmin(values[finite]))
    hi = float(np.nanmax(values[finite]))
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float64)
    scaled = (values - lo) / (hi - lo)
    return np.where(np.isfinite(scaled), scaled, 0.0)


def _safe_token(value: object) -> str:
    text = normalize_note(value).replace(" ", "_").replace("/", "_")
    return "".join(char for char in text if char.isalnum() or char == "_")
