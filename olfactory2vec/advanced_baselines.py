"""Advanced baseline, graph, and fusion embedding builders."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from olfactory2vec.config import LAYER_COLUMNS, LAYER_WEIGHTS, NOTE_COLUMNS
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.preprocessing import normalize_note


@dataclass
class EmbeddingBundle:
    """Aligned embeddings for perfumes, notes, and accords."""

    name: str
    perfume_embeddings: np.ndarray
    note_embeddings: np.ndarray
    accord_embeddings: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def build_tfidf_embeddings(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    dimension: int = 128,
    min_df: int = 1,
    accord_weight: float = 0.7,
    metadata_weight: float = 0.15,
    random_state: int = 42,
) -> EmbeddingBundle:
    """Build a TF-IDF baseline in a shared note/perfume feature space."""

    documents = [
        _perfume_document(row, accord_weight=accord_weight, metadata_weight=metadata_weight)
        for _, row in df.iterrows()
    ]
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\S+\b",
        min_df=max(1, int(min_df)),
        norm="l2",
        sublinear_tf=True,
    )
    perfume_features = vectorizer.fit_transform(documents)
    perfume_embeddings, reducer = _reduce_sparse(perfume_features, dimension, random_state)

    feature_names = vectorizer.get_feature_names_out()
    feature_index = {feature: idx for idx, feature in enumerate(feature_names)}
    note_features = _term_feature_matrix([_term_token("note", note) for note in vocab.id_to_note], feature_index)
    accord_features = _term_feature_matrix(
        [_term_token("accord", accord) for accord in vocab.id_to_accord],
        feature_index,
    )
    note_embeddings = _transform_sparse(note_features, reducer, dimension)
    accord_embeddings = _transform_sparse(accord_features, reducer, dimension)

    return EmbeddingBundle(
        name="tfidf",
        perfume_embeddings=_l2_normalize(perfume_embeddings),
        note_embeddings=_l2_normalize(note_embeddings),
        accord_embeddings=_l2_normalize(accord_embeddings),
        metrics={
            "features": int(perfume_features.shape[1]),
            "dimension": int(dimension),
            "min_df": int(min_df),
        },
    )


def build_ppmi_svd_embeddings(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    dimension: int = 128,
    accord_weight: float = 0.7,
    smoothing: float = 0.75,
    random_state: int = 42,
) -> EmbeddingBundle:
    """Build PPMI/SVD embeddings from perfume-entity cooccurrences."""

    matrix = _perfume_entity_matrix(df, vocab, accord_weight=accord_weight)
    cooccurrence = (matrix.T @ matrix).astype(np.float64)
    cooccurrence.setdiag(0.0)
    cooccurrence.eliminate_zeros()
    ppmi = _ppmi(cooccurrence, smoothing=smoothing)
    entity_embeddings, _ = _reduce_sparse(ppmi, dimension, random_state)
    perfume_embeddings = matrix @ entity_embeddings
    note_count = len(vocab.id_to_note)
    note_embeddings = entity_embeddings[:note_count]
    accord_embeddings = entity_embeddings[note_count : note_count + len(vocab.id_to_accord)]
    return EmbeddingBundle(
        name="ppmi_svd",
        perfume_embeddings=_l2_normalize(np.asarray(perfume_embeddings, dtype=np.float32)),
        note_embeddings=_l2_normalize(note_embeddings),
        accord_embeddings=_l2_normalize(accord_embeddings),
        metrics={
            "entities": int(matrix.shape[1]),
            "nonzero": int(matrix.nnz),
            "dimension": int(dimension),
        },
    )


def build_graph_svd_embeddings(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    dimension: int = 128,
    walk_window: int = 3,
    accord_weight: float = 0.8,
    brand_weight: float = 0.35,
    gender_weight: float = 0.2,
    random_state: int = 42,
) -> EmbeddingBundle:
    """Build a DeepWalk-style graph spectral embedding over heterogeneous nodes.

    The sparse matrix ``A + A^2 + ... + A^window`` approximates short random-walk
    contexts without materializing millions of walks, which keeps the fallback
    deterministic and suitable for smoke runs.
    """

    adjacency, offsets = _heterogeneous_adjacency(
        df,
        vocab,
        accord_weight=accord_weight,
        brand_weight=brand_weight,
        gender_weight=gender_weight,
    )
    transition = _row_normalize(adjacency)
    context = transition.copy()
    power = transition.copy()
    for _ in range(2, max(1, int(walk_window)) + 1):
        power = power @ transition
        context = context + power
    node_embeddings, _ = _reduce_sparse(context, dimension, random_state)

    perfume_slice = slice(offsets["perfume"], offsets["note"])
    note_slice = slice(offsets["note"], offsets["accord"])
    accord_slice = slice(offsets["accord"], offsets["brand"])
    return EmbeddingBundle(
        name="graph_svd",
        perfume_embeddings=_l2_normalize(node_embeddings[perfume_slice]),
        note_embeddings=_l2_normalize(node_embeddings[note_slice]),
        accord_embeddings=_l2_normalize(node_embeddings[accord_slice]),
        metrics={
            "nodes": int(adjacency.shape[0]),
            "edges": int(adjacency.nnz // 2),
            "walk_window": int(walk_window),
            "dimension": int(dimension),
        },
    )


def fuse_embedding_bundles(
    bundles: list[EmbeddingBundle],
    weights: dict[str, float] | None = None,
    name: str = "fusion",
) -> EmbeddingBundle:
    """Weighted L2-normalized fusion of compatible embedding bundles."""

    if not bundles:
        raise ValueError("At least one embedding bundle is required for fusion.")
    weights = weights or {bundle.name: 1.0 for bundle in bundles}
    dimension = max(bundle.perfume_embeddings.shape[1] for bundle in bundles)
    perfume = np.zeros((bundles[0].perfume_embeddings.shape[0], dimension), dtype=np.float32)
    notes = np.zeros((bundles[0].note_embeddings.shape[0], dimension), dtype=np.float32)
    accords = np.zeros((bundles[0].accord_embeddings.shape[0], dimension), dtype=np.float32)
    used: dict[str, float] = {}

    for bundle in bundles:
        weight = float(weights.get(bundle.name, 0.0))
        if weight <= 0:
            continue
        perfume += weight * _fit_dimension(bundle.perfume_embeddings, dimension)
        notes += weight * _fit_dimension(bundle.note_embeddings, dimension)
        if accords.shape[0] and bundle.accord_embeddings.shape[0]:
            accords += weight * _fit_dimension(bundle.accord_embeddings, dimension)
        used[bundle.name] = weight

    return EmbeddingBundle(
        name=name,
        perfume_embeddings=_l2_normalize(perfume),
        note_embeddings=_l2_normalize(notes),
        accord_embeddings=_l2_normalize(accords),
        metrics={"components": used, "dimension": int(dimension)},
    )


def _perfume_document(row: pd.Series, accord_weight: float, metadata_weight: float) -> str:
    tokens: list[str] = []
    for layer, column in LAYER_COLUMNS.items():
        repeats = max(1, int(round(float(LAYER_WEIGHTS[layer]) * 2)))
        for note in row.get(column, []) or []:
            token = _term_token("note", normalize_note(note))
            tokens.extend([token] * repeats)
            family = _family_token(normalize_note(note))
            if family:
                tokens.append(family)
    accord_repeats = max(1, int(round(float(accord_weight) * 2)))
    for accord in row.get("accords", []) or []:
        token = _term_token("accord", normalize_note(accord))
        tokens.extend([token] * accord_repeats)
    if metadata_weight > 0:
        brand = _safe_token(row.get("brand"))
        gender = _safe_token(row.get("gender"))
        if brand:
            tokens.append(f"brand__{brand}")
        if gender:
            tokens.append(f"gender__{gender}")
    return " ".join(tokens)


def _perfume_entity_matrix(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    accord_weight: float = 0.7,
) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    note_offset = 0
    accord_offset = len(vocab.id_to_note)
    for row_idx, (_, row) in enumerate(df.iterrows()):
        for layer, column in LAYER_COLUMNS.items():
            for note in row.get(column, []) or []:
                note_id = vocab.note_id(note)
                rows.append(row_idx)
                cols.append(note_offset + note_id)
                data.append(float(LAYER_WEIGHTS[layer]))
        for accord in row.get("accords", []) or []:
            accord_id = vocab.accord_id(accord)
            if accord_id is None:
                continue
            rows.append(row_idx)
            cols.append(accord_offset + accord_id)
            data.append(float(accord_weight))
    shape = (len(df), len(vocab.id_to_note) + len(vocab.id_to_accord))
    return sp.csr_matrix((data, (rows, cols)), shape=shape, dtype=np.float32)


def _heterogeneous_adjacency(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    accord_weight: float,
    brand_weight: float,
    gender_weight: float,
) -> tuple[sp.csr_matrix, dict[str, int]]:
    perfume_offset = 0
    note_offset = perfume_offset + len(df)
    accord_offset = note_offset + len(vocab.id_to_note)
    brand_offset = accord_offset + len(vocab.id_to_accord)
    gender_offset = brand_offset + len(vocab.id_to_brand)
    total_nodes = gender_offset + len(vocab.id_to_gender)
    offsets = {
        "perfume": perfume_offset,
        "note": note_offset,
        "accord": accord_offset,
        "brand": brand_offset,
        "gender": gender_offset,
    }
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    def add_edge(left: int, right: int, weight: float) -> None:
        rows.extend([left, right])
        cols.extend([right, left])
        data.extend([weight, weight])

    for perfume_idx, (_, row) in enumerate(df.iterrows()):
        for layer, column in LAYER_COLUMNS.items():
            for note in row.get(column, []) or []:
                add_edge(perfume_idx, note_offset + vocab.note_id(note), float(LAYER_WEIGHTS[layer]))
        for accord in row.get("accords", []) or []:
            accord_id = vocab.accord_id(accord)
            if accord_id is not None:
                add_edge(perfume_idx, accord_offset + accord_id, float(accord_weight))
        brand = str(row.get("brand") or "").strip()
        if brand in vocab.brand_to_id:
            add_edge(perfume_idx, brand_offset + vocab.brand_to_id[brand], float(brand_weight))
        gender = str(row.get("gender") or "").strip()
        if gender in vocab.gender_to_id:
            add_edge(perfume_idx, gender_offset + vocab.gender_to_id[gender], float(gender_weight))

    # Note-note and note-accord edges make olfactory structure explicit.
    entity_matrix = _perfume_entity_matrix(df, vocab, accord_weight=accord_weight)
    note_count = len(vocab.id_to_note)
    note_perfume = entity_matrix[:, :note_count].astype(bool).astype(np.float32)
    note_cooc = (note_perfume.T @ note_perfume).tocoo()
    for left, right, count in zip(note_cooc.row, note_cooc.col, note_cooc.data, strict=False):
        if left >= right or count <= 1:
            continue
        add_edge(note_offset + int(left), note_offset + int(right), math.log1p(float(count)) * 0.08)

    return sp.csr_matrix((data, (rows, cols)), shape=(total_nodes, total_nodes), dtype=np.float32), offsets


def _ppmi(cooccurrence: sp.csr_matrix, smoothing: float = 0.75) -> sp.csr_matrix:
    coo = cooccurrence.tocoo()
    total = float(coo.data.sum())
    if total <= 0:
        return cooccurrence.astype(np.float32)
    row_sums = np.asarray(cooccurrence.sum(axis=1)).ravel().astype(np.float64)
    col_sums = np.asarray(cooccurrence.sum(axis=0)).ravel().astype(np.float64)
    col_sums = np.power(np.maximum(col_sums, 1e-12), float(smoothing))
    col_sums = col_sums / max(float(col_sums.sum()), 1e-12) * total
    expected = row_sums[coo.row] * col_sums[coo.col] / total
    values = np.log((coo.data + 1e-12) / np.maximum(expected, 1e-12))
    values = np.maximum(values, 0.0)
    keep = values > 0
    return sp.csr_matrix(
        (values[keep].astype(np.float32), (coo.row[keep], coo.col[keep])),
        shape=cooccurrence.shape,
    )


def _reduce_sparse(
    matrix: sp.spmatrix,
    dimension: int,
    random_state: int,
) -> tuple[np.ndarray, TruncatedSVD | None]:
    matrix = matrix.astype(np.float32)
    if matrix.shape[0] == 0:
        return np.empty((0, dimension), dtype=np.float32), None
    max_components = max(1, min(matrix.shape[0] - 1, matrix.shape[1] - 1, int(dimension)))
    if max_components < 2 or matrix.shape[1] <= dimension:
        dense = matrix.toarray().astype(np.float32)
        return _fit_dimension(dense, dimension), None
    reducer = TruncatedSVD(n_components=max_components, random_state=random_state)
    dense = reducer.fit_transform(matrix).astype(np.float32)
    return _fit_dimension(dense, dimension), reducer


def _transform_sparse(
    matrix: sp.spmatrix,
    reducer: TruncatedSVD | None,
    dimension: int,
) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.empty((0, dimension), dtype=np.float32)
    if reducer is None:
        return _fit_dimension(matrix.toarray().astype(np.float32), dimension)
    return _fit_dimension(reducer.transform(matrix).astype(np.float32), dimension)


def _term_feature_matrix(tokens: list[str], feature_index: dict[str, int]) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row_idx, token in enumerate(tokens):
        col_idx = feature_index.get(token)
        if col_idx is None:
            continue
        rows.append(row_idx)
        cols.append(col_idx)
        data.append(1.0)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(tokens), len(feature_index)), dtype=np.float32)


def _row_normalize(matrix: sp.csr_matrix, eps: float = 1e-12) -> sp.csr_matrix:
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sums, dtype=np.float32)
    inv[row_sums > eps] = 1.0 / row_sums[row_sums > eps]
    return sp.diags(inv) @ matrix


def _fit_dimension(matrix: np.ndarray, dimension: int) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embedding matrix must be 2D")
    if matrix.shape[1] == dimension:
        return matrix
    if matrix.shape[1] > dimension:
        return matrix[:, :dimension].astype(np.float32)
    padding = np.zeros((matrix.shape[0], dimension - matrix.shape[1]), dtype=np.float32)
    return np.hstack([matrix, padding]).astype(np.float32)


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, eps)).astype(np.float32)


def _term_token(kind: str, label: str) -> str:
    return f"{kind}__{_safe_token(label)}"


def _family_token(label: str) -> str:
    from olfactory2vec.taxonomy import family_for_term

    family = family_for_term(label)
    return "" if family in {"unknown", "other"} else f"family__{family}"


def _safe_token(value: object) -> str:
    text = normalize_note(value)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text
