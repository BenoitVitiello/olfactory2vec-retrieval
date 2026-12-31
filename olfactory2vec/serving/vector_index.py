"""Vector index primitives used by product-facing services."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_EMBEDDING_FILES = (
    "perfume_embeddings.npy",
    "perfume_metadata.csv",
    "note_embeddings.npy",
    "note_metadata.csv",
)


@dataclass(frozen=True)
class VectorArtifacts:
    """In-memory representation of an exported embedding index."""

    perfume_embeddings: np.ndarray
    note_embeddings: np.ndarray
    perfume_metadata: pd.DataFrame
    note_metadata: pd.DataFrame


def is_complete_embeddings_dir(path: Path) -> bool:
    """Return whether a directory contains the full exported index."""

    return path.exists() and path.is_dir() and all((path / name).exists() for name in REQUIRED_EMBEDDING_FILES)


def load_vector_artifacts(path: Path) -> VectorArtifacts:
    """Load exported vectors and metadata from an embeddings directory."""

    perfume_embeddings = l2_normalize(np.load(path / "perfume_embeddings.npy").astype(np.float32))
    note_embeddings = l2_normalize(np.load(path / "note_embeddings.npy").astype(np.float32))
    perfume_metadata = pd.read_csv(path / "perfume_metadata.csv")
    note_metadata = pd.read_csv(path / "note_metadata.csv")
    if len(perfume_metadata) != perfume_embeddings.shape[0]:
        raise ValueError("Perfume metadata row count does not match perfume embeddings.")
    if len(note_metadata) != note_embeddings.shape[0]:
        raise ValueError("Note metadata row count does not match note embeddings.")
    return VectorArtifacts(
        perfume_embeddings=perfume_embeddings,
        note_embeddings=note_embeddings,
        perfume_metadata=perfume_metadata,
        note_metadata=note_metadata,
    )


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity against a normalized matrix."""

    query_2d = np.asarray(query, dtype=np.float32).reshape(1, -1)
    query_2d = l2_normalize(query_2d)
    return (matrix @ query_2d.T).ravel()


def top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Return top-k finite score indices in descending order."""

    finite = np.where(np.isfinite(scores))[0]
    if finite.size == 0:
        return np.array([], dtype=int)
    top_k = max(1, min(int(top_k), len(finite)))
    partial = finite[np.argpartition(scores[finite], -top_k)[-top_k:]]
    return partial[np.argsort(scores[partial])[::-1]]


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 2D array."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)
