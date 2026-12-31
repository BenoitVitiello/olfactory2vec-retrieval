"""Local nearest-neighbor retrieval backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievalResult:
    indices: np.ndarray
    scores: np.ndarray
    backend: str


class CosineRetrievalIndex:
    """Exact cosine retrieval with optional FAISS acceleration."""

    def __init__(self, embeddings: np.ndarray, prefer_faiss: bool = True) -> None:
        self.embeddings = embeddings.astype(np.float32)
        self.embeddings = self.embeddings / np.maximum(
            np.linalg.norm(self.embeddings, axis=1, keepdims=True),
            1e-12,
        )
        self.backend = "numpy"
        self.index = None
        if prefer_faiss:
            try:
                import faiss  # type: ignore

                self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
                self.index.add(self.embeddings)
                self.backend = "faiss"
            except ModuleNotFoundError:
                self.index = None

    def search(self, query: np.ndarray, top_k: int, exclude_self: int | None = None) -> RetrievalResult:
        query = query.astype(np.float32)
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        if self.index is not None:
            scores, indices = self.index.search(query.reshape(1, -1), top_k + (1 if exclude_self is not None else 0))
            scores = scores[0]
            indices = indices[0]
        else:
            scores = self.embeddings @ query
            indices = np.argsort(scores)[::-1][: top_k + (1 if exclude_self is not None else 0)]
            scores = scores[indices]
        if exclude_self is not None:
            keep = indices != int(exclude_self)
            indices = indices[keep][:top_k]
            scores = scores[keep][:top_k]
        return RetrievalResult(indices=indices.astype(np.int64), scores=scores.astype(np.float32), backend=self.backend)
