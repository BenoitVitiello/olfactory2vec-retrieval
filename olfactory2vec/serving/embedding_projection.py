"""Reusable embedding projection utilities for interactive visualizations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PCAProjection:
    """Cached PCA projection model for vectors already in one embedding space."""

    mean: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray
    coordinate_scale: float

    @classmethod
    def fit(cls, vectors: np.ndarray, dimensions: int = 3) -> "PCAProjection":
        """Fit a deterministic PCA model with NumPy SVD."""

        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array")
        if len(vectors) < 2:
            raise ValueError("at least two vectors are required for PCA")

        dims = max(1, int(dimensions))
        matrix = np.asarray(vectors, dtype=np.float32)
        mean = matrix.mean(axis=0)
        centered = matrix - mean
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:dims].astype(np.float32)
        if components.shape[0] < dims:
            padding = np.zeros((dims - components.shape[0], matrix.shape[1]), dtype=np.float32)
            components = np.vstack([components, padding])

        variance = np.square(singular_values) / max(len(matrix) - 1, 1)
        total_variance = float(variance.sum())
        explained = variance[:dims] / total_variance if total_variance > 1e-12 else np.zeros(dims)
        if len(explained) < dims:
            explained = np.pad(explained, (0, dims - len(explained)))

        projected = centered @ components.T
        norms = np.linalg.norm(projected[:, :3], axis=1)
        scale = float(np.percentile(norms[norms > 0], 95)) if np.any(norms > 0) else 1.0
        return cls(
            mean=mean.astype(np.float32),
            components=components.astype(np.float32),
            explained_variance_ratio=explained.astype(np.float32),
            coordinate_scale=max(scale, 1e-6),
        )

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """Project one or more vectors into the cached PCA basis."""

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        projected = (matrix - self.mean) @ self.components.T
        if projected.shape[1] < 3:
            projected = np.pad(projected, ((0, 0), (0, 3 - projected.shape[1])))
        return projected[:, :3].astype(np.float32)

    def metadata(self) -> dict[str, Any]:
        """Return API-safe projection metadata."""

        return {
            "method": "pca",
            "dimensions": 3,
            "explained_variance_ratio": [
                round(float(value), 6) for value in self.explained_variance_ratio[:3]
            ],
            "coordinate_scale": round(float(self.coordinate_scale), 6),
        }


def as_coordinate(values: np.ndarray | list[float] | tuple[float, ...]) -> list[float]:
    """Round a projected vector for compact JSON payloads."""

    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(vector) < 3:
        vector = np.pad(vector, (0, 3 - len(vector)))
    return [round(float(value), 6) for value in vector[:3]]
