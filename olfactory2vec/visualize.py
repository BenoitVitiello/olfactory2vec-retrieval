"""2D visualizations for learned olfactory spaces."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, DEFAULT_FIGURES_DIR, UNK_TOKEN
from olfactory2vec.search import load_embeddings

_MPL_CONFIG_DIR = Path(tempfile.gettempdir()) / "olfactory2vec-matplotlib"
_FONT_CACHE_DIR = Path(tempfile.gettempdir()) / "olfactory2vec-cache"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
_FONT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_FONT_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def visualize_embeddings(
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    random_state: int = 42,
) -> tuple[Path, Path]:
    """Create note and perfume 2D maps and return their paths."""

    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    notes_path = plot_notes_map(embeddings_dir, figures_path / "notes_map.png", random_state)
    perfumes_path = plot_perfumes_map(embeddings_dir, figures_path / "perfumes_map.png", random_state)
    return notes_path, perfumes_path


def plot_notes_map(
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    output_path: str | Path = DEFAULT_FIGURES_DIR / "notes_map.png",
    random_state: int = 42,
    label_top_n: int = 80,
) -> Path:
    """Project note embeddings to 2D and label frequent notes."""

    index = load_embeddings(embeddings_dir)
    metadata = index["note_metadata"].copy()
    embeddings = index["note_embeddings"]

    keep = metadata["note"].astype(str) != UNK_TOKEN
    metadata = metadata.loc[keep].reset_index(drop=True)
    embeddings = embeddings[keep.to_numpy()]
    coords, method = _project_2d(embeddings, random_state=random_state)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 10))
    ax.scatter(coords[:, 0], coords[:, 1], s=14, alpha=0.55, color="#276fbf", linewidths=0)
    ax.set_title(f"Learned note space ({method})")
    ax.set_xlabel("dimension 1")
    ax.set_ylabel("dimension 2")

    label_rows = metadata.sort_values("frequency", ascending=False).head(label_top_n)
    for row_idx, row in label_rows.iterrows():
        ax.text(
            coords[row_idx, 0],
            coords[row_idx, 1],
            str(row["note"]),
            fontsize=8,
            alpha=0.9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.2},
        )

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_perfumes_map(
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    output_path: str | Path = DEFAULT_FIGURES_DIR / "perfumes_map.png",
    random_state: int = 42,
) -> Path:
    """Project perfume embeddings to 2D, colored by gender when available."""

    index = load_embeddings(embeddings_dir)
    metadata = index["perfume_metadata"]
    embeddings = index["perfume_embeddings"]
    coords, method = _project_2d(embeddings, random_state=random_state)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 10))
    if "gender" in metadata.columns and metadata["gender"].notna().any():
        genders = metadata["gender"].fillna("unknown").astype(str)
        codes, uniques = pd.factorize(genders)
        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=codes,
            cmap="tab10",
            s=10,
            alpha=0.55,
            linewidths=0,
        )
        handles, _ = scatter.legend_elements(num=min(len(uniques), 10))
        ax.legend(handles, uniques[: len(handles)], title="gender", loc="best", fontsize=8)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=10, alpha=0.55, color="#2a9d8f", linewidths=0)

    ax.set_title(f"Learned perfume space ({method})")
    ax.set_xlabel("dimension 1")
    ax.set_ylabel("dimension 2")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _project_2d(embeddings: np.ndarray, random_state: int = 42) -> tuple[np.ndarray, str]:
    if embeddings.shape[0] == 0:
        raise ValueError("No embeddings available to visualize.")
    if embeddings.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float32), "single-point"

    try:
        import umap  # type: ignore

        n_neighbors = min(15, max(2, embeddings.shape[0] - 1))
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=random_state)
        return reducer.fit_transform(embeddings), "UMAP"
    except Exception:
        n_components = min(2, embeddings.shape[0], embeddings.shape[1])
        coords = PCA(n_components=n_components, random_state=random_state).fit_transform(embeddings)
        if coords.shape[1] == 1:
            coords = np.column_stack([coords[:, 0], np.zeros(coords.shape[0])])
        return coords.astype(np.float32), "PCA"
