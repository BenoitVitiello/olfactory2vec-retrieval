"""Advanced visualizations for notes, perfumes, families, and cooccurrence graphs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from olfactory2vec.advanced_export import load_advanced_export

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "olfactory2vec-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "olfactory2vec-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def visualize_run(
    run: str | Path,
    plots_dir: str | Path | None = None,
    random_state: int = 42,
    max_points: int = 3000,
) -> list[Path]:
    """Create PCA/UMAP/t-SNE plots for notes and perfumes."""

    export = load_advanced_export(run)
    embeddings_dir = Path(export["embeddings_dir"])
    output_dir = Path(plots_dir) if plots_dir else embeddings_dir.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    paths.extend(
        _plot_entity_projection(
            export["note_embeddings"],
            export["note_metadata"],
            label_column="note",
            color_column="family",
            output_prefix=output_dir / "notes",
            random_state=random_state,
            max_points=max_points,
        )
    )
    paths.extend(
        _plot_entity_projection(
            export["perfume_embeddings"],
            export["perfume_metadata"],
            label_column="perfume_name",
            color_column="gender",
            output_prefix=output_dir / "perfumes",
            random_state=random_state,
            max_points=max_points,
        )
    )
    graph_path = _plot_note_graph_if_available(embeddings_dir.parent / "reports", output_dir)
    if graph_path:
        paths.append(graph_path)
    return paths


def _plot_entity_projection(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    label_column: str,
    color_column: str,
    output_prefix: Path,
    random_state: int,
    max_points: int,
) -> list[Path]:
    if embeddings.shape[0] == 0:
        return []
    indices = _sample_indices(embeddings.shape[0], max_points, random_state)
    sampled = embeddings[indices]
    sampled_meta = metadata.iloc[indices].reset_index(drop=True)
    paths: list[Path] = []
    for method in ("pca", "umap", "tsne"):
        coords = _project(sampled, method=method, random_state=random_state)
        if coords is None:
            continue
        path = output_prefix.with_name(f"{output_prefix.name}_{method}.png")
        _scatter(coords, sampled_meta, label_column, color_column, path, title=f"{output_prefix.name} {method.upper()}")
        paths.append(path)
    return paths


def _project(embeddings: np.ndarray, method: str, random_state: int) -> np.ndarray | None:
    if embeddings.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float32)
    if method == "pca":
        components = min(2, embeddings.shape[0], embeddings.shape[1])
        coords = PCA(n_components=components, random_state=random_state).fit_transform(embeddings)
        if coords.shape[1] == 1:
            coords = np.column_stack([coords[:, 0], np.zeros(coords.shape[0])])
        return coords.astype(np.float32)
    if method == "umap":
        try:
            import umap  # type: ignore

            neighbors = min(20, max(2, embeddings.shape[0] - 1))
            return umap.UMAP(
                n_components=2,
                n_neighbors=neighbors,
                min_dist=0.08,
                metric="cosine",
                random_state=random_state,
            ).fit_transform(embeddings)
        except Exception:
            return None
    if method == "tsne":
        if embeddings.shape[0] < 10:
            return None
        perplexity = min(30, max(5, embeddings.shape[0] // 20))
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
            metric="cosine",
        ).fit_transform(embeddings)
    raise ValueError(f"Unknown projection method: {method}")


def _scatter(
    coords: np.ndarray,
    metadata: pd.DataFrame,
    label_column: str,
    color_column: str,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 9))
    labels = metadata[color_column].fillna("unknown").astype(str) if color_column in metadata.columns else pd.Series(["unknown"] * len(metadata))
    codes, uniques = pd.factorize(labels)
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=codes, cmap="tab20", s=13, alpha=0.68, linewidths=0)
    if len(uniques) <= 20:
        handles, _ = scatter.legend_elements(num=len(uniques))
        ax.legend(handles, list(uniques[: len(handles)]), title=color_column, loc="best", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("dimension 1")
    ax.set_ylabel("dimension 2")
    if label_column in metadata.columns:
        label_rows = metadata.head(60)
        for idx, row in label_rows.iterrows():
            ax.text(coords[idx, 0], coords[idx, 1], str(row[label_column])[:28], fontsize=7, alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_note_graph_if_available(reports_dir: Path, plots_dir: Path) -> Path | None:
    cooccurrence_path = reports_dir / "note_note_cooccurrence.csv"
    if not cooccurrence_path.exists():
        return None
    frame = pd.read_csv(cooccurrence_path).head(120)
    if frame.empty:
        return None
    try:
        import networkx as nx
    except Exception:
        return None
    graph = nx.Graph()
    for row in frame.itertuples(index=False):
        graph.add_edge(str(row.note_a), str(row.note_b), weight=float(row.count))
    if graph.number_of_nodes() == 0:
        return None
    positions = nx.spring_layout(graph, weight="weight", seed=42, k=0.55)
    output_path = plots_dir / "note_note_graph.png"
    fig, ax = plt.subplots(figsize=(14, 11))
    weights = np.asarray([graph[u][v]["weight"] for u, v in graph.edges()], dtype=float)
    widths = 0.3 + 2.5 * (weights / max(float(weights.max()), 1.0))
    nx.draw_networkx_edges(graph, positions, ax=ax, alpha=0.25, width=widths)
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=65, node_color="#2f80ed", alpha=0.8)
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=8)
    ax.set_title("Top note-note cooccurrence graph")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return output_path


def _sample_indices(size: int, max_points: int, random_state: int) -> np.ndarray:
    if max_points <= 0 or size <= max_points:
        return np.arange(size)
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(size, size=max_points, replace=False))
