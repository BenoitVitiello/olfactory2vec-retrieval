"""Graph diagnostics and random-walk positive expansion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path


def analyze_similarity_graph(edges: pd.DataFrame, num_nodes: int, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Compute graph density, reciprocal edges, components, hubs, and bias stats."""

    adjacency = _adjacency(edges, num_nodes)
    undirected = ((adjacency + adjacency.T) > 0).astype(np.float32)
    n_components, labels = connected_components(undirected, directed=False, return_labels=True)
    out_degree = np.asarray((adjacency > 0).sum(axis=1)).ravel()
    in_degree = np.asarray((adjacency > 0).sum(axis=0)).ravel()
    degree = out_degree + in_degree
    reciprocal = adjacency.multiply(adjacency.T > 0)
    hub_threshold = float(np.percentile(degree[degree > 0], 95)) if np.any(degree > 0) else 0.0
    hubs = np.flatnonzero(degree >= hub_threshold) if hub_threshold > 0 else np.asarray([], dtype=int)
    stats = {
        "nodes": int(num_nodes),
        "edges": int(len(edges)),
        "density": float(len(edges) / max(num_nodes * max(num_nodes - 1, 1), 1)),
        "reciprocal_edges": int(reciprocal.nnz),
        "weakly_connected_components": int(n_components),
        "largest_component_nodes": int(np.bincount(labels).max()) if labels.size else 0,
        "hub_threshold_degree": float(hub_threshold),
        "hub_count": int(len(hubs)),
        "max_degree": float(degree.max()) if degree.size else 0.0,
    }
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "graph_diagnostics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "node_idx": np.arange(num_nodes),
                "component": labels,
                "out_degree": out_degree,
                "in_degree": in_degree,
                "degree": degree,
                "is_hub": np.isin(np.arange(num_nodes), hubs),
            }
        ).to_csv(path / "graph_node_diagnostics.csv", index=False)
    return stats


def downweight_hub_edges(edges: pd.DataFrame, num_nodes: int, strength: float = 0.5) -> pd.DataFrame:
    """Reduce edge weights attached to high-degree targets/sources."""

    if edges.empty:
        return edges.copy()
    adjacency = _adjacency(edges, num_nodes)
    degree = np.asarray((adjacency > 0).sum(axis=0)).ravel() + np.asarray((adjacency > 0).sum(axis=1)).ravel()
    scale = 1.0 / np.sqrt(np.maximum(degree, 1.0))
    scale = scale / max(float(scale.max()), 1e-12)
    output = edges.copy()
    edge_scale = [
        (1.0 - strength) + strength * min(scale[int(row.source_idx)], scale[int(row.target_idx)])
        for row in output.itertuples(index=False)
    ]
    output["edge_weight"] = output["edge_weight"].astype(float) * np.asarray(edge_scale)
    output["weight"] = output.get("weight", output["edge_weight"]).astype(float) * np.asarray(edge_scale)
    output["hub_downweight"] = edge_scale
    return output


def random_walk_positive_pairs(
    df: pd.DataFrame,
    train_edges: pd.DataFrame,
    existing_positives: pd.DataFrame,
    num_nodes: int,
    top_k: int = 4,
    walk_steps: int = 3,
    restart_prob: float = 0.35,
    min_score: float = 1e-4,
) -> pd.DataFrame:
    """Create low-confidence weak positives from random-walk neighborhoods."""

    if train_edges.empty:
        return pd.DataFrame()
    transition = _row_normalize(_adjacency(train_edges, num_nodes))
    existing = set(zip(existing_positives.get("source_idx", []), existing_positives.get("target_idx", [])))
    rows: list[dict[str, Any]] = []
    sources = sorted(set(train_edges["source_idx"].astype(int)))
    for source_idx in sources:
        p0 = np.zeros(num_nodes, dtype=np.float64)
        p0[source_idx] = 1.0
        p = p0.copy()
        for _ in range(max(1, int(walk_steps))):
            p = restart_prob * p0 + (1.0 - restart_prob) * (p @ transition)
        p[source_idx] = 0.0
        for target_idx in np.argsort(p)[::-1][:top_k]:
            score = float(p[target_idx])
            if score < min_score or (source_idx, int(target_idx)) in existing:
                continue
            source_row = df.iloc[source_idx]
            target_row = df.iloc[int(target_idx)]
            rows.append(
                {
                    "source_idx": int(source_idx),
                    "target_idx": int(target_idx),
                    "source_perfume_id": str(source_row.get("perfume_id", "")),
                    "target_perfume_id": str(target_row.get("perfume_id", "")),
                    "source_id": str(source_row.get("perfume_id", "")),
                    "target_id": str(target_row.get("perfume_id", "")),
                    "source_name": str(source_row.get("perfume_name", "")),
                    "source_brand": str(source_row.get("brand", "")),
                    "target_name": str(target_row.get("perfume_name", "")),
                    "target_brand": str(target_row.get("brand", "")),
                    "wilson_score": score,
                    "edge_weight": score,
                    "weight": score,
                    "evidence_source": "random_walk_neighborhood",
                    "confidence_score": score,
                    "positive_type": "random_walk_weak",
                    "positive_weight": score,
                }
            )
    return pd.DataFrame(rows)


def graph_distance_lookup(train_edges: pd.DataFrame, num_nodes: int, pairs: list[tuple[int, int]]) -> dict[tuple[int, int], float]:
    """Return shortest-path distances for requested directed pairs."""

    if not pairs or train_edges.empty:
        return {pair: float("inf") for pair in pairs}
    adjacency = (_adjacency(train_edges, num_nodes) > 0).astype(np.float32)
    sources = sorted(set(src for src, _ in pairs))
    distances = shortest_path(adjacency, directed=True, unweighted=True, indices=sources)
    source_to_row = {source: row for row, source in enumerate(sources)}
    result: dict[tuple[int, int], float] = {}
    for source, target in pairs:
        result[(source, target)] = float(distances[source_to_row[source], target])
    return result


def _adjacency(edges: pd.DataFrame, num_nodes: int) -> sp.csr_matrix:
    if edges.empty:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    rows = edges["source_idx"].astype(int).to_numpy()
    cols = edges["target_idx"].astype(int).to_numpy()
    weights = edges.get("edge_weight", pd.Series(1.0, index=edges.index)).astype(float).to_numpy()
    return sp.csr_matrix((weights, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32)


def _row_normalize(matrix: sp.csr_matrix) -> sp.csr_matrix:
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.divide(1.0, row_sums, out=np.zeros_like(row_sums, dtype=np.float32), where=row_sums > 0)
    return sp.diags(inv).tocsr() @ matrix
