"""Stress-test and human-readable retrieval diagnostics."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from olfactory2vec.perception.graph_learning import graph_distance_lookup
from olfactory2vec.perception.retrieval_index import CosineRetrievalIndex


def stress_test_report(
    df: pd.DataFrame,
    rank_rows: pd.DataFrame,
    train_edges: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate rank quality by robustness slices."""

    if rank_rows.empty:
        return pd.DataFrame()
    groups = _stress_groups(df, train_edges)
    rows: list[dict[str, float | int | str]] = []
    for group_name, source_indices in groups.items():
        subset = rank_rows.loc[rank_rows["source_idx"].astype(int).isin(source_indices)]
        if subset.empty:
            continue
        rows.append(
            {
                "stress_group": group_name,
                "sources": int(subset["source_idx"].nunique()),
                "edges": int(len(subset)),
                "mrr": float(subset["reciprocal_rank"].mean()),
                "median_rank": float(subset["rank"].median()),
                "hit_at_10": float((subset["rank"] <= 10).mean()),
                "hit_at_20": float((subset["rank"] <= 20).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("stress_group")


def retrieval_diagnostics(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    split_edges: pd.DataFrame,
    train_edges: pd.DataFrame,
    top_k: int = 10,
    max_sources: int = 25,
) -> pd.DataFrame:
    """Explain nearest neighbors with notes, accords, graph relation, and split provenance."""

    if len(df) == 0:
        return pd.DataFrame()
    index = CosineRetrievalIndex(embeddings, prefer_faiss=True)
    source_indices = _diagnostic_sources(df, split_edges, max_sources=max_sources)
    relation_lookup = _relation_lookup(split_edges)
    note_sets = [_terms(row, ("top_notes", "heart_notes", "base_notes")) for _, row in df.iterrows()]
    accord_sets = [_terms(row, ("accords",)) for _, row in df.iterrows()]
    pairs: list[tuple[int, int]] = []
    preliminary: list[tuple[int, np.ndarray, np.ndarray]] = []
    for source_idx in source_indices:
        result = index.search(embeddings[source_idx], top_k=top_k, exclude_self=source_idx)
        preliminary.append((source_idx, result.indices, result.scores))
        pairs.extend((source_idx, int(idx)) for idx in result.indices)
    distances = graph_distance_lookup(train_edges, len(df), pairs)

    rows: list[dict[str, object]] = []
    for source_idx, indices, scores in preliminary:
        for rank, (target_idx, score) in enumerate(zip(indices, scores), start=1):
            target_idx = int(target_idx)
            shared_notes = sorted(note_sets[source_idx] & note_sets[target_idx])
            shared_accords = sorted(accord_sets[source_idx] & accord_sets[target_idx])
            relation = relation_lookup.get((source_idx, target_idx), "none")
            rows.append(
                {
                    "source_id": str(df.iloc[source_idx].get("perfume_id", "")),
                    "source": _label(df.iloc[source_idx]),
                    "rank": rank,
                    "neighbor_id": str(df.iloc[target_idx].get("perfume_id", "")),
                    "neighbor": _label(df.iloc[target_idx]),
                    "cosine_similarity": float(score),
                    "shared_notes": ", ".join(shared_notes),
                    "shared_accords": ", ".join(shared_accords),
                    "graph_distance_train": distances.get((source_idx, target_idx), float("inf")),
                    "edge_split_or_relation": relation,
                    "direct_reminds_me_link": relation in {"train", "val", "test"},
                    "explanation": _explain(shared_notes, shared_accords, relation, distances.get((source_idx, target_idx), float("inf"))),
                }
            )
    return pd.DataFrame(rows)


def _stress_groups(df: pd.DataFrame, train_edges: pd.DataFrame) -> dict[str, set[int]]:
    note_counts = np.asarray([
        len(_terms(row, ("top_notes", "heart_notes", "base_notes"))) for _, row in df.iterrows()
    ])
    brand_counts = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).value_counts()
    train_sources = set(train_edges["source_idx"].astype(int)) if not train_edges.empty else set()
    train_targets = set(train_edges["target_idx"].astype(int)) if not train_edges.empty else set()
    edge_nodes = train_sources | train_targets
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str)
    groups = {
        "cold_start_no_train_edges": set(range(len(df))) - edge_nodes,
        "sparse_notes": set(np.flatnonzero(note_counts <= np.percentile(note_counts, 20)).astype(int)),
        "many_notes": set(np.flatnonzero(note_counts >= np.percentile(note_counts, 80)).astype(int)),
        "niche_brands": set(idx for idx, brand in enumerate(brands) if brand_counts.get(brand, 0) <= 3),
        "very_popular_brands": set(idx for idx, brand in enumerate(brands) if brand_counts.get(brand, 0) >= brand_counts.quantile(0.95)),
    }
    return groups


def _diagnostic_sources(df: pd.DataFrame, split_edges: pd.DataFrame, max_sources: int) -> list[int]:
    if not split_edges.empty:
        return (
            split_edges.sort_values(["edge_weight", "wilson_score"], ascending=False)["source_idx"]
            .drop_duplicates()
            .head(max_sources)
            .astype(int)
            .tolist()
        )
    return list(range(min(len(df), max_sources)))


def _relation_lookup(split_edges: pd.DataFrame) -> dict[tuple[int, int], str]:
    lookup: dict[tuple[int, int], str] = {}
    if split_edges.empty:
        return lookup
    for row in split_edges.itertuples(index=False):
        lookup[(int(row.source_idx), int(row.target_idx))] = str(row.split)
    return lookup


def _terms(row: pd.Series, columns: tuple[str, ...]) -> set[str]:
    result: set[str] = set()
    for column in columns:
        values = row.get(column, []) or []
        if isinstance(values, str):
            result.update(value.strip() for value in values.split(",") if value.strip())
        else:
            result.update(str(value).strip() for value in values if str(value).strip())
    return result


def _label(row: pd.Series) -> str:
    return f"{row.get('brand', '')} - {row.get('perfume_name', '')}".strip(" -")


def _explain(shared_notes: list[str], shared_accords: list[str], relation: str, graph_distance: float) -> str:
    parts: list[str] = []
    if relation in {"train", "val", "test"}:
        parts.append(f"direct reminds_me edge in {relation}")
    elif np.isfinite(graph_distance):
        parts.append(f"reachable in train graph at distance {graph_distance:.0f}")
    if shared_notes:
        parts.append(f"shared notes: {', '.join(shared_notes[:6])}")
    if shared_accords:
        parts.append(f"shared accords: {', '.join(shared_accords[:4])}")
    return "; ".join(parts) if parts else "high embedding similarity without simple metadata explanation"
