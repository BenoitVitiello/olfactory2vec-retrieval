"""Retrieval evaluation for perception-oriented embedding candidates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd


ScoreProvider = Callable[[int], np.ndarray]


@dataclass(frozen=True)
class RetrievalEvaluation:
    """Aggregate and per-edge retrieval results."""

    metrics: dict[str, float | int | str]
    rank_rows: pd.DataFrame


def evaluate_retrieval(
    edges: pd.DataFrame,
    score_provider: ScoreProvider,
    num_items: int,
    scorer_name: str,
    train_edges: pd.DataFrame | None = None,
    positive_threshold: float = 0.5,
    k_values: Iterable[int] = (5, 10, 50),
) -> RetrievalEvaluation:
    """Evaluate ranked retrieval against held-out positive edges."""

    k_values = tuple(sorted({int(k) for k in k_values if int(k) > 0}))
    if not k_values:
        k_values = (10,)
    empty_metrics = _empty_metrics(scorer_name, k_values)
    if edges.empty:
        return RetrievalEvaluation(empty_metrics, pd.DataFrame())

    positives = edges.loc[edges["wilson_score"] >= float(positive_threshold)].copy()
    if positives.empty:
        return RetrievalEvaluation(empty_metrics | {"coverage_graph_edges_evaluated": int(len(edges))}, pd.DataFrame())

    train_targets = _targets_by_source(train_edges) if train_edges is not None else {}
    positives_by_source: dict[int, dict[int, float]] = defaultdict(dict)
    edge_payloads: dict[tuple[int, int], pd.Series] = {}
    for _, row in positives.iterrows():
        source = int(row["source_idx"])
        target = int(row["target_idx"])
        positives_by_source[source][target] = max(
            float(row.get("edge_weight", 1.0)),
            positives_by_source[source].get(target, 0.0),
        )
        edge_payloads[(source, target)] = row

    per_source_rows: list[dict[str, float | int | str]] = []
    rank_rows: list[dict[str, float | int | str]] = []
    reciprocal_ranks: list[float] = []
    weighted_rr: list[float] = []
    positive_scores: list[float] = []

    for source_idx, target_weights in positives_by_source.items():
        scores = np.asarray(score_provider(source_idx), dtype=np.float64).copy()
        if scores.shape[0] != num_items:
            raise ValueError(f"{scorer_name} produced {scores.shape[0]} scores, expected {num_items}")
        scores[source_idx] = -np.inf
        for seen_target in train_targets.get(source_idx, set()):
            if seen_target not in target_weights:
                scores[int(seen_target)] = -np.inf

        order = np.argsort(scores)[::-1]
        rank_lookup = np.empty(num_items, dtype=np.int64)
        rank_lookup[order] = np.arange(1, num_items + 1, dtype=np.int64)
        targets = set(target_weights)
        target_count = len(targets)
        source_metrics: dict[str, float | int | str] = {
            "scorer": scorer_name,
            "source_idx": int(source_idx),
            "positive_targets": int(target_count),
        }
        ranks = [int(rank_lookup[target]) for target in targets]
        first_rank = min(ranks) if ranks else num_items
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        total_weight = sum(target_weights.values()) or 1.0
        weighted_rr.append(sum((target_weights[target] / total_weight) * (1.0 / rank_lookup[target]) for target in targets))

        for k in k_values:
            top_k = set(int(idx) for idx in order[:k])
            hits = len(targets & top_k)
            source_metrics[f"recall_at_{k}"] = float(hits / max(target_count, 1))
            source_metrics[f"precision_at_{k}"] = float(hits / k)
            source_metrics[f"map_at_{k}"] = _average_precision_at_k(order, targets, k)
            source_metrics[f"ndcg_at_{k}"] = _ndcg_at_k(order, target_weights, k)

        per_source_rows.append(source_metrics)
        for target_idx, weight in target_weights.items():
            payload = edge_payloads[(source_idx, target_idx)]
            rank = int(rank_lookup[target_idx])
            score = float(scores[target_idx])
            positive_scores.append(score)
            rank_rows.append(
                {
                    "scorer": scorer_name,
                    "source_id": payload.get("source_id", ""),
                    "target_id": payload.get("target_id", ""),
                    "source_idx": int(source_idx),
                    "target_idx": int(target_idx),
                    "rank": rank,
                    "score": score,
                    "edge_weight": float(weight),
                    "wilson_score": float(payload.get("wilson_score", np.nan)),
                    "reciprocal_rank": 1.0 / rank,
                }
            )

    per_source = pd.DataFrame(per_source_rows)
    metrics = _empty_metrics(scorer_name, k_values)
    metrics.update(
        {
            "coverage_graph_edges_evaluated": int(len(edges)),
            "positive_edges_evaluated": int(len(rank_rows)),
            "coverage_perfumes_evaluated": int(len(positives_by_source)),
            "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
            "weighted_mrr": float(np.mean(weighted_rr)) if weighted_rr else 0.0,
            "median_rank": float(np.median([row["rank"] for row in rank_rows])) if rank_rows else float("nan"),
            "mean_positive_score": float(np.mean(positive_scores)) if positive_scores else float("nan"),
        }
    )
    for k in k_values:
        for metric in ("recall", "precision", "map", "ndcg"):
            column = f"{metric}_at_{k}"
            metrics[column] = float(per_source[column].mean()) if column in per_source else 0.0
    return RetrievalEvaluation(metrics, pd.DataFrame(rank_rows))


def evaluate_embeddings(
    name: str,
    embeddings: np.ndarray,
    edges: pd.DataFrame,
    train_edges: pd.DataFrame | None = None,
    positive_threshold: float = 0.5,
    k_values: Iterable[int] = (5, 10, 50),
) -> RetrievalEvaluation:
    """Evaluate L2-normalized dense embeddings by cosine similarity."""

    normalized = embeddings.astype(np.float32)
    normalized = normalized / np.maximum(np.linalg.norm(normalized, axis=1, keepdims=True), 1e-12)
    return evaluate_retrieval(
        edges=edges,
        score_provider=lambda source_idx: normalized @ normalized[int(source_idx)],
        num_items=normalized.shape[0],
        scorer_name=name,
        train_edges=train_edges,
        positive_threshold=positive_threshold,
        k_values=k_values,
    )


def nearest_neighbor_examples(
    df: pd.DataFrame,
    embeddings_by_model: dict[str, np.ndarray],
    edges: pd.DataFrame,
    max_sources: int = 8,
    top_k: int = 8,
) -> pd.DataFrame:
    """Build qualitative nearest-neighbor rows for sources with held-out positives."""

    if edges.empty or not embeddings_by_model:
        return pd.DataFrame()
    sources = (
        edges.sort_values(["edge_weight", "wilson_score"], ascending=False)["source_idx"]
        .drop_duplicates()
        .head(max_sources)
        .astype(int)
        .tolist()
    )
    rows: list[dict[str, object]] = []
    normalized_models = {
        name: emb.astype(np.float32) / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        for name, emb in embeddings_by_model.items()
    }
    heldout_targets = _targets_by_source(edges)
    for source_idx in sources:
        source = df.iloc[source_idx]
        target_labels = [
            _label(df.iloc[target_idx])
            for target_idx in sorted(heldout_targets.get(source_idx, set()))
            if target_idx < len(df)
        ]
        for model_name, embeddings in normalized_models.items():
            scores = embeddings @ embeddings[source_idx]
            scores[source_idx] = -np.inf
            order = np.argsort(scores)[::-1][:top_k]
            rows.append(
                {
                    "model": model_name,
                    "source_id": source.get("perfume_id", ""),
                    "source": _label(source),
                    "heldout_targets": " | ".join(target_labels[:10]),
                    "neighbors": " | ".join(_label(df.iloc[idx]) for idx in order),
                    "scores": " | ".join(f"{float(scores[idx]):.4f}" for idx in order),
                }
            )
    return pd.DataFrame(rows)


def _targets_by_source(edges: pd.DataFrame | None) -> dict[int, set[int]]:
    targets: dict[int, set[int]] = defaultdict(set)
    if edges is None or edges.empty:
        return targets
    for _, row in edges.iterrows():
        targets[int(row["source_idx"])].add(int(row["target_idx"]))
    return targets


def _average_precision_at_k(order: np.ndarray, targets: set[int], k: int) -> float:
    if not targets:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(order[:k], start=1):
        if int(item) in targets:
            hits += 1
            precision_sum += hits / rank
    return float(precision_sum / min(len(targets), k))


def _ndcg_at_k(order: np.ndarray, target_weights: dict[int, float], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(order[:k], start=1):
        gain = float(target_weights.get(int(item), 0.0))
        if gain > 0:
            dcg += gain / np.log2(rank + 1)
    ideal = sorted(target_weights.values(), reverse=True)[:k]
    idcg = sum(float(gain) / np.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _empty_metrics(scorer_name: str, k_values: tuple[int, ...]) -> dict[str, float | int | str]:
    metrics: dict[str, float | int | str] = {
        "scorer": scorer_name,
        "coverage_graph_edges_evaluated": 0,
        "positive_edges_evaluated": 0,
        "coverage_perfumes_evaluated": 0,
        "mrr": 0.0,
        "weighted_mrr": 0.0,
        "median_rank": float("nan"),
        "mean_positive_score": float("nan"),
    }
    for k in k_values:
        metrics[f"recall_at_{k}"] = 0.0
        metrics[f"precision_at_{k}"] = 0.0
        metrics[f"map_at_{k}"] = 0.0
        metrics[f"ndcg_at_{k}"] = 0.0
    return metrics


def _label(row: pd.Series) -> str:
    brand = str(row.get("brand", "")).strip()
    name = str(row.get("perfume_name", "")).strip()
    return f"{brand} - {name}".strip(" -")
