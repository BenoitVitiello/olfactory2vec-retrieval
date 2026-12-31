"""Ranking and constraint metrics for user-pair evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


ScoreProvider = Callable[[int], np.ndarray]


@dataclass(frozen=True)
class RankingEvaluation:
    """Detailed ranking outputs for one scorer."""

    metrics: dict[str, float | int]
    rows: pd.DataFrame


def ndcg_from_rank(rank: int, k: int) -> float:
    """Return single-relevant-item NDCG@k for a 1-based rank."""

    if rank <= 0 or rank > k:
        return 0.0
    return float(1.0 / np.log2(rank + 1))


def evaluate_user_pair_ranking(
    edges: pd.DataFrame,
    score_provider: ScoreProvider,
    num_perfumes: int,
    wilson_threshold: float = 0.5,
    negative_threshold: float = 0.25,
    scorer_name: str = "model",
) -> RankingEvaluation:
    """Evaluate one scorer against resolved local user-similarity edges."""

    if edges.empty:
        empty = {"scorer": scorer_name, "coverage_edges_evaluated": 0}
        return RankingEvaluation(empty, pd.DataFrame())

    positives = edges.loc[edges["wilson_score"] >= float(wilson_threshold)].copy()
    negatives = edges.loc[
        (edges["wilson_score"] <= float(negative_threshold))
        | ((edges["votes_no"] > edges["votes_for"]) & (edges["votes_no"] > 0))
    ].copy()

    rows: list[dict[str, float | int | str]] = []
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    positive_by_source: dict[int, list[float]] = defaultdict(list)
    negative_by_source: dict[int, list[float]] = defaultdict(list)

    score_cache: dict[int, np.ndarray] = {}

    def scores_for(source_idx: int) -> np.ndarray:
        if source_idx not in score_cache:
            scores = np.asarray(score_provider(source_idx), dtype=np.float64).copy()
            if scores.shape[0] != num_perfumes:
                raise ValueError(
                    f"score_provider returned {scores.shape[0]} scores, expected {num_perfumes}"
                )
            scores[source_idx] = -np.inf
            score_cache[source_idx] = scores
        return score_cache[source_idx]

    weights: list[float] = []
    ranks: list[int] = []
    reciprocal_ranks: list[float] = []
    ndcg5: list[float] = []
    ndcg10: list[float] = []

    for row in positives.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.target_idx)
        scores = scores_for(source_idx)
        target_score = float(scores[target_idx])
        greater = int((scores > target_score).sum())
        tied = int(np.isclose(scores, target_score, rtol=1e-12, atol=1e-12).sum())
        rank = greater + max(tied, 1)
        ranks.append(rank)
        reciprocal_ranks.append(1.0 / rank)
        ndcg5.append(ndcg_from_rank(rank, 5))
        ndcg10.append(ndcg_from_rank(rank, 10))
        weight = float(getattr(row, "edge_weight", 1.0))
        weights.append(weight)
        positive_scores.append(target_score)
        positive_by_source[source_idx].append(target_score)
        rows.append(
            {
                "scorer": scorer_name,
                "source_id": row.source_id,
                "target_id": row.target_id,
                "source_idx": source_idx,
                "target_idx": target_idx,
                "wilson_score": float(row.wilson_score),
                "edge_weight": weight,
                "score": target_score,
                "rank": rank,
                "hit_at_1": int(rank <= 1),
                "hit_at_5": int(rank <= 5),
                "hit_at_10": int(rank <= 10),
                "recall_at_50": int(rank <= 50),
                "reciprocal_rank": 1.0 / rank,
                "ndcg_at_5": ndcg_from_rank(rank, 5),
                "ndcg_at_10": ndcg_from_rank(rank, 10),
            }
        )

    for row in negatives.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.target_idx)
        scores = scores_for(source_idx)
        score = float(scores[target_idx])
        negative_scores.append(score)
        negative_by_source[source_idx].append(score)

    weights_array = np.asarray(weights, dtype=np.float64)
    if weights_array.size:
        weights_array = weights_array / max(float(weights_array.sum()), 1e-12)
    ranks_array = np.asarray(ranks, dtype=np.int64)
    rr_array = np.asarray(reciprocal_ranks, dtype=np.float64)
    ndcg5_array = np.asarray(ndcg5, dtype=np.float64)
    ndcg10_array = np.asarray(ndcg10, dtype=np.float64)

    violation_count = 0
    comparison_count = 0
    for source_idx, pos_scores in positive_by_source.items():
        neg_scores = negative_by_source.get(source_idx, [])
        for pos_score in pos_scores:
            for neg_score in neg_scores:
                comparison_count += 1
                violation_count += int(neg_score >= pos_score)

    mean_positive = float(np.mean(positive_scores)) if positive_scores else float("nan")
    mean_negative = float(np.mean(negative_scores)) if negative_scores else float("nan")
    metrics: dict[str, float | int | str] = {
        "scorer": scorer_name,
        "hit_at_1": _mean_bool(ranks_array <= 1),
        "hit_at_5": _mean_bool(ranks_array <= 5),
        "hit_at_10": _mean_bool(ranks_array <= 10),
        "recall_at_5": _mean_bool(ranks_array <= 5),
        "recall_at_10": _mean_bool(ranks_array <= 10),
        "recall_at_50": _mean_bool(ranks_array <= 50),
        "mrr": float(rr_array.mean()) if rr_array.size else 0.0,
        "weighted_mrr": float((rr_array * weights_array).sum()) if rr_array.size else 0.0,
        "ndcg_at_5": float(ndcg5_array.mean()) if ndcg5_array.size else 0.0,
        "ndcg_at_10": float(ndcg10_array.mean()) if ndcg10_array.size else 0.0,
        "weighted_ndcg_at_10": float((ndcg10_array * weights_array).sum())
        if ndcg10_array.size
        else 0.0,
        "mean_cosine_positive_score": mean_positive,
        "mean_cosine_negative_score": mean_negative,
        "positive_negative_margin": mean_positive - mean_negative
        if np.isfinite(mean_positive) and np.isfinite(mean_negative)
        else float("nan"),
        "constraint_violation_rate": float(violation_count / max(comparison_count, 1)),
        "constraint_comparisons": int(comparison_count),
        "coverage_perfumes_evaluated": int(positives["source_idx"].nunique()),
        "coverage_notes_covered": 0,
        "coverage_graph_edges_evaluated": int(len(edges)),
        "positive_edges_evaluated": int(len(positives)),
        "negative_edges_evaluated": int(len(negatives)),
        "median_rank": float(np.median(ranks_array)) if ranks_array.size else float("nan"),
        "mean_rank": float(ranks_array.mean()) if ranks_array.size else float("nan"),
    }
    return RankingEvaluation(metrics, pd.DataFrame(rows))


def _mean_bool(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(values.astype(float).mean())
