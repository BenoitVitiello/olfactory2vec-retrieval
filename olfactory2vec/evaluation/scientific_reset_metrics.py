"""Query-level retrieval metrics for Scientific Reset v2.

Scores are ordered from largest to smallest; exact ties follow perfume ID.
The evaluation only needs the ranks of the held-out positives. Counting the
candidates ahead of each positive avoids sorting a full table for every query.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


ScoreProvider = Callable[[str], np.ndarray]


@dataclass(frozen=True)
class RankingPolicy:
    """Candidate filtering rules for one declared retrieval protocol."""

    protocol: str
    exclude_self: bool = True
    filter_train_positives: bool = False

    def __post_init__(self) -> None:
        if self.protocol not in {"inductive", "transductive_catalog"}:
            raise ValueError(f"Unknown retrieval protocol: {self.protocol}")


@dataclass(frozen=True)
class QueryGroundTruth:
    """All held-out positives and optional train history for one anchor."""

    query_id: str
    positive_ids: tuple[str, ...]
    positive_weights: Mapping[str, float]
    known_train_positive_ids: tuple[str, ...] = ()
    graph_available: bool | None = None


@dataclass(frozen=True)
class QueryMetrics:
    """Metrics and positive ranks for one evaluable query."""

    query_id: str
    candidate_count: int
    positive_count: int
    values: Mapping[str, float]
    positive_ranks: tuple[int, ...]
    graph_available: bool | None = None

    def to_record(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "candidate_count": self.candidate_count,
            "positive_count": self.positive_count,
            "graph_available": self.graph_available,
            **self.values,
        }


@dataclass(frozen=True)
class EvaluationResult:
    """Macro metrics and query-level evidence for one scorer."""

    metrics: Mapping[str, float | int | str]
    rows: pd.DataFrame
    positive_ranks: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class _CatalogIndex:
    """Keep catalogue lookups outside the query loop; scores retain row order."""

    perfume_ids: np.ndarray
    identity_groups: np.ndarray
    index_by_id: Mapping[str, int]
    id_order: np.ndarray

    @classmethod
    def from_frame(cls, catalog: pd.DataFrame) -> _CatalogIndex:
        if "perfume_id" not in catalog.columns:
            raise ValueError("Catalog is missing perfume_id")
        ids = catalog["perfume_id"].astype(str).to_numpy()
        index_by_id = {perfume_id: index for index, perfume_id in enumerate(ids)}
        if len(index_by_id) != len(ids):
            raise ValueError("Catalog contains duplicate perfume_id values")
        groups = (
            catalog["identity_group_id"].astype(str).to_numpy()
            if "identity_group_id" in catalog.columns
            else ids
        )
        # Integer group labels make repeated alias filtering inexpensive.
        _, group_codes = np.unique(groups, return_inverse=True)
        return cls(ids, group_codes, index_by_id, np.argsort(ids, kind="stable"))

    def candidate_indices(
        self,
        query_id: str,
        known_train_positives: Iterable[str],
        policy: RankingPolicy,
    ) -> np.ndarray:
        query = str(query_id)
        if query not in self.index_by_id:
            raise ValueError(f"Query perfume_id is missing from catalog: {query_id}")
        excluded_groups: set[int] = set()
        if policy.exclude_self:
            excluded_groups.add(int(self.identity_groups[self.index_by_id[query]]))
        if policy.filter_train_positives:
            for perfume_id in known_train_positives:
                index = self.index_by_id.get(str(perfume_id))
                if index is not None:
                    excluded_groups.add(int(self.identity_groups[index]))
        excluded = np.isin(self.identity_groups, list(excluded_groups))
        return self.id_order[~excluded[self.id_order]]


def build_candidate_ids(
    catalog: pd.DataFrame,
    query_id: str,
    known_train_positives: Iterable[str],
    policy: RankingPolicy,
) -> tuple[str, ...]:
    """Build a stable candidate set, excluding identity aliases when known."""

    catalog_index = _CatalogIndex.from_frame(catalog)
    indices = catalog_index.candidate_indices(query_id, known_train_positives, policy)
    return tuple(catalog_index.perfume_ids[indices])


def rank_candidates(
    query_id: str,
    candidate_ids: Sequence[str],
    scores: np.ndarray,
    perfume_ids: Sequence[str] | np.ndarray,
) -> pd.DataFrame:
    """Rank candidates by score, breaking exact ties by stable perfume ID."""

    ids = np.asarray(perfume_ids, dtype=str)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != ids.shape[0]:
        raise ValueError(
            f"Score vector shape {values.shape} does not match catalog size {ids.shape[0]}"
        )
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("perfume_ids must be unique")
    index_by_id = {perfume_id: index for index, perfume_id in enumerate(ids)}
    unknown = sorted(set(map(str, candidate_ids)).difference(index_by_id))
    if unknown:
        raise ValueError(f"Candidates missing from score vector: {unknown[:5]}")
    candidate_values = np.asarray(
        [values[index_by_id[str(perfume_id)]] for perfume_id in candidate_ids],
        dtype=np.float64,
    )
    if not np.isfinite(candidate_values).all():
        raise ValueError(f"Scorer returned non-finite candidate scores for query {query_id}")
    ranking = pd.DataFrame(
        {
            "query_id": str(query_id),
            "candidate_id": [str(perfume_id) for perfume_id in candidate_ids],
            "score": candidate_values,
        }
    )
    ranking = ranking.sort_values(
        ["score", "candidate_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1, dtype=np.int64)
    return ranking


def evaluate_query(
    query_id: str,
    ranking: pd.DataFrame,
    positives: Iterable[str],
    positive_weights: Mapping[str, float],
    *,
    hit_k: Sequence[int] = (1, 5, 10),
    recall_k: Sequence[int] = (5, 10, 50),
    ndcg_k: Sequence[int] = (10,),
    graph_available: bool | None = None,
) -> QueryMetrics | None:
    """Evaluate one ranking; return ``None`` when no positive is retrievable."""

    required = {"candidate_id", "rank"}
    missing = sorted(required.difference(ranking.columns))
    if missing:
        raise ValueError(f"Ranking is missing columns: {missing}")
    rank_by_id = {
        str(perfume_id): int(rank)
        for perfume_id, rank in zip(ranking["candidate_id"], ranking["rank"], strict=True)
    }
    return _metrics_from_ranks(
        query_id,
        len(ranking),
        rank_by_id,
        positives,
        positive_weights,
        hit_k=hit_k,
        recall_k=recall_k,
        ndcg_k=ndcg_k,
        graph_available=graph_available,
    )


def _metrics_from_ranks(
    query_id: str,
    candidate_count: int,
    rank_by_id: Mapping[str, int],
    positives: Iterable[str],
    positive_weights: Mapping[str, float],
    *,
    hit_k: Sequence[int],
    recall_k: Sequence[int],
    ndcg_k: Sequence[int],
    graph_available: bool | None,
) -> QueryMetrics | None:
    """Share the metric formulas between tabular and direct rank evaluation."""

    relevant_ids = tuple(sorted(set(map(str, positives)).intersection(rank_by_id)))
    if not relevant_ids:
        return None
    ranks = tuple(sorted(rank_by_id[perfume_id] for perfume_id in relevant_ids))
    weights = _normalized_positive_weights(relevant_ids, positive_weights)
    values: dict[str, float] = {}
    first_rank = min(ranks)
    for k in _positive_k(hit_k):
        values[f"hit_at_{k}"] = float(first_rank <= k)
    for k in _positive_k(recall_k):
        values[f"recall_at_{k}"] = float(sum(rank <= k for rank in ranks) / len(ranks))
    values["mrr"] = 1.0 / first_rank
    values["weighted_mrr"] = float(
        sum(weights[perfume_id] / rank_by_id[perfume_id] for perfume_id in relevant_ids)
    )
    for k in _positive_k(ndcg_k):
        binary_dcg = sum(1.0 / math.log2(rank + 1.0) for rank in ranks if rank <= k)
        binary_idcg = sum(
            1.0 / math.log2(rank + 1.0)
            for rank in range(1, min(len(ranks), k) + 1)
        )
        values[f"ndcg_at_{k}"] = float(binary_dcg / binary_idcg) if binary_idcg else 0.0

        weighted_dcg = sum(
            weights[perfume_id] / math.log2(rank_by_id[perfume_id] + 1.0)
            for perfume_id in relevant_ids
            if rank_by_id[perfume_id] <= k
        )
        ideal_weights = sorted(weights.values(), reverse=True)[:k]
        weighted_idcg = sum(
            weight / math.log2(rank + 1.0)
            for rank, weight in enumerate(ideal_weights, start=1)
        )
        values[f"weighted_ndcg_at_{k}"] = (
            float(weighted_dcg / weighted_idcg) if weighted_idcg else 0.0
        )
    values["median_positive_rank"] = float(np.median(np.asarray(ranks, dtype=np.float64)))
    return QueryMetrics(
        query_id=str(query_id),
        candidate_count=int(candidate_count),
        positive_count=len(relevant_ids),
        values=values,
        positive_ranks=ranks,
        graph_available=graph_available,
    )


def _positive_ranks(
    candidate_ids: np.ndarray,
    candidate_scores: np.ndarray,
    positives: Iterable[str],
) -> dict[str, int]:
    """Find exact positive ranks; candidate IDs must already be sorted.

    There are few positives per query in the community data. Each rank takes
    one scan of the scores, with no full ranking table or truncated top-K.
    """

    ranks: dict[str, int] = {}
    for perfume_id in sorted(set(map(str, positives))):
        position = int(np.searchsorted(candidate_ids, perfume_id))
        if position == len(candidate_ids) or candidate_ids[position] != perfume_id:
            continue
        score = candidate_scores[position]
        higher = np.count_nonzero(candidate_scores > score)
        # Earlier candidates have smaller IDs and win exact-score ties.
        tied_before = np.count_nonzero(candidate_scores[:position] == score)
        ranks[perfume_id] = 1 + int(higher) + int(tied_before)
    return ranks


def evaluate_protocol(
    queries: Iterable[QueryGroundTruth],
    score_provider: ScoreProvider,
    catalog: pd.DataFrame,
    policy: RankingPolicy,
    *,
    hit_k: Sequence[int] = (1, 5, 10),
    recall_k: Sequence[int] = (5, 10, 50),
    ndcg_k: Sequence[int] = (10,),
    scorer_name: str = "model",
) -> EvaluationResult:
    """Evaluate a scorer against a protocol with macro aggregation by anchor."""

    catalog_index = _CatalogIndex.from_frame(catalog)
    query_rows = sorted(tuple(queries), key=lambda item: str(item.query_id))
    query_ids = [str(item.query_id) for item in query_rows]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("QueryGroundTruth query_id values must be unique")

    evaluated: list[QueryMetrics] = []
    excluded_queries = 0
    all_positive_ranks: list[int] = []
    for query in query_rows:
        indices = catalog_index.candidate_indices(
            query.query_id,
            query.known_train_positive_ids,
            policy,
        )
        scores = np.asarray(score_provider(str(query.query_id)), dtype=np.float64)
        if scores.shape != (len(catalog),):
            raise ValueError(
                f"Score vector shape {scores.shape} does not match catalog size {len(catalog)}"
            )
        candidate_scores = scores[indices]
        if not np.isfinite(candidate_scores).all():
            raise ValueError(f"Scorer returned non-finite candidate scores for query {query.query_id}")
        ranks = _positive_ranks(
            catalog_index.perfume_ids[indices], candidate_scores, query.positive_ids
        )
        metrics = _metrics_from_ranks(
            query.query_id,
            len(indices),
            ranks,
            query.positive_ids,
            query.positive_weights,
            hit_k=hit_k,
            recall_k=recall_k,
            ndcg_k=ndcg_k,
            graph_available=query.graph_available,
        )
        if metrics is None:
            excluded_queries += 1
            continue
        evaluated.append(metrics)
        all_positive_ranks.extend(metrics.positive_ranks)

    rows = pd.DataFrame([item.to_record() for item in evaluated])
    if not rows.empty:
        rows = rows.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    aggregate: dict[str, float | int | str] = {
        "scorer": scorer_name,
        "protocol": policy.protocol,
        "catalog_size": int(len(catalog)),
        "input_queries": int(len(query_rows)),
        "evaluated_queries": int(len(evaluated)),
        "excluded_queries": int(excluded_queries),
        "positive_relations": int(sum(item.positive_count for item in evaluated)),
        "median_positive_rank": float(np.median(all_positive_ranks))
        if all_positive_ranks
        else 0.0,
    }
    value_names = sorted(
        {
            name
            for item in evaluated
            for name in item.values
            if name != "median_positive_rank"
        }
    )
    for name in value_names:
        aggregate[name] = float(np.mean([float(item.values[name]) for item in evaluated]))
    if any(item.graph_available is not None for item in evaluated):
        for available, prefix in ((True, "graph_available"), (False, "graph_unavailable")):
            subset = [item for item in evaluated if item.graph_available is available]
            aggregate[f"{prefix}_queries"] = len(subset)
            for name in value_names:
                aggregate[f"{prefix}_{name}"] = (
                    float(np.mean([float(item.values[name]) for item in subset])) if subset else 0.0
                )
    return EvaluationResult(
        metrics=aggregate,
        rows=rows,
        positive_ranks=tuple(all_positive_ranks),
    )


def queries_from_relations(
    evaluation_relations: pd.DataFrame,
    train_relations: pd.DataFrame | None = None,
    *,
    graph_available_by_id: Mapping[str, bool] | None = None,
) -> tuple[QueryGroundTruth, ...]:
    """Build one ground-truth object per positive query anchor."""

    required = {"source_id", "target_id", "label_class"}
    missing = sorted(required.difference(evaluation_relations.columns))
    if missing:
        raise ValueError(f"Evaluation relations are missing columns: {missing}")
    work = evaluation_relations.copy()
    if "query_eligible" in work.columns:
        work = work.loc[work["query_eligible"].fillna(False).astype(bool)]
    positives = work.loc[work["label_class"].eq("positive")].copy()
    if "edge_weight" not in positives.columns:
        positives["edge_weight"] = 1.0
    positives["edge_weight"] = pd.to_numeric(positives["edge_weight"], errors="coerce").fillna(1.0)
    collapsed = (
        positives.groupby(["source_id", "target_id"], as_index=False, sort=True)["edge_weight"]
        .max()
        .sort_values(["source_id", "target_id"], kind="mergesort")
    )

    train_lookup: dict[str, tuple[str, ...]] = {}
    if train_relations is not None and not train_relations.empty:
        train_missing = sorted(required.difference(train_relations.columns))
        if train_missing:
            raise ValueError(f"Train relations are missing columns: {train_missing}")
        train_positive = train_relations.loc[train_relations["label_class"].eq("positive")]
        for source_id, group in train_positive.groupby("source_id", sort=True):
            train_lookup[str(source_id)] = tuple(sorted(set(group["target_id"].astype(str))))

    queries: list[QueryGroundTruth] = []
    availability = graph_available_by_id or {}
    for source_id, group in collapsed.groupby("source_id", sort=True):
        source = str(source_id)
        weights = {
            str(row.target_id): float(row.edge_weight)
            for row in group.itertuples(index=False)
        }
        queries.append(
            QueryGroundTruth(
                query_id=source,
                positive_ids=tuple(sorted(weights)),
                positive_weights=weights,
                known_train_positive_ids=train_lookup.get(source, ()),
                graph_available=availability.get(source),
            )
        )
    return tuple(queries)


def paired_bootstrap_delta(
    candidate_rows: pd.DataFrame,
    baseline_rows: pd.DataFrame,
    metric: str,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Compute a deterministic paired anchor-bootstrap confidence interval."""

    for label, frame in (("candidate", candidate_rows), ("baseline", baseline_rows)):
        missing = sorted({"query_id", metric}.difference(frame.columns))
        if missing:
            raise ValueError(f"{label} rows are missing columns: {missing}")
        if frame["query_id"].astype(str).duplicated().any():
            raise ValueError(f"{label} rows contain duplicate query IDs")
    candidate = candidate_rows.assign(query_id=candidate_rows["query_id"].astype(str)).set_index("query_id")
    baseline = baseline_rows.assign(query_id=baseline_rows["query_id"].astype(str)).set_index("query_id")
    if set(candidate.index) != set(baseline.index):
        raise ValueError("Paired bootstrap inputs must contain the same query IDs")
    query_ids = sorted(candidate.index)
    if not query_ids:
        raise ValueError("Paired bootstrap requires at least one query")
    differences = (
        pd.to_numeric(candidate.loc[query_ids, metric], errors="coerce").to_numpy(dtype=np.float64)
        - pd.to_numeric(baseline.loc[query_ids, metric], errors="coerce").to_numpy(dtype=np.float64)
    )
    if not np.isfinite(differences).all():
        raise ValueError(f"Paired bootstrap metric contains non-finite values: {metric}")
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")
    rng = np.random.default_rng(int(seed))
    bootstrap_means = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(int(n_bootstrap)):
        sample = rng.integers(0, len(differences), size=len(differences))
        bootstrap_means[index] = float(differences[sample].mean())
    return {
        "metric": str(metric),
        "delta": float(differences.mean()),
        "ci_lower": float(np.percentile(bootstrap_means, 2.5)),
        "ci_upper": float(np.percentile(bootstrap_means, 97.5)),
        "confidence_level": 0.95,
        "queries": int(len(differences)),
        "bootstrap_iterations": int(n_bootstrap),
        "seed": int(seed),
    }


def _normalized_positive_weights(
    positive_ids: Sequence[str],
    positive_weights: Mapping[str, float],
) -> dict[str, float]:
    weights: dict[str, float] = {}
    for perfume_id in positive_ids:
        raw = positive_weights.get(perfume_id, 1.0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 1.0
        weights[perfume_id] = value if math.isfinite(value) and value > 0 else 1.0
    total = sum(weights.values())
    return {perfume_id: value / total for perfume_id, value in weights.items()}


def _positive_k(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(sorted(set(int(value) for value in values)))
    if any(value <= 0 for value in result):
        raise ValueError("Metric cutoffs must be positive")
    return result
