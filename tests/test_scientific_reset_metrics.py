from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.evaluation.scientific_reset_metrics import (
    QueryGroundTruth,
    RankingPolicy,
    build_candidate_ids,
    evaluate_protocol,
    evaluate_query,
    paired_bootstrap_delta,
    queries_from_relations,
    rank_candidates,
)


def _catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"perfume_id": "q", "identity_group_id": "gq"},
            {"perfume_id": "a", "identity_group_id": "ga"},
            {"perfume_id": "b", "identity_group_id": "gb"},
            {"perfume_id": "c", "identity_group_id": "gc"},
            {"perfume_id": "q-alias", "identity_group_id": "gq"},
        ]
    )


def test_candidate_policy_excludes_self_aliases_and_only_filters_train_when_requested() -> None:
    inductive = RankingPolicy(protocol="inductive", filter_train_positives=False)
    transductive = RankingPolicy(protocol="transductive_catalog", filter_train_positives=True)

    assert build_candidate_ids(_catalog(), "q", {"b"}, inductive) == ("a", "b", "c")
    assert build_candidate_ids(_catalog(), "q", {"b"}, transductive) == ("a", "c")


def test_ranking_uses_exact_score_then_stable_perfume_id_for_ties() -> None:
    perfume_ids = np.asarray(["q", "b", "a", "c"])
    scores = np.asarray([1.0, 0.8, 0.8, 0.1])

    ranking = rank_candidates("q", ("a", "b", "c"), scores, perfume_ids)

    assert ranking["candidate_id"].tolist() == ["a", "b", "c"]
    assert ranking["rank"].tolist() == [1, 2, 3]


def test_query_metrics_match_hand_calculation_with_multiple_weighted_positives() -> None:
    ranking = pd.DataFrame(
        {
            "candidate_id": ["a", "b", "c"],
            "score": [0.9, 0.8, 0.1],
            "rank": [1, 2, 3],
        }
    )

    result = evaluate_query(
        "q",
        ranking,
        positives=("a", "c"),
        positive_weights={"a": 3.0, "c": 1.0},
        hit_k=(1, 2),
        recall_k=(1, 3),
        ndcg_k=(3,),
    )

    assert result is not None
    assert result.values["hit_at_1"] == 1.0
    assert result.values["recall_at_1"] == 0.5
    assert result.values["recall_at_3"] == 1.0
    assert result.values["mrr"] == 1.0
    assert result.values["weighted_mrr"] == pytest.approx(3.0 / 4.0 + (1.0 / 4.0) / 3.0)
    expected_ndcg = (1.0 + 1.0 / math.log2(4.0)) / (1.0 + 1.0 / math.log2(3.0))
    assert result.values["ndcg_at_3"] == pytest.approx(expected_ndcg)
    expected_weighted_ndcg = (0.75 + 0.25 / math.log2(4.0)) / (
        0.75 + 0.25 / math.log2(3.0)
    )
    assert result.values["weighted_ndcg_at_3"] == pytest.approx(expected_weighted_ndcg)
    assert result.positive_ranks == (1, 3)


def test_query_without_retrievable_positive_is_explicitly_excluded() -> None:
    ranking = pd.DataFrame(
        {"candidate_id": ["a"], "score": [0.5], "rank": [1]}
    )

    assert evaluate_query("q", ranking, positives=("missing",), positive_weights={}) is None


def test_protocol_metrics_are_macro_averaged_over_queries_not_edges() -> None:
    catalog = pd.DataFrame(
        [
            {"perfume_id": "q1", "identity_group_id": "q1"},
            {"perfume_id": "q2", "identity_group_id": "q2"},
            {"perfume_id": "a", "identity_group_id": "a"},
            {"perfume_id": "b", "identity_group_id": "b"},
            {"perfume_id": "c", "identity_group_id": "c"},
        ]
    )
    queries = (
        QueryGroundTruth("q1", ("a", "b"), {"a": 1.0, "b": 1.0}),
        QueryGroundTruth("q2", ("c",), {"c": 1.0}),
    )
    vectors = {
        "q1": np.asarray([0.0, 0.0, 0.9, 0.8, 0.1]),
        "q2": np.asarray([0.0, 0.0, 0.8, 0.7, 0.1]),
    }

    result = evaluate_protocol(
        queries,
        lambda query_id: vectors[query_id],
        catalog,
        RankingPolicy(protocol="inductive", filter_train_positives=False),
        hit_k=(1,),
        recall_k=(1,),
        ndcg_k=(1,),
    )

    assert result.metrics["recall_at_1"] == pytest.approx((0.5 + 0.0) / 2.0)
    assert result.metrics["hit_at_1"] == pytest.approx((1.0 + 0.0) / 2.0)
    assert result.metrics["evaluated_queries"] == 2
    assert result.metrics["positive_relations"] == 3


def test_queries_collapse_duplicate_targets_and_collect_train_positives() -> None:
    evaluation = pd.DataFrame(
        [
            {"source_id": "q", "target_id": "a", "label_class": "positive", "edge_weight": 2.0, "query_eligible": True},
            {"source_id": "q", "target_id": "a", "label_class": "positive", "edge_weight": 3.0, "query_eligible": True},
            {"source_id": "q", "target_id": "b", "label_class": "negative", "edge_weight": 1.0, "query_eligible": True},
        ]
    )
    train = pd.DataFrame(
        [
            {"source_id": "q", "target_id": "c", "label_class": "positive"},
        ]
    )

    queries = queries_from_relations(evaluation, train)

    assert len(queries) == 1
    assert queries[0].positive_ids == ("a",)
    assert queries[0].positive_weights == {"a": 3.0}
    assert queries[0].known_train_positive_ids == ("c",)


def test_evaluation_is_invariant_to_catalog_and_query_order() -> None:
    catalog = _catalog().iloc[:4]
    queries = (
        QueryGroundTruth("q", ("a",), {"a": 1.0}),
    )
    score_by_id = {"q": 1.0, "a": 0.8, "b": 0.7, "c": 0.6}

    def evaluate(frame: pd.DataFrame):
        ids = frame["perfume_id"].astype(str).tolist()
        return evaluate_protocol(
            queries,
            lambda _: np.asarray([score_by_id[item] for item in ids]),
            frame,
            RankingPolicy(protocol="inductive", filter_train_positives=False),
        )

    left = evaluate(catalog.reset_index(drop=True))
    right = evaluate(catalog.sample(frac=1.0, random_state=5).reset_index(drop=True))

    assert left.metrics == right.metrics
    pd.testing.assert_frame_equal(left.rows, right.rows)


def test_paired_bootstrap_is_deterministic_and_requires_matching_queries() -> None:
    candidate = pd.DataFrame({"query_id": ["a", "b", "c"], "mrr": [1.0, 0.5, 0.25]})
    baseline = pd.DataFrame({"query_id": ["a", "b", "c"], "mrr": [0.5, 0.5, 0.0]})

    first = paired_bootstrap_delta(candidate, baseline, "mrr", n_bootstrap=200, seed=42)
    second = paired_bootstrap_delta(candidate, baseline, "mrr", n_bootstrap=200, seed=42)

    assert first == second
    assert first["delta"] == pytest.approx(0.25)
    assert first["queries"] == 3

    with pytest.raises(ValueError, match="same query IDs"):
        paired_bootstrap_delta(candidate.iloc[:2], baseline, "mrr")


@pytest.mark.parametrize("exclude_self", [True, False])
@pytest.mark.parametrize("filter_train", [True, False])
@pytest.mark.parametrize("score_case", ["all_tied", "near_ties", "mixed"])
def test_direct_evaluation_matches_full_sort_with_aliases_and_ties(
    exclude_self: bool, filter_train: bool, score_case: str
) -> None:
    catalog = pd.DataFrame(
        {
            "perfume_id": ["q", "q-alias", "a", "b", "c", "train", "train-alias", "z"],
            "identity_group_id": ["q", "q", "a", "b", "c", "train", "train", "z"],
        }
    )
    if score_case == "all_tied":
        scores = np.zeros(len(catalog))
    elif score_case == "near_ties":
        scores = np.asarray([0.5, 0.5, 0.5, np.nextafter(0.5, 1.0), 0.5, 1.0, 1.0, -0.0])
    else:
        scores = np.random.default_rng(42).integers(-2, 3, size=len(catalog)).astype(float)
    score_by_id = dict(zip(catalog["perfume_id"], scores, strict=True))
    queries = (
        QueryGroundTruth(
            "q", ("a", "a", "b", "c", "q-alias", "train-alias", "absent"),
            {"a": 3.0, "b": 0.0, "c": float("nan"), "q-alias": -1.0},
            ("train", "absent"), graph_available=False,
        ),
        QueryGroundTruth("z", ("q", "b"), {"q": 1.0, "b": 5.0}, ("q",), graph_available=True),
        QueryGroundTruth("a", ("absent",), {}, graph_available=False),
    )
    policy = RankingPolicy(
        protocol="transductive_catalog", exclude_self=exclude_self,
        filter_train_positives=filter_train,
    )

    # This slow reference is deliberately independent of the candidate index
    # and rank-counting implementation used in evaluate_protocol.
    expected_rows = []
    expected_ranks = []
    group_by_id = catalog.set_index("perfume_id")["identity_group_id"].to_dict()
    for query in sorted(queries, key=lambda item: item.query_id):
        excluded_groups = {group_by_id[query.query_id]} if exclude_self else set()
        if filter_train:
            excluded_groups.update(
                group_by_id[item] for item in query.known_train_positive_ids if item in group_by_id
            )
        candidates = [item for item, group in group_by_id.items() if group not in excluded_groups]
        candidates.sort(key=lambda item: (-score_by_id[item], item))
        ranking = pd.DataFrame(
            {"candidate_id": candidates, "rank": np.arange(1, len(candidates) + 1)}
        )
        reference = evaluate_query(
            query.query_id, ranking, query.positive_ids, query.positive_weights,
            graph_available=query.graph_available,
        )
        if reference is not None:
            expected_rows.append(reference.to_record())
            expected_ranks.extend(reference.positive_ranks)

    for seed in (7, 19):
        shuffled = catalog.sample(frac=1.0, random_state=seed)
        result = evaluate_protocol(
            reversed(queries),
            lambda _: np.asarray([score_by_id[item] for item in shuffled["perfume_id"]]),
            shuffled, policy,
        )
        pd.testing.assert_frame_equal(result.rows, pd.DataFrame(expected_rows))
        assert result.positive_ranks == tuple(expected_ranks)
        assert result.metrics["excluded_queries"] == 1
        assert result.metrics["graph_available_queries"] == 1
        assert result.metrics["graph_unavailable_queries"] == 1


def test_direct_evaluation_filters_aliases_before_checking_score_finiteness() -> None:
    catalog = _catalog()
    query = QueryGroundTruth("q", ("a", "c"), {})
    scores = np.asarray([float("nan"), 0.4, -0.1, 0.3, float("inf")])

    result = evaluate_protocol((query,), lambda _: scores, catalog, RankingPolicy("inductive"))

    assert result.positive_ranks == (1, 2)
    assert result.rows.loc[0, "candidate_count"] == 3
    scores[2] = float("nan")
    with pytest.raises(ValueError, match="non-finite candidate scores"):
        evaluate_protocol((query,), lambda _: scores, catalog, RankingPolicy("inductive"))


@pytest.mark.parametrize("scores", [np.zeros(4), np.zeros((5, 1)), np.zeros(())])
def test_direct_evaluation_rejects_misaligned_score_vectors(scores: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Score vector shape"):
        evaluate_protocol(
            (QueryGroundTruth("q", ("a",), {}),), lambda _: scores,
            _catalog(), RankingPolicy("inductive"),
        )


def test_direct_evaluation_excludes_queries_with_no_remaining_candidates() -> None:
    catalog = pd.DataFrame({"perfume_id": ["q", "alias"], "identity_group_id": ["q", "q"]})

    result = evaluate_protocol(
        (QueryGroundTruth("q", ("alias",), {}),), lambda _: np.zeros(2),
        catalog, RankingPolicy("inductive"),
    )

    assert result.rows.empty
    assert result.metrics["evaluated_queries"] == 0
    assert result.metrics["excluded_queries"] == 1
    assert result.positive_ranks == ()
