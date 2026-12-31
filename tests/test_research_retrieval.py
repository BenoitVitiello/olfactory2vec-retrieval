import numpy as np
import pandas as pd
import pytest

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.research import build_evidence_explanation, top_cosine_indices
from olfactory2vec.scoring import ScoringContext, rank_order


def test_top_k_ties_follow_export_order_and_exclude_query():
    scores = np.array([1.0, 0.8, 0.8, 0.8, 0.1])
    assert rank_order(scores, 2, exclude_idx=0).tolist() == [1, 2]
    assert scores[0] == 1.0  # Retrieval must not alter the caller's scores.


@pytest.mark.parametrize("scores, k, excluded", [([], 4, None), ([1.0], 4, 0), ([1.0], 0, None)])
def test_no_candidate_means_no_recommendation(scores, k, excluded):
    assert rank_order(np.array(scores), k, excluded).size == 0


def test_masked_and_nonfinite_candidates_are_never_returned():
    scores = np.array([np.nan, -np.inf, 0.5, np.inf, 0.1])
    assert rank_order(scores, 10).tolist() == [2, 4]


def test_no_overlap_does_not_invent_an_embedding_explanation():
    explanation = build_evidence_explanation({}, [], ["iris"])
    assert explanation == "No exact overlap in the listed notes or accords. Differs by iris."


def test_cosine_search_has_no_neighbor_for_a_single_perfume():
    indices, scores = top_cosine_indices(np.array([[1.0, 0.0]]), 0)
    assert indices.size == scores.size == 0


def test_demo_metadata_scores_match_the_scientific_reference():
    # Deliberately oppose rating and vote count: popularity used to replace the
    # rating term in the demo, although both formulas had the same method name.
    metadata = pd.DataFrame({
        "perfume_id": ["q", "a", "b"],
        "brand": ["A", "A", "B"],
        "gender": ["unisex", "unisex", "women"],
        "year": [2000, 2005, np.nan],
        "top_notes": [["lemon"], ["lemon"], ["rose"]],
        "heart_notes": [["iris"], [], ["rose"]],
        "base_notes": [["musk"], ["musk"], []],
        "accords": [[], [], []],
        "rating_value": [3.0, 5.0, 1.0],
        "rating_count": [10, 1, 10000],
    })
    context = ScoringContext(metadata, np.eye(3, dtype=np.float32))
    reference = next(s for s in build_baseline_scorers(metadata) if s.name == "metadata_composite")
    for query_index in range(len(metadata)):
        np.testing.assert_allclose(context.metadata_composite_scores(query_index),
                                   reference.score_for_source(query_index), rtol=0, atol=1e-14)
