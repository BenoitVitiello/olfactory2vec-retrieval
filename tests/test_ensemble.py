import numpy as np
import pytest
from types import SimpleNamespace
from olfactory2vec.experiments.ensemble import normalize_scores, ScoreEnsemble


class FixedScores:
    def __init__(self, scores):
        self.scores = np.array(scores)

    def score(self, index):
        return self.scores


def test_score_normalization_handles_constant_and_affine_scores():
    assert not normalize_scores([3, 3, 3]).any()
    np.testing.assert_allclose(
        normalize_scores([1, 2, 5]), normalize_scores([12, 14, 20])
    )


def test_rank_fusion_ties_follow_id_order():
    scores = normalize_scores([0.5, 0.5, 0.1], "rrf10", ["b", "a", "c"])
    assert scores[1] > scores[0] > scores[2]


def test_ensemble_preserves_endpoint_behavior():
    model = ScoreEnsemble(
        [FixedScores([1, 2, 3]), FixedScores([3, 2, 1])],
        [1.0, 0.0],
        np.array(["a", "b", "c"]),
    )
    np.testing.assert_allclose(model.score(0), [0, 0.5, 1])
    with pytest.raises(ValueError, match="sum to one"):
        ScoreEnsemble(model.models, [1, 1], model.perfume_ids)


def test_ensemble_rejects_misaligned_nested_catalog_ids():
    model = FixedScores([1, 2])
    model.graph = SimpleNamespace(perfume_ids=["b", "a"])
    with pytest.raises(ValueError, match="order differ"):
        ScoreEnsemble([model], [1.0], np.array(["a", "b"]))
