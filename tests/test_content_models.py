"""Scientific checks for the independent content retrieval experiments."""

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.content_models import (
    ContentFeatures,
    build_content_model,
)


def catalogue():
    return pd.DataFrame(
        {
            "perfume_id": ["a", "b", "c", "d"],
            "top_notes": [
                ["orange blossom"],
                ["orange"],
                ["orange blossom", "rose"],
                [],
            ],
            "heart_notes": [[], ["blossom"], [], []],
            "base_notes": [["musk"], ["musk"], ["musk"], []],
            "accords": [["floral"], ["citrus"], ["floral"], []],
            "brand": ["same", "same", "other", "none"],
            "perfume_name": ["secret one", "secret two", "secret three", "secret four"],
        }
    )


def test_multiword_notes_are_atomic_and_metadata_is_excluded():
    frame = catalogue()
    features = ContentFeatures.from_catalog(frame)
    assert "orange blossom" in features.note_names
    assert "top_notes:orange blossom" in features.layer_names
    assert all(
        "secret" not in token and "same" not in token for token in features.note_names
    )
    config = {"family": "cosine", "layer_mix": 0, "accord_weight": 0, "idf_power": 0}
    scores = build_content_model(frame, config).score(0)
    assert scores[2] > scores[1]
    assert scores[3] == 0


@pytest.mark.parametrize("family", ["cosine", "tversky", "bm25", "svd", "ppmi"])
def test_models_are_finite_and_ignore_relation_labels(family):
    frame = catalogue()
    config = {"family": family, "dimensions": 2}
    model = build_content_model(frame, config)
    changed = frame.assign(brand="new brand", perfume_name="new name")
    second = build_content_model(
        changed, config, train=pd.DataFrame({"label": ["fake"]})
    )
    for source_idx in range(len(frame)):
        assert np.isfinite(model.score(source_idx)).all()
        np.testing.assert_allclose(
            model.score(source_idx), second.score(source_idx), atol=1e-12
        )


def test_weighted_jaccard_has_exact_set_interpretation():
    frame = catalogue()
    model = build_content_model(
        frame, {"family": "tversky", "layer_mix": 0, "accord_weight": 0, "idf_power": 0}
    )
    assert model.score(0)[0] == pytest.approx(1.0)
    assert model.score(0)[2] == pytest.approx(2 / 3)
    assert model.score(0)[1] == pytest.approx(1 / 4)
    assert model.score(3)[3] == 0


def test_tversky_direction_weights_query_and_candidate_unmatched_mass():
    frame = catalogue()
    model = build_content_model(
        frame,
        {
            "family": "tversky",
            "layer_mix": 0,
            "accord_weight": 0,
            "idf_power": 0,
            "alpha": 1,
            "beta": 0.25,
        },
    )
    assert model.score(0)[2] == pytest.approx(2 / 2.25)
    assert model.score(2)[0] == pytest.approx(2 / 3)


def test_tversky_rejects_features_without_weighted_set_interpretation():
    with pytest.raises(ValueError, match="binary accord"):
        build_content_model(catalogue(), {"family": "tversky", "accord_rank_power": 1})
