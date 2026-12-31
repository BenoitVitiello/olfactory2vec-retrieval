"""Check direct atomic products and sparse full-catalogue predictions."""

import numpy as np
import pandas as pd

from olfactory2vec.experiments.content_models import build_content_model
from olfactory2vec.experiments.sparse_note_weights import (
    NoteFeatureSpace,
    fit_sparse_note_weights,
    predefined_sparse_note_grid,
)


def catalogue():
    return pd.DataFrame(
        {
            "perfume_id": list("abcd"),
            "top_notes": [["orange blossom"], ["orange"], ["orange blossom"], ["rose"]],
            "heart_notes": [["musk"], ["musk"], [], []],
            "base_notes": [[], [], ["musk"], ["rose"]],
            "accords": [["floral"], ["citrus"], ["floral"], ["floral"]],
            "brand": ["one", "one", "two", "two"],
            "gender": ["women", "men", "women", "unisex"],
            "year": [2000, 2001, 2000, np.nan],
            "rating_value": [4.0, 3.0, 5.0, 4.0],
        }
    )


def test_atomic_products_are_named_and_full_scores_match_pair_products():
    frame = catalogue()
    features = NoteFeatureSpace.from_catalog(frame)
    assert "note:orange blossom" in features.feature_names
    rows = pd.DataFrame(
        {
            "source_idx": [0, 0, 1, 2],
            "target_idx": [2, 1, 3, 0],
            "label": [1, 0, 0, 1],
            "weight": [1.0, 0.5, 0.15, 1.0],
            "origin": ["observed", "observed", "unobserved", "observed"],
        }
    )
    base = build_content_model(frame, {"family": "bm25"})
    for regime in ("content", "metadata"):
        model = fit_sparse_note_weights(
            features, rows, base, {"regime": regime, "C": 1.0, "mix": 0.3}
        )
        for source in range(len(frame)):
            pairs = features.pairs(
                np.full(len(frame), source), np.arange(len(frame)), regime
            )
            expected = np.asarray(pairs @ model.coefficients).ravel() + model.intercept
            np.testing.assert_allclose(
                model.learned_scores(source), expected, atol=1e-12
            )
            assert np.isfinite(model.score(source)).all()


def test_grid_is_predefined_and_has_no_name_features():
    assert len(predefined_sparse_note_grid()) == 18
    features = NoteFeatureSpace.from_catalog(
        catalogue().assign(perfume_name="unused private label")
    )
    assert not any(
        "private" in name or "perfume_name" in name
        for name in features.names("metadata")
    )
