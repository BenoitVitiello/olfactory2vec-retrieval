"""Check what the transparent score means and which inputs it can use."""

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.experiments.transparent_hybrid import (
    CANONICAL_WEIGHTS,
    HybridComponents,
    TransparentHybrid,
    predefined_hybrid_grid,
)


def catalogue():
    return pd.DataFrame(
        {
            "perfume_id": ["a", "b", "c"],
            "top_notes": [["rose"], ["rose"], ["orange blossom"]],
            "heart_notes": [["musk"], [], ["rose"]],
            "base_notes": [[], ["musk"], []],
            "accords": [["floral"], ["floral"], ["citrus"]],
            "brand": ["one", "one", "two"],
            "gender": ["unisex", "women", "unisex"],
            "year": [2000, 2010, np.nan],
            "rating_value": [4, 5, 3],
        }
    )


def test_canonical_mixture_matches_reference_without_rating_count():
    frame = catalogue()
    reference = {x.name: x for x in build_baseline_scorers(frame)}["metadata_composite"]
    model = TransparentHybrid(HybridComponents.from_catalog(frame), CANONICAL_WEIGHTS)
    for index in range(len(frame)):
        np.testing.assert_allclose(
            model.score(index), reference.score_for_source(index), atol=1e-12
        )


def test_content_regime_excludes_metadata_and_grid_is_reproducible():
    first, second = predefined_hybrid_grid(), predefined_hybrid_grid()
    assert first == second
    assert len(first) == 273
    for config in first:
        assert np.sum(config["weights"]) == pytest.approx(1)
        assert min(config["weights"]) >= 0
        if config["regime"] == "content":
            assert sum(config["weights"][4:]) == 0
    with pytest.raises(ValueError, match="cannot use metadata"):
        TransparentHybrid(
            HybridComponents.from_catalog(catalogue()), CANONICAL_WEIGHTS, "content"
        )


def test_components_have_finite_unit_scale_and_ignore_names():
    frame = catalogue()
    first = HybridComponents.from_catalog(frame)
    second = HybridComponents.from_catalog(
        frame.assign(perfume_name="arbitrary new text", rating_count=10**9)
    )
    for index in range(len(frame)):
        values = first.score_components(index)
        assert np.isfinite(values).all()
        assert values.min() >= -1e-12
        assert values.max() <= 1 + 1e-12
        np.testing.assert_allclose(values, second.score_components(index))


def test_normalization_changes_only_brand_and_gender_matching():
    frame = catalogue()
    frame.loc[1, "brand"] = " ONE "
    frame.loc[1, "gender"] = " UNISEX "
    frame["brand_normalized"] = ["one", "one", "two"]
    raw = HybridComponents.from_catalog(frame).score_components(0)
    normalized = HybridComponents.from_catalog(
        frame, normalize_brand=True, normalize_gender=True
    ).score_components(0)
    np.testing.assert_array_equal(
        raw[[0, 1, 2, 3, 6, 7]], normalized[[0, 1, 2, 3, 6, 7]]
    )
    assert raw[4, 1] == 0 and normalized[4, 1] == 1
    assert raw[5, 1] == 0 and normalized[5, 1] == 1
