"""Gain alignment, held-out provenance and feature regimes for graded ranking."""

import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.graded_ranker import (
    prepare_graded_targets,
    check_gain_recovery,
    build_graded_ranker,
)
from olfactory2vec.experiments.pair_ranker import PairFeatures, sample_training_pairs


def catalog():
    return pd.DataFrame(
        {
            "perfume_id": list("abcd"),
            "identity_group_id": list("ABCD"),
            "perfume_name": ["Rose one", "Rose two", "Citrus three", "Held out"],
            "brand": ["x", "x", "y", "x"],
            "gender": ["women", "women", "unisex", "women"],
            "top_notes": [["orange blossom"], ["orange blossom"], ["orange"], ["rose"]],
            "heart_notes": [["rose"], ["rose"], ["lemon"], ["rose"]],
            "base_notes": [["musk"], ["musk"], ["vetiver"], ["musk"]],
            "accords": [["floral"], ["floral"], ["citrus"], ["floral"]],
            "year": [2000, 2001, 2020, 2010],
            "rating_value": [4, 4.1, 3.5, 4],
            "rating_count": [10, 20, 5, 7],
        }
    )


def train():
    return pd.DataFrame(
        {
            "source_idx": [0, 1, 0],
            "target_idx": [1, 2, 2],
            "label_class": ["positive", "positive", "negative"],
            "edge_weight": [2.0, 5.0, 1.0],
            "split": ["train"] * 3,
        }
    )


def test_grades_recover_positive_gains_without_double_weighting():
    rows = pd.DataFrame(
        {
            "source_idx": [0, 0, 1, 1],
            "target_idx": [1, 2, 0, 2],
            "label": [1, 0, 1, 0],
            "weight": [np.sqrt(5), 0.5, np.sqrt(2), 0.15],
            "origin": ["observed", "observed", "observed", "unobserved"],
        }
    )
    targets = prepare_graded_targets(rows)
    np.testing.assert_allclose(targets.gains, [0, 2, 5])
    np.testing.assert_allclose(targets.gains[targets.labels], [5, 0, 2, 0])
    np.testing.assert_array_equal(targets.labels, [2, 0, 1, 0])
    np.testing.assert_array_equal(targets.sample_weights, [1, 0.5, 1, 0.15])
    np.testing.assert_array_equal(targets.groups, [2, 2])
    with pytest.raises(ValueError, match="sorted"):
        prepare_graded_targets(rows.iloc[[0, 2, 1, 3]])


def test_fitting_rejects_held_out_labels_and_clipped_positive_weights():
    with pytest.raises(ValueError, match="split='train'"):
        build_graded_ranker(
            catalog(), train().assign(split="val"), {"features": "metadata"}
        )
    with pytest.raises(ValueError, match="unclipped"):
        check_gain_recovery(train().assign(edge_weight=[11.0, 5.0, 1.0]))
    features = PairFeatures(catalog())
    rows = sample_training_pairs(features, train(), {})
    assert 3 not in set(rows.source_idx) | set(rows.target_idx)
    with pytest.raises(ValueError, match="split='train'"):
        prepare_graded_targets(rows.assign(split="test"))


def test_metadata_features_do_not_depend_on_perfume_names():
    original = catalog()
    changed = original.assign(perfume_name=["Different", "Names", "Everywhere", "Here"])
    first, second = PairFeatures(original), PairFeatures(changed)
    np.testing.assert_array_equal(
        first.for_source(0, "metadata"), second.for_source(0, "metadata")
    )
    assert not any("name" in name for name in first.feature_names["metadata"])
    assert not np.array_equal(first.for_source(0, "name"), second.for_source(0, "name"))


def run_native_check(check_name):
    """Keep LightGBM outside the process that also tests PyTorch models."""
    program = """
import os, runpy, sys
print(f'native graded check={sys.argv[2]} pid={os.getpid()}', flush=True)
checks = runpy.run_path(sys.argv[1])
checks[sys.argv[2]]()
"""
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "MPLCONFIGDIR": "/tmp/olfactory2vec-matplotlib",
    }
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-X",
                "faulthandler",
                "-c",
                program,
                str(Path(__file__).resolve()),
                check_name,
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=45,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"Native graded check exceeded 45 seconds: {error.stdout}")
    assert completed.returncode == 0, completed.stdout


def test_lightgbm_accepts_834_distinct_positive_gains():
    run_native_check("native_gain_compatibility")


def native_gain_compatibility():
    from lightgbm import LGBMRanker

    gains = np.r_[0.0, np.linspace(1.386, 8.615, 834)]
    labels = np.tile(np.arange(len(gains)), 2)
    x = pd.DataFrame({"ordinal": labels.astype(float), "wave": np.sin(labels)})
    estimator = LGBMRanker(
        label_gain=gains.tolist(),
        objective="lambdarank",
        n_estimators=2,
        num_leaves=3,
        min_child_samples=20,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    estimator.fit(x, labels, group=[len(gains), len(gains)])
    assert np.isfinite(estimator.predict(x)).all()


def test_fitted_model_pickle_preserves_scores_and_gain_mapping():
    run_native_check("native_pickle_roundtrip")


def native_pickle_roundtrip():
    config = {
        "features": "metadata",
        "rounds": 3,
        "leaves": 3,
        "min_leaf": 1,
        "random_per_anchor": 0,
        "hard_per_anchor": 0,
        "l2": 1,
        "seed": 42,
    }
    model = build_graded_ranker(catalog(), train(), config)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(model.score(0), restored.score(0))
    np.testing.assert_allclose(model.label_gain, [0, 2, 5])
    assert model.training_summary["positive_sample_weight"] == 1.0
    assert model.training_summary["positive_gain_levels"] == 2


def test_monotone_ranker_keeps_similarity_scores_increasing():
    run_native_check("native_monotone_predictions")


def native_monotone_predictions():
    config = {
        "features": "metadata",
        "rounds": 10,
        "leaves": 3,
        "min_leaf": 1,
        "random_per_anchor": 0,
        "hard_per_anchor": 0,
        "l2": 1,
        "seed": 42,
        "monotone": True,
    }
    model = build_graded_ranker(catalog(), train(), config)
    names = model.training_summary["feature_names"]
    constraints = model.estimator.get_params()["monotone_constraints"]
    for name in ("notes_jaccard", "accord_cosine", "same_brand", "same_gender"):
        assert constraints[names.index(name)] == 1
        base = model.features.for_source(0, "metadata")[:1]
        grid = np.repeat(base, 21, axis=0)
        grid[:, names.index(name)] = np.linspace(0, 1, len(grid))
        assert np.all(np.diff(model.predict_features(grid)) >= -1e-12)
    for name in ("notes_source_count", "rating_count_target", "rating_value_target"):
        assert constraints[names.index(name)] == 0
    assert model.estimator.get_params()["monotone_constraints_method"] == "advanced"
