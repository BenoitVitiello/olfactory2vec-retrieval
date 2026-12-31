import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.pair_ranker import PairFeatures, build_pair_ranker, sample_training_pairs


def toy_catalog():
    return pd.DataFrame({
        "perfume_id": ["a", "b", "c", "held_out"], "identity_group_id": ["a", "b", "c", "held_out"],
        "perfume_name": ["Rose one", "Rose two", "Citrus three", "Rose four"],
        "brand": ["x", "x", "y", "x"], "gender": ["women", "women", "unisex", "women"],
        "top_notes": [["orange blossom"], ["orange blossom"], ["orange"], ["rose"]],
        "heart_notes": [["rose"], ["rose"], ["lemon"], ["rose"]],
        "base_notes": [["musk"], ["musk"], ["vetiver"], ["musk"]],
        "accords": [["floral"], ["floral"], ["citrus"], ["floral"]],
        "year": [2000, 2001, 2020, np.nan], "rating_value": [4, 4.1, 3.5, np.nan],
        "rating_count": [10, 20, 5, np.nan],
    })


def toy_train():
    return pd.DataFrame({"source_idx": [0, 0, 1], "target_idx": [1, 2, 2],
                         "label_class": ["positive", "negative", "negative"], "edge_weight": [2, 1, 1]})


def test_multiword_notes_and_feature_ablation():
    features = PairFeatures(toy_catalog())
    values = features.pairs(np.array([0, 0]), np.array([1, 2]), "notes")
    assert values[0, 0] == 1
    assert values[1, 0] == 0  # orange is not orange blossom
    assert np.isfinite(values).all()
    assert not any("brand" in name or "name_" in name or "rating" in name or "accord" in name
                   for name in features.feature_names["notes"])
    assert features.for_source(3, "name").shape[0] == 4
    assert np.isfinite(features.for_source(3, "name")).all()
    source, target = np.zeros(4, dtype=int), np.arange(4)
    np.testing.assert_array_equal(features._dot(features.binary["notes"], source, target),
                                  features._dot(features.binary["notes"], source, target, binary=True))


@pytest.mark.parametrize("strategy", ["shared_note", "nearest"])
def test_unknown_pairs_do_not_label_held_out_identity(strategy):
    features = PairFeatures(toy_catalog())
    train = toy_train().iloc[:1]
    config = {"random_per_anchor": 20, "hard_per_anchor": 20, "hard_strategy": strategy}
    rows = sample_training_pairs(features, train, config)
    assert set(rows.source_idx) | set(rows.target_idx) == {0, 1}
    assert not (rows.source_idx == rows.target_idx).any()
    assert rows.origin.eq("observed").all()
    again = sample_training_pairs(features, train, config)
    pd.testing.assert_frame_equal(rows, again)


def test_zero_unknown_sample_setting():
    rows = sample_training_pairs(PairFeatures(toy_catalog()), toy_train(), {"random_per_anchor": 0, "hard_per_anchor": 0})
    assert rows.origin.eq("observed").all()


def test_model_pickle_roundtrip_and_score_contract():
    model = build_pair_ranker(toy_catalog(), toy_train(), {"family": "logistic", "features": "notes", "random_per_anchor": 0, "hard_per_anchor": 0})
    scores = model.score(0)
    assert scores.shape == (4,)
    assert scores[1] > scores[2]
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.score(0), scores)


def test_relation_popularity_uses_training_endpoints_only():
    features = PairFeatures(toy_catalog())
    features.fit_graph_degrees(toy_train())
    assert np.all(features.graph_values[3] == 0)
    assert features.graph_values[0, 0] > 0
    assert features.graph_values[2, 0] == 0
    values = features.pairs(np.array([3]), np.array([0]), "metadata_graph")
    assert np.isfinite(values).all()
    assert all("candidate_train_" in key for key in features.feature_names["metadata_graph"][-5:])
    training = sample_training_pairs(features, toy_train(), {"random_per_anchor": 0, "hard_per_anchor": 0})
    train_values = features.training_pairs(training, "metadata_graph")
    pair_position = np.flatnonzero((training.source_idx == 0) & (training.target_idx == 1))[0]
    assert train_values[pair_position, -5] == 0  # this relation was the sole positive


def test_validation_relations_are_rejected_by_fitting_api():
    features = PairFeatures(toy_catalog())
    validation = toy_train().assign(split="val")
    with pytest.raises(ValueError, match="split='train'"):
        sample_training_pairs(features, validation, {})
    with pytest.raises(ValueError, match="split='train'"):
        features.fit_graph_degrees(validation)


def _check_named_prediction(family):
    config = {"family": family, "features": "notes", "rounds": 10, "leaves": 3, "min_leaf": 1, "l2": 0,
              "random_per_anchor": 0, "hard_per_anchor": 0}
    model = build_pair_ranker(toy_catalog(), toy_train(), config)
    values = model.features.for_source(0, "notes")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = model.estimator.predict(values) if family == "lambdarank" else model.estimator.predict_proba(values)[:, 1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = model.predict_features(values)
    np.testing.assert_array_equal(actual, expected)
    assert actual[1] > actual[2]
    assert not any("valid feature names" in str(item.message) for item in caught)


@pytest.mark.parametrize("family", ["lightgbm", "lambdarank"])
def test_lightgbm_named_prediction_preserves_scores(family, tmp_path):
    import importlib.util
    import os
    from pathlib import Path
    import subprocess
    import sys

    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("Optional native LightGBM is unavailable")
    code = ("import os,runpy; print(os.getpid(),flush=True); "
            f"runpy.run_path('tests/test_pair_ranker.py')['_check_named_prediction']({family!r})")
    result = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, timeout=60,
                            env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                                     MPLCONFIGDIR=str(tmp_path)))
    assert result.returncode == 0, result.stdout + result.stderr
