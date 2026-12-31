"""Small behavioral checks for the note metric-learning experiment."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from olfactory2vec.experiments.neural_retrieval import (
    NeuralConfig,
    NeuralRetrievalModel,
    NeuralSeedEnsemble,
    batch_relation_masks,
    build_lexical_features,
    build_training_relations,
    fit_neural_model,
    note_records,
    supervised_contrastive_loss,
)


def example_catalog():
    return pd.DataFrame(
        {
            "perfume_id": ["a", "alias_a", "b", "c", "d", "e"],
            "identity_group_id": ["A", "A", "B", "C", "D", "E"],
            "top_notes": [
                ["green apple"],
                ["green apple"],
                ["pear"],
                ["lemon"],
                ["rose"],
                ["lemon"],
            ],
            "heart_notes": [
                ["rose"],
                ["rose"],
                ["rose"],
                ["lavender"],
                ["jasmine"],
                ["lavender"],
            ],
            "base_notes": [
                ["white musk"],
                ["white musk"],
                ["musk"],
                ["cedar"],
                ["musk"],
                ["cedar"],
            ],
            "accords": [
                ["fruity"],
                ["fruity"],
                ["fruity"],
                ["citrus"],
                ["floral"],
                ["citrus"],
            ],
        }
    )


def example_train():
    return pd.DataFrame(
        {
            "source_idx": [0, 2, 3, 0, 2, 3],
            "target_idx": [2, 4, 5, 3, 3, 4],
            "label_class": [
                "positive",
                "positive",
                "positive",
                "negative",
                "negative",
                "negative",
            ],
            "edge_weight": [1.0] * 6,
        }
    )


def test_compound_note_tokens_and_optional_accords():
    records = note_records(example_catalog())
    assert "top::green apple" in records[0]
    assert "top::green" not in records[0]
    assert not any(key.startswith("accord::") for key in records[0])
    assert (
        note_records(example_catalog(), include_accords=True)[0]["accord::fruity"]
        == 0.5
    )
    features = build_lexical_features(example_catalog(), dimension=4)
    assert "note::white musk" in features.feature_names
    np.testing.assert_allclose(
        features.matrix.multiply(features.matrix).sum(axis=1), 1.0, atol=1e-6
    )


def test_known_positives_reverse_aliases_and_explicit_negatives():
    relations = build_training_relations(example_catalog(), example_train())
    positive, negative, valid = batch_relation_masks(
        relations, np.array([2, 0]), np.array([0, 1, 2, 3])
    )
    assert positive[0, 0] > 0 and positive[0, 1] > 0  # reverse relation and its alias
    assert not negative[0, 0] and not negative[0, 1]
    assert not valid[1, 0] and not valid[1, 1]  # both self-identity rows are excluded
    assert negative[1, 3]
    assert 1 not in relations.anchors  # aliases do not get extra sampling weight


def test_conflicting_identity_relation_is_not_used_as_supervision():
    train = pd.concat(
        [
            example_train(),
            pd.DataFrame(
                {
                    "source_idx": [1],
                    "target_idx": [2],
                    "label_class": ["negative"],
                    "edge_weight": [1.0],
                }
            ),
        ],
        ignore_index=True,
    )
    relations = build_training_relations(example_catalog(), train)
    positive, negative, valid = batch_relation_masks(
        relations, np.array([0]), np.array([2])
    )
    assert positive[0, 0] == 0 and not negative[0, 0]
    assert not valid[0, 0]


def test_loss_uses_all_positives_and_penalizes_explicit_negatives():
    scores = torch.tensor([[0.6, 0.1, 0.4]], requires_grad=True)
    weights = torch.tensor([[1.0, 1.0, 0.0]])
    negatives = torch.tensor([[False, False, True]])
    valid = torch.tensor([[True, True, True]])
    config = NeuralConfig(temperature=1.0)
    loss = supervised_contrastive_loss(scores, weights, negatives, valid, config)
    loss.backward()
    assert scores.grad[0, 1] < 0  # the weaker second positive is still learned
    assert scores.grad[0, 2] > 0
    unweighted = supervised_contrastive_loss(
        scores.detach(),
        weights,
        negatives,
        valid,
        replace(config, explicit_negative_weight=1.0),
    )
    assert loss.detach() > unweighted


def test_training_is_deterministic_and_saved_weights_reconstruct_scores(tmp_path):
    config = NeuralConfig(
        architecture="mlp", dimension=4, hidden_dim=8, epochs=2, batch_size=8
    )
    catalog, train = example_catalog(), example_train()
    first = fit_neural_model(catalog, train, config)
    second = fit_neural_model(catalog, train, config)
    np.testing.assert_array_equal(first.embeddings, second.embeddings)
    assert np.isfinite(first.score(0)).all()
    assert first.history.explicit_negative_comparisons.sum() > 0
    assert np.max(np.abs(first.embeddings - first.features.reduced)) > 1e-4
    first.save(tmp_path / "model")
    loaded = NeuralRetrievalModel.load(tmp_path / "model")
    np.testing.assert_allclose(loaded.score(0), first.score(0), rtol=1e-6, atol=1e-6)
    assert loaded.perfume_ids == catalog.perfume_id.tolist()
    assert loaded.training_counts == first.training_counts


def test_seed_ensemble_is_the_mean_score_and_reloads(tmp_path):
    config = NeuralConfig(dimension=4, epochs=1, batch_size=8)
    models = [
        fit_neural_model(example_catalog(), example_train(), replace(config, seed=seed))
        for seed in (42, 7)
    ]
    ensemble = NeuralSeedEnsemble(models)
    expected = np.mean([model.score(0) for model in models], axis=0)
    np.testing.assert_allclose(ensemble.score(0), expected, atol=1e-6)
    paths = [tmp_path / f"seed{seed}" for seed in (42, 7)]
    for model, path in zip(models, paths):
        model.save(path)
    ensemble.save(tmp_path / "ensemble", paths)
    loaded = NeuralSeedEnsemble.load(tmp_path / "ensemble")
    np.testing.assert_allclose(loaded.score(0), expected, atol=1e-6)
