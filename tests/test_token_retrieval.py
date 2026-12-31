"""Token models preserve note identity, layer structure and training provenance."""

import numpy as np
import pandas as pd
import pytest
import torch

from olfactory2vec.experiments.token_retrieval import (
    TokenConfig,
    TokenEncoder,
    TokenRetrievalModel,
    build_token_inputs,
    fit_token_model,
)


def catalog_fixture():
    return pd.DataFrame(
        {
            "perfume_id": list("abcdef"),
            "identity_group_id": list("ABCDEF"),
            "top_notes": [
                ["green apple", "pear"],
                ["pear"],
                ["lemon"],
                ["lemon"],
                ["rose"],
                ["rose"],
            ],
            "heart_notes": [
                ["rose"],
                ["rose"],
                ["lavender"],
                ["lavender"],
                ["jasmine"],
                ["jasmine"],
            ],
            "base_notes": [
                ["white musk"],
                ["musk"],
                ["cedar"],
                ["cedar"],
                ["musk"],
                ["musk"],
            ],
            "accords": [
                ["fruity"],
                ["fruity"],
                ["citrus"],
                ["citrus"],
                ["floral"],
                ["floral"],
            ],
        }
    )


def train_fixture():
    return pd.DataFrame(
        {
            "source_idx": [0, 2, 4, 0, 2, 4],
            "target_idx": [1, 3, 5, 2, 4, 0],
            "label_class": ["positive"] * 3 + ["negative"] * 3,
            "edge_weight": [1.0] * 6,
        }
    )


def test_vocabulary_keeps_compounds_and_shares_notes_across_layers():
    catalog = catalog_fixture()
    catalog.at[0, "base_notes"] = ["green apple", "white musk"]
    inputs = build_token_inputs(catalog)
    token = inputs.vocabulary.index("note::green apple")
    occurrences = np.flatnonzero(inputs.ids[0] == token)
    assert set(inputs.layer_ids[0, occurrences]) == {2, 4}
    assert "note::green" not in inputs.vocabulary
    assert "accord::fruity" in inputs.vocabulary


def test_truncation_retains_capacity_for_every_field():
    catalog = catalog_fixture()
    for field in ("top_notes", "heart_notes", "base_notes", "accords"):
        catalog.at[0, field] = [f"name {i}" for i in range(20)]
    inputs = build_token_inputs(catalog, max_length=9)
    assert inputs.ids.shape == (6, 9)
    assert set(inputs.layer_ids[0]) == {1, 2, 3, 4, 5}
    assert inputs.truncated_perfumes >= 1


@pytest.mark.parametrize("architecture", ["deepsets", "transformer"])
def test_encoder_has_no_within_layer_order_dependence(architecture):
    config = TokenConfig(
        architecture=architecture,
        dimension=8,
        heads=2,
        layers=1,
        output_dim=8,
        dropout=0,
    )
    inputs = build_token_inputs(catalog_fixture())
    encoder = TokenEncoder(len(inputs.vocabulary), inputs.idf, config).eval()
    ids = torch.from_numpy(inputs.ids[:1]).long()
    layers = torch.from_numpy(inputs.layer_ids[:1]).long()
    permutation = torch.arange(ids.shape[1])
    permutation[1], permutation[2] = permutation[2].clone(), permutation[1].clone()
    with torch.no_grad():
        first = encoder(ids, layers)
        swapped = encoder(ids[:, permutation], layers[:, permutation])
    torch.testing.assert_close(first, swapped, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("architecture", ["deepsets", "transformer"])
def test_training_reproducibility_and_saved_state(architecture, tmp_path):
    config = TokenConfig(
        architecture=architecture,
        dimension=8,
        heads=2,
        layers=1,
        output_dim=8,
        max_length=16,
        epochs=2,
        batch_size=8,
    )
    catalog, train = catalog_fixture(), train_fixture()
    first = fit_token_model(catalog, train, config)
    second = fit_token_model(catalog, train, config)
    np.testing.assert_array_equal(first.embeddings, second.embeddings)
    assert first.history.explicit_negative_comparisons.sum() > 0
    assert np.isfinite(first.score(0)).all()
    first.save(tmp_path / architecture)
    loaded = TokenRetrievalModel.load(tmp_path / architecture)
    np.testing.assert_allclose(first.score(0), loaded.score(0), atol=1e-6)
    assert loaded.training_counts == first.training_counts
