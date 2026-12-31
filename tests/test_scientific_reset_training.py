from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from olfactory2vec.evaluation.scientific_reset_runner import ProtocolInputs
from olfactory2vec.training.scientific_reset import (
    ScientificResetTrainingConfig,
    build_train_positive_pairs,
    train_candidate,
)


def _inputs() -> ProtocolInputs:
    catalog = pd.DataFrame(
        {
            "perfume_id": ["a", "b", "c", "d", "q", "p"],
            "metadata_index": range(6),
            "identity_group_id": [f"i{x}" for x in range(6)],
            "perfume_name": ["A", "B", "C", "D", "Query", "Positive"],
            "brand": ["x", "x", "y", "y", "z", "z"],
            "top_notes": ["lemon", "lemon", "pepper", "pepper", "rose", "rose"],
            "heart_notes": ["rose", "rose", "iris", "iris", "jasmine", "jasmine"],
            "base_notes": ["musk", "musk", "wood", "wood", "amber", "amber"],
            "mainaccord1": ["fresh", "fresh", "woody", "woody", "floral", "floral"],
        }
    )
    train = pd.DataFrame(
        {
            "source_idx": [0, 1, 2, 3],
            "target_idx": [1, 0, 3, 2],
            "source_id": ["a", "b", "c", "d"],
            "target_id": ["b", "a", "d", "c"],
            "label_class": ["positive"] * 4,
            "edge_weight": [2.0, 2.0, 1.0, 1.0],
            "query_eligible": [True] * 4,
        }
    )
    validation = pd.DataFrame(
        {
            "source_idx": [4],
            "target_idx": [5],
            "source_id": ["q"],
            "target_id": ["p"],
            "label_class": ["positive"],
            "edge_weight": [1.5],
            "query_eligible": [True],
        }
    )
    return ProtocolInputs(
        protocol="inductive",
        directory=Path("fixture"),
        manifest={"manifest_sha256": "fixture", "development_only": True},
        audit={"passed": True},
        catalog=catalog,
        train=train,
        validation=validation,
        verified_files=(),
    )


def _config(system: str) -> ScientificResetTrainingConfig:
    graph = system == "graph_aware_note_accord_masked"
    return ScientificResetTrainingConfig(
        system=system,
        active_views=("note", "accord", "graph") if graph else ("note", "accord"),
        seed=42,
        latent_dim=8,
        hidden_dim=12,
        note_embedding_dim=6,
        batch_size=3,
        epochs=2,
        learning_rate=1e-3,
        weight_decay=0.0,
        dropout=0.0,
        temperature=0.12,
        lambda_view=0.2,
        lambda_graph=1.0,
        max_notes_per_layer=3,
        min_note_freq=1,
        min_accord_freq=1,
        graph_dim=3 if graph else 0,
        early_stopping_patience=0,
        device="cpu",
    )


def test_train_pairs_use_only_direct_positive_train_rows() -> None:
    train = _inputs().train.copy()
    negative = train.iloc[[0]].copy()
    negative["label_class"] = "negative"
    negative["target_idx"] = 5
    combined = pd.concat([train, negative], ignore_index=True)

    pairs = build_train_positive_pairs(combined, catalog_size=6)

    assert set(map(tuple, pairs[["source_idx", "positive_idx"]].to_numpy())) == {
        (0, 1),
        (1, 0),
        (2, 3),
        (3, 2),
    }
    assert 5 not in set(pairs["positive_idx"])


def test_graph_aware_training_masks_inductive_validation_anchors() -> None:
    result = train_candidate(
        _inputs(),
        _config("graph_aware_note_accord_masked"),
        hit_k=(1, 2),
        recall_k=(1, 2),
        ndcg_k=(2, 10),
    )

    assert result.graph_available.tolist() == [True, True, True, True, False, False]
    assert result.evaluation.rows.loc[0, "graph_available"] == np.bool_(False)
    assert result.evaluation.metrics["graph_unavailable_queries"] == 1
    assert result.best_epoch in {1, 2}
    assert np.isfinite(result.embeddings).all()


def test_graph_free_training_is_prediction_deterministic() -> None:
    first = train_candidate(
        _inputs(),
        _config("graph_free_note_accord"),
        hit_k=(1, 2),
        recall_k=(1, 2),
        ndcg_k=(2, 10),
    )
    second = train_candidate(
        _inputs(),
        _config("graph_free_note_accord"),
        hit_k=(1, 2),
        recall_k=(1, 2),
        ndcg_k=(2, 10),
    )

    assert not first.graph_available.any()
    assert np.array_equal(first.embeddings, second.embeddings)
    assert first.history.equals(second.history)
    assert all(torch.equal(first.model_state_dict[key], second.model_state_dict[key]) for key in first.model_state_dict)
