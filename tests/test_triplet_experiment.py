from __future__ import annotations

import numpy as np
import pandas as pd

from olfactory2vec.advanced_export import validate_embedding_export
from olfactory2vec.perception.triplet_experiment import (
    assert_no_source_leakage,
    build_triplets,
    evaluate_embedding_matrix,
    export_triplet_embeddings,
    load_perfume_frame,
)


def _metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "perfume_id": "p1",
                "perfume_name": "Rose Bright",
                "brand": "A",
                "gender": "unisex",
                "rating_value": 4.1,
                "rating_count": 100,
                "year": 2020,
                "top_notes": "bergamot",
                "heart_notes": "rose",
                "base_notes": "musk",
                "accords": "rose, musky",
            },
            {
                "perfume_id": "p2",
                "perfume_name": "Rose Soft",
                "brand": "B",
                "gender": "women",
                "rating_value": 4.0,
                "rating_count": 80,
                "year": 2021,
                "top_notes": "lemon",
                "heart_notes": "rose",
                "base_notes": "musk",
                "accords": "rose, powdery",
            },
            {
                "perfume_id": "p3",
                "perfume_name": "Dry Woods",
                "brand": "C",
                "gender": "men",
                "rating_value": 3.8,
                "rating_count": 30,
                "year": 2018,
                "top_notes": "grapefruit",
                "heart_notes": "vetiver",
                "base_notes": "cedar",
                "accords": "woody",
            },
            {
                "perfume_id": "p4",
                "perfume_name": "Amber Woods",
                "brand": "D",
                "gender": "unisex",
                "rating_value": 3.9,
                "rating_count": 45,
                "year": 2019,
                "top_notes": "orange",
                "heart_notes": "amber",
                "base_notes": "cedar",
                "accords": "amber, woody",
            },
        ]
    )


def _train_edges() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_idx": 0,
                "target_idx": 1,
                "source_id": "p1",
                "target_id": "p2",
                "wilson_score": 0.7,
                "edge_weight": 2.0,
                "split": "train",
            },
            {
                "source_idx": 0,
                "target_idx": 2,
                "source_id": "p1",
                "target_id": "p3",
                "wilson_score": 0.2,
                "edge_weight": 1.0,
                "split": "train",
            },
        ]
    )


def test_triplet_dataset_creation_uses_random_and_hard_negatives() -> None:
    hard = pd.DataFrame(
        [
            {"source_idx": 0, "negative_idx": 2, "negative_strategy": "note_overlap"},
            {"source_idx": 0, "negative_idx": 3, "negative_strategy": "accord_overlap"},
        ]
    )
    triplets = build_triplets(
        _train_edges(),
        num_items=5,
        positive_threshold=0.5,
        random_negatives_per_positive=1,
        hard_negatives_per_positive=1,
        hard_negatives=hard,
        seed=3,
    )

    assert {"source_idx", "positive_idx", "negative_idx", "negative_strategy", "positive_weight"}.issubset(
        triplets.columns
    )
    assert set(triplets["negative_strategy"]) == {"random", "note_overlap"}
    assert (triplets["positive_idx"] != triplets["negative_idx"]).all()
    assert not ((triplets["source_idx"].eq(0)) & (triplets["negative_idx"].eq(1))).any()


def test_source_leakage_detection_raises_on_overlapping_sources() -> None:
    splits = {
        "train": pd.DataFrame([{"source_idx": 0, "target_idx": 1}]),
        "val": pd.DataFrame([{"source_idx": 0, "target_idx": 2}]),
        "test": pd.DataFrame([{"source_idx": 3, "target_idx": 1}]),
    }

    try:
        assert_no_source_leakage(splits)
    except ValueError as exc:
        assert "Source leakage" in str(exc)
    else:
        raise AssertionError("Expected source leakage check to raise")


def test_filtered_ranking_metrics_remove_train_positive_candidates() -> None:
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.95, 0.05],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    eval_edges = pd.DataFrame(
        [
            {
                "source_idx": 0,
                "target_idx": 2,
                "source_id": "p1",
                "target_id": "p3",
                "wilson_score": 0.8,
                "edge_weight": 1.0,
            }
        ]
    )
    train_edges = pd.DataFrame(
        [
            {
                "source_idx": 0,
                "target_idx": 1,
                "source_id": "p1",
                "target_id": "p2",
                "wilson_score": 0.9,
                "edge_weight": 1.0,
            }
        ]
    )

    result = evaluate_embedding_matrix(
        "toy",
        embeddings,
        eval_edges=eval_edges,
        train_edges=train_edges,
        positive_threshold=0.5,
        k_values=(1, 5, 10),
    )

    assert result.metrics["hit_at_1"] == 1.0
    assert result.metrics["recall_at_1"] == 1.0
    assert result.metrics["mrr"] == 1.0
    assert result.metrics["filtered_train_positive_candidates"] == 1
    assert result.ranks.iloc[0]["rank"] == 1


def test_export_shape_and_metadata_alignment(tmp_path) -> None:
    metadata_path = tmp_path / "perfume_metadata.csv"
    _metadata_frame().to_csv(metadata_path, index=False)
    run_dir = tmp_path / "run"
    model_outputs = run_dir / "model_outputs"
    metrics_dir = run_dir / "metrics"
    model_outputs.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1],
        ],
        dtype=np.float32,
    )
    np.save(model_outputs / "perfume_embeddings.npy", embeddings)
    (run_dir / "triplet_config.json").write_text('{"seed": 7, "embedding_dim": 3}', encoding="utf-8")
    (metrics_dir / "best_validation_metrics.json").write_text('{"ndcg_at_10": 1.0}', encoding="utf-8")

    export_dir = export_triplet_embeddings(run_dir=run_dir, metadata_path=metadata_path)
    result = validate_embedding_export(export_dir, expected_dim=3)
    exported_metadata = load_perfume_frame(export_dir / "perfume_metadata.csv")

    assert result["perfume_count"] == 4
    assert result["note_count"] >= 4
    assert exported_metadata["perfume_id"].tolist() == ["p1", "p2", "p3", "p4"]
