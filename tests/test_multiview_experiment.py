from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import pandas as pd

from models.multiview.contrastive_loss import (
    graph_supervised_contrastive_loss,
    multiview_infonce_loss,
    symmetric_info_nce,
)
from models.multiview.dataset import build_multiview_tensor_store
from models.multiview.graph_confidence import apply_confidence_to_edges, score_graph_confidence
from models.multiview.multiview_encoder import MultiViewEncoder
from olfactory2vec.advanced_export import validate_embedding_export
from scripts.train_multiview import (
    add_hard_negatives_to_graph_pairs,
    apply_training_mode_defaults,
    build_false_negative_exclusions,
    build_graph_positive_pairs,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "perfume_id": "p1",
                "perfume_name": "Rose Bright",
                "brand": "A",
                "gender": "unisex",
                "year": 2020,
                "top_notes": ["bergamot", "lemon"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "citrus"],
            },
            {
                "perfume_id": "p2",
                "perfume_name": "Rose Soft",
                "brand": "B",
                "gender": "women",
                "year": 2021,
                "top_notes": ["orange"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "powdery"],
            },
            {
                "perfume_id": "p3",
                "perfume_name": "Dry Woods",
                "brand": "C",
                "gender": "men",
                "year": 2018,
                "top_notes": ["grapefruit"],
                "heart_notes": ["vetiver"],
                "base_notes": ["cedar"],
                "accords": ["woody"],
            },
            {
                "perfume_id": "p4",
                "perfume_name": "Citrus Clean",
                "brand": "D",
                "gender": "unisex",
                "year": 2017,
                "top_notes": ["bergamot", "lemon"],
                "heart_notes": ["neroli"],
                "base_notes": ["musk"],
                "accords": ["citrus", "fresh"],
            },
            {
                "perfume_id": "p5",
                "perfume_name": "Amber Night",
                "brand": "E",
                "gender": "unisex",
                "year": 2015,
                "top_notes": ["pepper"],
                "heart_notes": ["labdanum"],
                "base_notes": ["amber"],
                "accords": ["amber", "warm spicy"],
            },
        ]
    )


def _edges() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 1, "wilson_score": 0.8, "edge_weight": 2.0},
            {"source_idx": 1, "target_idx": 0, "wilson_score": 0.7, "edge_weight": 1.5},
            {"source_idx": 1, "target_idx": 2, "wilson_score": 0.7, "edge_weight": 1.0},
        ]
    )


def test_multiview_tensor_store_shapes() -> None:
    store = build_multiview_tensor_store(_frame(), train_edges=_edges(), max_notes_per_layer=3, graph_dim=4, seed=5)

    assert store.top_note_ids.shape == (5, 3)
    assert store.accord_vectors.shape[0] == 5
    assert store.metadata_ids.shape[0] == 5
    assert store.graph_features.shape == (5, 4)
    assert store.note_vocab_size > 1


def test_multiview_encoder_outputs_normalized_views() -> None:
    store = build_multiview_tensor_store(_frame(), train_edges=_edges(), max_notes_per_layer=3, graph_dim=4, seed=5)
    model = MultiViewEncoder(
        active_views=["note", "accord", "metadata", "graph"],
        note_vocab_size=store.note_vocab_size,
        accord_dim=store.accord_dim,
        metadata_fields=store.metadata_fields,
        graph_dim=store.graph_dim,
        latent_dim=8,
        hidden_dim=16,
        note_embedding_dim=6,
        metadata_embedding_dim=4,
    )

    batch = store.batch([0, 1, 2], device=torch.device("cpu"))
    outputs = model(batch)
    fused = model.encode_fused(batch)

    assert set(outputs) == {"note", "accord", "metadata", "graph"}
    assert outputs["note"].shape == (3, 8)
    assert fused.shape == (3, 8)
    assert torch.allclose(fused.norm(dim=1), torch.ones(3), atol=1e-5)


def test_multiview_infonce_prefers_aligned_pairs() -> None:
    left = torch.nn.functional.normalize(torch.eye(4), dim=1)
    right = left.clone()
    shuffled = right[[1, 0, 3, 2]]

    aligned_loss = symmetric_info_nce(left, right, temperature=0.1)
    shuffled_loss = symmetric_info_nce(left, shuffled, temperature=0.1)
    combined = multiview_infonce_loss({"a": left, "b": right}, temperature=0.1)

    assert aligned_loss < shuffled_loss
    assert torch.isfinite(combined)


def test_graph_positive_pair_construction_uses_weights() -> None:
    pairs = build_graph_positive_pairs(
        train_edges=_edges(),
        num_items=5,
        positive_threshold=0.5,
        graph_positive_weight=2.0,
        two_hop_positive_weight=0.25,
        use_two_hop=False,
        max_positive_pairs=None,
        seed=1,
    )

    row = pairs.loc[(pairs["source_idx"] == 0) & (pairs["positive_idx"] == 1)].iloc[0]

    assert set(pairs["positive_relation"]) == {"one_hop"}
    assert float(row["positive_weight"]) == 4.0


def test_two_hop_positive_generation() -> None:
    pairs = build_graph_positive_pairs(
        train_edges=_edges(),
        num_items=5,
        positive_threshold=0.5,
        graph_positive_weight=1.0,
        two_hop_positive_weight=0.5,
        use_two_hop=True,
        max_positive_pairs=None,
        seed=1,
    )

    two_hop = pairs.loc[pairs["positive_relation"].eq("two_hop")]

    assert ((two_hop["source_idx"] == 0) & (two_hop["positive_idx"] == 2)).any()


def test_hard_negatives_exclude_graph_neighbors() -> None:
    pairs = build_graph_positive_pairs(
        train_edges=_edges(),
        num_items=5,
        positive_threshold=0.5,
        graph_positive_weight=1.0,
        two_hop_positive_weight=0.5,
        use_two_hop=True,
        max_positive_pairs=None,
        seed=1,
    )
    exclusions = build_false_negative_exclusions(pairs, false_negative_hop_exclusion=2)
    with_negatives = add_hard_negatives_to_graph_pairs(
        df=_frame(),
        graph_positive_pairs=pairs,
        exclusion_lookup=exclusions,
        source="notes",
        num_hard_negatives=2,
        triplet_embeddings_path=None,
        baseline_embeddings_dir=None,
        embedding_matrix=None,
        max_note_overlap=None,
        seed=3,
    )

    for row in with_negatives.itertuples(index=False):
        if int(row.negative_idx) >= 0:
            assert int(row.negative_idx) not in exclusions.get(int(row.source_idx), set())


def test_graph_supervised_contrastive_loss_is_finite() -> None:
    anchor = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
    candidate = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    loss = graph_supervised_contrastive_loss(
        anchor_embeddings=anchor,
        candidate_embeddings=candidate,
        anchor_indices=torch.tensor([0, 1, 2]),
        candidate_indices=torch.tensor([1, 2, 3, 4, 0]),
        positive_targets={0: {1}, 1: {2}, 2: {3}},
        weights=torch.ones(3),
        temperature=0.07,
        hard_negative_temperature=0.1,
    )

    assert torch.isfinite(loss)


def test_weighted_graph_supervised_contrastive_loss_is_finite() -> None:
    anchor = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
    candidate = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    loss = graph_supervised_contrastive_loss(
        anchor_embeddings=anchor,
        candidate_embeddings=candidate,
        anchor_indices=torch.tensor([0, 1, 2]),
        candidate_indices=torch.tensor([1, 2, 3, 4, 0]),
        positive_targets={0: {1: 0.2}, 1: {2: 0.8}, 2: {3: 1.0}},
        weights=None,
        temperature=0.07,
        hard_negative_temperature=0.1,
    )

    assert torch.isfinite(loss)


def test_graph_confidence_is_bounded() -> None:
    scored = score_graph_confidence(_frame(), _edges(), hub_penalty_strength=0.25, temperature=1.0)

    assert scored["graph_confidence"].between(0.0, 1.0).all()


def test_reciprocal_edges_increase_graph_confidence() -> None:
    frame = _frame()
    one_way = pd.DataFrame([{"source_idx": 0, "target_idx": 1, "wilson_score": 0.8, "edge_weight": 1.0}])
    reciprocal = pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 1, "wilson_score": 0.8, "edge_weight": 1.0},
            {"source_idx": 1, "target_idx": 0, "wilson_score": 0.8, "edge_weight": 1.0},
        ]
    )

    one_way_score = float(score_graph_confidence(frame, one_way, hub_penalty_strength=0.0).iloc[0]["graph_confidence"])
    reciprocal_score = float(score_graph_confidence(frame, reciprocal, hub_penalty_strength=0.0).iloc[0]["graph_confidence"])

    assert reciprocal_score > one_way_score


def test_hub_penalty_decreases_graph_confidence() -> None:
    rows = [{"source_idx": 0, "target_idx": 1, "wilson_score": 0.8, "edge_weight": 1.0}]
    rows.extend(
        {"source_idx": source_idx, "target_idx": 1, "wilson_score": 0.8, "edge_weight": 1.0}
        for source_idx in range(2, 5)
    )
    edges = pd.DataFrame(rows)

    without_penalty = float(score_graph_confidence(_frame(), edges, hub_penalty_strength=0.0).iloc[0]["graph_confidence"])
    with_penalty = float(score_graph_confidence(_frame(), edges, hub_penalty_strength=1.0).iloc[0]["graph_confidence"])

    assert with_penalty < without_penalty


def test_confidence_pruning_removes_only_low_confidence_edges() -> None:
    scored = pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 1, "wilson_score": 0.9, "edge_weight": 1.0, "graph_confidence": 0.05},
            {"source_idx": 1, "target_idx": 2, "wilson_score": 0.9, "edge_weight": 1.0, "graph_confidence": 0.20},
        ]
    )

    pruned = apply_confidence_to_edges(scored, min_confidence=0.10, drop_low_confidence=True)

    assert len(pruned) == 1
    assert int(pruned.iloc[0]["source_idx"]) == 1


def test_graph_pos_only_training_mode_defaults_disable_hard_negatives() -> None:
    class Args:
        training_mode = "graph_pos_only"
        run_dir = "outputs/experiments/multiview_contrastive"
        ablations = "graph_pos_note_hard"
        num_hard_negatives = 8
        use_two_hop_positives = True
        two_hop_positive_weight = 0.35
        false_negative_hop_exclusion = 2
        use_graph_confidence = True
        graph_confidence_min = 0.20
        drop_low_confidence_edges = True

    args = Args()
    apply_training_mode_defaults(args, raw_args=[])

    assert args.run_dir == "outputs/experiments/graph_pos_only_main"
    assert args.ablations == "graph_pos_only_main"
    assert args.num_hard_negatives == 0
    assert args.use_two_hop_positives is False
    assert args.false_negative_hop_exclusion == 1
    assert args.use_graph_confidence is False
    assert args.graph_confidence_min == 0.0
    assert args.drop_low_confidence_edges is False


def test_train_script_smoke_export_shape(tmp_path: Path) -> None:
    metadata = tmp_path / "perfume_metadata.csv"
    splits_dir = tmp_path / "splits"
    run_dir = tmp_path / "run"
    splits_dir.mkdir()

    frame = _frame().copy()
    for column in ("top_notes", "heart_notes", "base_notes", "accords"):
        frame[column] = frame[column].map(lambda values: ", ".join(values))
    frame.to_csv(metadata, index=False)
    pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 1, "wilson_score": 0.9, "edge_weight": 1.0},
            {"source_idx": 1, "target_idx": 2, "wilson_score": 0.8, "edge_weight": 1.0},
        ]
    ).to_csv(splits_dir / "reminds_me_train.csv", index=False)
    pd.DataFrame(
        [{"source_idx": 3, "target_idx": 0, "wilson_score": 0.8, "edge_weight": 1.0}]
    ).to_csv(splits_dir / "reminds_me_val.csv", index=False)
    pd.DataFrame(
        [{"source_idx": 4, "target_idx": 0, "wilson_score": 0.8, "edge_weight": 1.0}]
    ).to_csv(splits_dir / "reminds_me_test.csv", index=False)

    command = [
        sys.executable,
        "scripts/train_multiview.py",
        "--run-dir",
        str(run_dir),
        "--metadata",
        str(metadata),
        "--splits-dir",
        str(splits_dir),
        "--baseline-embeddings-dir",
        str(run_dir / "missing_baseline"),
        "--triplet-embeddings",
        str(run_dir / "missing_triplet.npy"),
        "--previous-multiview-embeddings",
        str(run_dir / "missing_multiview.npy"),
        "--ablations",
        "graph_pos_only",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--latent-dim",
        "8",
        "--hidden-dim",
        "16",
        "--note-embedding-dim",
        "6",
        "--metadata-embedding-dim",
        "4",
        "--graph-dim",
        "2",
        "--max-graph-triplets",
        "4",
        "--lambda-graph",
        "1.0",
        "--lambda-view",
        "0.1",
        "--overwrite",
    ]
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)

    result = validate_embedding_export(run_dir / "embeddings", expected_dim=8)
    embeddings = np.load(run_dir / "embeddings" / "perfume_embeddings.npy")

    assert result["perfume_count"] == 5
    assert embeddings.shape == (5, 8)
