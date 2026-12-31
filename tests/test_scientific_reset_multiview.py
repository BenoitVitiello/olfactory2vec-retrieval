from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from models.multiview.contrastive_loss import multiview_infonce_loss
from models.multiview.dataset import build_multiview_tensor_store
from models.multiview.multiview_encoder import MultiViewEncoder


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"perfume_id": "p0", "top_notes": ["lemon"], "heart_notes": ["rose"], "base_notes": ["musk"], "accords": ["fresh"]},
            {"perfume_id": "p1", "top_notes": ["orange"], "heart_notes": ["rose"], "base_notes": ["wood"], "accords": ["citrus"]},
            {"perfume_id": "p2", "top_notes": ["pepper"], "heart_notes": ["iris"], "base_notes": ["amber"], "accords": ["warm"]},
        ]
    )


def _edges() -> pd.DataFrame:
    return pd.DataFrame(
        [{"source_idx": 0, "target_idx": 1, "edge_weight": 2.0}]
    )


def test_zero_missing_strategy_emits_exact_zero_features_and_availability_mask() -> None:
    store = build_multiview_tensor_store(
        _frame(),
        train_edges=_edges(),
        graph_dim=3,
        seed=42,
        graph_missing_strategy="zero",
    )

    assert store.graph_available.tolist() == [True, True, False]
    assert np.linalg.norm(store.graph_features[0]) > 0
    assert np.linalg.norm(store.graph_features[1]) > 0
    assert np.array_equal(store.graph_features[2], np.zeros(3, dtype=np.float32))
    batch = store.batch([0, 2], torch.device("cpu"))
    assert batch["graph_available"].dtype == torch.bool
    assert batch["graph_available"].tolist() == [True, False]


def test_zero_missing_strategy_is_deterministic_and_empty_graph_has_no_available_nodes() -> None:
    first = build_multiview_tensor_store(
        _frame(), train_edges=_edges(), graph_dim=3, seed=7, graph_missing_strategy="zero"
    )
    second = build_multiview_tensor_store(
        _frame(), train_edges=_edges(), graph_dim=3, seed=7, graph_missing_strategy="zero"
    )
    empty = build_multiview_tensor_store(
        _frame(), train_edges=None, graph_dim=3, seed=7, graph_missing_strategy="zero"
    )

    assert np.array_equal(first.graph_features, second.graph_features)
    assert np.array_equal(first.graph_available, second.graph_available)
    assert not empty.graph_available.any()
    assert np.array_equal(empty.graph_features, np.zeros((3, 3), dtype=np.float32))


def test_legacy_random_strategy_remains_available_but_does_not_claim_graph_coverage() -> None:
    store = build_multiview_tensor_store(
        _frame(), train_edges=_edges(), graph_dim=3, seed=42, graph_missing_strategy="legacy_random"
    )

    assert store.graph_available.tolist() == [True, True, False]
    assert np.linalg.norm(store.graph_features[2]) > 0


def test_masked_fusion_ignores_graph_encoder_for_unavailable_rows() -> None:
    torch.manual_seed(42)
    store = build_multiview_tensor_store(
        _frame(),
        train_edges=_edges(),
        graph_dim=3,
        seed=42,
        graph_missing_strategy="zero",
    )
    model = MultiViewEncoder(
        active_views=["note", "accord", "graph"],
        note_vocab_size=store.note_vocab_size,
        accord_dim=store.accord_dim,
        metadata_fields=store.metadata_fields,
        graph_dim=store.graph_dim,
        latent_dim=6,
        hidden_dim=8,
        note_embedding_dim=4,
        dropout=0.0,
    ).eval()
    batch = store.batch([0, 2], torch.device("cpu"))

    with torch.no_grad():
        outputs = model(batch)
        fused = model.encode_fused(batch)
        expected_unavailable = torch.nn.functional.normalize(
            (outputs["note"][1] + outputs["accord"][1]) / 2.0,
            dim=0,
        )

    assert torch.equal(outputs["graph"][1], torch.zeros_like(outputs["graph"][1]))
    assert torch.allclose(fused[1], expected_unavailable, atol=1e-6)
    assert torch.isfinite(fused).all()
    assert torch.allclose(fused.norm(dim=1), torch.ones(2), atol=1e-5)


def test_graph_free_store_does_not_construct_graph_view(monkeypatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("graph construction must remain disabled")

    monkeypatch.setattr("models.multiview.dataset.build_graph_view_artifact", fail_if_called)
    store = build_multiview_tensor_store(
        _frame(),
        train_edges=_edges(),
        graph_dim=3,
        include_graph_view=False,
    )

    assert store.graph_features.shape == (3, 0)
    assert not store.graph_available.any()


def test_multiview_alignment_excludes_unavailable_graph_rows() -> None:
    note = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    accord = note.clone()
    graph_a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    graph_b = graph_a.clone()
    graph_b[2] = torch.tensor([100.0, -100.0])
    mask = torch.tensor([True, True, False])

    first = multiview_infonce_loss(
        {"note": note, "accord": accord, "graph": graph_a},
        availability_masks={"graph": mask},
    )
    second = multiview_infonce_loss(
        {"note": note, "accord": accord, "graph": graph_b},
        availability_masks={"graph": mask},
    )

    assert torch.equal(first, second)
