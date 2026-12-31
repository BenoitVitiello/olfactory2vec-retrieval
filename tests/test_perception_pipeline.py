from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from olfactory2vec.advanced_export import validate_embedding_export
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.perception.evaluation import evaluate_embeddings
from olfactory2vec.perception.export import export_model_version
from olfactory2vec.perception.features import build_feature_blocks
from olfactory2vec.perception.losses import metric_loss
from olfactory2vec.perception.models import build_graph_svd_artifact, build_matrix_artifact
from olfactory2vec.perception.negative_sampling import build_hard_negatives
from olfactory2vec.perception.leakage import assert_no_leakage, run_anti_leakage_checks
from olfactory2vec.perception.retrieval_index import CosineRetrievalIndex
from olfactory2vec.perception.similarity_dataset import build_similarity_dataset


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "perfume_id": "p1",
                "perfume_name": "Rose One",
                "brand": "A",
                "gender": "unisex",
                "rating_value": 4.0,
                "rating_count": 100,
                "top_notes": ["bergamot"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "musky"],
            },
            {
                "perfume_id": "p2",
                "perfume_name": "Rose Two",
                "brand": "B",
                "gender": "women",
                "rating_value": 4.2,
                "rating_count": 80,
                "top_notes": ["citrus"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "powdery"],
            },
            {
                "perfume_id": "p3",
                "perfume_name": "Vetiver",
                "brand": "A",
                "gender": "men",
                "rating_value": 3.9,
                "rating_count": 50,
                "top_notes": ["grapefruit"],
                "heart_notes": ["vetiver"],
                "base_notes": ["cedar"],
                "accords": ["woody"],
            },
        ]
    )


def _edges() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_idx": 0,
                "target_idx": 1,
                "source_id": "p1",
                "target_id": "p2",
                "votes_for": 10,
                "votes_no": 1,
                "total_votes": 11,
                "wilson_score": 0.7,
                "edge_weight": 2.0,
                "split": "test",
            }
        ]
    )


def test_feature_blocks_and_matrix_artifact_shapes() -> None:
    df = _tiny_frame()
    vocab = EntityVocabulary.build(df, min_note_freq=1, min_accord_freq=1)
    blocks = build_feature_blocks(df, max_text_features=32)

    assert blocks["note_bag"].matrix.shape[0] == len(df)
    assert blocks["weighted_notes"].matrix.nnz > 0
    artifact = build_matrix_artifact("weighted_notes", df, vocab, blocks["weighted_notes"].matrix, 8, 1)
    assert artifact.perfume_embeddings.shape == (3, 8)
    assert artifact.note_embeddings.shape[1] == 8
    assert np.isfinite(artifact.perfume_embeddings).all()


def test_retrieval_metrics_rank_known_positive() -> None:
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    result = evaluate_embeddings(
        "toy",
        embeddings,
        _edges(),
        train_edges=pd.DataFrame(),
        positive_threshold=0.5,
        k_values=(1, 2),
    )
    assert result.metrics["recall_at_1"] == 1.0
    assert result.metrics["precision_at_1"] == 1.0
    assert result.metrics["map_at_1"] == 1.0
    assert result.rank_rows.iloc[0]["rank"] == 1


def test_graph_artifact_and_export_contract(tmp_path) -> None:
    df = _tiny_frame()
    vocab = EntityVocabulary.build(df, min_note_freq=1, min_accord_freq=1)
    blocks = build_feature_blocks(df, max_text_features=32)
    artifact = build_graph_svd_artifact(
        df=df,
        vocab=vocab,
        train_edges=_edges().assign(split="train"),
        fallback_matrix=blocks["weighted_notes"].matrix,
        dimension=8,
        seed=3,
        walk_window=2,
    )
    export_dir = export_model_version(
        output_dir=tmp_path,
        df=df,
        vocab=vocab,
        artifact=artifact,
        config={"seed": 3},
        evaluation_metrics={"test": {"ndcg_at_10": 1.0}},
    )
    result = validate_embedding_export(export_dir, expected_dim=8)
    assert result["perfume_count"] == 3
    assert result["note_count"] == len(vocab.id_to_note)


def test_similarity_dataset_tracks_unresolved_mentions(tmp_path) -> None:
    df = _tiny_frame()
    path = tmp_path / "reminds.jsonl"
    path.write_text(
        "\n".join(
            [
                '{"perfume_id":"p1","name":"Rose One","brand":"A","reminds_me":[{"perfume_id":"p2","name":"Rose Two","brand":"B","for_count":9,"against_count":1},{"perfume_id":"missing","name":"Missing","brand":"Z","for_count":3,"against_count":0}]}'
            ]
        ),
        encoding="utf-8",
    )
    dataset = build_similarity_dataset(df, path, min_total_votes=1, positive_threshold=0.4)
    assert len(dataset.edges) == 1
    assert len(dataset.unresolved) == 1
    assert {"source_perfume_id", "target_perfume_id", "confidence_score"}.issubset(dataset.edges.columns)


def test_negative_sampling_strategies_return_blocked_safe_rows() -> None:
    df = _tiny_frame()
    blocks = build_feature_blocks(df, max_text_features=32)
    positives = _edges().rename(columns={"edge_weight": "positive_weight"})
    positives["positive_type"] = "direct"
    result = build_hard_negatives(
        df,
        positives,
        blocks,
        strategies=["random", "same_brand", "note_overlap", "metadata_similar"],
        seed=11,
    )
    assert not result.negatives.empty
    assert (result.negatives["negative_idx"] != result.negatives["positive_idx"]).all()
    assert set(result.negatives["negative_strategy"]).issubset(
        {"random", "same_brand", "note_overlap", "metadata_similar"}
    )


def test_metric_loss_dispatcher_all_variants() -> None:
    source = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    positive = torch.nn.functional.normalize(source + 0.1 * torch.randn(4, 8), dim=1)
    negative = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    weights = torch.ones(4)
    for name in [
        "contrastive",
        "triplet",
        "supcon",
        "ntxent",
        "ranking",
        "bpr",
        "multi_similarity",
        "circle",
        "proxy_anchor",
        "sampled_softmax",
    ]:
        loss = metric_loss(name, source, positive, negative, weights)
        assert torch.isfinite(loss)


def test_retrieval_index_numpy_backend() -> None:
    embeddings = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], dtype=np.float32)
    index = CosineRetrievalIndex(embeddings, prefer_faiss=False)
    result = index.search(embeddings[0], top_k=1, exclude_self=0)
    assert result.backend == "numpy"
    assert result.indices.tolist() == [1]


def test_anti_leakage_checks_pass_clean_split() -> None:
    df = _tiny_frame()
    split_edges = pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 1, "split": "train"},
            {"source_idx": 2, "target_idx": 1, "split": "test"},
        ]
    )
    train_edges = split_edges.loc[split_edges["split"].eq("train")].copy()
    checks = run_anti_leakage_checks(df, split_edges, train_edges)
    assert_no_leakage(checks)
