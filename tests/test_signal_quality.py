from __future__ import annotations

import numpy as np
import pandas as pd

from olfactory2vec.analysis.signal_quality import (
    _description_text_matrix,
    analyze_note_relationships,
    build_confidence_weighted_graph_edges,
    graph_from_edges,
    signal_availability_table,
)
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.perception.features import build_feature_blocks
from olfactory2vec.perception.similarity_dataset import SimilarityDataset


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "perfume_id": "p1",
                "perfume_name": "Rose Citrus",
                "brand": "A",
                "gender": "unisex",
                "rating_value": 4.0,
                "rating_count": 100,
                "top_notes": ["bergamot"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "citrus"],
                "description": "",
            },
            {
                "perfume_id": "p2",
                "perfume_name": "Rose Musk",
                "brand": "B",
                "gender": "women",
                "rating_value": 4.1,
                "rating_count": 80,
                "top_notes": ["lemon"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "accords": ["rose", "musky"],
                "description": "",
            },
            {
                "perfume_id": "p3",
                "perfume_name": "Dry Woods",
                "brand": "C",
                "gender": "men",
                "rating_value": 3.8,
                "rating_count": 30,
                "top_notes": ["grapefruit"],
                "heart_notes": ["vetiver"],
                "base_notes": ["cedar"],
                "accords": ["woody"],
                "description": "A dry woody vetiver profile.",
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
                "source_perfume_id": "p1",
                "target_perfume_id": "p2",
                "votes_for": 9.0,
                "votes_no": 1.0,
                "total_votes": 10.0,
                "wilson_score": 0.7,
                "edge_weight": 2.0,
            },
            {
                "source_idx": 1,
                "target_idx": 0,
                "source_id": "p2",
                "target_id": "p1",
                "source_perfume_id": "p2",
                "target_perfume_id": "p1",
                "votes_for": 8.0,
                "votes_no": 1.0,
                "total_votes": 9.0,
                "wilson_score": 0.68,
                "edge_weight": 1.8,
            },
        ]
    )


def test_description_text_matrix_does_not_backfill_notes() -> None:
    df = _frame()
    text = _description_text_matrix(df, max_features=32)
    assert text.shape[0] == len(df)
    assert text[0].nnz == 0
    assert text[1].nnz == 0
    assert text[2].nnz > 0


def test_signal_availability_marks_missing_also_like() -> None:
    df = _frame()
    similarity = SimilarityDataset(edges=_edges(), positives=_edges(), unresolved=pd.DataFrame(), stats={})
    availability = signal_availability_table(df, similarity, {})
    also_like = availability.loc[availability["signal"].eq("people_who_like_this_also_like")].iloc[0]
    reminds = availability.loc[availability["signal"].eq("reminds_me")].iloc[0]
    assert also_like["available_perfumes"] == 0
    assert also_like["estimated_information_content"] == "unavailable"
    assert reminds["unique_values_or_edges"] == 2


def test_confidence_weighted_graph_combines_reciprocal_and_note_edges() -> None:
    df = _frame()
    blocks = build_feature_blocks(df, max_text_features=32)
    providers = {
        "_weighted_notes_matrix": blocks["weighted_notes"].matrix,
        "_accord_matrix": blocks["accords"].matrix,
    }
    edges = build_confidence_weighted_graph_edges(
        df,
        _edges(),
        providers,
        {
            "graph": {
                "note_top_k": 1,
                "accord_top_k": 1,
                "min_note_similarity": 0.1,
                "min_accord_similarity": 0.1,
            }
        },
    )
    graph = graph_from_edges(edges, len(df))
    reciprocal = edges.loc[(edges["source_idx"].eq(0)) & (edges["target_idx"].eq(1))].iloc[0]
    assert "direct_reminds_me" in reciprocal["evidence_source"]
    assert "reciprocal_reminds_me" in reciprocal["evidence_source"]
    assert graph.has_edge(0, 1)


def test_note_relationship_export_shapes(tmp_path) -> None:
    df = _frame()
    vocab = EntityVocabulary.build(df, min_note_freq=1, min_accord_freq=1)
    result = analyze_note_relationships(
        df,
        vocab,
        output_dir=tmp_path,
        config={"note_relationships": {"embedding_dim": 8, "min_note_frequency": 1}},
        seed=7,
    )
    embeddings = np.load(result["note_embeddings_path"])
    metadata = pd.read_csv(tmp_path / "note_relationships" / "note_metadata.csv")
    assert embeddings.shape[1] == 8
    assert embeddings.shape[0] == len(metadata)
    assert (tmp_path / "note_relationships" / "note_embedding.npy").exists()
