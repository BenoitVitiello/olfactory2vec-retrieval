from __future__ import annotations

import pandas as pd
import pytest

from olfactory2vec.evaluation.scientific_reset_protocol import (
    build_canonical_relation_table,
    build_identity_table,
    build_inductive_protocol,
    build_transductive_protocol,
    canonical_relation_key,
    classify_directional_row,
    normalize_identity_text,
    stable_bucket,
)


def _metadata() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"perfume_id": "p1", "perfume_name": "Rose d'Été", "brand": "Maison A"},
            {"perfume_id": "p1-alias", "perfume_name": "rose d ete", "brand": "Maison-A"},
            {"perfume_id": "p2", "perfume_name": "Cedar", "brand": "Maison B"},
            {"perfume_id": "p3", "perfume_name": "Musk", "brand": "Maison C"},
            {"perfume_id": "p4", "perfume_name": "Iris", "brand": "Maison D"},
        ]
    )


def _relations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 2, "source_id": "p1", "target_id": "p2", "wilson_score": 0.80, "votes_for": 8, "votes_no": 1},
            {"source_idx": 2, "target_idx": 0, "source_id": "p2", "target_id": "p1", "wilson_score": 0.70, "votes_for": 7, "votes_no": 1},
            {"source_idx": 2, "target_idx": 3, "source_id": "p2", "target_id": "p3", "wilson_score": 0.65, "votes_for": 6, "votes_no": 1},
            {"source_idx": 3, "target_idx": 4, "source_id": "p3", "target_id": "p4", "wilson_score": 0.20, "votes_for": 1, "votes_no": 7},
            {"source_idx": 4, "target_idx": 2, "source_id": "p4", "target_id": "p2", "wilson_score": 0.40, "votes_for": 4, "votes_no": 4},
        ]
    )


def test_identity_normalization_and_secondary_duplicate_grouping() -> None:
    assert normalize_identity_text("  Rose d'Été!! ") == "rose d ete"
    identities = build_identity_table(_metadata())

    assert identities.loc[0, "identity_group_id"] == identities.loc[1, "identity_group_id"]
    assert identities.loc[0, "secondary_identity_key"] == "maison a::rose d ete"
    assert identities.loc[2, "identity_group_id"] != identities.loc[0, "identity_group_id"]


def test_relation_key_and_bucket_are_order_invariant() -> None:
    assert canonical_relation_key("g2", "g1") == canonical_relation_key("g1", "g2")
    assert stable_bucket("scientific_reset_v2", "g1", seed=42) == stable_bucket(
        "scientific_reset_v2", "g1", seed=42
    )
    assert 0 <= stable_bucket("scientific_reset_v2", "g1", seed=42) <= 99


@pytest.mark.parametrize(
    ("wilson", "votes_for", "votes_no", "expected"),
    [
        (0.50, 5, 1, "positive"),
        (0.25, 5, 1, "negative"),
        (0.40, 1, 2, "negative"),
        (0.40, 2, 2, "neutral"),
    ],
)
def test_directional_label_thresholds(
    wilson: float, votes_for: int, votes_no: int, expected: str
) -> None:
    assert (
        classify_directional_row(
            wilson,
            votes_for,
            votes_no,
            positive_min_wilson=0.50,
            negative_max_wilson=0.25,
        )
        == expected
    )


def test_canonical_relations_preserve_directions_and_flag_conflicts() -> None:
    identities = build_identity_table(_metadata())
    rows = _relations()
    conflict = pd.DataFrame(
        [
            {"source_idx": 0, "target_idx": 3, "source_id": "p1", "target_id": "p3", "wilson_score": 0.80, "votes_for": 8, "votes_no": 1},
            {"source_idx": 3, "target_idx": 0, "source_id": "p3", "target_id": "p1", "wilson_score": 0.20, "votes_for": 1, "votes_no": 8},
        ]
    )
    canonical = build_canonical_relation_table(pd.concat([rows, conflict], ignore_index=True), identities)

    p1_group = identities.loc[identities["perfume_id"].eq("p1"), "identity_group_id"].iloc[0]
    p2_group = identities.loc[identities["perfume_id"].eq("p2"), "identity_group_id"].iloc[0]
    p3_group = identities.loc[identities["perfume_id"].eq("p3"), "identity_group_id"].iloc[0]
    bidirectional = canonical.loc[
        canonical["relation_key"].eq(canonical_relation_key(p1_group, p2_group))
    ]
    conflicted = canonical.loc[
        canonical["relation_key"].eq(canonical_relation_key(p1_group, p3_group))
    ]

    assert set(bidirectional["direction_key"]) == {f"{p1_group}->{p2_group}", f"{p2_group}->{p1_group}"}
    assert not bidirectional["label_conflicted"].any()
    assert conflicted["label_conflicted"].all()
    assert set(conflicted["label_class"]) == {"positive", "negative"}


def test_relation_table_rejects_index_identity_mismatch() -> None:
    identities = build_identity_table(_metadata())
    bad = _relations().iloc[[0]].copy()
    bad.loc[:, "source_idx"] = 3

    with pytest.raises(ValueError, match="source_idx/source_id mismatch"):
        build_canonical_relation_table(bad, identities)


def test_protocol_builders_are_deterministic_and_keep_relation_groups_together() -> None:
    identities = build_identity_table(_metadata())
    canonical = build_canonical_relation_table(_relations(), identities)

    inductive_a = build_inductive_protocol(canonical, identities, seed=42)
    inductive_b = build_inductive_protocol(
        canonical.sample(frac=1.0, random_state=7).reset_index(drop=True), identities, seed=42
    )
    transductive = build_transductive_protocol(canonical, identities, seed=42)

    for split_name in ("train", "val", "test"):
        left = getattr(inductive_a, split_name)["relation_key"].tolist()
        right = getattr(inductive_b, split_name)["relation_key"].tolist()
        assert left == right

    transductive_locations: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        for key in getattr(transductive, split_name)["relation_key"]:
            transductive_locations.setdefault(key, set()).add(split_name)
    assert all(len(splits) == 1 for splits in transductive_locations.values())

    held_out = set(
        inductive_a.anchor_partitions.loc[
            inductive_a.anchor_partitions["split"].isin(["val", "test"]), "identity_group_id"
        ]
    )
    train_endpoints = set(inductive_a.train["source_identity_group"]) | set(
        inductive_a.train["target_identity_group"]
    )
    assert train_endpoints.isdisjoint(held_out)
