"""Canonical identities, relations, and split policies for Scientific Reset v2."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL_NAMESPACE = "scientific_reset_v2"
SPLIT_COLUMNS = ("train", "val", "test")


@dataclass(frozen=True)
class ProtocolArtifacts:
    """In-memory artifacts for one deterministic retrieval protocol."""

    protocol: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame
    anchor_partitions: pd.DataFrame


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def normalize_identity_text(value: Any) -> str:
    """Normalize catalog identity text without semantic correction."""

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(value).casefold())
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    alphanumeric = "".join(char if char.isalnum() else " " for char in without_marks)
    return re.sub(r"\s+", " ", alphanumeric).strip()


def build_identity_table(metadata: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic identity groups to stable perfume metadata."""

    required = {"perfume_id", "perfume_name", "brand"}
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"Perfume metadata is missing required columns: {missing}")
    output = metadata.copy().reset_index(drop=True)
    output["metadata_index"] = np.arange(len(output), dtype=np.int64)
    if output["perfume_id"].isna().any():
        raise ValueError("Perfume metadata contains a missing perfume_id")
    output["perfume_id"] = output["perfume_id"].astype(str).str.strip()
    if output["perfume_id"].eq("").any():
        raise ValueError("Perfume metadata contains an empty perfume_id")
    output["brand_normalized"] = output["brand"].map(normalize_identity_text)
    output["perfume_name_normalized"] = output["perfume_name"].map(normalize_identity_text)
    output["secondary_identity_key"] = np.where(
        output["brand_normalized"].ne("") & output["perfume_name_normalized"].ne(""),
        output["brand_normalized"] + "::" + output["perfume_name_normalized"],
        "",
    )

    union_find = _UnionFind(len(output))
    first_by_id: dict[str, int] = {}
    first_by_secondary: dict[str, int] = {}
    for row in output.itertuples(index=False):
        index = int(row.metadata_index)
        perfume_id = str(row.perfume_id)
        if perfume_id in first_by_id:
            union_find.union(index, first_by_id[perfume_id])
        else:
            first_by_id[perfume_id] = index
        secondary_key = str(row.secondary_identity_key)
        if secondary_key:
            if secondary_key in first_by_secondary:
                union_find.union(index, first_by_secondary[secondary_key])
            else:
                first_by_secondary[secondary_key] = index

    component_ids: dict[int, list[str]] = {}
    for row in output.itertuples(index=False):
        component_ids.setdefault(union_find.find(int(row.metadata_index)), []).append(str(row.perfume_id))
    group_names = {
        root: f"identity:{min(sorted(set(perfume_ids)))}"
        for root, perfume_ids in component_ids.items()
    }
    output["identity_group_id"] = [
        group_names[union_find.find(index)] for index in output["metadata_index"].astype(int)
    ]
    output["identity_group_size"] = output.groupby("identity_group_id")["metadata_index"].transform("size")
    return output


def canonical_relation_key(left_identity: str, right_identity: str) -> str:
    """Return an order-invariant key for an undirected identity relation."""

    left, right = sorted((str(left_identity), str(right_identity)))
    return f"{left}||{right}"


def stable_bucket(
    namespace: str,
    key: str,
    seed: int = 42,
) -> int:
    """Map a stable key to one of 100 deterministic buckets."""

    digest = hashlib.sha256(f"{namespace}:{int(seed)}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def bucket_split(bucket: int) -> str:
    """Map canonical 80/10/10 buckets to split names."""

    if not 0 <= int(bucket) <= 99:
        raise ValueError(f"Bucket must be between 0 and 99, got {bucket}")
    if bucket <= 79:
        return "train"
    if bucket <= 89:
        return "val"
    return "test"


def classify_directional_row(
    wilson_score: float,
    votes_for: float | int | None,
    votes_no: float | int | None,
    *,
    positive_min_wilson: float = 0.50,
    negative_max_wilson: float = 0.25,
    negative_when_votes_no_exceeds_votes_for: bool = True,
    require_at_least_one_negative_vote: bool = True,
) -> str:
    """Classify one directional community-similarity row."""

    score = float(wilson_score)
    if not math.isfinite(score):
        raise ValueError("wilson_score must be finite")
    positive = score >= float(positive_min_wilson)
    negative = score <= float(negative_max_wilson)
    if negative_when_votes_no_exceeds_votes_for and _finite(votes_for) and _finite(votes_no):
        negative_votes = float(votes_no)
        negative = negative or (
            negative_votes > float(votes_for)
            and (negative_votes >= 1.0 or not require_at_least_one_negative_vote)
        )
    if positive and negative:
        return "conflict"
    if positive:
        return "positive"
    if negative:
        return "negative"
    return "neutral"


def build_canonical_relation_table(
    relations: pd.DataFrame,
    identity_table: pd.DataFrame,
    *,
    positive_min_wilson: float = 0.50,
    negative_max_wilson: float = 0.25,
    negative_when_votes_no_exceeds_votes_for: bool = True,
    require_at_least_one_negative_vote: bool = True,
) -> pd.DataFrame:
    """Resolve relation rows to identities and annotate conflicts and duplicates."""

    required = {"source_id", "target_id", "wilson_score"}
    missing = sorted(required.difference(relations.columns))
    if missing:
        raise ValueError(f"Relation table is missing required columns: {missing}")
    identity_required = {"metadata_index", "perfume_id", "identity_group_id"}
    missing_identity = sorted(identity_required.difference(identity_table.columns))
    if missing_identity:
        raise ValueError(f"Identity table is missing required columns: {missing_identity}")

    output = relations.copy().reset_index(drop=True)
    if "split" in output.columns and "historical_split" not in output.columns:
        output = output.rename(columns={"split": "historical_split"})
    if "input_row" not in output.columns:
        output["input_row"] = np.arange(len(output), dtype=np.int64)
    output["source_id"] = output["source_id"].astype(str).str.strip()
    output["target_id"] = output["target_id"].astype(str).str.strip()
    output["wilson_score"] = pd.to_numeric(output["wilson_score"], errors="coerce")
    if output["wilson_score"].isna().any() or ~np.isfinite(output["wilson_score"]).all():
        raise ValueError("Relation table contains missing or non-finite wilson_score values")

    identity_by_id = (
        identity_table[["perfume_id", "identity_group_id"]]
        .drop_duplicates("perfume_id")
        .set_index("perfume_id")["identity_group_id"]
    )
    unknown_sources = sorted(set(output["source_id"]).difference(identity_by_id.index))
    unknown_targets = sorted(set(output["target_id"]).difference(identity_by_id.index))
    if unknown_sources or unknown_targets:
        raise ValueError(
            "Relations reference perfume IDs missing from metadata: "
            f"sources={unknown_sources[:5]}, targets={unknown_targets[:5]}"
        )
    _validate_relation_indices(output, identity_table)

    output["source_identity_group"] = output["source_id"].map(identity_by_id)
    output["target_identity_group"] = output["target_id"].map(identity_by_id)
    output["relation_key"] = [
        canonical_relation_key(source, target)
        for source, target in zip(
            output["source_identity_group"], output["target_identity_group"], strict=True
        )
    ]
    output["direction_key"] = (
        output["source_identity_group"].astype(str)
        + "->"
        + output["target_identity_group"].astype(str)
    )
    output["self_relation"] = output["source_identity_group"].eq(output["target_identity_group"])

    votes_for = output["votes_for"] if "votes_for" in output.columns else pd.Series(np.nan, index=output.index)
    votes_no = output["votes_no"] if "votes_no" in output.columns else pd.Series(np.nan, index=output.index)
    output["label_class"] = [
        classify_directional_row(
            score,
            for_votes,
            no_votes,
            positive_min_wilson=positive_min_wilson,
            negative_max_wilson=negative_max_wilson,
            negative_when_votes_no_exceeds_votes_for=negative_when_votes_no_exceeds_votes_for,
            require_at_least_one_negative_vote=require_at_least_one_negative_vote,
        )
        for score, for_votes, no_votes in zip(
            output["wilson_score"], votes_for, votes_no, strict=True
        )
    ]
    labels_by_relation = output.groupby("relation_key")["label_class"].agg(
        lambda values: tuple(sorted(set(values)))
    )
    output["relation_label_classes"] = output["relation_key"].map(
        labels_by_relation.map(lambda values: "|".join(values))
    )
    conflict_by_relation = labels_by_relation.map(
        lambda values: len(values) != 1 or "conflict" in values
    )
    output["label_conflicted"] = output["relation_key"].map(conflict_by_relation).astype(bool)
    output["duplicate_direction"] = output.duplicated("direction_key", keep=False)

    fingerprint_columns = [
        column
        for column in (
            "source_id",
            "target_id",
            "wilson_score",
            "votes_for",
            "votes_no",
            "total_votes",
            "edge_weight",
        )
        if column in output.columns
    ]
    output["exact_duplicate"] = output.duplicated(fingerprint_columns, keep=False)
    output["canonical_row_id"] = [
        _row_hash(row, fingerprint_columns) for _, row in output.iterrows()
    ]
    output["eligible_for_protocol"] = (
        ~output["label_conflicted"]
        & ~output["self_relation"]
        & output["label_class"].isin(["positive", "negative"])
    )
    return _sort_relation_rows(output)


def build_inductive_protocol(
    canonical_relations: pd.DataFrame,
    identity_table: pd.DataFrame,
    *,
    namespace: str = PROTOCOL_NAMESPACE,
    seed: int = 42,
) -> ProtocolArtifacts:
    """Build anchor-disjoint partitions with held-out anchors absent from train graph."""

    _require_canonical_columns(canonical_relations)
    eligible = _deduplicate_exact_rows(
        canonical_relations.loc[canonical_relations["eligible_for_protocol"]].copy()
    )
    positive = eligible.loc[eligible["label_class"].eq("positive")]
    eligible_anchors = sorted(set(positive["source_identity_group"]))
    if identity_table["identity_group_id"].nunique() < 2:
        eligible_anchors = []
    anchor_partitions = pd.DataFrame(
        {
            "identity_group_id": eligible_anchors,
            "bucket": [stable_bucket(namespace, key, seed=seed) for key in eligible_anchors],
        }
    )
    if anchor_partitions.empty:
        anchor_partitions = pd.DataFrame(columns=["identity_group_id", "bucket", "split"])
    else:
        anchor_partitions["split"] = anchor_partitions["bucket"].map(bucket_split)
        anchor_partitions = anchor_partitions.sort_values("identity_group_id").reset_index(drop=True)
    anchor_split = anchor_partitions.set_index("identity_group_id")["split"].to_dict()

    eligible["source_anchor_split"] = eligible["source_identity_group"].map(anchor_split)
    relation_assignments: dict[str, tuple[str | None, str | None]] = {}
    for relation_key, group in eligible.groupby("relation_key", sort=True):
        source_splits = sorted(set(group["source_anchor_split"].dropna().astype(str)))
        if not source_splits:
            relation_assignments[str(relation_key)] = (None, "no_evaluable_anchor")
        elif len(source_splits) > 1:
            relation_assignments[str(relation_key)] = (None, "cross_anchor_split_conflict")
        else:
            relation_assignments[str(relation_key)] = (source_splits[0], None)

    eligible["split"] = eligible["relation_key"].map(
        lambda key: relation_assignments[str(key)][0]
    )
    eligible["exclusion_reason"] = eligible["relation_key"].map(
        lambda key: relation_assignments[str(key)][1]
    )
    held_out = set(
        anchor_partitions.loc[anchor_partitions["split"].isin(["val", "test"]), "identity_group_id"]
    )
    forbidden_train_relation = eligible["split"].eq("train") & (
        eligible["source_identity_group"].isin(held_out)
        | eligible["target_identity_group"].isin(held_out)
    )
    forbidden_keys = set(eligible.loc[forbidden_train_relation, "relation_key"])
    if forbidden_keys:
        forbidden = eligible["relation_key"].isin(forbidden_keys)
        eligible.loc[forbidden, "split"] = None
        eligible.loc[forbidden, "exclusion_reason"] = "heldout_anchor_incident_train_edge"
    eligible["query_eligible"] = eligible["source_anchor_split"].eq(eligible["split"])

    excluded = _base_exclusions(canonical_relations)
    dynamic_excluded = eligible.loc[eligible["split"].isna()].copy()
    excluded = _combine_exclusions(excluded, dynamic_excluded)
    retained = eligible.loc[eligible["split"].notna()].copy()
    evaluable_anchor_groups = set(
        retained.loc[
            retained["label_class"].eq("positive") & retained["query_eligible"],
            "source_identity_group",
        ]
    )
    anchor_partitions = anchor_partitions.loc[
        anchor_partitions["identity_group_id"].isin(evaluable_anchor_groups)
    ].reset_index(drop=True)
    return ProtocolArtifacts(
        protocol="inductive",
        train=_select_split(retained, "train"),
        val=_select_split(retained, "val"),
        test=_select_split(retained, "test"),
        excluded=excluded,
        anchor_partitions=anchor_partitions,
    )


def build_transductive_protocol(
    canonical_relations: pd.DataFrame,
    identity_table: pd.DataFrame,
    *,
    namespace: str = PROTOCOL_NAMESPACE,
    seed: int = 42,
) -> ProtocolArtifacts:
    """Build relation-disjoint partitions for fixed-catalog graph completion."""

    _require_canonical_columns(canonical_relations)
    eligible = _deduplicate_exact_rows(
        canonical_relations.loc[canonical_relations["eligible_for_protocol"]].copy()
    )
    eligible["bucket"] = eligible["relation_key"].map(
        lambda key: stable_bucket(namespace, str(key), seed=seed)
    )
    eligible["split"] = eligible["bucket"].map(bucket_split)
    eligible["query_eligible"] = eligible["label_class"].eq("positive")
    eligible["exclusion_reason"] = None
    return ProtocolArtifacts(
        protocol="transductive_catalog",
        train=_select_split(eligible, "train"),
        val=_select_split(eligible, "val"),
        test=_select_split(eligible, "test"),
        excluded=_base_exclusions(canonical_relations),
        anchor_partitions=pd.DataFrame(columns=["identity_group_id", "bucket", "split"]),
    )


def _validate_relation_indices(relations: pd.DataFrame, identities: pd.DataFrame) -> None:
    id_by_index = identities.set_index("metadata_index")["perfume_id"].astype(str)
    for prefix in ("source", "target"):
        index_column = f"{prefix}_idx"
        id_column = f"{prefix}_id"
        if index_column not in relations.columns:
            continue
        numeric = pd.to_numeric(relations[index_column], errors="coerce")
        if numeric.isna().any() or (numeric % 1 != 0).any():
            raise ValueError(f"{index_column} contains missing or non-integer values")
        indices = numeric.astype(int)
        invalid = ~indices.isin(id_by_index.index)
        if invalid.any():
            raise ValueError(f"{index_column} contains metadata indices outside the catalog")
        resolved = id_by_index.loc[indices].reset_index(drop=True)
        provided = relations[id_column].astype(str).reset_index(drop=True)
        mismatch = resolved.ne(provided)
        if mismatch.any():
            raise ValueError(f"{index_column}/{id_column} mismatch at {int(mismatch.idxmax())}")


def _require_canonical_columns(relations: pd.DataFrame) -> None:
    required = {
        "source_identity_group",
        "target_identity_group",
        "relation_key",
        "direction_key",
        "label_class",
        "label_conflicted",
        "eligible_for_protocol",
        "canonical_row_id",
    }
    missing = sorted(required.difference(relations.columns))
    if missing:
        raise ValueError(f"Canonical relation table is missing columns: {missing}")


def _deduplicate_exact_rows(relations: pd.DataFrame) -> pd.DataFrame:
    return _sort_relation_rows(relations).drop_duplicates("canonical_row_id", keep="first").copy()


def _base_exclusions(canonical_relations: pd.DataFrame) -> pd.DataFrame:
    excluded = canonical_relations.loc[~canonical_relations["eligible_for_protocol"]].copy()
    if excluded.empty:
        excluded["exclusion_reason"] = pd.Series(dtype="object")
        return excluded
    excluded["exclusion_reason"] = np.select(
        [
            excluded["label_conflicted"],
            excluded["self_relation"],
            excluded["label_class"].eq("neutral"),
        ],
        ["label_conflict", "self_relation", "neutral_label"],
        default="row_label_conflict",
    )
    return _sort_relation_rows(excluded)


def _combine_exclusions(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    if left.empty:
        return _sort_relation_rows(right)
    if right.empty:
        return _sort_relation_rows(left)
    return _sort_relation_rows(pd.concat([left, right], ignore_index=True, sort=False))


def _select_split(relations: pd.DataFrame, split_name: str) -> pd.DataFrame:
    selected = relations.loc[relations["split"].eq(split_name)].copy()
    return _sort_relation_rows(selected).reset_index(drop=True)


def _sort_relation_rows(relations: pd.DataFrame) -> pd.DataFrame:
    sort_columns = [
        column
        for column in (
            "relation_key",
            "direction_key",
            "label_class",
            "source_id",
            "target_id",
            "wilson_score",
            "votes_for",
            "votes_no",
            "total_votes",
            "edge_weight",
            "canonical_row_id",
        )
        if column in relations.columns
    ]
    if not sort_columns:
        return relations.reset_index(drop=True)
    return relations.sort_values(sort_columns, kind="mergesort", na_position="last").reset_index(drop=True)


def _row_hash(row: pd.Series, columns: list[str]) -> str:
    parts: list[str] = []
    for column in columns:
        value = row[column]
        parts.append("<NA>" if pd.isna(value) else repr(value))
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
