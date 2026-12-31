"""Blocking leakage audits for Scientific Reset v2 protocol artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd

from olfactory2vec.evaluation.scientific_reset_protocol import ProtocolArtifacts


def audit_protocol(
    artifacts: ProtocolArtifacts,
    identity_table: pd.DataFrame,
) -> dict[str, Any]:
    """Return deterministic counts for every blocking protocol invariant."""

    frames = {
        "train": artifacts.train.copy(),
        "val": artifacts.val.copy(),
        "test": artifacts.test.copy(),
    }
    combined_parts: list[pd.DataFrame] = []
    for split_name, frame in frames.items():
        part = frame.copy()
        part["audit_split"] = split_name
        combined_parts.append(part)
    combined = pd.concat(combined_parts, ignore_index=True, sort=False)
    catalog_groups = set(identity_table["identity_group_id"].astype(str))

    checks = [
        _check(
            "relation_split_overlap",
            _group_split_overlap(combined, "relation_key"),
            "Undirected relation keys present in more than one split.",
        ),
        _check(
            "reverse_direction_split_overlap",
            _reverse_split_overlap(combined),
            "Reverse directions present in different splits.",
        ),
        _check(
            "exact_duplicate_split_overlap",
            _group_split_overlap(combined, "canonical_row_id"),
            "Exact canonical rows present in more than one split.",
        ),
        _check(
            "duplicate_canonical_row_within_split",
            _duplicate_within_split(combined),
            "Exact canonical rows repeated inside one split.",
        ),
        _check(
            "label_conflict_retained",
            int(combined.get("label_conflicted", pd.Series(dtype=bool)).fillna(False).sum()),
            "Rows from label-conflicted undirected groups retained.",
        ),
        _check(
            "missing_catalog_identity",
            _missing_catalog_identities(combined, catalog_groups),
            "Relation endpoints missing from the canonical catalog.",
        ),
        _check(
            "anchor_identity_split_overlap",
            _anchor_split_overlap(artifacts.anchor_partitions),
            "Inductive anchor identity assigned to multiple splits.",
        ),
        _check(
            "anchor_without_evaluable_positive",
            _anchors_without_evaluable_positive(artifacts, combined),
            "Declared anchor partition has no retained positive query relation.",
        ),
        _check(
            "heldout_anchor_incident_train_edge",
            _heldout_anchor_train_incidence(artifacts),
            "Validation or test anchor incident to a train relation.",
        ),
    ]
    row_counts = {name: int(len(frame)) for name, frame in frames.items()}
    positive_counts = {
        name: int(frame.get("label_class", pd.Series(dtype=str)).eq("positive").sum())
        for name, frame in frames.items()
    }
    relation_group_counts = {
        name: int(frame["relation_key"].nunique()) if "relation_key" in frame.columns else 0
        for name, frame in frames.items()
    }
    evaluable_anchor_counts = {
        name: _evaluable_anchor_count(frame) for name, frame in frames.items()
    }
    evaluable_query_counts = {
        name: _evaluable_query_count(frame) for name, frame in frames.items()
    }
    return {
        "schema_version": "olfactory2vec_scientific_reset_audit_v1",
        "protocol": artifacts.protocol,
        "passed": all(check["passed"] for check in checks),
        "blocking_checks": checks,
        "counts": {
            "rows": row_counts,
            "relation_groups": relation_group_counts,
            "positive_rows": positive_counts,
            "evaluable_positive_anchors": evaluable_anchor_counts,
            "evaluable_positive_queries": evaluable_query_counts,
            "excluded_rows": int(len(artifacts.excluded)),
            "identity_groups": int(identity_table["identity_group_id"].nunique()),
            "anchor_groups": int(artifacts.anchor_partitions["identity_group_id"].nunique())
            if not artifacts.anchor_partitions.empty
            else 0,
        },
    }


def assert_protocol_audit(audit: dict[str, Any]) -> None:
    """Raise when any blocking check reports a non-zero count."""

    failures = [
        check for check in audit.get("blocking_checks", []) if not bool(check.get("passed"))
    ]
    if failures:
        details = "; ".join(
            f"{check['name']}={check['count']}" for check in failures
        )
        raise AssertionError(f"Scientific Reset protocol audit failed: {details}")


def _check(name: str, count: int, description: str) -> dict[str, Any]:
    return {
        "name": name,
        "count": int(count),
        "passed": int(count) == 0,
        "description": description,
    }


def _group_split_overlap(combined: pd.DataFrame, column: str) -> int:
    if combined.empty or column not in combined.columns:
        return 0
    return int((combined.groupby(column)["audit_split"].nunique() > 1).sum())


def _reverse_split_overlap(combined: pd.DataFrame) -> int:
    required = {"source_identity_group", "target_identity_group", "audit_split"}
    if combined.empty or not required.issubset(combined.columns):
        return 0
    directions = {
        (str(row.source_identity_group), str(row.target_identity_group)): str(row.audit_split)
        for row in combined.itertuples(index=False)
    }
    overlaps: set[tuple[str, str]] = set()
    for (source, target), split in directions.items():
        reverse_split = directions.get((target, source))
        if reverse_split is not None and reverse_split != split:
            overlaps.add(tuple(sorted((source, target))))
    return len(overlaps)


def _duplicate_within_split(combined: pd.DataFrame) -> int:
    if combined.empty or "canonical_row_id" not in combined.columns:
        return 0
    return int(combined.duplicated(["audit_split", "canonical_row_id"]).sum())


def _missing_catalog_identities(combined: pd.DataFrame, catalog_groups: set[str]) -> int:
    if combined.empty:
        return 0
    endpoints = set(combined["source_identity_group"].astype(str)) | set(
        combined["target_identity_group"].astype(str)
    )
    return len(endpoints.difference(catalog_groups))


def _anchor_split_overlap(anchor_partitions: pd.DataFrame) -> int:
    if anchor_partitions.empty:
        return 0
    return int(
        (anchor_partitions.groupby("identity_group_id")["split"].nunique() > 1).sum()
    )


def _heldout_anchor_train_incidence(artifacts: ProtocolArtifacts) -> int:
    if artifacts.protocol != "inductive" or artifacts.anchor_partitions.empty or artifacts.train.empty:
        return 0
    held_out = set(
        artifacts.anchor_partitions.loc[
            artifacts.anchor_partitions["split"].isin(["val", "test"]), "identity_group_id"
        ].astype(str)
    )
    endpoints = set(artifacts.train["source_identity_group"].astype(str)) | set(
        artifacts.train["target_identity_group"].astype(str)
    )
    return len(endpoints.intersection(held_out))


def _anchors_without_evaluable_positive(
    artifacts: ProtocolArtifacts,
    combined: pd.DataFrame,
) -> int:
    if artifacts.anchor_partitions.empty:
        return 0
    query_eligible = combined.get(
        "query_eligible", pd.Series(False, index=combined.index)
    ).fillna(False)
    positive = combined.loc[
        combined.get("label_class", pd.Series(index=combined.index, dtype=str)).eq("positive")
        & query_eligible
    ]
    evaluable = set(
        zip(
            positive["source_identity_group"].astype(str),
            positive["audit_split"].astype(str),
        )
    )
    declared = set(
        zip(
            artifacts.anchor_partitions["identity_group_id"].astype(str),
            artifacts.anchor_partitions["split"].astype(str),
        )
    )
    return len(declared.difference(evaluable))


def _evaluable_anchor_count(frame: pd.DataFrame) -> int:
    if frame.empty or "label_class" not in frame.columns:
        return 0
    query_eligible = frame.get("query_eligible", pd.Series(True, index=frame.index)).fillna(False)
    return int(
        frame.loc[
            frame["label_class"].eq("positive") & query_eligible,
            "source_identity_group",
        ].nunique()
    )


def _evaluable_query_count(frame: pd.DataFrame) -> int:
    """Count directional perfume-ID queries, distinct from identity anchors."""

    if frame.empty or "label_class" not in frame.columns:
        return 0
    query_eligible = frame.get("query_eligible", pd.Series(True, index=frame.index)).fillna(False)
    return int(
        frame.loc[
            frame["label_class"].eq("positive") & query_eligible,
            "source_id",
        ].astype(str).nunique()
    )
