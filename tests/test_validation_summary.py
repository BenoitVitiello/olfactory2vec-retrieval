"""Synthetic fixtures for evidence checks; no experiment results are generated."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.analysis.validation_summary import (
    PROTOCOLS,
    REPORTED_METRICS,
    SYSTEMS,
    load_validation_summary,
    read_validation_run,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    sha256_file,
    sha256_json,
    write_json_atomic,
)


def _rehash_run(run_dir: Path) -> None:
    """Re-seal a fixture to test content consistency beyond byte integrity."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["files"] = [
        {"name": name, "bytes": (run_dir / name).stat().st_size, "sha256": sha256_file(run_dir / name)}
        for name in ("metrics.json", "queries.csv")
    ]
    write_json_atomic(run_dir / "manifest.json", attach_manifest_hash(manifest))


def _write_fixture_run(
    root: Path, protocol: str = "inductive", system: str = "tfidf_notes"
) -> Path:
    """Write a tiny synthetic run with two queries and self-consistent hashes."""
    run_dir = root / protocol / system / "validation"
    run_dir.mkdir(parents=True)
    queries = pd.DataFrame(
        {
            "query_id": ["001", "002"],
            "candidate_count": [9, 9],
            "positive_count": [1, 2],
            "weighted_ndcg_at_10": [0.1, 0.7],
            "hit_at_10": [0.0, 1.0],
            "mrr": [0.25, 1.0],
        }
    )
    queries.to_csv(run_dir / "queries.csv", index=False)
    metrics = {
        "evaluated_queries": 2, "positive_relations": 3, "catalog_size": 10,
        **{metric: float(queries[metric].mean()) for metric in REPORTED_METRICS},
    }
    payload = {
        "stage": "validation", "protocol": protocol, "development_only": True,
        "system": {"name": system, "eligible_for_selection": system != "legacy_contaminated_control"},
        "metrics": metrics,
    }
    # The saved trained runs predate explicit policy fields; fixtures retain
    # this difference so their absence is not mistaken for a policy conflict.
    if not system.startswith("graph_"):
        payload["candidate_policy"] = {
            "exclude_self_identity": True,
            "filter_train_positives": protocol == "transductive_catalog",
        }
    write_json_atomic(run_dir / "metrics.json", payload)
    manifest = {
        **payload, "test_split_read": False,
        "protocol_manifest_sha256": sha256_json({"synthetic_fixture_protocol": protocol}),
    }
    write_json_atomic(run_dir / "manifest.json", attach_manifest_hash(manifest))
    _rehash_run(run_dir)
    return run_dir


def _replace_payload_field(run_dir: Path, field: str, value: object) -> None:
    for name in ("metrics.json", "manifest.json"):
        payload = json.loads((run_dir / name).read_text())
        payload[field] = value
        write_json_atomic(run_dir / name, payload)
    _rehash_run(run_dir)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _write_fixture_run(tmp_path)


@pytest.fixture
def study_root(tmp_path: Path) -> Path:
    for protocol in PROTOCOLS:
        for system in SYSTEMS:
            _write_fixture_run(tmp_path, protocol, system)
    return tmp_path


def test_summary_reproduces_macro_means_and_preserves_query_identifiers(run_dir: Path) -> None:
    row = read_validation_run(run_dir)

    assert row["weighted_ndcg_at_10"] == pytest.approx(0.4)
    assert row["queries"] == 2
    assert row["development_only"] is True
    assert row["metrics_sha256"] == sha256_file(run_dir / "metrics.json")
    assert row["query_scope_sha256"] == sha256_json(
        [
            {"query_id": "001", "candidate_count": 9, "positive_count": 1},
            {"query_id": "002", "candidate_count": 9, "positive_count": 2},
        ]
    )


def test_non_validation_path_is_refused_before_opening_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="validation directories only"):
        read_validation_run(tmp_path / "test")


@pytest.mark.parametrize("field,value", [("stage", "test"), ("test_split_read", True), ("test_split_read", None)])
def test_validation_requires_explicit_locked_test_manifest(
    run_dir: Path, field: str, value: object
) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest[field] = value
    write_json_atomic(run_dir / "manifest.json", attach_manifest_hash(manifest))

    with pytest.raises(ValueError, match="validation-only result"):
        read_validation_run(run_dir)


def test_manifest_tampering_is_detected(run_dir: Path) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["development_only"] = False
    write_json_atomic(run_dir / "manifest.json", manifest)

    with pytest.raises(ValueError, match="Manifest hash mismatch"):
        read_validation_run(run_dir)


@pytest.mark.parametrize("name", ["metrics.json", "queries.csv"])
def test_artifact_tampering_is_detected_before_content_is_used(run_dir: Path, name: str) -> None:
    with (run_dir / name).open("a") as handle:
        handle.write("\n")

    with pytest.raises(ValueError, match="does not match its manifest"):
        read_validation_run(run_dir)


def test_payload_scope_is_checked_even_after_rehashing(run_dir: Path) -> None:
    payload = json.loads((run_dir / "metrics.json").read_text())
    payload["stage"] = "test"
    write_json_atomic(run_dir / "metrics.json", payload)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match="Unexpected validation scope"):
        read_validation_run(run_dir)


def test_payload_and_manifest_must_agree_after_rehashing(run_dir: Path) -> None:
    payload = json.loads((run_dir / "metrics.json").read_text())
    payload["development_only"] = False
    write_json_atomic(run_dir / "metrics.json", payload)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match="disagree on development_only"):
        read_validation_run(run_dir)


@pytest.mark.parametrize("metric", REPORTED_METRICS)
def test_changed_query_mean_is_rejected_even_with_valid_file_hashes(run_dir: Path, metric: str) -> None:
    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    queries[metric] = 0.0
    queries.to_csv(run_dir / "queries.csv", index=False)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match=f"Query mean does not reproduce {metric}"):
        read_validation_run(run_dir)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_per_query_metrics_are_rejected(run_dir: Path, value: float) -> None:
    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    queries.loc[0, "mrr"] = value
    queries.to_csv(run_dir / "queries.csv", index=False)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match="Invalid mrr values"):
        read_validation_run(run_dir)


@pytest.mark.parametrize("query_ids", [["001", "001"], ["001", None]])
def test_query_ids_must_be_present_and_unique(run_dir: Path, query_ids: list) -> None:
    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    queries["query_id"] = query_ids
    queries.to_csv(run_dir / "queries.csv", index=False)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match="Query IDs must be present and unique"):
        read_validation_run(run_dir)


@pytest.mark.parametrize("field,value,message", [("evaluated_queries", 3, "Query count"), ("positive_relations", 4, "Positive count")])
def test_saved_counts_must_match_query_rows(run_dir: Path, field: str, value: int, message: str) -> None:
    payload = json.loads((run_dir / "metrics.json").read_text())
    payload["metrics"][field] = value
    _replace_payload_field(run_dir, "metrics", payload["metrics"])

    with pytest.raises(ValueError, match=message):
        read_validation_run(run_dir)


def test_summary_keeps_protocols_and_controls_separate(study_root: Path) -> None:
    summary = load_validation_summary(study_root)

    assert len(summary) == 10
    assert set(summary["protocol"]) == set(PROTOCOLS)
    assert summary.loc[summary["system"].eq("legacy_contaminated_control"), "eligible_for_selection"].eq(False).all()
    assert summary.loc[summary["system"].str.startswith("graph_"), "candidate_policy_sha256"].isna().all()
    assert summary["source"].str.endswith("/validation/metrics.json").all()


@pytest.mark.parametrize("field,values", [("query_id", ["001", "003"]), ("candidate_count", [8, 9]), ("positive_count", [2, 1])])
def test_same_totals_do_not_make_different_query_scopes_comparable(
    study_root: Path, field: str, values: list
) -> None:
    run_dir = study_root / "inductive" / "tfidf_notes" / "validation"
    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    queries[field] = values
    queries.to_csv(run_dir / "queries.csv", index=False)
    _rehash_run(run_dir)

    with pytest.raises(ValueError, match="not comparable on query_scope_sha256"):
        load_validation_summary(study_root)


def test_query_scope_hash_is_invariant_to_row_order(run_dir: Path) -> None:
    original = read_validation_run(run_dir)
    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    queries.iloc[::-1].to_csv(run_dir / "queries.csv", index=False)
    _rehash_run(run_dir)

    assert read_validation_run(run_dir)["query_scope_sha256"] == original["query_scope_sha256"]


def test_declared_candidate_policies_must_match(study_root: Path) -> None:
    run_dir = study_root / "inductive" / "tfidf_notes" / "validation"
    _replace_payload_field(run_dir, "candidate_policy", {"exclude_self_identity": False, "filter_train_positives": False})

    with pytest.raises(ValueError, match="not comparable on candidate_policy"):
        load_validation_summary(study_root)


def test_protocol_fingerprints_must_match_within_comparison(study_root: Path) -> None:
    run_dir = study_root / "inductive" / "tfidf_notes" / "validation"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["protocol_manifest_sha256"] = sha256_json({"different_fixture_protocol": True})
    write_json_atomic(run_dir / "manifest.json", attach_manifest_hash(manifest))

    with pytest.raises(ValueError, match="not comparable on protocol_manifest_sha256"):
        load_validation_summary(study_root)


def test_missing_run_is_reported_explicitly(study_root: Path) -> None:
    run_dir = study_root / "inductive" / "tfidf_notes" / "validation"
    run_dir.rename(run_dir.with_name("missing_fixture_run"))

    with pytest.raises(FileNotFoundError, match="TODO: restore the local validation run"):
        load_validation_summary(study_root)


def test_run_directory_and_recorded_scope_must_agree(study_root: Path) -> None:
    run_dir = study_root / "inductive" / "tfidf_notes" / "validation"
    _replace_payload_field(run_dir, "protocol", "transductive_catalog")

    with pytest.raises(ValueError, match="metadata disagrees with its directory"):
        load_validation_summary(study_root)
