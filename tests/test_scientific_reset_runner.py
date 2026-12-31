from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    read_and_verify_manifest,
    sha256_file,
    sha256_json,
    write_json_atomic,
)
from olfactory2vec.evaluation.scientific_reset_runner import (
    load_validation_inputs,
    run_reference_validations,
)


def _write_protocol(root: Path, protocol: str = "transductive_catalog") -> Path:
    directory = root / protocol
    directory.mkdir(parents=True)
    catalog = pd.DataFrame(
        {
            "perfume_id": ["q", "p", "train-positive", "other"],
            "metadata_index": [0, 1, 2, 3],
            "identity_group_id": ["iq", "ip", "it", "io"],
            "perfume_name": ["Query", "Positive", "Seen", "Other"],
            "brand": ["A", "A", "B", "C"],
            "gender": ["u", "u", "m", "f"],
            "year": [2020, 2021, 2010, 2000],
            "rating_value": [4.0, 4.2, 3.0, 2.0],
            "rating_count": [10, 20, 5, 1],
            "top_notes": ["bergamot", "bergamot", "rose", "leather"],
            "heart_notes": ["rose", "rose", "iris", "tobacco"],
            "base_notes": ["musk", "musk", "wood", "amber"],
            "mainaccord1": ["floral", "floral", "woody", "warm spicy"],
        }
    )
    train = pd.DataFrame(
        {
            "source_id": ["q"],
            "target_id": ["train-positive"],
            "label_class": ["positive"],
            "edge_weight": [0.8],
            "query_eligible": [True],
        }
    )
    validation = pd.DataFrame(
        {
            "source_id": ["q"],
            "target_id": ["p"],
            "label_class": ["positive"],
            "edge_weight": [0.9],
            "query_eligible": [True],
        }
    )
    catalog.to_csv(directory / "catalog.csv", index=False)
    train.to_csv(directory / "train.csv", index=False)
    validation.to_csv(directory / "val.csv", index=False)
    audit = attach_manifest_hash(
        {
            "schema_version": "test_audit_v1",
            "protocol": protocol,
            "passed": True,
        }
    )
    write_json_atomic(directory / "audit.json", audit)
    (directory / "test.csv").write_text("must_not_be_read\n", encoding="utf-8")
    files = []
    for name in ("catalog.csv", "train.csv", "val.csv", "audit.json", "test.csv"):
        path = directory / name
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = attach_manifest_hash(
        {
            "schema_version": "test_protocol_v1",
            "protocol_version": "scientific_reset_v2",
            "protocol": protocol,
            "canonical": False,
            "development_only": True,
            "audit_passed": True,
            "files": files,
        }
    )
    write_json_atomic(directory / "manifest.json", manifest)
    return directory


def _write_config(path: Path, protocol_root: Path, output_root: Path, embeddings: Path) -> None:
    payload = {
        "protocol_version": "scientific_reset_v2",
        "seed": 42,
        "outputs": {
            "protocol_root": str(protocol_root),
            "experiment_root": str(output_root),
            "stable_export": str(embeddings),
        },
        "evaluation": {
            "hit_k": [1, 2],
            "recall_k": [1, 2],
            "ndcg_k": [2],
        },
        "reference_systems": {
            "tfidf_notes": {"eligible_for_selection": True},
            "metadata_composite": {"eligible_for_selection": True},
            "legacy_contaminated_control": {"eligible_for_selection": False},
        },
        "limitations": ["no_sensory_panel_ground_truth"],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    for manifest_path in protocol_root.glob("*/manifest.json"):
        manifest = read_and_verify_manifest(manifest_path)
        manifest["configuration"] = {"resolved_sha256": sha256_json(payload)}
        write_json_atomic(manifest_path, attach_manifest_hash(manifest))


def test_load_validation_inputs_ignores_test_file_integrity(tmp_path: Path) -> None:
    protocol_dir = _write_protocol(tmp_path / "protocols")
    (protocol_dir / "test.csv").write_text("changed after manifest\n", encoding="utf-8")
    loaded = load_validation_inputs(protocol_dir)
    assert loaded.protocol == "transductive_catalog"
    assert {record["name"] for record in loaded.verified_files} == {
        "catalog.csv",
        "train.csv",
        "val.csv",
        "audit.json",
    }


def test_reference_runner_writes_deterministic_validation_outputs(tmp_path: Path) -> None:
    protocol_root = tmp_path / "protocols"
    _write_protocol(protocol_root)
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    np.save(
        embeddings / "perfume_embeddings.npy",
        np.asarray([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32),
    )
    config = tmp_path / "config.yaml"
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    _write_config(config, protocol_root, first_root, embeddings)
    systems = ("tfidf_notes", "metadata_composite", "legacy_contaminated_control")

    first = run_reference_validations(config, "transductive_catalog", systems)
    second = run_reference_validations(
        config,
        "transductive_catalog",
        systems,
        output_root=second_root,
    )

    assert len(first) == len(second) == 3
    for system in systems:
        first_dir = first_root / "transductive_catalog" / system / "validation"
        second_dir = second_root / "transductive_catalog" / system / "validation"
        assert (first_dir / "metrics.json").read_bytes() == (second_dir / "metrics.json").read_bytes()
        assert (first_dir / "queries.csv").read_bytes() == (second_dir / "queries.csv").read_bytes()
        first_manifest = read_and_verify_manifest(first_dir / "manifest.json")
        second_manifest = read_and_verify_manifest(second_dir / "manifest.json")
        assert first_manifest == second_manifest
        assert first_manifest["test_split_read"] is False

    legacy_manifest = json.loads(
        (first_root / "transductive_catalog/legacy_contaminated_control/validation/manifest.json")
        .read_text(encoding="utf-8")
    )
    assert legacy_manifest["system"]["eligible_for_selection"] is False
    assert legacy_manifest["system"]["diagnostic_only"] is True
    assert legacy_manifest["system"]["leakage_status"] == "contaminated_legacy"


def test_reference_runner_refuses_test_stage_before_reading_inputs(tmp_path: Path) -> None:
    missing_config = tmp_path / "does-not-exist.yaml"
    with pytest.raises(ValueError, match="final test split remains locked"):
        run_reference_validations(
            missing_config,
            "inductive",
            ["tfidf_notes"],
            stage="test",
        )


def test_reference_runner_refuses_to_overwrite(tmp_path: Path) -> None:
    protocol_root = tmp_path / "protocols"
    _write_protocol(protocol_root, protocol="inductive")
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    config = tmp_path / "config.yaml"
    output_root = tmp_path / "outputs"
    _write_config(config, protocol_root, output_root, embeddings)
    run_reference_validations(config, "inductive", ["tfidf_notes"])
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_reference_validations(config, "inductive", ["tfidf_notes"])


def test_reference_runner_rejects_protocol_configuration_mismatch(tmp_path: Path) -> None:
    protocol_root = tmp_path / "protocols"
    _write_protocol(protocol_root, protocol="inductive")
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    config = tmp_path / "config.yaml"
    _write_config(config, protocol_root, tmp_path / "outputs", embeddings)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["seed"] = 7
    config.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="configuration fingerprint mismatch"):
        run_reference_validations(config, "inductive", ["tfidf_notes"])
