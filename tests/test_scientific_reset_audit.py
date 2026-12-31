from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml

from olfactory2vec.evaluation.scientific_reset_audit import (
    assert_protocol_audit,
    audit_protocol,
)
from olfactory2vec.evaluation.scientific_reset_builder import build_protocol_package
from olfactory2vec.evaluation.scientific_reset_protocol import (
    ProtocolArtifacts,
    build_canonical_relation_table,
    build_identity_table,
    build_inductive_protocol,
    build_transductive_protocol,
    stable_bucket,
)
from olfactory2vec.evaluation.scientific_reset_provenance import read_and_verify_manifest


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.DataFrame(
        [
            {"perfume_id": f"p{index}", "perfume_name": f"Perfume {index}", "brand": f"Brand {index}"}
            for index in range(12)
        ]
    )
    rows: list[dict[str, object]] = []
    for index in range(11):
        rows.append(
            {
                "source_idx": index,
                "target_idx": index + 1,
                "source_id": f"p{index}",
                "target_id": f"p{index + 1}",
                "wilson_score": 0.70,
                "votes_for": 7,
                "votes_no": 1,
            }
        )
    identities = build_identity_table(metadata)
    return identities, build_canonical_relation_table(pd.DataFrame(rows), identities)


@pytest.mark.parametrize("protocol_name", ["inductive", "transductive_catalog"])
def test_generated_protocols_pass_every_blocking_audit(protocol_name: str) -> None:
    identities, canonical = _fixture()
    artifacts = (
        build_inductive_protocol(canonical, identities, seed=42)
        if protocol_name == "inductive"
        else build_transductive_protocol(canonical, identities, seed=42)
    )

    audit = audit_protocol(artifacts, identities)

    assert_protocol_audit(audit)
    assert audit["passed"] is True
    assert all(check["count"] == 0 for check in audit["blocking_checks"])


def test_audit_distinguishes_identity_anchors_from_perfume_queries() -> None:
    identities, canonical = _fixture()
    artifacts = build_transductive_protocol(canonical, identities, seed=42)
    split_name = next(
        name for name in ("train", "val", "test") if not getattr(artifacts, name).empty
    )
    frame = getattr(artifacts, split_name).copy()
    positive_index = frame.index[frame["label_class"].eq("positive")][0]
    duplicate = frame.loc[[positive_index]].copy()
    duplicate["source_id"] = "alternate-perfume-row"
    duplicated_artifacts = ProtocolArtifacts(
        protocol=artifacts.protocol,
        train=pd.concat([artifacts.train, duplicate], ignore_index=True)
        if split_name == "train"
        else artifacts.train,
        val=pd.concat([artifacts.val, duplicate], ignore_index=True)
        if split_name == "val"
        else artifacts.val,
        test=pd.concat([artifacts.test, duplicate], ignore_index=True)
        if split_name == "test"
        else artifacts.test,
        excluded=artifacts.excluded,
        anchor_partitions=artifacts.anchor_partitions,
    )

    audit = audit_protocol(duplicated_artifacts, identities)

    counts = audit["counts"]
    assert counts["evaluable_positive_queries"][split_name] == (
        counts["evaluable_positive_anchors"][split_name] + 1
    )


def test_audit_rejects_relation_overlap() -> None:
    identities, canonical = _fixture()
    artifacts = build_transductive_protocol(canonical, identities, seed=42)
    nonempty_name = next(
        name for name in ("train", "val", "test") if not getattr(artifacts, name).empty
    )
    duplicated = getattr(artifacts, nonempty_name).iloc[[0]].copy()
    broken = ProtocolArtifacts(
        protocol=artifacts.protocol,
        train=pd.concat([artifacts.train, duplicated], ignore_index=True),
        val=pd.concat([artifacts.val, duplicated], ignore_index=True),
        test=artifacts.test,
        excluded=artifacts.excluded,
        anchor_partitions=artifacts.anchor_partitions,
    )

    audit = audit_protocol(broken, identities)

    with pytest.raises(AssertionError, match="relation_split_overlap"):
        assert_protocol_audit(audit)


def test_atomic_builder_writes_reproducible_self_hashed_protocols(tmp_path: Path) -> None:
    metadata, relations = _builder_fixture()
    metadata_path = tmp_path / "metadata.csv"
    metadata.to_csv(metadata_path, index=False)
    relation_paths: list[Path] = []
    for split_name, frame in zip(
        ("train", "val", "test"),
        (relations.iloc[:100], relations.iloc[100:200], relations.iloc[200:]),
        strict=True,
    ):
        path = tmp_path / f"reminds_me_{split_name}.csv"
        frame.to_csv(path, index=False)
        relation_paths.append(path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        (Path(__file__).resolve().parents[1] / "configs/scientific_reset_v2.yaml").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )

    first = tmp_path / "protocols-a"
    second = tmp_path / "protocols-b"
    common = {
        "config_path": config_path,
        "metadata_path": metadata_path,
        "relation_paths": relation_paths,
        "repo_root": Path(__file__).resolve().parents[1],
        "allow_dirty_development": True,
    }
    build_protocol_package(output_root=first, **common)
    build_protocol_package(output_root=second, **common)

    for protocol in ("inductive", "transductive_catalog"):
        manifest = read_and_verify_manifest(first / protocol / "manifest.json")
        audit = read_and_verify_manifest(first / protocol / "audit.json")
        assert manifest["canonical"] is (not bool(manifest["source"]["changes"]))
        assert manifest["development_only"] is bool(manifest["source"]["changes"])
        assert manifest["audit_passed"] is True
        assert audit["passed"] is True
        assert (first / protocol / "train.csv").read_bytes() == (
            second / protocol / "train.csv"
        ).read_bytes()
        assert (first / protocol / "manifest.json").read_bytes() == (
            second / protocol / "manifest.json"
        ).read_bytes()

    with pytest.raises(FileExistsError, match="cannot be overwritten"):
        build_protocol_package(output_root=first, **common)


def test_builder_rejects_dirty_source_without_development_flag(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    tracked = repo / "scripts/example.py"
    tracked.parent.mkdir()
    tracked.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "scripts/example.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Scientific Reset Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "initial",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    tracked.write_text("dirty\n", encoding="utf-8")
    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/scientific_reset_v2.yaml").read_text(
            encoding="utf-8"
        )
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    metadata, relations = _builder_fixture()
    metadata_path = tmp_path / "metadata.csv"
    relations_path = tmp_path / "relations.csv"
    metadata.to_csv(metadata_path, index=False)
    relations.to_csv(relations_path, index=False)

    with pytest.raises(RuntimeError, match="clean source tree"):
        build_protocol_package(
            config_path=config_path,
            metadata_path=metadata_path,
            relation_paths=[relations_path],
            output_root=tmp_path / "blocked",
            repo_root=repo,
        )


def _builder_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.DataFrame(
        [
            {"perfume_id": f"p{index}", "perfume_name": f"Perfume {index}", "brand": "Fixture"}
            for index in range(301)
        ]
    )
    rows = pd.DataFrame(
        [
            {
                "source_idx": index,
                "target_idx": 300,
                "source_id": f"p{index}",
                "target_id": "p300",
                "wilson_score": 0.75,
                "votes_for": 8,
                "votes_no": 1,
                "total_votes": 9,
                "edge_weight": 2.0,
            }
            for index in range(300)
        ]
    )
    anchor_splits = {
        "train" if stable_bucket("scientific_reset_v2", f"identity:p{index}", 42) <= 79 else
        "val" if stable_bucket("scientific_reset_v2", f"identity:p{index}", 42) <= 89 else
        "test"
        for index in range(300)
    }
    assert anchor_splits == {"train", "val", "test"}
    return metadata, rows
