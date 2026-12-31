"""Atomic protocol-package builder for Scientific Reset v2."""

from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

from olfactory2vec.evaluation.scientific_reset_audit import (
    assert_protocol_audit,
    audit_protocol,
)
from olfactory2vec.evaluation.scientific_reset_protocol import (
    ProtocolArtifacts,
    build_canonical_relation_table,
    build_identity_table,
    build_inductive_protocol,
    build_transductive_protocol,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    collect_dependency_versions,
    get_git_revision,
    get_source_status,
    sha256_file,
    sha256_json,
    write_json_atomic,
)


DIRECT_DEPENDENCIES = (
    "networkx",
    "numpy",
    "pandas",
    "PyYAML",
    "scikit-learn",
    "scipy",
    "torch",
)
SOURCE_PREFIXES = ("configs/", "models/", "olfactory2vec/", "scripts/", "tests/")
SOURCE_FILES = {
    "Makefile",
    "pyproject.toml",
    "requirements.txt",
    "requirements-v2.lock",
}


def load_scientific_reset_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate the v2 configuration."""

    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Scientific Reset config must be a mapping: {config_path}")
    required = {"protocol_version", "namespace", "seed", "labels", "splits", "evaluation"}
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"Scientific Reset config is missing keys: {missing}")
    if payload["protocol_version"] != "scientific_reset_v2":
        raise ValueError("protocol_version must be scientific_reset_v2")
    expected_buckets = {
        "train_buckets": [0, 79],
        "validation_buckets": [80, 89],
        "test_buckets": [90, 99],
    }
    for key, expected in expected_buckets.items():
        if list(payload["splits"].get(key, [])) != expected:
            raise ValueError(f"Canonical split policy requires {key}: {expected}")
    return payload


def load_relation_inputs(paths: Iterable[str | Path], repo_root: str | Path) -> pd.DataFrame:
    """Combine resolved relation CSVs while retaining local input provenance."""

    root = Path(repo_root).resolve()
    frames: list[pd.DataFrame] = []
    for raw_path in sorted((Path(path) for path in paths), key=lambda item: item.as_posix()):
        path = raw_path.resolve()
        frame = pd.read_csv(path)
        frame["input_file"] = _relative_path(path, root)
        frame["input_row"] = range(len(frame))
        frames.append(frame)
    if not frames:
        raise ValueError("At least one relation input is required")
    return pd.concat(frames, ignore_index=True, sort=False)


def build_protocol_package(
    *,
    config_path: str | Path,
    metadata_path: str | Path,
    relation_paths: Iterable[str | Path],
    output_root: str | Path,
    repo_root: str | Path = ".",
    allow_dirty_development: bool = False,
) -> dict[str, Any]:
    """Build both audited protocols and publish their directory atomically."""

    repo = Path(repo_root).resolve()
    config_file = Path(config_path).resolve()
    metadata_file = Path(metadata_path).resolve()
    relations_files = sorted(
        (Path(path).resolve() for path in relation_paths), key=lambda item: item.as_posix()
    )
    destination = Path(output_root).resolve()
    if destination.exists():
        raise FileExistsError(
            f"Protocol version already exists and cannot be overwritten: {destination}"
        )

    config = load_scientific_reset_config(config_file)
    source_changes = _execution_source_status(repo)
    if source_changes and not allow_dirty_development:
        preview = "\n".join(source_changes[:20])
        suffix = "\n..." if len(source_changes) > 20 else ""
        raise RuntimeError(
            "Canonical protocol generation requires a clean source tree. "
            "Use --allow-dirty-development only for non-canonical local inspection.\n"
            f"{preview}{suffix}"
        )

    metadata_frame = pd.read_csv(metadata_file)
    relation_frame = load_relation_inputs(relations_files, repo)
    identity_table = build_identity_table(metadata_frame)
    label_config = config["labels"]
    canonical_relations = build_canonical_relation_table(
        relation_frame,
        identity_table,
        positive_min_wilson=float(label_config["positive_min_wilson"]),
        negative_max_wilson=float(label_config["negative_max_wilson"]),
        negative_when_votes_no_exceeds_votes_for=bool(
            label_config["negative_when_votes_no_exceeds_votes_for"]
        ),
        require_at_least_one_negative_vote=bool(
            label_config["require_at_least_one_negative_vote"]
        ),
    )
    builders = (
        build_inductive_protocol,
        build_transductive_protocol,
    )
    artifacts = {
        builder.__name__.removeprefix("build_").removesuffix("_protocol"): builder(
            canonical_relations,
            identity_table,
            namespace=str(config["namespace"]),
            seed=int(config["seed"]),
        )
        for builder in builders
    }
    artifacts["transductive_catalog"] = artifacts.pop("transductive")
    audits = {
        protocol: audit_protocol(protocol_artifacts, identity_table)
        for protocol, protocol_artifacts in artifacts.items()
    }
    for audit in audits.values():
        assert_protocol_audit(audit)
    _assert_evaluable_splits(artifacts)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        manifests: dict[str, Any] = {}
        for protocol in ("inductive", "transductive_catalog"):
            manifests[protocol] = _write_protocol_directory(
                directory=temporary / protocol,
                artifacts=artifacts[protocol],
                audit=audits[protocol],
                identity_table=identity_table,
                config=config,
                config_file=config_file,
                metadata_file=metadata_file,
                relation_files=relations_files,
                repo=repo,
                source_changes=source_changes,
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return {
        "output_root": str(destination),
        "canonical": not source_changes,
        "protocols": manifests,
    }


def _write_protocol_directory(
    *,
    directory: Path,
    artifacts: ProtocolArtifacts,
    audit: dict[str, Any],
    identity_table: pd.DataFrame,
    config: dict[str, Any],
    config_file: Path,
    metadata_file: Path,
    relation_files: list[Path],
    repo: Path,
    source_changes: list[str],
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    frames = {
        "train.csv": artifacts.train,
        "val.csv": artifacts.val,
        "test.csv": artifacts.test,
        "catalog.csv": identity_table,
        "excluded_conflicts.csv": artifacts.excluded,
        "anchor_partitions.csv": artifacts.anchor_partitions,
    }
    for filename, frame in frames.items():
        _write_csv(directory / filename, frame)

    audit_payload = attach_manifest_hash(audit)
    write_json_atomic(directory / "audit.json", audit_payload)
    readme = _protocol_readme(artifacts.protocol, canonical=not source_changes)
    (directory / "README.md").write_text(readme, encoding="utf-8")

    output_files = [
        _file_record(directory / filename)
        for filename in (
            "train.csv",
            "val.csv",
            "test.csv",
            "catalog.csv",
            "excluded_conflicts.csv",
            "anchor_partitions.csv",
            "audit.json",
            "README.md",
        )
    ]
    manifest = attach_manifest_hash(
        {
            "schema_version": "olfactory2vec_scientific_reset_protocol_manifest_v1",
            "protocol_version": config["protocol_version"],
            "protocol": artifacts.protocol,
            "canonical": not source_changes,
            "development_only": bool(source_changes),
            "source": {
                "git_revision": get_git_revision(repo),
                "clean": not source_changes,
                "changes": source_changes,
            },
            "runtime": {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "dependencies": collect_dependency_versions(DIRECT_DEPENDENCIES),
            },
            "configuration": {
                "path": _relative_path(config_file, repo),
                "sha256": sha256_file(config_file),
                "resolved_sha256": sha256_json(config),
                "seed": int(config["seed"]),
                "namespace": str(config["namespace"]),
                "labels": config["labels"],
                "splits": config["splits"],
            },
            "inputs": {
                "metadata": _input_record(metadata_file, repo),
                "relations": [_input_record(path, repo) for path in relation_files],
            },
            "counts": audit["counts"],
            "audit_passed": bool(audit["passed"]),
            "files": output_files,
            "scope": (
                "Fragrance similarity retrieval using note-pyramid metadata and "
                "community-similarity proxy supervision."
            ),
            "limitations": config.get("limitations", []),
        }
    )
    write_json_atomic(directory / "manifest.json", manifest)
    return manifest


def _assert_evaluable_splits(artifacts: dict[str, ProtocolArtifacts]) -> None:
    failures: list[str] = []
    for protocol, protocol_artifacts in artifacts.items():
        for split_name in ("val", "test"):
            frame = getattr(protocol_artifacts, split_name)
            positives = frame.loc[
                frame.get("label_class", pd.Series(index=frame.index, dtype=str)).eq("positive")
                & frame.get("query_eligible", pd.Series(False, index=frame.index)).fillna(False)
            ]
            if positives.empty:
                failures.append(f"{protocol}:{split_name}")
    if failures:
        raise ValueError(f"Protocol splits have no evaluable positive anchors: {failures}")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def _file_record(path: Path) -> dict[str, Any]:
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _input_record(path: Path, repo: Path) -> dict[str, Any]:
    return {
        "path": _relative_path(path, repo),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _relative_path(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.name


def _execution_source_status(repo: Path) -> list[str]:
    changes = get_source_status(repo)
    selected: list[str] = []
    for change in changes:
        raw_paths = change[3:].split(" -> ") if len(change) >= 4 else [change]
        if any(
            path in SOURCE_FILES or path.startswith(SOURCE_PREFIXES)
            for path in raw_paths
        ):
            selected.append(change)
    return selected


def _protocol_readme(protocol: str, *, canonical: bool) -> str:
    status = "canonical" if canonical else "development-only (dirty source tree)"
    if protocol == "inductive":
        description = (
            "Held-out anchor identities have no incident relation in the training graph. "
            "This is the primary generalization protocol."
        )
    else:
        description = (
            "Catalog identities may be known, but undirected relation groups and their "
            "reverse directions cannot cross splits. This is a transductive catalog task."
        )
    return (
        f"# Scientific Reset v2 — {protocol}\n\n"
        f"Status: {status}.\n\n"
        f"{description}\n\n"
        "The supervision is a community-similarity proxy. The protocol has no "
        "formula-level, molecular, concentration, drydown, or sensory-panel data.\n"
    )
