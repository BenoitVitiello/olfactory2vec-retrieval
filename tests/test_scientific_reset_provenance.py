from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from olfactory2vec.evaluation.scientific_reset_provenance import (
    assert_clean_source_tree,
    attach_manifest_hash,
    canonical_json_bytes,
    get_git_revision,
    get_source_status,
    read_and_verify_manifest,
    sha256_file,
    sha256_json,
    write_json_atomic,
)


def test_canonical_json_and_hash_ignore_mapping_order() -> None:
    left = {"b": [2, 1], "a": {"value": "é"}}
    right = {"a": {"value": "é"}, "b": [2, 1]}

    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert sha256_json(left) == sha256_json(right)
    assert sha256_json({"value": 1}) != sha256_json({"value": 2})


def test_sha256_file_changes_when_one_byte_changes(tmp_path: Path) -> None:
    path = tmp_path / "input.bin"
    path.write_bytes(b"abc")
    first = sha256_file(path)
    path.write_bytes(b"abd")

    assert sha256_file(path) != first


def test_atomic_json_write_leaves_no_partial_file(tmp_path: Path) -> None:
    destination = tmp_path / "nested/manifest.json"

    write_json_atomic(destination, {"b": 2, "a": 1})

    assert json.loads(destination.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    assert not list(destination.parent.glob(f".{destination.name}.*.tmp"))


def test_manifest_verification_rejects_modified_payload(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_json_atomic(path, attach_manifest_hash({"schema_version": "test_v1", "rows": 3}))
    assert read_and_verify_manifest(path)["rows"] == 3

    modified = json.loads(path.read_text(encoding="utf-8"))
    modified["rows"] = 4
    path.write_text(json.dumps(modified), encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        read_and_verify_manifest(path)


def test_clean_source_control_and_allowed_generated_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    tracked = repo / "tracked.txt"
    tracked.write_text("clean\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(
        repo,
        "-c",
        "user.name=Scientific Reset Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "initial",
    )

    assert get_git_revision(repo)
    assert get_source_status(repo) == []
    assert_clean_source_tree(repo)

    generated = repo / "generated/result.json"
    generated.parent.mkdir()
    generated.write_text("{}\n", encoding="utf-8")
    assert get_source_status(repo, allow_generated=("generated/**",)) == []

    tracked.write_text("dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean source tree"):
        assert_clean_source_tree(repo, allow_generated=("generated/**",))


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
