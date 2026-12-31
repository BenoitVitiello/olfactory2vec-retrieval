"""Deterministic provenance helpers for Scientific Reset v2 artifacts."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping


MANIFEST_HASH_FIELD = "manifest_sha256"


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON deterministically for hashing and durable manifests."""

    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def sha256_json(payload: Any) -> str:
    """Return the SHA-256 of the canonical JSON representation."""

    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading the complete artifact in memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def attach_manifest_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a manifest copy carrying a hash of every other field."""

    result = dict(payload)
    result.pop(MANIFEST_HASH_FIELD, None)
    result[MANIFEST_HASH_FIELD] = sha256_json(result)
    return result


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Write canonical JSON beside its destination and atomically replace it."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(canonical_json_bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def read_and_verify_manifest(path: str | Path) -> dict[str, Any]:
    """Read a self-hashed manifest and reject any post-write modification."""

    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded_hash = payload.pop(MANIFEST_HASH_FIELD, None)
    if not recorded_hash:
        raise ValueError(f"Manifest has no {MANIFEST_HASH_FIELD}: {manifest_path}")
    actual_hash = sha256_json(payload)
    if recorded_hash != actual_hash:
        raise ValueError(
            f"Manifest hash mismatch for {manifest_path}: "
            f"recorded={recorded_hash}, actual={actual_hash}"
        )
    payload[MANIFEST_HASH_FIELD] = recorded_hash
    return payload


def get_git_revision(repo: str | Path = ".") -> str:
    """Return the full Git revision for a repository."""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(repo),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def get_source_status(
    repo: str | Path = ".",
    allow_generated: Iterable[str] = (),
) -> list[str]:
    """Return tracked or untracked source changes not covered by allowed globs."""

    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=Path(repo),
        check=True,
        capture_output=True,
    )
    allowed = tuple(str(pattern) for pattern in allow_generated)
    tokens = result.stdout.split(b"\0")
    changes: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not token:
            continue
        text = token.decode("utf-8", errors="surrogateescape")
        if len(text) < 4:
            changes.append(text)
            continue
        status = text[:2]
        path = text[3:]
        paths = [path]
        if "R" in status or "C" in status:
            if index < len(tokens) and tokens[index]:
                paths.append(tokens[index].decode("utf-8", errors="surrogateescape"))
                index += 1
        if all(_matches_any(item, allowed) for item in paths):
            continue
        changes.append(f"{status} {' -> '.join(paths)}")
    return sorted(changes)


def assert_clean_source_tree(
    repo: str | Path = ".",
    allow_generated: Iterable[str] = (),
) -> None:
    """Fail canonical execution when versioned or untracked source differs."""

    changes = get_source_status(repo, allow_generated=allow_generated)
    if changes:
        preview = "\n".join(changes[:20])
        suffix = "\n..." if len(changes) > 20 else ""
        raise RuntimeError(f"Canonical run requires a clean source tree:\n{preview}{suffix}")


def collect_dependency_versions(distributions: Iterable[str]) -> dict[str, str]:
    """Resolve exact installed versions for named direct distributions."""

    versions: dict[str, str] = {}
    missing: list[str] = []
    for name in sorted(set(distributions)):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        raise RuntimeError(f"Missing direct dependencies: {', '.join(missing)}")
    return versions


def _matches_any(path: str, patterns: tuple[str, ...]) -> bool:
    normalized = path.replace(os.sep, "/")
    return any(
        fnmatch.fnmatch(normalized, pattern)
        or normalized == pattern.rstrip("/**")
        for pattern in patterns
    )
