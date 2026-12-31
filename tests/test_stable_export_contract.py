from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from olfactory2vec.advanced_export import LEGACY_REQUIRED_FILES, validate_embedding_export


REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "reports/scientific_reset_v2/stable_export_baseline.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hashes(directory: Path) -> dict[str, str]:
    return {name: _sha256(directory / name) for name in LEGACY_REQUIRED_FILES}


def test_stable_export_matches_frozen_baseline_or_valid_promotion() -> None:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    export_dir = REPO_ROOT / baseline["export_directory"]

    if not export_dir.exists():
        pytest.skip("The stable local export is intentionally not stored in Git.")

    result = validate_embedding_export(export_dir, expected_dim=baseline["counts"]["embedding_dim"])
    assert result["perfume_count"] == baseline["counts"]["perfumes"]
    assert result["note_count"] == baseline["counts"]["notes"]

    current_hashes = _hashes(export_dir)
    baseline_hashes = {
        name: record["sha256"] for name, record in baseline["files"].items()
    }
    promotion_receipt = export_dir / "promotion_receipt.json"

    if not promotion_receipt.exists():
        assert current_hashes == baseline_hashes
        return

    receipt = json.loads(promotion_receipt.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "olfactory2vec_promotion_receipt_v1"
    assert receipt["previous_files"] == baseline_hashes
    assert receipt["promoted_files"] == current_hashes
