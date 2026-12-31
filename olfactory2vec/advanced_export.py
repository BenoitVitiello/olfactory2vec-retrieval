"""Advanced export format while preserving legacy web compatibility."""

from __future__ import annotations

import json
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from olfactory2vec.entities import (
    EntityVocabulary,
    build_accord_metadata,
    build_note_metadata,
    build_perfume_metadata,
)

if TYPE_CHECKING:
    from olfactory2vec.advanced_baselines import EmbeddingBundle


LEGACY_REQUIRED_FILES = (
    "perfume_embeddings.npy",
    "note_embeddings.npy",
    "perfume_metadata.csv",
    "note_metadata.csv",
)


def write_advanced_export(
    run_dir: str | Path,
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    bundle: EmbeddingBundle,
    config: dict[str, Any],
    component_summaries: list[dict[str, Any]],
    centrality: dict[str, float] | None = None,
) -> Path:
    """Write a complete embedding export and return the embeddings directory."""

    run_path = Path(run_dir)
    embeddings_dir = run_path / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    perfume_metadata = build_perfume_metadata(df, vocab)
    note_metadata = build_note_metadata(df, vocab, centrality=centrality)
    accord_metadata = build_accord_metadata(df, vocab)

    np.save(embeddings_dir / "perfume_embeddings.npy", bundle.perfume_embeddings.astype(np.float32))
    np.save(embeddings_dir / "note_embeddings.npy", bundle.note_embeddings.astype(np.float32))
    if bundle.accord_embeddings.size:
        np.save(embeddings_dir / "accord_embeddings.npy", bundle.accord_embeddings.astype(np.float32))
    else:
        np.save(
            embeddings_dir / "accord_embeddings.npy",
            np.empty((0, bundle.perfume_embeddings.shape[1]), dtype=np.float32),
        )

    perfume_metadata.to_csv(embeddings_dir / "perfume_metadata.csv", index=False)
    note_metadata.to_csv(embeddings_dir / "note_metadata.csv", index=False)
    accord_metadata.to_csv(embeddings_dir / "accord_metadata.csv", index=False)

    _write_json_records(embeddings_dir / "perfume_metadata.json", perfume_metadata)
    _write_json_records(embeddings_dir / "note_metadata.json", note_metadata)
    _write_json_records(embeddings_dir / "accord_metadata.json", accord_metadata)
    vocab.save(embeddings_dir / "entity_vocabulary.json")
    _write_note_vocab_compat(embeddings_dir / "vocab.json", vocab)
    _write_json(embeddings_dir / "config.json", config)
    _write_json(
        embeddings_dir / "components.json",
        {
            "final_model": bundle.name,
            "final_metrics": bundle.metrics,
            "components": component_summaries,
        },
    )
    write_export_manifest(
        embeddings_dir,
        extra={
            "model_name": bundle.name,
            "metrics": bundle.metrics,
            "component_count": len(component_summaries),
        },
    )
    return embeddings_dir


def copy_embedding_export(run: str | Path, target: str | Path) -> Path:
    """Copy one run's embeddings directory to a target export directory."""

    run_path = Path(run)
    source = run_path / "embeddings" if (run_path / "embeddings").exists() else run_path
    validate_embedding_export(source)

    target_path = Path(target)
    if target_path.exists():
        shutil.rmtree(target_path)
    target_path.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, target_path / item.name)
    validate_embedding_export(target_path)
    write_export_manifest(target_path)
    return target_path


def validate_embedding_export(path: str | Path, expected_dim: int | None = None) -> dict[str, Any]:
    """Validate the stable export consumed by the web app."""

    directory = Path(path)
    if (directory / "embeddings").exists():
        directory = directory / "embeddings"
    if not directory.exists():
        raise FileNotFoundError(f"Embedding export not found: {directory}")

    missing = [name for name in LEGACY_REQUIRED_FILES if not (directory / name).exists()]
    if missing:
        raise ValueError(f"Missing required embedding export files in {directory}: {missing}")

    perfume_embeddings = np.load(directory / "perfume_embeddings.npy").astype(np.float32)
    note_embeddings = np.load(directory / "note_embeddings.npy").astype(np.float32)
    perfume_metadata = pd.read_csv(directory / "perfume_metadata.csv")
    note_metadata = pd.read_csv(directory / "note_metadata.csv")

    if perfume_embeddings.ndim != 2 or note_embeddings.ndim != 2:
        raise ValueError("Embedding arrays must be two-dimensional")
    if perfume_embeddings.shape[1] != note_embeddings.shape[1]:
        raise ValueError(
            "Perfume and note embedding dimensions differ: "
            f"{perfume_embeddings.shape[1]} != {note_embeddings.shape[1]}"
        )
    if expected_dim is not None and perfume_embeddings.shape[1] != int(expected_dim):
        raise ValueError(
            f"Embedding dimension is {perfume_embeddings.shape[1]}, expected {int(expected_dim)}"
        )
    if perfume_embeddings.shape[0] != len(perfume_metadata):
        raise ValueError(
            "perfume_embeddings.npy rows do not match perfume_metadata.csv rows: "
            f"{perfume_embeddings.shape[0]} != {len(perfume_metadata)}"
        )
    if note_embeddings.shape[0] != len(note_metadata):
        raise ValueError(
            "note_embeddings.npy rows do not match note_metadata.csv rows: "
            f"{note_embeddings.shape[0]} != {len(note_metadata)}"
        )
    if not np.isfinite(perfume_embeddings).all() or not np.isfinite(note_embeddings).all():
        raise ValueError("Embedding arrays contain NaN or infinite values")
    if perfume_embeddings.shape[0] and np.any(np.linalg.norm(perfume_embeddings, axis=1) <= 0):
        raise ValueError("perfume_embeddings.npy contains zero vectors")
    if note_embeddings.shape[0] and np.any(np.linalg.norm(note_embeddings, axis=1) <= 0):
        raise ValueError("note_embeddings.npy contains zero vectors")

    required_perfume_columns = {"perfume_id", "perfume_name", "brand"}
    missing_perfume_columns = sorted(required_perfume_columns.difference(perfume_metadata.columns))
    if missing_perfume_columns:
        raise ValueError(f"perfume_metadata.csv is missing columns: {missing_perfume_columns}")
    if perfume_metadata["perfume_id"].astype(str).duplicated().any():
        raise ValueError("perfume_metadata.csv contains duplicate perfume_id values")

    required_note_columns = {"note_id", "note", "frequency"}
    missing_note_columns = sorted(required_note_columns.difference(note_metadata.columns))
    if missing_note_columns:
        raise ValueError(f"note_metadata.csv is missing columns: {missing_note_columns}")
    if note_metadata["note_id"].duplicated().any():
        raise ValueError("note_metadata.csv contains duplicate note_id values")
    if note_metadata["note"].astype(str).duplicated().any():
        raise ValueError("note_metadata.csv contains duplicate note values")

    return {
        "embeddings_dir": str(directory),
        "perfume_count": int(perfume_embeddings.shape[0]),
        "note_count": int(note_embeddings.shape[0]),
        "embedding_dim": int(perfume_embeddings.shape[1]),
    }


def write_export_manifest(
    path: str | Path,
    expected_dim: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a small manifest next to the stable web export files."""

    result = validate_embedding_export(path, expected_dim=expected_dim)
    directory = Path(result["embeddings_dir"])
    required_files = list(LEGACY_REQUIRED_FILES)
    optional_files = sorted(
        item.name
        for item in directory.iterdir()
        if item.is_file() and item.name not in required_files and item.name != "export_manifest.json"
    )
    payload: dict[str, Any] = {
        "schema_version": "olfactory2vec_export_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "embeddings_dir": str(directory),
        "consumer_env_var": "OLFACTORY2VEC_EMBEDDINGS_DIR",
        "contract": {
            "required_files": required_files,
            "stable": True,
        },
        "counts": {
            "perfumes": result["perfume_count"],
            "notes": result["note_count"],
            "embedding_dim": result["embedding_dim"],
        },
        "files": [_file_manifest(directory / name) for name in required_files],
        "optional_files": optional_files,
        "model_scope": (
            "Structured fragrance embeddings from note-pyramid representation and "
            "proxy perceptual supervision."
        ),
        "limitations": [
            "No formula-level data.",
            "No molecular data.",
            "No concentration data.",
            "No drydown time-series data.",
            "No sensory-panel ground truth.",
            "Community-similarity labels can be noisy and popularity-biased.",
        ],
    }
    if extra:
        payload["extra"] = extra

    manifest_path = directory / "export_manifest.json"
    _write_json(manifest_path, payload)
    return manifest_path


def is_advanced_export(path: str | Path) -> bool:
    directory = Path(path)
    return directory.exists() and all((directory / name).exists() for name in LEGACY_REQUIRED_FILES)


def load_advanced_export(path: str | Path) -> dict[str, Any]:
    """Load advanced or legacy-compatible embedding artifacts."""

    directory = Path(path)
    if (directory / "embeddings").exists():
        directory = directory / "embeddings"
    missing = [name for name in LEGACY_REQUIRED_FILES if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing embedding export files in {directory}: {missing}")

    payload: dict[str, Any] = {
        "embeddings_dir": directory,
        "perfume_embeddings": _l2_normalize(np.load(directory / "perfume_embeddings.npy").astype(np.float32)),
        "note_embeddings": _l2_normalize(np.load(directory / "note_embeddings.npy").astype(np.float32)),
        "perfume_metadata": pd.read_csv(directory / "perfume_metadata.csv"),
        "note_metadata": pd.read_csv(directory / "note_metadata.csv"),
    }
    accord_path = directory / "accord_embeddings.npy"
    accord_meta_path = directory / "accord_metadata.csv"
    if accord_path.exists() and accord_meta_path.exists():
        payload["accord_embeddings"] = _l2_normalize(np.load(accord_path).astype(np.float32))
        payload["accord_metadata"] = pd.read_csv(accord_meta_path)
    else:
        payload["accord_embeddings"] = np.empty((0, payload["note_embeddings"].shape[1]), dtype=np.float32)
        payload["accord_metadata"] = pd.DataFrame(columns=["accord_id", "accord", "frequency"])
    return payload


def _write_json_records(path: Path, frame: pd.DataFrame) -> None:
    records = json.loads(frame.to_json(orient="records", force_ascii=False))
    _write_json(path, records)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _file_manifest(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _write_note_vocab_compat(path: Path, vocab: EntityVocabulary) -> None:
    payload = {
        "note_to_id": vocab.note_to_id,
        "id_to_note": vocab.id_to_note,
        "frequencies": vocab.note_frequencies,
        "min_freq": vocab.min_note_freq,
        "unk_token": "<unk>",
        "layer_ids": vocab.layer_ids,
    }
    _write_json(path, payload)


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, eps)).astype(np.float32)
