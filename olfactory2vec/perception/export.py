"""Versioned export helpers for perception research runs."""

from __future__ import annotations

import json
import gzip
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.advanced_baselines import EmbeddingBundle
from olfactory2vec.advanced_export import copy_embedding_export, validate_embedding_export, write_advanced_export
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.perception.models import ModelArtifact


def export_model_version(
    output_dir: str | Path,
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    artifact: ModelArtifact,
    config: dict[str, Any],
    evaluation_metrics: dict[str, Any],
) -> Path:
    """Write one versioned embedding export and return its embeddings directory."""

    version_dir = Path(output_dir) / "versions" / artifact.name
    config_hash = _config_hash(config)
    timestamp = datetime.now(timezone.utc).isoformat()
    export_df = df.copy()
    export_df["model_version"] = artifact.name
    export_df["training_config_hash"] = config_hash
    export_df["export_timestamp_utc"] = timestamp
    export_df["evaluation_summary"] = json.dumps(evaluation_metrics, ensure_ascii=False, sort_keys=True)
    bundle = EmbeddingBundle(
        name=artifact.name,
        perfume_embeddings=artifact.perfume_embeddings,
        note_embeddings=artifact.note_embeddings,
        accord_embeddings=artifact.accord_embeddings,
        metrics={**artifact.metrics, "evaluation": evaluation_metrics},
    )
    embeddings_dir = write_advanced_export(
        run_dir=version_dir,
        df=export_df,
        vocab=vocab,
        bundle=bundle,
        config=config,
        component_summaries=[{"name": artifact.name, **artifact.metrics}],
        centrality=None,
    )
    _write_vector_jsonl(
        embeddings_dir / "perfume_embedding_vectors.jsonl.gz",
        export_df.reset_index(drop=True),
        artifact.perfume_embeddings,
        artifact.name,
        config_hash,
        timestamp,
        evaluation_metrics,
    )
    validate_embedding_export(embeddings_dir, expected_dim=artifact.perfume_embeddings.shape[1])
    return embeddings_dir


def export_best_model(
    output_dir: str | Path,
    best_version_embeddings: str | Path,
    stable_dir: str | Path | None = None,
    publish_stable: bool = False,
) -> dict[str, str]:
    """Copy the selected version to `output_dir/embeddings` and optionally stable export."""

    output_path = Path(output_dir)
    best_export = copy_embedding_export(best_version_embeddings, output_path / "embeddings")
    result = {"best_model": str(best_export)}
    if publish_stable:
        if stable_dir is None:
            raise ValueError("stable_dir is required when publish_stable=true")
        stable_export = copy_embedding_export(best_export, stable_dir)
        result["stable_export"] = str(stable_export)
    return result


def write_run_manifest(output_dir: str | Path, payload: dict[str, Any]) -> Path:
    """Write the top-level perception run manifest."""

    path = Path(output_dir) / "perception_run_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _config_hash(config: dict[str, Any]) -> str:
    serialized = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _write_vector_jsonl(
    path: Path,
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
    model_version: str,
    config_hash: str,
    timestamp: str,
    evaluation_summary: dict[str, Any],
) -> None:
    """Write production-friendly embedding records while preserving NPY export."""

    summary = json.dumps(evaluation_summary, ensure_ascii=False, sort_keys=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for idx, row in metadata.iterrows():
            record = {
                "perfume_id": str(row.get("perfume_id", "")),
                "perfume_name": str(row.get("perfume_name", "")),
                "brand": str(row.get("brand", "")),
                "embedding": embeddings[idx].astype(float).round(8).tolist(),
                "model_version": model_version,
                "training_config_hash": config_hash,
                "timestamp": timestamp,
                "evaluation_summary": summary,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
