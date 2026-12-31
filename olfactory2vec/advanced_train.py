"""Config-driven advanced training orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.advanced_baselines import (
    EmbeddingBundle,
    build_graph_svd_embeddings,
    build_ppmi_svd_embeddings,
    build_tfidf_embeddings,
    fuse_embedding_bundles,
)
from olfactory2vec.advanced_evaluate import evaluate_run
from olfactory2vec.advanced_export import copy_embedding_export, write_advanced_export
from olfactory2vec.advanced_visualize import visualize_run
from olfactory2vec.audit import audit_ml_pipeline, note_centrality
from olfactory2vec.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.embed import export_embeddings
from olfactory2vec.entities import EntityVocabulary, build_accord_metadata
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.train import TrainConfig, train_model


def train_from_config(config_path: str | Path) -> dict[str, Any]:
    """Run an advanced training job from a YAML config."""

    config_file = Path(config_path)
    config = load_config(config_file)
    run_dir = _run_dir(config, config_file)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)

    trainer = str(config.get("trainer", config.get("mode", "hybrid"))).lower()
    if trainer in {"mean", "contrastive", "transformer"}:
        result = _train_torch_model(config, run_dir, trainer)
    else:
        result = _train_hybrid_model(config, run_dir)

    if bool(config.get("publish_best", False)):
        target = Path(config.get("best_target", DEFAULT_OUTPUT_DIR / "experiments" / "best" / "embeddings"))
        result["best_export"] = str(copy_embedding_export(Path(result["run_dir"]), target))
    return result


def smoke_test(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run a fast end-to-end smoke check."""

    path = Path(config_path) if config_path else Path("ml/debug.yaml")
    result = train_from_config(path)
    export_dir = Path(result["embeddings_dir"])
    required = [
        export_dir / "perfume_embeddings.npy",
        export_dir / "note_embeddings.npy",
        export_dir / "perfume_metadata.csv",
        export_dir / "note_metadata.csv",
        export_dir / "evaluation_summary.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Smoke test did not produce required files: {missing}")
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML or JSON config."""

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if config_path.suffix.lower() == ".json":
        return json.loads(config_path.read_text(encoding="utf-8"))
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ModuleNotFoundError(
            "PyYAML is required for YAML configs. Install requirements.txt."
        ) from exc
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must contain a mapping at top level: {config_path}")
    return payload


def _train_hybrid_model(config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    data_path = Path(config.get("data_path", DEFAULT_DATA_PATH))
    seed = int(config.get("seed", 42))
    dimension = int(config.get("dimension", config.get("embedding_dim", 128)))
    min_note_freq = int(config.get("min_note_freq", config.get("min_freq", 2)))
    min_accord_freq = int(config.get("min_accord_freq", 1))

    raw_df = load_perfume_csv(data_path)
    max_rows = int(config.get("max_rows", 0) or 0)
    if max_rows > 0:
        raw_df = raw_df.head(max_rows).copy()
    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    vocab = EntityVocabulary.build(
        df,
        min_note_freq=min_note_freq,
        min_accord_freq=min_accord_freq,
    )
    if len(vocab.id_to_note) <= 1:
        raise ValueError("Vocabulary only contains <unk>. Lower min_note_freq.")

    audit_ml_pipeline(
        data_path=data_path,
        reports_dir=run_dir / "reports",
        min_note_freq=min_note_freq,
        min_accord_freq=min_accord_freq,
        top_pairs=int(config.get("top_pairs", 5000)),
        max_rows=max_rows or None,
    )
    centrality = _load_centrality(run_dir / "reports" / "note_note_cooccurrence.csv")

    model_configs = config.get("models") or [
        {"type": "tfidf", "weight": 0.2},
        {"type": "ppmi_svd", "weight": 0.45},
        {"type": "graph_svd", "weight": 0.35},
    ]
    bundles: list[EmbeddingBundle] = []
    weights: dict[str, float] = {}
    component_summaries: list[dict[str, Any]] = []
    for model_config in model_configs:
        bundle = _build_component(df, vocab, model_config, dimension=dimension, seed=seed)
        bundles.append(bundle)
        weights[bundle.name] = float(model_config.get("weight", 1.0))
        component_summaries.append({"name": bundle.name, "weight": weights[bundle.name], **bundle.metrics})

    final_name = str(config.get("final_model_name", "hybrid_fusion"))
    final_bundle = fuse_embedding_bundles(bundles, weights=weights, name=final_name)
    embeddings_dir = write_advanced_export(
        run_dir=run_dir,
        df=df,
        vocab=vocab,
        bundle=final_bundle,
        config=config,
        component_summaries=component_summaries,
        centrality=centrality,
    )
    summary, report_path = evaluate_run(
        run=run_dir,
        top_k=int(config.get("evaluation", {}).get("top_k", 10)),
        sample_perfumes=int(config.get("evaluation", {}).get("sample_perfumes", 500)),
        seed=seed,
    )
    plot_paths: list[Path] = []
    if bool(config.get("visualize", True)):
        plot_paths = visualize_run(
            run=run_dir,
            random_state=seed,
            max_points=int(config.get("visualization", {}).get("max_points", 3000)),
        )
    return {
        "run_dir": str(run_dir),
        "embeddings_dir": str(embeddings_dir),
        "evaluation_report": str(report_path),
        "plots": [str(path) for path in plot_paths],
        "summary": summary,
        "components": component_summaries,
    }


def _train_torch_model(config: dict[str, Any], run_dir: Path, trainer: str) -> dict[str, Any]:
    data_path = Path(config.get("data_path", DEFAULT_DATA_PATH))
    model_type = "transformer" if trainer == "transformer" else "mean"
    train_cfg = TrainConfig(
        data_path=data_path,
        output_dir=run_dir,
        min_freq=int(config.get("min_note_freq", config.get("min_freq", 3))),
        embedding_dim=int(config.get("embedding_dim", config.get("dimension", 128))),
        epochs=int(config.get("epochs", 8)),
        batch_size=int(config.get("batch_size", 256)),
        learning_rate=float(config.get("learning_rate", 1e-3)),
        validation_fraction=float(config.get("validation_fraction", 0.15)),
        seed=int(config.get("seed", 42)),
        device=str(config.get("device", "auto")),
        model_type=model_type,
        attention_mode=str(config.get("attention_mode", "olfactory_causal")),
        num_heads=int(config.get("num_heads", 4)),
        num_layers=int(config.get("num_layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
        early_stopping_patience=int(config.get("early_stopping_patience", 5)),
        early_stopping_min_delta=float(config.get("early_stopping_min_delta", 1e-4)),
        contrastive_weight=float(config.get("contrastive_weight", 0.0 if trainer == "transformer" else 0.2)),
        contrastive_temperature=float(config.get("contrastive_temperature", 0.1)),
    )
    _, _, _ = train_model(train_cfg)
    export_embeddings(
        data_path=data_path,
        embeddings_dir=run_dir / "embeddings",
        batch_size=int(config.get("export_batch_size", 512)),
        device=str(config.get("device", "auto")),
    )
    _augment_legacy_export(run_dir, data_path, config)
    summary, report_path = evaluate_run(
        run=run_dir,
        top_k=int(config.get("evaluation", {}).get("top_k", 10)),
        sample_perfumes=int(config.get("evaluation", {}).get("sample_perfumes", 500)),
        seed=int(config.get("seed", 42)),
    )
    plot_paths: list[Path] = []
    if bool(config.get("visualize", True)):
        plot_paths = visualize_run(run=run_dir, random_state=int(config.get("seed", 42)))
    return {
        "run_dir": str(run_dir),
        "embeddings_dir": str(run_dir / "embeddings"),
        "evaluation_report": str(report_path),
        "plots": [str(path) for path in plot_paths],
        "summary": summary,
        "components": [{"name": trainer, "weight": 1.0}],
    }


def _build_component(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    model_config: dict[str, Any],
    dimension: int,
    seed: int,
) -> EmbeddingBundle:
    model_type = str(model_config.get("type", "ppmi_svd")).lower()
    if model_type == "tfidf":
        return build_tfidf_embeddings(
            df,
            vocab,
            dimension=dimension,
            min_df=int(model_config.get("min_df", 1)),
            accord_weight=float(model_config.get("accord_weight", 0.7)),
            metadata_weight=float(model_config.get("metadata_weight", 0.15)),
            random_state=seed,
        )
    if model_type in {"ppmi", "ppmi_svd", "svd"}:
        return build_ppmi_svd_embeddings(
            df,
            vocab,
            dimension=dimension,
            accord_weight=float(model_config.get("accord_weight", 0.7)),
            smoothing=float(model_config.get("smoothing", 0.75)),
            random_state=seed,
        )
    if model_type in {"graph", "graph_svd", "node2vec", "deepwalk"}:
        return build_graph_svd_embeddings(
            df,
            vocab,
            dimension=dimension,
            walk_window=int(model_config.get("walk_window", 3)),
            accord_weight=float(model_config.get("accord_weight", 0.8)),
            brand_weight=float(model_config.get("brand_weight", 0.35)),
            gender_weight=float(model_config.get("gender_weight", 0.2)),
            random_state=seed,
        )
    raise ValueError(f"Unsupported advanced model component: {model_type}")


def _augment_legacy_export(run_dir: Path, data_path: Path, config: dict[str, Any]) -> None:
    """Add advanced metadata files around an export produced by embed.py."""

    raw_df = load_perfume_csv(data_path)
    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    vocab = EntityVocabulary.build(
        df,
        min_note_freq=int(config.get("min_note_freq", config.get("min_freq", 3))),
        min_accord_freq=int(config.get("min_accord_freq", 1)),
    )
    embeddings_dir = run_dir / "embeddings"
    note_embeddings = np.load(embeddings_dir / "note_embeddings.npy").astype(np.float32)
    dimension = int(note_embeddings.shape[1])
    accord_metadata = build_accord_metadata(df, vocab)
    accord_embeddings = np.zeros((len(accord_metadata), dimension), dtype=np.float32)
    np.save(embeddings_dir / "accord_embeddings.npy", accord_embeddings)
    accord_metadata.to_csv(embeddings_dir / "accord_metadata.csv", index=False)
    accord_metadata.to_json(
        embeddings_dir / "accord_metadata.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )
    perfume_metadata = pd.read_csv(embeddings_dir / "perfume_metadata.csv")
    note_metadata = pd.read_csv(embeddings_dir / "note_metadata.csv")
    perfume_metadata.to_json(
        embeddings_dir / "perfume_metadata.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )
    note_metadata.to_json(
        embeddings_dir / "note_metadata.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )
    vocab.save(embeddings_dir / "entity_vocabulary.json")
    (embeddings_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (embeddings_dir / "components.json").write_text(
        json.dumps({"final_model": config.get("trainer", "torch"), "components": []}, indent=2),
        encoding="utf-8",
    )


def _run_dir(config: dict[str, Any], config_file: Path) -> Path:
    if config.get("run_dir"):
        return Path(config["run_dir"])
    output_root = Path(config.get("output_root", DEFAULT_OUTPUT_DIR / "experiments"))
    experiment_name = str(config.get("experiment_name", config_file.stem))
    return output_root / experiment_name


def _load_centrality(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    return note_centrality(frame)
