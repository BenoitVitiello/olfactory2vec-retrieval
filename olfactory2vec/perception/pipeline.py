"""End-to-end perception-oriented research pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, DEFAULT_OUTPUT_DIR
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.evaluation.split_user_pairs import assign_splits
from olfactory2vec.perception.diagnostics import retrieval_diagnostics, stress_test_report
from olfactory2vec.perception.graph_learning import (
    analyze_similarity_graph,
    downweight_hub_edges,
    random_walk_positive_pairs,
)
from olfactory2vec.perception.leakage import run_anti_leakage_checks
from olfactory2vec.perception.negative_sampling import build_hard_negatives
from olfactory2vec.perception.data_audit import ResearchData, load_research_data, write_schema_audit
from olfactory2vec.perception.evaluation import evaluate_embeddings, nearest_neighbor_examples
from olfactory2vec.perception.export import export_best_model, export_model_version, write_run_manifest
from olfactory2vec.perception.features import build_feature_blocks
from olfactory2vec.perception.models import ModelArtifact, build_candidate_embeddings
from olfactory2vec.perception.pretraining import run_self_supervised_pretraining
from olfactory2vec.perception.similarity_dataset import SimilarityDataset, build_similarity_dataset


LOGGER = logging.getLogger(__name__)


def run_perception_research(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run a complete local perception-model benchmark and export pipeline."""

    config = load_pipeline_config(config_path)
    logging.basicConfig(level=str(config.get("logging", {}).get("level", "INFO")).upper())
    seed = int(config.get("seed", 42))
    np.random.seed(seed)

    output_dir = Path(
        config.get("output_dir")
        or config.get("export", {}).get("output_dir")
        or DEFAULT_OUTPUT_DIR / "experiments" / "perception_research"
    )
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config.get("data", {})
    data = load_research_data(
        perfume_csv=data_cfg.get("perfume_csv"),
        reminds_me_path=data_cfg.get("reminds_me_jsonl") or data_cfg.get("reminds_me_path"),
        augment_from_reminds_me=bool(data_cfg.get("augment_from_reminds_me", True)),
        max_rows=int(data_cfg.get("max_rows", 0) or 0),
    )
    similarity = _load_similarity_dataset(data, config)
    graph_dir = output_dir / "graph_diagnostics"
    graph_stats = analyze_similarity_graph(similarity.edges, len(data.df), output_dir=graph_dir)
    if bool(config.get("graph_training", {}).get("downweight_hubs", False)):
        similarity = SimilarityDataset(
            edges=downweight_hub_edges(
                similarity.edges,
                len(data.df),
                strength=float(config.get("graph_training", {}).get("hub_downweight_strength", 0.5)),
            ),
            positives=similarity.positives,
            unresolved=similarity.unresolved,
            stats=similarity.stats,
        )
    edges = similarity.edges
    split_edges = _split_edges(edges, config)
    _write_splits(split_edges, output_dir / "splits")
    _write_similarity_dataset(similarity, split_edges, output_dir / "similarity_dataset")
    audit_summary = write_schema_audit(data, reports_dir, edges=edges)

    vocab = EntityVocabulary.build(
        data.df,
        min_note_freq=int(config.get("features", {}).get("min_note_freq", 2)),
        min_accord_freq=int(config.get("features", {}).get("min_accord_freq", 1)),
    )
    blocks = build_feature_blocks(
        data.df,
        max_text_features=int(config.get("features", {}).get("max_text_features", 4096)),
        include_metadata=bool(config.get("features", {}).get("include_metadata", True)),
    )
    pretraining_result = run_self_supervised_pretraining(
        data.df,
        blocks,
        {**config.get("self_supervised", {}), "seed": seed, "embedding_dim": int(config.get("models", {}).get("dimension", 128))},
        output_dir / "pretraining",
    )
    if pretraining_result.get("checkpoint"):
        config.setdefault("metric_training", {})["pretrained_checkpoint"] = pretraining_result["checkpoint"]
    split_positives = _split_positives(similarity.positives, split_edges)
    train_positives = split_positives.loc[split_positives["split"] == "train"].copy() if not split_positives.empty else pd.DataFrame()
    random_walk_positives = pd.DataFrame()
    if bool(config.get("graph_training", {}).get("use_random_walk_positives", False)):
        random_walk_positives = random_walk_positive_pairs(
            data.df,
            split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame(),
            train_positives,
            num_nodes=len(data.df),
            top_k=int(config.get("graph_training", {}).get("random_walk_top_k", 4)),
            walk_steps=int(config.get("graph_training", {}).get("random_walk_steps", 3)),
            restart_prob=float(config.get("graph_training", {}).get("restart_prob", 0.35)),
        )
        if not random_walk_positives.empty:
            random_walk_positives["split"] = "train"
            train_positives = pd.concat([train_positives, random_walk_positives], ignore_index=True, sort=False)
    _write_random_walk_positives(random_walk_positives, output_dir / "graph_diagnostics")
    negative_result = build_hard_negatives(
        data.df,
        train_positives,
        blocks,
        strategies=config.get("negative_sampling", {}).get(
            "strategies",
            [
                "random",
                "same_brand",
                "same_gender",
                "note_overlap",
                "accord_overlap",
                "popularity_matched",
                "metadata_similar",
            ],
        ),
        negatives_per_positive=int(config.get("negative_sampling", {}).get("negatives_per_positive", 1)),
        seed=seed,
    )
    _write_negative_artifacts(negative_result.negatives, negative_result.summary, output_dir / "negative_sampling")
    artifacts = build_candidate_embeddings(
        df=data.df,
        vocab=vocab,
        blocks=blocks,
        train_edges=split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame(),
        train_positives=train_positives,
        train_negatives=negative_result.negatives,
        config=config,
        run_dir=output_dir,
    )

    comparison, rank_tables = _evaluate_artifacts(artifacts, split_edges, config)
    comparison_path = reports_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    _write_rank_tables(rank_tables, reports_dir)
    leakage = run_anti_leakage_checks(
        data.df,
        split_edges,
        split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame(),
    )
    leakage_path = reports_dir / "anti_leakage_checks.csv"
    leakage.to_csv(leakage_path, index=False)
    ablation = _shortcut_ablation_table(data.df, artifacts, top_k=int(config.get("evaluation", {}).get("shortcut_top_k", 10)))
    ablation_path = reports_dir / "shortcut_ablation.csv"
    ablation.to_csv(ablation_path, index=False)

    best_name = _select_best_model(comparison, artifacts, config)
    version_exports: dict[str, str] = {}
    export_cfg = config.get("export", {})
    if bool(export_cfg.get("export_all_versions", True)):
        for name, artifact in artifacts.items():
            metrics = _metrics_for_model(comparison, name)
            version_exports[name] = str(
                export_model_version(
                    output_dir=output_dir,
                    df=data.df,
                    vocab=vocab,
                    artifact=artifact,
                    config=config,
                    evaluation_metrics=metrics,
                )
            )
    else:
        artifact = artifacts[best_name]
        version_exports[best_name] = str(
            export_model_version(
                output_dir=output_dir,
                df=data.df,
                vocab=vocab,
                artifact=artifact,
                config=config,
                evaluation_metrics=_metrics_for_model(comparison, best_name),
            )
        )

    publish_stable = bool(export_cfg.get("publish_stable", False))
    stable_dir = Path(export_cfg.get("stable_dir", DEFAULT_EMBEDDINGS_DIR))
    if publish_stable and _has_blocking_publish_todo(data, audit_summary, export_cfg):
        raise RuntimeError(
            "Refusing to publish stable export because this run used incomplete local community data. "
            "Set export.allow_partial_graph_publish=true to override."
        )
    export_result = export_best_model(
        output_dir=output_dir,
        best_version_embeddings=version_exports[best_name],
        stable_dir=stable_dir,
        publish_stable=publish_stable,
    )

    qualitative = nearest_neighbor_examples(
        data.df,
        {name: artifact.perfume_embeddings for name, artifact in artifacts.items()},
        split_edges.loc[split_edges["split"] == "test"].copy() if not split_edges.empty else pd.DataFrame(),
        max_sources=int(config.get("evaluation", {}).get("qualitative_sources", 8)),
        top_k=int(config.get("evaluation", {}).get("qualitative_top_k", 8)),
    )
    qualitative_path = reports_dir / "nearest_neighbor_examples.csv"
    qualitative.to_csv(qualitative_path, index=False)
    selected_rank_key = f"{best_name}_test"
    stress = stress_test_report(
        data.df,
        rank_tables.get(selected_rank_key, pd.DataFrame()),
        split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame(),
    )
    stress_path = reports_dir / "stress_test_report.csv"
    stress.to_csv(stress_path, index=False)
    retrieval_diag = retrieval_diagnostics(
        data.df,
        artifacts[best_name].perfume_embeddings,
        split_edges,
        split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame(),
        top_k=int(config.get("evaluation", {}).get("diagnostic_top_k", 10)),
        max_sources=int(config.get("evaluation", {}).get("diagnostic_sources", 25)),
    )
    retrieval_diag_path = reports_dir / "retrieval_diagnostics.csv"
    retrieval_diag.to_csv(retrieval_diag_path, index=False)

    report_path = reports_dir / "perception_research_report.md"
    _write_technical_report(
        path=report_path,
        data=data,
        audit_summary=audit_summary,
        similarity=similarity,
        comparison=comparison,
        ablation=ablation,
        negative_summary=negative_result.summary,
        graph_stats=graph_stats,
        leakage=leakage,
        stress=stress,
        best_name=best_name,
        export_result=export_result,
        qualitative_path=qualitative_path,
        config=config,
    )
    manifest = {
        "config_path": str(config_path) if config_path else None,
        "output_dir": str(output_dir),
        "reports_dir": str(reports_dir),
        "data": {
            "perfume_csv": str(data.perfume_csv),
            "reminds_me_path": str(data.reminds_me_path) if data.reminds_me_path else None,
            "perfumes": int(len(data.df)),
            "resolved_edges": int(len(edges)),
            "positive_pairs": int(len(similarity.positives)),
            "unresolved_mentions": int(len(similarity.unresolved)),
            "random_walk_positive_pairs": int(len(random_walk_positives)),
        },
        "pretraining": pretraining_result,
        "best_model": best_name,
        "version_exports": version_exports,
        "best_export": export_result,
        "comparison_csv": str(comparison_path),
        "ablation_csv": str(ablation_path),
        "anti_leakage_checks_csv": str(leakage_path),
        "stress_test_csv": str(stress_path),
        "retrieval_diagnostics_csv": str(retrieval_diag_path),
        "report": str(report_path),
    }
    manifest_path = write_run_manifest(output_dir, manifest)
    manifest["manifest"] = str(manifest_path)
    return manifest


def load_pipeline_config(config_path: str | Path | None) -> dict[str, Any]:
    """Load YAML/JSON config with conservative defaults."""

    defaults: dict[str, Any] = {
        "seed": 42,
        "data": {
            "perfume_csv": "data/fra_cleaned.csv",
            "reminds_me_jsonl": None,
            "augment_from_reminds_me": True,
        },
        "features": {
            "min_note_freq": 2,
            "min_accord_freq": 1,
            "max_text_features": 4096,
            "include_metadata": True,
        },
        "graph": {
            "min_total_votes": 3.0,
            "wilson_z": 1.64,
            "similarity_formula": "wilson",
            "confidence_formula": "log",
            "confidence_tau": 10.0,
        },
        "split": {
            "mode": "source",
            "train_fraction": 0.8,
            "val_fraction": 0.1,
        },
        "models": {
            "dimension": 128,
        },
        "training": {
            "epochs": 12,
            "batch_size": 512,
            "positive_threshold": 0.5,
            "learning_rate": 1e-3,
        },
        "self_supervised": {
            "enabled": False,
        },
        "graph_training": {
            "downweight_hubs": False,
            "use_random_walk_positives": False,
        },
        "evaluation": {
            "positive_threshold": 0.5,
            "k_values": [5, 10, 50],
            "selection_split": "val",
            "selection_metric": "ndcg_at_10",
            "shortcut_top_k": 10,
            "diagnostic_top_k": 10,
            "diagnostic_sources": 25,
        },
        "export": {
            "output_dir": str(DEFAULT_OUTPUT_DIR / "experiments" / "perception_research"),
            "stable_dir": str(DEFAULT_EMBEDDINGS_DIR),
            "export_all_versions": True,
            "publish_stable": False,
            "allow_partial_graph_publish": False,
        },
    }
    if config_path is None:
        return defaults
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Perception config not found: {path}")
    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError("PyYAML is required for YAML configs.") from exc
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Perception config must be a mapping: {path}")
    return _deep_merge(defaults, loaded)


def _load_similarity_dataset(data: ResearchData, config: dict[str, Any]) -> SimilarityDataset:
    if data.reminds_me_path is None:
        return SimilarityDataset(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
    graph_cfg = config.get("graph", {})
    return build_similarity_dataset(
        data.df,
        data.reminds_me_path,
        min_total_votes=float(graph_cfg.get("min_total_votes", 3.0)),
        wilson_z=float(graph_cfg.get("wilson_z", 1.64)),
        similarity_formula=str(graph_cfg.get("similarity_formula", "wilson")),
        confidence_formula=str(graph_cfg.get("confidence_formula", "log")),
        confidence_tau=float(graph_cfg.get("confidence_tau", 10.0)),
        positive_threshold=float(config.get("training", {}).get("positive_threshold", 0.5)),
        reciprocal_bonus=float(graph_cfg.get("reciprocal_bonus", 0.20)),
        co_mention_bonus=float(graph_cfg.get("co_mention_bonus", 0.10)),
        duplicate_bonus=float(graph_cfg.get("duplicate_bonus", 0.15)),
    )


def _split_edges(edges: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if edges.empty:
        output = edges.copy()
        output["split"] = []
        return output
    split_cfg = config.get("split", {})
    return assign_splits(
        edges,
        seed=int(config.get("seed", 42)),
        split_mode=str(split_cfg.get("mode", "source")),
        train_fraction=float(split_cfg.get("train_fraction", 0.8)),
        val_fraction=float(split_cfg.get("val_fraction", 0.1)),
    )


def _write_splits(split_edges: pd.DataFrame, splits_dir: Path) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    if split_edges.empty:
        pd.DataFrame().to_csv(splits_dir / "reminds_me_train.csv", index=False)
        pd.DataFrame().to_csv(splits_dir / "reminds_me_val.csv", index=False)
        pd.DataFrame().to_csv(splits_dir / "reminds_me_test.csv", index=False)
        pd.DataFrame().to_csv(splits_dir / "reminds_me_split_summary.csv", index=False)
        return
    for split_name in ("train", "val", "test"):
        split_edges.loc[split_edges["split"] == split_name].to_csv(
            splits_dir / f"reminds_me_{split_name}.csv",
            index=False,
        )
    split_edges.groupby("split").agg(
        edges=("source_id", "count"),
        sources=("source_id", "nunique"),
        targets=("target_id", "nunique"),
        mean_wilson=("wilson_score", "mean"),
        mean_total_votes=("total_votes", "mean"),
    ).reset_index().to_csv(splits_dir / "reminds_me_split_summary.csv", index=False)


def _write_similarity_dataset(
    similarity: SimilarityDataset,
    split_edges: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    similarity.edges.to_csv(output_dir / "weighted_similarity_edges.csv", index=False)
    similarity.positives.to_csv(output_dir / "positive_pairs.csv", index=False)
    similarity.unresolved.to_csv(output_dir / "unresolved_mentions.csv", index=False)
    split_edges.to_csv(output_dir / "weighted_similarity_edges_with_splits.csv", index=False)
    (output_dir / "similarity_dataset_stats.json").write_text(
        json.dumps(similarity.stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _split_positives(positives: pd.DataFrame, split_edges: pd.DataFrame) -> pd.DataFrame:
    if positives.empty:
        return positives.copy()
    output = positives.copy()
    if split_edges.empty:
        output["split"] = "train"
        return output
    source_split = (
        split_edges[["source_idx", "split"]]
        .drop_duplicates("source_idx")
        .set_index("source_idx")["split"]
        .to_dict()
    )
    output["split"] = output["source_idx"].map(lambda idx: source_split.get(int(idx), "train"))
    return output


def _write_negative_artifacts(negatives: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    negatives.to_csv(output_dir / "hard_negatives.csv", index=False)
    summary.to_csv(output_dir / "hard_negative_summary.csv", index=False)


def _write_random_walk_positives(positives: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    positives.to_csv(output_dir / "random_walk_positive_pairs.csv", index=False)


def _evaluate_artifacts(
    artifacts: dict[str, ModelArtifact],
    split_edges: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    eval_cfg = config.get("evaluation", {})
    k_values = eval_cfg.get("k_values", [5, 10, 50])
    positive_threshold = float(eval_cfg.get("positive_threshold", 0.5))
    train_edges = split_edges.loc[split_edges["split"] == "train"].copy() if not split_edges.empty else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    rank_tables: dict[str, pd.DataFrame] = {}
    for name, artifact in artifacts.items():
        for split_name in ("val", "test"):
            edges = split_edges.loc[split_edges["split"] == split_name].copy() if not split_edges.empty else pd.DataFrame()
            result = evaluate_embeddings(
                name=name,
                embeddings=artifact.perfume_embeddings,
                edges=edges,
                train_edges=train_edges,
                positive_threshold=positive_threshold,
                k_values=k_values,
            )
            row = {"split": split_name, **result.metrics}
            rows.append(row)
            rank_tables[f"{name}_{split_name}"] = result.rank_rows
    return pd.DataFrame(rows), rank_tables


def _write_rank_tables(rank_tables: dict[str, pd.DataFrame], reports_dir: Path) -> None:
    rank_dir = reports_dir / "rank_tables"
    rank_dir.mkdir(parents=True, exist_ok=True)
    for name, table in rank_tables.items():
        if not table.empty:
            table.to_csv(rank_dir / f"{name}.csv", index=False)


def _shortcut_ablation_table(
    df: pd.DataFrame,
    artifacts: dict[str, ModelArtifact],
    top_k: int = 10,
    max_sources: int = 1000,
) -> pd.DataFrame:
    """Measure metadata and overlap shortcuts among nearest neighbors."""

    if not artifacts:
        return pd.DataFrame()
    sample_indices = np.arange(min(len(df), max_sources))
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    genders = df.get("gender", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    popularity = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0.0)
    popularity = np.log1p(popularity.to_numpy(dtype=np.float64))
    note_sets = [_row_terms(row, ("top_notes", "heart_notes", "base_notes")) for _, row in df.iterrows()]
    accord_sets = [_row_terms(row, ("accords",)) for _, row in df.iterrows()]
    rows: list[dict[str, float | str | int]] = []
    for name, artifact in artifacts.items():
        emb = artifact.perfume_embeddings.astype(np.float32)
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        same_brand: list[float] = []
        same_gender: list[float] = []
        note_jaccard: list[float] = []
        accord_jaccard: list[float] = []
        popularity_delta: list[float] = []
        for source_idx in sample_indices:
            scores = emb @ emb[int(source_idx)]
            scores[int(source_idx)] = -np.inf
            order = np.argsort(scores)[::-1][:top_k]
            same_brand.extend((brands[order] == brands[int(source_idx)]).astype(float).tolist())
            same_gender.extend((genders[order] == genders[int(source_idx)]).astype(float).tolist())
            note_jaccard.extend(_jaccard(note_sets[int(source_idx)], note_sets[int(idx)]) for idx in order)
            accord_jaccard.extend(_jaccard(accord_sets[int(source_idx)], accord_sets[int(idx)]) for idx in order)
            popularity_delta.extend(np.abs(popularity[order] - popularity[int(source_idx)]).tolist())
        rows.append(
            {
                "model": name,
                "top_k": int(top_k),
                "sample_sources": int(len(sample_indices)),
                "same_brand_rate": float(np.mean(same_brand)) if same_brand else 0.0,
                "same_gender_rate": float(np.mean(same_gender)) if same_gender else 0.0,
                "mean_note_jaccard": float(np.mean(note_jaccard)) if note_jaccard else 0.0,
                "mean_accord_jaccard": float(np.mean(accord_jaccard)) if accord_jaccard else 0.0,
                "mean_log_popularity_delta": float(np.mean(popularity_delta)) if popularity_delta else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _select_best_model(
    comparison: pd.DataFrame,
    artifacts: dict[str, ModelArtifact],
    config: dict[str, Any],
) -> str:
    if comparison.empty:
        return next(iter(artifacts))
    eval_cfg = config.get("evaluation", {})
    split = str(eval_cfg.get("selection_split", "val"))
    metric = str(eval_cfg.get("selection_metric", "ndcg_at_10"))
    excluded = set(str(name) for name in eval_cfg.get("exclude_from_selection", []))
    candidates = comparison.loc[comparison["split"] == split].copy()
    if excluded and "scorer" in candidates:
        candidates = candidates.loc[~candidates["scorer"].astype(str).isin(excluded)].copy()
    if candidates.empty or metric not in candidates.columns:
        candidates = comparison.copy()
        if excluded and "scorer" in candidates:
            candidates = candidates.loc[~candidates["scorer"].astype(str).isin(excluded)].copy()
    candidates[metric] = pd.to_numeric(candidates.get(metric, 0.0), errors="coerce").fillna(0.0)
    best = str(candidates.sort_values([metric, "mrr"], ascending=False).iloc[0]["scorer"])
    return best if best in artifacts else next(iter(artifacts))


def _metrics_for_model(comparison: pd.DataFrame, model_name: str) -> dict[str, Any]:
    rows = comparison.loc[comparison["scorer"] == model_name]
    return json.loads(rows.to_json(orient="records")) if not rows.empty else {}


def _has_blocking_publish_todo(
    data: ResearchData,
    audit_summary: dict[str, Any],
    export_cfg: dict[str, Any],
) -> bool:
    if bool(export_cfg.get("allow_partial_graph_publish", False)):
        return False
    source_text = "\n".join(data.source_notes)
    if "TODO: full local `fragrantica_flaresolverr.jsonl` was not found" in source_text:
        return True
    min_sources = int(export_cfg.get("min_sources_for_stable_publish", 5000))
    return int(audit_summary.get("reminds_me_sources_resolved", 0)) < min_sources


def _write_technical_report(
    path: Path,
    data: ResearchData,
    audit_summary: dict[str, Any],
    similarity: SimilarityDataset,
    comparison: pd.DataFrame,
    ablation: pd.DataFrame,
    negative_summary: pd.DataFrame,
    graph_stats: dict[str, Any],
    leakage: pd.DataFrame,
    stress: pd.DataFrame,
    best_name: str,
    export_result: dict[str, str],
    qualitative_path: Path,
    config: dict[str, Any],
) -> None:
    metric = str(config.get("evaluation", {}).get("selection_metric", "ndcg_at_10"))
    test_rows = comparison.loc[comparison["split"] == "test"].copy() if not comparison.empty else pd.DataFrame()
    val_rows = comparison.loc[comparison["split"] == "val"].copy() if not comparison.empty else pd.DataFrame()
    sorted_test = test_rows.sort_values(metric, ascending=False) if metric in test_rows else test_rows
    lines = [
        "# Perception-Oriented Olfactory2Vec Research Run",
        "",
        "This run optimizes fragrance similarity retrieval against local `reminds_me` community-similarity edges. It does not use formula-level, molecular, concentration, drydown, or sensory-panel data.",
        "",
        "## Data",
        "",
        f"- perfume_csv: `{data.perfume_csv}`",
        f"- reminds_me: `{data.reminds_me_path}`" if data.reminds_me_path else "- reminds_me: TODO missing local file",
        f"- perfume rows: {len(data.df):,}",
        f"- resolved directed edges: {audit_summary.get('reminds_me_edges_resolved', 0):,}",
        f"- resolved source perfumes: {audit_summary.get('reminds_me_sources_resolved', 0):,}",
        f"- unresolved mentions: {len(similarity.unresolved):,}",
        f"- derived positive pairs: {len(similarity.positives):,}",
        f"- graph density: {_graph_density(len(data.df), len(similarity.edges)):.8f}",
        f"- weakly connected components: {graph_stats.get('weakly_connected_components', 0):,}",
        f"- hub count: {graph_stats.get('hub_count', 0):,}",
        "",
    ]
    if data.source_notes:
        lines.extend(["## Data Notes", ""])
        lines.extend(f"- {note}" for note in data.source_notes)
        lines.append("")

    lines.extend(
        [
            "## Model Comparison",
            "",
            _frame_as_markdown(
                sorted_test[
                    [
                        column
                        for column in (
                            "scorer",
                            "positive_edges_evaluated",
                            "recall_at_5",
                            "recall_at_10",
                            "recall_at_20",
                            "precision_at_10",
                            "map_at_10",
                            "ndcg_at_10",
                            "mrr",
                        )
                        if column in sorted_test.columns
                    ]
                ].head(20)
                if not sorted_test.empty
                else pd.DataFrame()
            ),
            "",
            "## Hard Negatives",
            "",
            _frame_as_markdown(negative_summary if not negative_summary.empty else pd.DataFrame()),
            "",
            "## Anti-Leakage Checks",
            "",
            _frame_as_markdown(leakage if not leakage.empty else pd.DataFrame()),
            "",
            "## Shortcut Ablations",
            "",
            _frame_as_markdown(
                ablation[
                    [
                        "model",
                        "same_brand_rate",
                        "same_gender_rate",
                        "mean_note_jaccard",
                        "mean_accord_jaccard",
                        "mean_log_popularity_delta",
                    ]
                ]
                if not ablation.empty
                else pd.DataFrame()
            ),
            "",
            "## Stress Tests",
            "",
            _frame_as_markdown(stress if not stress.empty else pd.DataFrame()),
            "",
            "## Selected Export",
            "",
            f"- best_model: `{best_name}`",
            f"- best_export: `{export_result.get('best_model')}`",
            f"- qualitative_examples: `{qualitative_path}`",
            "",
            "## Technical Conclusion",
            "",
            *_conclusion_lines(comparison, best_name, metric, val_rows, test_rows),
            "",
            "## Remaining Weaknesses",
            "",
            "- Community labels are sparse and can be popularity-biased.",
            "- Note and accord metadata cannot represent formula, dosage, ingredient quality, evaporation, or drydown.",
            "- Missing or unresolved `reminds_me` targets reduce evaluation coverage.",
            "- A production export should be published only after the full intended local scrape is available and the selected model beats deterministic baselines on held-out edges.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _graph_density(num_nodes: int, num_edges: int) -> float:
    denom = max(num_nodes * max(num_nodes - 1, 1), 1)
    return float(num_edges / denom)


def _conclusion_lines(
    comparison: pd.DataFrame,
    best_name: str,
    metric: str,
    val_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
) -> list[str]:
    if comparison.empty or test_rows.empty:
        return [
            "- TODO: no held-out edge metrics were available, so the pipeline cannot compare NLP, graph, and hybrid signals.",
            "- TODO: rerun after supplying the full local `reminds_me` scrape.",
        ]
    lines = [f"- Best validation-selected model: `{best_name}`."]
    test_metric = _model_metric(test_rows, best_name, metric)
    if test_metric is not None:
        lines.append(f"- Test `{metric}` for `{best_name}`: {test_metric:.4f}.")

    text_metric = _model_metric(test_rows, "text_tfidf", metric)
    graph_metric = _model_metric(test_rows, "graph_svd", metric)
    contrastive_metric = _model_metric(test_rows, "contrastive_hybrid", metric)
    metric_metric = _model_metric(test_rows, "metric_ntxent", metric)
    current_metric = _model_metric(test_rows, "current_olfactory2vec", metric)
    weighted_metric = _model_metric(test_rows, "weighted_notes", metric)
    if text_metric is not None and metric_metric is not None:
        relation = "higher" if metric_metric > text_metric else "not higher"
        lines.append(f"- The strongest learned metric variant is {relation} than the text TF-IDF candidate on test `{metric}` ({metric_metric:.4f} vs {text_metric:.4f}).")
    if current_metric is not None and metric_metric is not None:
        relation = "higher" if metric_metric > current_metric else "not higher"
        lines.append(f"- The strongest learned metric variant is {relation} than the current stable Olfactory2Vec export on test `{metric}` ({metric_metric:.4f} vs {current_metric:.4f}).")
        lines.append("- The current stable export is reported as an operational baseline, not a split-controlled retraining result for this benchmark.")
    if text_metric is not None and graph_metric is not None:
        relation = "higher" if graph_metric > text_metric else "not higher"
        lines.append(f"- Graph retrieval is {relation} than the text TF-IDF candidate on test `{metric}` ({graph_metric:.4f} vs {text_metric:.4f}).")
    if text_metric is not None and contrastive_metric is not None:
        relation = "higher" if contrastive_metric > text_metric else "not higher"
        lines.append(f"- Contrastive hybrid retrieval is {relation} than the text TF-IDF candidate on test `{metric}` ({contrastive_metric:.4f} vs {text_metric:.4f}).")
    if weighted_metric is not None:
        lines.append(f"- Weighted note-pyramid baseline test `{metric}`: {weighted_metric:.4f}.")
    lines.append(f"- Production recommendation for this local run: use `{best_name}` only as a versioned research export until the full intended local `reminds_me` graph is available and re-evaluated.")
    low_validation_coverage = True
    if "positive_edges_evaluated" in val_rows:
        low_validation_coverage = float(val_rows["positive_edges_evaluated"].sum()) < 100
    if low_validation_coverage:
        lines.append("- TODO: validation coverage is low; treat model selection as provisional.")
    return lines


def _model_metric(rows: pd.DataFrame, model_name: str, metric: str) -> float | None:
    if rows.empty or metric not in rows.columns:
        return None
    match = rows.loc[rows["scorer"] == model_name]
    if match.empty:
        return None
    value = pd.to_numeric(match.iloc[0][metric], errors="coerce")
    return float(value) if pd.notna(value) else None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _row_terms(row: pd.Series, columns: tuple[str, ...]) -> set[str]:
    terms: set[str] = set()
    for column in columns:
        values = row.get(column, []) or []
        if isinstance(values, str):
            terms.update(value.strip() for value in values.split(",") if value.strip())
        else:
            terms.update(str(value).strip() for value in values if str(value).strip())
    return terms


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return float(len(left & right) / max(len(left | right), 1))


def _frame_as_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in frame.columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}" if np.isfinite(value) else "")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)
