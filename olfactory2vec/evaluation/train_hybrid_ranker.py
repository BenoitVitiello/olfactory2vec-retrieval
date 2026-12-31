"""Train simple local hybrid rankers from deterministic pair features."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # pragma: no cover - depends on scikit-learn version
    from sklearn.ensemble import HistGradientBoostingClassifier
except ImportError:  # pragma: no cover
    HistGradientBoostingClassifier = None

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.evaluation.diagnose_embeddings import label_edges, load_split_edges
from olfactory2vec.evaluation.eval_embeddings import markdown_table
from olfactory2vec.evaluation.metrics import evaluate_user_pair_ranking, ndcg_from_rank
from olfactory2vec.research import load_research_export
from olfactory2vec.scoring import (
    DEFAULT_HYBRID_WEIGHTS,
    FEATURE_GROUPS,
    FORMULA_FEATURES,
    ScoringContext,
    normalized_hybrid_weights,
    rank_of_target,
)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    diagnostics_dir = Path(args.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_research_export(args.embeddings_dir)
    split_edges = load_split_edges(len(bundle.perfume_metadata))
    missing = [split for split in ("train", "val", "test") if split not in split_edges]
    if missing:
        raise SystemExit(f"Missing split files for hybrid training: {', '.join(missing)}")

    train_edges = split_edges["train"]
    context = ScoringContext(
        bundle.perfume_metadata,
        bundle.perfume_embeddings,
        raw_embeddings=np.load(Path(args.embeddings_dir) / "perfume_embeddings.npy").astype(np.float32),
        train_edges=train_edges,
        positive_threshold=args.wilson_threshold,
    )

    all_edges = pd.concat([split_edges[split] for split in ("train", "val", "test")], ignore_index=True)
    labeled_edges = label_edges(all_edges, args.wilson_threshold, args.negative_threshold)
    pair_features = context.features_for_pairs(labeled_edges, include_rank=True)
    save_pair_features(pair_features, diagnostics_dir)

    train_frame = training_rows(pair_features, "train")
    val_frame = training_rows(pair_features, "val")
    test_frame = training_rows(pair_features, "test")
    if train_frame.empty or val_frame.empty or test_frame.empty:
        raise SystemExit("Train/validation/test labeled rows must include positive and negative examples.")

    model_records, chosen_models = train_feature_ablation_models(
        train_frame=train_frame,
        val_frame=val_frame,
        args=args,
    )
    weights_payload = learn_formula_weights(train_frame, val_frame)
    weights_path = output_dir / "hybrid_weights.json"
    weights_path.write_text(json.dumps(weights_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    baseline_summary = evaluate_deterministic_scorers(
        bundle=bundle,
        context=context,
        test_edges=split_edges["test"],
        weights=weights_payload["weights"],
        args=args,
    )
    learned_summary, learned_rows = evaluate_learned_rankers(
        context=context,
        test_edges=split_edges["test"],
        chosen_models=chosen_models,
        args=args,
    )

    pair_model_selection = pd.DataFrame(model_records)
    pair_model_selection.to_csv(output_dir / "pair_model_selection.csv", index=False)
    feature_importances = collect_feature_importances(chosen_models)
    feature_importances.to_csv(output_dir / "feature_importances.csv", index=False)

    ablation = pd.concat([baseline_summary, learned_summary], ignore_index=True)
    ablation = add_delta_columns(ablation)
    ablation = ablation.sort_values("weighted_ndcg_at_10", ascending=False)
    ablation.to_csv(output_dir / "feature_ablation_summary.csv", index=False)
    if not learned_rows.empty:
        learned_rows.to_csv(output_dir / "learned_ranker_details.csv", index=False)

    best_row = ablation.iloc[0].to_dict() if not ablation.empty else {}
    metrics_payload = {
        "status": "complete",
        "config": {
            "embeddings_dir": str(args.embeddings_dir),
            "output_dir": str(output_dir),
            "diagnostics_dir": str(diagnostics_dir),
            "wilson_threshold": args.wilson_threshold,
            "negative_threshold": args.negative_threshold,
        },
        "pair_dataset": {
            "rows": int(len(pair_features)),
            "labeled_rows": int(pair_features["target_label"].isin([0, 1]).sum()),
            "positive_rows": int((pair_features["target_label"] == 1).sum()),
            "negative_rows": int((pair_features["target_label"] == 0).sum()),
            "parquet_or_csv": str(pair_feature_output_path(diagnostics_dir)),
        },
        "hybrid_weights": weights_payload,
        "best_ranker": best_row,
        "feature_ablation": ablation.to_dict(orient="records"),
        "pair_model_selection": pair_model_selection.to_dict(orient="records"),
    }
    (output_dir / "hybrid_ranker_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )
    (output_dir / "hybrid_ranker_report.md").write_text(
        render_report(ablation, pair_model_selection, feature_importances, weights_payload),
        encoding="utf-8",
    )
    save_best_model(chosen_models, best_row, output_dir, weights_payload)

    print(ablation.to_string(index=False))
    print(f"saved hybrid ranker outputs: {output_dir}")


def training_rows(pair_features: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = pair_features.loc[
        (pair_features["split"] == split) & (pair_features["target_label"].isin([0, 1]))
    ].copy()
    rows["target_label"] = rows["target_label"].astype(int)
    return rows


def train_feature_ablation_models(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    chosen: dict[str, dict[str, Any]] = {}
    model_factories = candidate_model_factories(args.seed)
    for feature_group, configured_columns in FEATURE_GROUPS.items():
        feature_columns = [column for column in configured_columns if column in train_frame.columns]
        if not feature_columns:
            continue
        best_record: dict[str, Any] | None = None
        best_model: Any | None = None
        for model_name, factory in model_factories.items():
            model = factory()
            x_train = clean_feature_matrix(train_frame, feature_columns)
            y_train = train_frame["target_label"].astype(int).to_numpy()
            weights = train_frame["edge_weight"].astype(float).to_numpy()
            fit_model(model, x_train, y_train, weights)

            val_scores = predict_model_scores(model, clean_feature_matrix(val_frame, feature_columns))
            y_val = val_frame["target_label"].astype(int).to_numpy()
            record = {
                "feature_group": feature_group,
                "model_name": model_name,
                "feature_count": int(len(feature_columns)),
                "validation_roc_auc": safe_roc_auc(y_val, val_scores),
                "validation_average_precision": safe_average_precision(y_val, val_scores),
            }
            records.append(record)
            if best_record is None or model_selection_key(record) > model_selection_key(best_record):
                best_record = record
                best_model = model
        if best_record is not None and best_model is not None:
            chosen[feature_group] = {
                "model": best_model,
                "model_name": best_record["model_name"],
                "feature_columns": feature_columns,
                "validation_roc_auc": best_record["validation_roc_auc"],
                "validation_average_precision": best_record["validation_average_precision"],
            }
    return records, chosen


def candidate_model_factories(seed: int):
    factories = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        ),
        "ridge_classifier": lambda: make_pipeline(
            StandardScaler(),
            RidgeClassifier(class_weight="balanced", random_state=seed),
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=160,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=seed),
    }
    if HistGradientBoostingClassifier is not None:
        factories["hist_gradient_boosting"] = lambda: HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.05,
            l2_regularization=0.02,
            random_state=seed,
        )
    return factories


def fit_model(model: Any, x_train: pd.DataFrame, y_train: np.ndarray, weights: np.ndarray) -> None:
    if hasattr(model, "steps"):
        final_name = model.steps[-1][0]
        model.fit(x_train, y_train, **{f"{final_name}__sample_weight": weights})
    else:
        model.fit(x_train, y_train, sample_weight=weights)


def predict_model_scores(model: Any, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1].astype(np.float64)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=np.float64)
    return np.asarray(model.predict(x), dtype=np.float64)


def clean_feature_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return (
        frame[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float64)
    )


def model_selection_key(record: dict[str, Any]) -> tuple[float, float]:
    ap = record.get("validation_average_precision")
    auc = record.get("validation_roc_auc")
    return (
        float(ap) if np.isfinite(ap) else -1.0,
        float(auc) if np.isfinite(auc) else -1.0,
    )


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def safe_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def learn_formula_weights(train_frame: pd.DataFrame, val_frame: pd.DataFrame) -> dict[str, Any]:
    feature_columns = [column for column in FORMULA_FEATURES if column in train_frame.columns]
    default_weights = normalized_hybrid_weights(DEFAULT_HYBRID_WEIGHTS)
    if len(feature_columns) != len(FORMULA_FEATURES):
        return {
            "source": "hand_defaults_missing_formula_features",
            "weights": default_weights,
            "validation_average_precision": None,
        }
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    x_train = clean_feature_matrix(train_frame, feature_columns)
    y_train = train_frame["target_label"].astype(int).to_numpy()
    model.fit(x_train, y_train, sample_weight=train_frame["edge_weight"].astype(float).to_numpy())
    coefficients = dict(zip(feature_columns, model.coef_[0], strict=False))
    learned_weights = coefficients_to_formula_weights(coefficients)
    y_val = val_frame["target_label"].astype(int).to_numpy()
    learned_scores = formula_scores_from_features(val_frame, learned_weights)
    default_scores = formula_scores_from_features(val_frame, default_weights)
    learned_ap = safe_average_precision(y_val, learned_scores)
    default_ap = safe_average_precision(y_val, default_scores)
    if np.isfinite(learned_ap) and learned_ap >= default_ap:
        return {
            "source": "train_logistic_coefficients_selected_by_validation_ap",
            "weights": learned_weights,
            "validation_average_precision": learned_ap,
            "hand_default_validation_average_precision": default_ap,
            "raw_coefficients": {key: float(value) for key, value in coefficients.items()},
        }
    return {
        "source": "hand_defaults_selected_by_validation_ap",
        "weights": default_weights,
        "validation_average_precision": default_ap,
        "learned_validation_average_precision": learned_ap,
        "raw_coefficients": {key: float(value) for key, value in coefficients.items()},
    }


def coefficients_to_formula_weights(coefficients: dict[str, float]) -> dict[str, float]:
    weights = {
        "embedding": max(float(coefficients.get("embedding_cosine", 0.0)), 0.0),
        "note": max(float(coefficients.get("layer_weighted_note_jaccard", 0.0)), 0.0),
        "tfidf": max(float(coefficients.get("tfidf_similarity", 0.0)), 0.0),
        "accord": max(float(coefficients.get("accord_jaccard", 0.0)), 0.0),
        "brand": max(float(coefficients.get("same_brand", 0.0)), 0.0),
        "gender": max(float(coefficients.get("same_gender", 0.0)), 0.0),
        "popularity": max(float(coefficients.get("candidate_popularity", 0.0)), 0.0),
        "year": max(-float(coefficients.get("year_distance_norm", 0.0)), 0.0),
    }
    total = sum(weights.values())
    if total <= 1e-12:
        return normalized_hybrid_weights(DEFAULT_HYBRID_WEIGHTS)
    return {key: float(value / total) for key, value in weights.items()}


def formula_scores_from_features(frame: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    normalized = normalized_hybrid_weights(weights)
    return (
        normalized["embedding"] * frame["embedding_cosine"].astype(float).to_numpy()
        + normalized["note"] * frame["layer_weighted_note_jaccard"].astype(float).to_numpy()
        + normalized["tfidf"] * frame["tfidf_similarity"].astype(float).to_numpy()
        + normalized["accord"] * frame["accord_jaccard"].astype(float).to_numpy()
        + normalized["brand"] * frame["same_brand"].astype(float).to_numpy()
        + normalized["gender"] * frame["same_gender"].astype(float).to_numpy()
        + normalized["popularity"] * frame["candidate_popularity"].astype(float).to_numpy()
        - normalized["year"] * frame["year_distance_norm"].astype(float).to_numpy()
    )


def evaluate_deterministic_scorers(
    bundle,
    context: ScoringContext,
    test_edges: pd.DataFrame,
    weights: dict[str, float],
    args: argparse.Namespace,
) -> pd.DataFrame:
    scorers = build_baseline_scorers(
        bundle.perfume_metadata,
        embeddings_dir=args.embeddings_dir,
        seed=args.seed,
    )
    rows: list[dict[str, Any]] = []
    for scorer in scorers:
        result = evaluate_user_pair_ranking(
            edges=test_edges,
            score_provider=scorer.score_for_source,
            num_perfumes=len(bundle.perfume_metadata),
            wilson_threshold=args.wilson_threshold,
            negative_threshold=args.negative_threshold,
            scorer_name=scorer.name,
        )
        metrics = dict(result.metrics)
        metrics["feature_group"] = "deterministic_baseline"
        metrics["model_name"] = scorer.name
        metrics["validation_roc_auc"] = np.nan
        metrics["validation_average_precision"] = np.nan
        rows.append(metrics)
    hybrid_result = evaluate_user_pair_ranking(
        edges=test_edges,
        score_provider=lambda source_idx: context.score_vector(source_idx, "hybrid", weights),
        num_perfumes=len(bundle.perfume_metadata),
        wilson_threshold=args.wilson_threshold,
        negative_threshold=args.negative_threshold,
        scorer_name="hybrid_formula",
    )
    hybrid_metrics = dict(hybrid_result.metrics)
    hybrid_metrics["feature_group"] = "deterministic_hybrid"
    hybrid_metrics["model_name"] = "hybrid_formula"
    hybrid_metrics["validation_roc_auc"] = np.nan
    hybrid_metrics["validation_average_precision"] = np.nan
    rows.append(hybrid_metrics)
    return pd.DataFrame(rows)


def evaluate_learned_rankers(
    context: ScoringContext,
    test_edges: pd.DataFrame,
    chosen_models: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    positives = test_edges.loc[test_edges["wilson_score"] >= float(args.wilson_threshold)].copy()
    negatives = test_edges.loc[
        (test_edges["wilson_score"] <= float(args.negative_threshold))
        | ((test_edges["votes_no"] > test_edges["votes_for"]) & (test_edges["votes_no"] > 0))
    ].copy()
    if positives.empty:
        return pd.DataFrame(), pd.DataFrame()
    source_indices = sorted(set(positives["source_idx"].astype(int)) | set(negatives["source_idx"].astype(int)))
    detail_rows: dict[str, list[dict[str, Any]]] = {group: [] for group in chosen_models}
    negative_scores: dict[str, dict[int, list[float]]] = {group: {} for group in chosen_models}

    positive_by_source = {source: group for source, group in positives.groupby("source_idx")}
    negative_by_source = {source: group for source, group in negatives.groupby("source_idx")}
    for source_idx in source_indices:
        features = context.feature_frame_for_source(int(source_idx), include_rank=True)
        for group_name, spec in chosen_models.items():
            scores = predict_model_scores(
                spec["model"],
                clean_feature_matrix(features, spec["feature_columns"]),
            )
            scores[int(source_idx)] = -np.inf
            for row in positive_by_source.get(source_idx, pd.DataFrame()).itertuples(index=False):
                target_idx = int(row.target_idx)
                rank = rank_of_target(scores, target_idx)
                detail_rows[group_name].append(
                    {
                        "scorer": f"learned_{group_name}",
                        "source_id": row.source_id,
                        "target_id": row.target_id,
                        "source_idx": int(source_idx),
                        "target_idx": target_idx,
                        "wilson_score": float(row.wilson_score),
                        "edge_weight": float(getattr(row, "edge_weight", 1.0)),
                        "score": float(scores[target_idx]),
                        "rank": rank,
                        "hit_at_1": int(rank <= 1),
                        "hit_at_5": int(rank <= 5),
                        "hit_at_10": int(rank <= 10),
                        "recall_at_50": int(rank <= 50),
                        "reciprocal_rank": 1.0 / rank,
                        "ndcg_at_5": ndcg_from_rank(rank, 5),
                        "ndcg_at_10": ndcg_from_rank(rank, 10),
                    }
                )
            group_negative_scores = negative_scores[group_name].setdefault(int(source_idx), [])
            for row in negative_by_source.get(source_idx, pd.DataFrame()).itertuples(index=False):
                group_negative_scores.append(float(scores[int(row.target_idx)]))

    summary_rows = []
    all_details = []
    for group_name, rows in detail_rows.items():
        details = pd.DataFrame(rows)
        if details.empty:
            continue
        all_details.append(details)
        summary = summarize_detail_rows(
            details,
            negative_scores[group_name],
            test_edges,
            scorer=f"learned_{group_name}",
        )
        spec = chosen_models[group_name]
        summary["feature_group"] = group_name
        summary["model_name"] = spec["model_name"]
        summary["validation_roc_auc"] = spec["validation_roc_auc"]
        summary["validation_average_precision"] = spec["validation_average_precision"]
        summary_rows.append(summary)
    summary_df = pd.DataFrame(summary_rows)
    details_df = pd.concat(all_details, ignore_index=True) if all_details else pd.DataFrame()
    return summary_df, details_df


def summarize_detail_rows(
    details: pd.DataFrame,
    negative_scores_by_source: dict[int, list[float]],
    test_edges: pd.DataFrame,
    scorer: str,
) -> dict[str, Any]:
    ranks = details["rank"].to_numpy(dtype=np.int64)
    rr = details["reciprocal_rank"].to_numpy(dtype=np.float64)
    ndcg5 = details["ndcg_at_5"].to_numpy(dtype=np.float64)
    ndcg10 = details["ndcg_at_10"].to_numpy(dtype=np.float64)
    weights = details["edge_weight"].to_numpy(dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)
    violation_count = 0
    comparison_count = 0
    for source_idx, group in details.groupby("source_idx"):
        negatives = negative_scores_by_source.get(int(source_idx), [])
        for positive_score in group["score"].astype(float):
            for negative_score in negatives:
                comparison_count += 1
                violation_count += int(negative_score >= positive_score)
    return {
        "scorer": scorer,
        "hit_at_1": float(np.mean(ranks <= 1)),
        "hit_at_5": float(np.mean(ranks <= 5)),
        "hit_at_10": float(np.mean(ranks <= 10)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "recall_at_50": float(np.mean(ranks <= 50)),
        "mrr": float(rr.mean()),
        "weighted_mrr": float((rr * weights).sum()),
        "ndcg_at_5": float(ndcg5.mean()),
        "ndcg_at_10": float(ndcg10.mean()),
        "weighted_ndcg_at_10": float((ndcg10 * weights).sum()),
        "mean_cosine_positive_score": float(details["score"].mean()),
        "mean_cosine_negative_score": float("nan"),
        "positive_negative_margin": float("nan"),
        "constraint_violation_rate": float(violation_count / max(comparison_count, 1)),
        "constraint_comparisons": int(comparison_count),
        "coverage_perfumes_evaluated": int(details["source_idx"].nunique()),
        "coverage_notes_covered": 0,
        "coverage_graph_edges_evaluated": int(len(test_edges)),
        "positive_edges_evaluated": int(len(details)),
        "negative_edges_evaluated": int(sum(len(values) for values in negative_scores_by_source.values())),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(ranks.mean()),
    }


def add_delta_columns(ablation: pd.DataFrame) -> pd.DataFrame:
    output = ablation.copy()
    metric = "weighted_ndcg_at_10"
    metadata_value = scorer_metric(output, "metadata_composite", metric)
    embedding_value = scorer_metric(output, "current_model_embeddings", metric)
    notes_metadata_value = scorer_metric(output, "learned_notes_metadata", metric)
    output["delta_weighted_ndcg_vs_metadata_composite"] = output[metric] - metadata_value
    output["delta_weighted_ndcg_vs_embedding_cosine"] = output[metric] - embedding_value
    output["delta_weighted_ndcg_vs_learned_notes_metadata"] = output[metric] - notes_metadata_value
    return output


def scorer_metric(frame: pd.DataFrame, scorer: str, metric: str) -> float:
    rows = frame.loc[frame["scorer"] == scorer, metric]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0])


def collect_feature_importances(chosen_models: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for group_name, spec in chosen_models.items():
        model = spec["model"]
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        columns = spec["feature_columns"]
        values: np.ndarray | None = None
        kind = ""
        if hasattr(estimator, "coef_"):
            values = np.asarray(estimator.coef_).ravel().astype(np.float64)
            kind = "coefficient"
        elif hasattr(estimator, "feature_importances_"):
            values = np.asarray(estimator.feature_importances_).ravel().astype(np.float64)
            kind = "feature_importance"
        if values is None:
            continue
        for column, value in zip(columns, values, strict=False):
            rows.append(
                {
                    "feature_group": group_name,
                    "model_name": spec["model_name"],
                    "feature": column,
                    "importance_type": kind,
                    "value": float(value),
                    "abs_value": float(abs(value)),
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["feature_group", "abs_value"], ascending=[True, False])
    return result


def save_pair_features(pair_features: pd.DataFrame, diagnostics_dir: Path) -> None:
    parquet_path = diagnostics_dir / "pair_features.parquet"
    try:
        pair_features.to_parquet(parquet_path, index=False)
    except Exception:
        pair_features.to_csv(diagnostics_dir / "pair_features.csv", index=False)


def pair_feature_output_path(diagnostics_dir: Path) -> Path:
    parquet_path = diagnostics_dir / "pair_features.parquet"
    if parquet_path.exists():
        return parquet_path
    return diagnostics_dir / "pair_features.csv"


def save_best_model(
    chosen_models: dict[str, dict[str, Any]],
    best_row: dict[str, Any],
    output_dir: Path,
    weights_payload: dict[str, Any],
) -> None:
    scorer = str(best_row.get("scorer", ""))
    if not scorer.startswith("learned_"):
        return
    group_name = scorer.replace("learned_", "", 1)
    spec = chosen_models.get(group_name)
    if spec is None:
        return
    with (output_dir / "model.pkl").open("wb") as fh:
        pickle.dump(
            {
                "scorer": scorer,
                "feature_group": group_name,
                "model_name": spec["model_name"],
                "feature_columns": spec["feature_columns"],
                "model": spec["model"],
                "hybrid_weights": weights_payload,
            },
            fh,
        )


def render_report(
    ablation: pd.DataFrame,
    pair_model_selection: pd.DataFrame,
    feature_importances: pd.DataFrame,
    weights_payload: dict[str, Any],
) -> str:
    lines = [
        "# Hybrid Ranker Evaluation",
        "",
        "## Ranking Results",
        "",
        markdown_table(ablation[display_columns(ablation)]),
        "",
        "## Hybrid Formula Weights",
        "",
        f"- Source: `{weights_payload.get('source', 'unknown')}`.",
        f"- Weights: `{weights_payload.get('weights', {})}`.",
        "",
        "## Pair-Level Model Selection",
        "",
    ]
    if pair_model_selection.empty:
        lines.append("No pair-level model selection rows were produced.")
    else:
        lines.append(markdown_table(pair_model_selection.sort_values("validation_average_precision", ascending=False).head(20)))
    lines.extend(["", "## Feature Importances", ""])
    if feature_importances.empty:
        lines.append("No model importances were available.")
    else:
        lines.append(markdown_table(feature_importances.head(30)))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Rows prefixed `learned_` are simple feature-based rankers trained on local train split pairs and evaluated on the local source-held-out test split.",
            "- The ablation columns report whether adding embedding features improves weighted NDCG@10 over note+metadata features and over embedding-only retrieval.",
            "- These rankers are diagnostic models, not production recommenders.",
        ]
    )
    return "\n".join(lines) + "\n"


def display_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in (
            "scorer",
            "feature_group",
            "model_name",
            "hit_at_10",
            "mrr",
            "ndcg_at_10",
            "weighted_ndcg_at_10",
            "delta_weighted_ndcg_vs_metadata_composite",
            "delta_weighted_ndcg_vs_embedding_cosine",
            "delta_weighted_ndcg_vs_learned_notes_metadata",
            "validation_average_precision",
            "median_rank",
            "mean_rank",
        )
        if column in frame.columns
    ]


def json_default(obj: object) -> object:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--output-dir", default="outputs/evaluation/hybrid_ranker")
    parser.add_argument("--diagnostics-dir", default="outputs/evaluation/diagnostics")
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
