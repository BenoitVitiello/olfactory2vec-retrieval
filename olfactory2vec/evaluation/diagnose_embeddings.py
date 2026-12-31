"""Diagnose embedding-vs-baseline retrieval behavior on local evaluation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.evaluation.eval_embeddings import DEFAULT_EDGE_CANDIDATES, load_edges, markdown_table
from olfactory2vec.evaluation.metrics import evaluate_user_pair_ranking
from olfactory2vec.research import load_research_export, row_title
from olfactory2vec.scoring import ScoringContext


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_research_export(args.embeddings_dir)
    split_edges = load_split_edges(len(bundle.perfume_metadata))
    eval_edges = resolve_eval_edges(args, len(bundle.perfume_metadata), split_edges)
    if eval_edges.empty:
        raise SystemExit("No local evaluation edges found. Expected outputs/splits/reminds_me_test.csv.")

    train_edges = split_edges.get("train", pd.DataFrame())
    context = ScoringContext(
        bundle.perfume_metadata,
        bundle.perfume_embeddings,
        raw_embeddings=np.load(Path(args.embeddings_dir) / "perfume_embeddings.npy").astype(np.float32),
        train_edges=train_edges,
        positive_threshold=args.wilson_threshold,
    )

    summary, details = evaluate_baselines(
        bundle=bundle,
        edges=eval_edges,
        args=args,
    )
    summary.to_csv(output_dir / "baseline_metrics_recomputed.csv", index=False)

    labeled_edges = label_edges(eval_edges, args.wilson_threshold, args.negative_threshold)
    labeled_edges = labeled_edges.loc[labeled_edges["target_label"].isin([0, 1])].copy()
    pair_features = context.features_for_pairs(labeled_edges, include_rank=True)
    pair_features.to_csv(output_dir / "diagnostic_pair_features.csv", index=False)

    per_anchor = build_per_anchor_metrics(details, eval_edges, train_edges)
    per_anchor.to_csv(output_dir / "per_anchor_metrics.csv", index=False)

    stratified = build_stratified_metrics(details, eval_edges, context, args)
    stratified.to_csv(output_dir / "stratified_metrics.csv", index=False)

    correlations = build_correlations(pair_features)
    correlations.to_csv(output_dir / "pair_feature_correlations.csv", index=False)

    bootstrap = bootstrap_metrics(details, iterations=args.bootstrap_iterations, seed=args.seed)
    bootstrap.to_csv(output_dir / "bootstrap_metrics.csv", index=False)

    figure_paths = write_figures(pair_features, figures_dir, args.seed)
    sanity_text = render_sanity_checks(
        bundle=bundle,
        context=context,
        split_edges=split_edges,
        details=details,
        positive_features=context.features_for_pairs(
            eval_edges.loc[eval_edges["wilson_score"] >= args.wilson_threshold].copy(),
            include_rank=False,
        ),
        args=args,
    )
    (output_dir / "sanity_checks.md").write_text(sanity_text, encoding="utf-8")

    dataset_stats = dataset_statistics(eval_edges, split_edges, len(bundle.perfume_metadata), args)
    split_info = infer_split_policy(split_edges)
    failure_examples = mine_brief_failure_examples(details, context, eval_edges, args)

    metrics_payload = {
        "status": "complete",
        "config": {
            "embeddings_dir": str(args.embeddings_dir),
            "output_dir": str(output_dir),
            "wilson_threshold": args.wilson_threshold,
            "negative_threshold": args.negative_threshold,
            "bootstrap_iterations": args.bootstrap_iterations,
        },
        "dataset": dataset_stats,
        "split_policy": split_info,
        "baseline_summary": summary.to_dict(orient="records"),
        "top_correlations": correlations.head(20).to_dict(orient="records"),
        "figure_paths": [str(path) for path in figure_paths],
        "bootstrap_metrics_csv": str(output_dir / "bootstrap_metrics.csv"),
        "sanity_checks_md": str(output_dir / "sanity_checks.md"),
    }
    (output_dir / "diagnostic_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )

    report = render_diagnostic_report(
        summary=summary,
        dataset_stats=dataset_stats,
        split_info=split_info,
        correlations=correlations,
        bootstrap=bootstrap,
        failure_examples=failure_examples,
        figure_paths=figure_paths,
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    audit = render_audit(
        summary=summary,
        dataset_stats=dataset_stats,
        split_info=split_info,
        correlations=correlations,
        bootstrap=bootstrap,
        failure_examples=failure_examples,
        existing_outputs=inspect_existing_outputs(),
    )
    (docs_dir / "evaluation_audit.md").write_text(audit, encoding="utf-8")

    print(f"saved diagnostics: {output_dir}")
    print(f"saved audit: {docs_dir / 'evaluation_audit.md'}")


def evaluate_baselines(bundle, edges: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    scorers = build_baseline_scorers(
        bundle.perfume_metadata,
        embeddings_dir=args.embeddings_dir,
        seed=args.seed,
        layer_weights={
            "top": args.layer_weight_top,
            "heart": args.layer_weight_heart,
            "base": args.layer_weight_base,
        },
    )
    summary_rows: list[dict[str, Any]] = []
    detail_frames: list[pd.DataFrame] = []
    for scorer in scorers:
        result = evaluate_user_pair_ranking(
            edges=edges,
            score_provider=scorer.score_for_source,
            num_perfumes=len(bundle.perfume_metadata),
            wilson_threshold=args.wilson_threshold,
            negative_threshold=args.negative_threshold,
            scorer_name=scorer.name,
        )
        summary_rows.append(result.metrics)
        if not result.rows.empty:
            detail_frames.append(result.rows)
    summary = pd.DataFrame(summary_rows)
    if "weighted_ndcg_at_10" in summary.columns:
        summary = summary.sort_values("weighted_ndcg_at_10", ascending=False)
    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    return summary, details


def load_split_edges(num_perfumes: int) -> dict[str, pd.DataFrame]:
    split_edges: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = Path("outputs/splits") / f"reminds_me_{split}.csv"
        if path.exists():
            frame = load_edges([path], num_perfumes)
            if not frame.empty:
                frame["split"] = split
                split_edges[split] = frame
    return split_edges


def resolve_eval_edges(
    args: argparse.Namespace,
    num_perfumes: int,
    split_edges: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    if args.edges:
        return load_edges([Path(path) for path in args.edges], num_perfumes)
    if "test" in split_edges:
        return split_edges["test"].copy()
    for path in DEFAULT_EDGE_CANDIDATES:
        if path.exists():
            return load_edges([path], num_perfumes)
    return pd.DataFrame()


def label_edges(edges: pd.DataFrame, wilson_threshold: float, negative_threshold: float) -> pd.DataFrame:
    labeled = edges.copy()
    positive = labeled["wilson_score"] >= float(wilson_threshold)
    negative = (labeled["wilson_score"] <= float(negative_threshold)) | (
        (labeled["votes_no"] > labeled["votes_for"]) & (labeled["votes_no"] > 0)
    )
    labeled["target_label"] = np.where(positive, 1, np.where(negative, 0, np.nan))
    return labeled


def dataset_statistics(
    eval_edges: pd.DataFrame,
    split_edges: dict[str, pd.DataFrame],
    num_perfumes: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    positive = eval_edges["wilson_score"] >= float(args.wilson_threshold)
    negative = (eval_edges["wilson_score"] <= float(args.negative_threshold)) | (
        (eval_edges["votes_no"] > eval_edges["votes_for"]) & (eval_edges["votes_no"] > 0)
    )
    all_edges = pd.concat(split_edges.values(), ignore_index=True) if split_edges else eval_edges
    return {
        "evaluated_edges": int(len(eval_edges)),
        "evaluated_positive_edges": int(positive.sum()),
        "evaluated_negative_edges": int(negative.sum()),
        "evaluated_neutral_edges": int(len(eval_edges) - positive.sum() - negative.sum()),
        "unique_anchors_all_eval_edges": int(eval_edges["source_idx"].nunique()),
        "unique_anchors_positive_eval_edges": int(eval_edges.loc[positive, "source_idx"].nunique()),
        "unique_target_perfumes_all_eval_edges": int(eval_edges["target_idx"].nunique()),
        "unique_target_perfumes_positive_eval_edges": int(eval_edges.loc[positive, "target_idx"].nunique()),
        "candidate_perfumes": int(num_perfumes),
        "all_split_edges": int(len(all_edges)),
        "all_split_unique_anchors": int(all_edges["source_idx"].nunique()),
        "all_split_unique_targets": int(all_edges["target_idx"].nunique()),
    }


def infer_split_policy(split_edges: dict[str, pd.DataFrame]) -> dict[str, Any]:
    if not split_edges:
        return {"available": False, "policy": "unknown", "notes": "No split files found."}
    source_sets = {split: set(frame["source_id"].astype(str)) for split, frame in split_edges.items()}
    edge_sets = {
        split: set(zip(frame["source_id"].astype(str), frame["target_id"].astype(str), strict=False))
        for split, frame in split_edges.items()
    }
    source_overlaps: dict[str, int] = {}
    edge_overlaps: dict[str, int] = {}
    splits = sorted(split_edges)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            key = f"{left}_vs_{right}"
            source_overlaps[key] = len(source_sets[left] & source_sets[right])
            edge_overlaps[key] = len(edge_sets[left] & edge_sets[right])
    source_level = all(value == 0 for value in source_overlaps.values())
    edge_level = all(value == 0 for value in edge_overlaps.values())
    if source_level:
        policy = "source-perfume-level split"
    elif edge_level:
        policy = "edge-level split or non-overlapping edge split"
    else:
        policy = "overlapping or unknown split"
    return {
        "available": True,
        "policy": policy,
        "source_overlaps": source_overlaps,
        "edge_overlaps": edge_overlaps,
        "split_sizes": {
            split: {
                "edges": int(len(frame)),
                "sources": int(frame["source_id"].nunique()),
                "targets": int(frame["target_id"].nunique()),
            }
            for split, frame in split_edges.items()
        },
        "known_train_positives_removed_from_ranking": False,
        "ranking_candidate_policy": "Each positive target is ranked against all exported perfumes except the anchor itself.",
    }


def build_per_anchor_metrics(
    details: pd.DataFrame,
    eval_edges: pd.DataFrame,
    train_edges: pd.DataFrame,
) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()
    eval_degree = eval_edges.groupby("source_idx").size().rename("eval_anchor_degree")
    train_degree = train_edges.groupby("source_idx").size().rename("train_anchor_degree") if not train_edges.empty else None
    per_anchor = (
        details.groupby(["scorer", "source_idx", "source_id"], as_index=False)
        .agg(
            mrr=("reciprocal_rank", "mean"),
            hit_at_10=("hit_at_10", "mean"),
            ndcg_at_10=("ndcg_at_10", "mean"),
            positives=("target_idx", "count"),
            median_rank=("rank", "median"),
            mean_rank=("rank", "mean"),
        )
        .merge(eval_degree.reset_index(), on="source_idx", how="left")
    )
    if train_degree is not None:
        per_anchor = per_anchor.merge(train_degree.reset_index(), on="source_idx", how="left")
    else:
        per_anchor["train_anchor_degree"] = 0
    return per_anchor.fillna({"train_anchor_degree": 0})


def build_stratified_metrics(
    details: pd.DataFrame,
    eval_edges: pd.DataFrame,
    context: ScoringContext,
    args: argparse.Namespace,
) -> pd.DataFrame:
    positives = eval_edges.loc[eval_edges["wilson_score"] >= float(args.wilson_threshold)].copy()
    if positives.empty or details.empty:
        return pd.DataFrame()
    features = context.features_for_pairs(positives, include_rank=False)
    feature_cols = [
        "source_idx",
        "target_idx",
        "anchor_degree",
        "candidate_degree",
        "anchor_popularity",
        "candidate_popularity",
        "shared_note_count",
        "same_brand",
        "same_gender",
        "year_distance",
        "candidate_rating_count_log",
    ]
    merged = details.merge(features[feature_cols], on=["source_idx", "target_idx"], how="left")
    merged["anchor_degree_bucket"] = quantile_bucket(merged["anchor_degree"], "degree")
    merged["target_degree_bucket"] = quantile_bucket(merged["candidate_degree"], "degree")
    merged["anchor_popularity_bucket"] = quantile_bucket(merged["anchor_popularity"], "popularity")
    merged["target_popularity_bucket"] = quantile_bucket(merged["candidate_popularity"], "popularity")
    anchor_note_counts = [
        len(context.metadata.iloc[int(idx)].get("top_notes", []) or [])
        + len(context.metadata.iloc[int(idx)].get("heart_notes", []) or [])
        + len(context.metadata.iloc[int(idx)].get("base_notes", []) or [])
        for idx in merged["source_idx"].astype(int)
    ]
    merged["anchor_note_count_bucket"] = fixed_count_bucket(pd.Series(anchor_note_counts, index=merged.index))
    merged["shared_note_count_bucket"] = fixed_shared_bucket(merged["shared_note_count"])
    merged["same_brand_bucket"] = np.where(merged["same_brand"] >= 1.0, "same_brand", "different_brand")
    merged["same_gender_bucket"] = np.where(merged["same_gender"] >= 1.0, "same_gender", "different_gender")
    merged["year_distance_bucket"] = year_bucket(merged["year_distance"])
    merged["rating_count_bucket"] = quantile_bucket(merged["candidate_rating_count_log"], "rating_count")
    rows = []
    for dimension in (
        "anchor_degree_bucket",
        "target_degree_bucket",
        "anchor_popularity_bucket",
        "target_popularity_bucket",
        "anchor_note_count_bucket",
        "shared_note_count_bucket",
        "same_brand_bucket",
        "same_gender_bucket",
        "year_distance_bucket",
        "rating_count_bucket",
    ):
        grouped = merged.groupby(["scorer", dimension], dropna=False)
        for (scorer, bucket), group in grouped:
            rows.append(
                {
                    "stratum": dimension,
                    "bucket": str(bucket),
                    "scorer": scorer,
                    "positive_edges": int(len(group)),
                    "hit_at_10": float(group["hit_at_10"].mean()),
                    "mrr": float(group["reciprocal_rank"].mean()),
                    "ndcg_at_10": float(group["ndcg_at_10"].mean()),
                    "median_rank": float(group["rank"].median()),
                    "mean_rank": float(group["rank"].mean()),
                }
            )
    return pd.DataFrame(rows)


def build_correlations(pair_features: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        "embedding_cosine",
        "note_jaccard",
        "layer_weighted_note_jaccard",
        "tfidf_similarity",
        "accord_jaccard",
        "same_brand",
        "same_gender",
        "rating_value_diff",
        "rating_count_log_diff",
        "year_distance",
        "candidate_popularity",
        "metadata_composite_score",
        "anchor_degree",
        "candidate_degree",
        "known_train_edge",
        "train_shared_neighbors",
    ]
    rows = []
    for feature in feature_cols:
        if feature not in pair_features.columns:
            continue
        values = pd.to_numeric(pair_features[feature], errors="coerce")
        if values.notna().sum() < 3 or values.nunique(dropna=True) < 2:
            continue
        rows.append(
            {
                "feature": feature,
                "pearson_label": safe_corr(values, pair_features["target_label"], method="pearson"),
                "spearman_label": safe_corr(values, pair_features["target_label"], method="spearman"),
                "pearson_wilson_score": safe_corr(values, pair_features["wilson_score"], method="pearson"),
                "spearman_wilson_score": safe_corr(values, pair_features["wilson_score"], method="spearman"),
                "pearson_edge_weight": safe_corr(values, pair_features["edge_weight"], method="pearson"),
                "spearman_edge_weight": safe_corr(values, pair_features["edge_weight"], method="spearman"),
            }
        )
    correlations = pd.DataFrame(rows)
    if not correlations.empty:
        correlations["abs_spearman_label"] = correlations["spearman_label"].abs()
        correlations = correlations.sort_values("abs_spearman_label", ascending=False)
    return correlations


def safe_corr(left: pd.Series, right: pd.Series, method: str) -> float:
    frame = pd.DataFrame({"left": left, "right": pd.to_numeric(right, errors="coerce")}).dropna()
    if len(frame) < 3 or frame["left"].nunique() < 2 or frame["right"].nunique() < 2:
        return float("nan")
    return float(frame["left"].corr(frame["right"], method=method))


def bootstrap_metrics(details: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for scorer, group in details.groupby("scorer"):
        per_anchor = (
            group.groupby("source_idx")
            .agg(
                edge_count=("target_idx", "count"),
                hit10_sum=("hit_at_10", "sum"),
                rr_sum=("reciprocal_rank", "sum"),
                ndcg10_sum=("ndcg_at_10", "sum"),
                weighted_ndcg10_sum=("ndcg_at_10", lambda values: float(np.sum(values * group.loc[values.index, "edge_weight"]))),
                weight_sum=("edge_weight", "sum"),
            )
            .reset_index(drop=True)
        )
        actual = aggregate_anchor_sample(per_anchor)
        samples = []
        anchor_count = len(per_anchor)
        for _ in range(max(int(iterations), 1)):
            sampled = per_anchor.iloc[rng.integers(0, anchor_count, size=anchor_count)]
            samples.append(aggregate_anchor_sample(sampled))
        sample_df = pd.DataFrame(samples)
        for metric in ("hit_at_10", "mrr", "ndcg_at_10", "weighted_ndcg_at_10"):
            rows.append(
                {
                    "scorer": scorer,
                    "metric": metric,
                    "mean": actual[metric],
                    "ci_lower": float(sample_df[metric].quantile(0.025)),
                    "ci_upper": float(sample_df[metric].quantile(0.975)),
                    "bootstrap_unit": "anchor",
                    "iterations": int(iterations),
                    "anchors": int(anchor_count),
                }
            )
    return pd.DataFrame(rows)


def aggregate_anchor_sample(frame: pd.DataFrame) -> dict[str, float]:
    edge_count = max(float(frame["edge_count"].sum()), 1.0)
    weight_sum = max(float(frame["weight_sum"].sum()), 1e-12)
    return {
        "hit_at_10": float(frame["hit10_sum"].sum() / edge_count),
        "mrr": float(frame["rr_sum"].sum() / edge_count),
        "ndcg_at_10": float(frame["ndcg10_sum"].sum() / edge_count),
        "weighted_ndcg_at_10": float(frame["weighted_ndcg10_sum"].sum() / weight_sum),
    }


def write_figures(pair_features: pd.DataFrame, figures_dir: Path, seed: int) -> list[Path]:
    paths: list[Path] = []
    plot_specs = [
        ("embedding_cosine", "Embedding cosine"),
        ("note_jaccard", "Note Jaccard"),
        ("tfidf_similarity", "TF-IDF layered-note similarity"),
    ]
    for feature, title in plot_specs:
        path = figures_dir / f"{feature}_positive_negative_distribution.png"
        plot_distribution(pair_features, feature, title, path)
        paths.append(path)
    scatter_sample = pair_features.sample(min(len(pair_features), 10000), random_state=seed) if len(pair_features) else pair_features
    paths.append(
        plot_scatter(
            scatter_sample,
            x="note_jaccard",
            y="embedding_cosine",
            title="Embedding cosine vs note overlap",
            path=figures_dir / "embedding_cosine_vs_note_overlap.png",
        )
    )
    paths.append(
        plot_scatter(
            scatter_sample,
            x="metadata_composite_score",
            y="embedding_cosine",
            title="Embedding cosine vs metadata composite",
            path=figures_dir / "embedding_cosine_vs_metadata_composite.png",
        )
    )
    return paths


def plot_distribution(frame: pd.DataFrame, feature: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    positives = frame.loc[frame["target_label"] == 1, feature].dropna()
    negatives = frame.loc[frame["target_label"] == 0, feature].dropna()
    ax.hist(negatives, bins=50, alpha=0.55, density=True, label="negative", color="#667085")
    ax.hist(positives, bins=50, alpha=0.55, density=True, label="positive", color="#c2410c")
    ax.set_title(title)
    ax.set_xlabel(feature)
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_scatter(frame: pd.DataFrame, x: str, y: str, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = np.where(frame["target_label"] == 1, "#c2410c", "#667085")
    ax.scatter(frame[x], frame[y], s=8, alpha=0.35, c=colors)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def render_sanity_checks(
    bundle,
    context: ScoringContext,
    split_edges: dict[str, pd.DataFrame],
    details: pd.DataFrame,
    positive_features: pd.DataFrame,
    args: argparse.Namespace,
) -> str:
    metadata = bundle.perfume_metadata.copy()
    name_key = (
        metadata["brand"].fillna("").astype(str).str.lower().str.strip()
        + " / "
        + metadata["perfume_name"].fillna("").astype(str).str.lower().str.strip()
    )
    duplicate_ids = metadata["perfume_id"].duplicated(keep=False).sum()
    duplicate_names = int(name_key.duplicated(keep=False).sum())
    metadata_key = (
        name_key
        + " / "
        + metadata["top_notes"].apply(lambda values: ",".join(sorted(values or [])))
        + " / "
        + metadata["heart_notes"].apply(lambda values: ",".join(sorted(values or [])))
        + " / "
        + metadata["base_notes"].apply(lambda values: ",".join(sorted(values or [])))
    )
    highly_similar = int(metadata_key.duplicated(keep=False).sum())
    split_info = infer_split_policy(split_edges)
    leakage_lines = [
        f"- Split policy inferred as: {split_info.get('policy', 'unknown')}.",
        f"- Source overlaps: `{split_info.get('source_overlaps', {})}`.",
        f"- Edge overlaps: `{split_info.get('edge_overlaps', {})}`.",
        "- The current ranking evaluator does not remove known train positives from the all-perfume candidate set.",
        "- The stable export does not include a training manifest proving whether test edges were excluded during embedding training; this remains unresolved.",
    ]

    popularity_rows = []
    if not details.empty and not positive_features.empty:
        merged = details.merge(
            positive_features[
                ["source_idx", "target_idx", "candidate_degree", "candidate_rating_count_log"]
            ],
            on=["source_idx", "target_idx"],
            how="left",
        )
        for scorer, group in merged.groupby("scorer"):
            popularity_rows.append(
                {
                    "scorer": scorer,
                    "spearman_rank_candidate_degree": safe_corr(
                        group["rank"], group["candidate_degree"], method="spearman"
                    ),
                    "spearman_rank_rating_count": safe_corr(
                        group["rank"], group["candidate_rating_count_log"], method="spearman"
                    ),
                }
            )
    popularity = pd.DataFrame(popularity_rows)

    rng = np.random.default_rng(args.seed)
    n = len(context.embeddings)
    sample_size = min(100000, max(n, 1))
    a = rng.integers(0, n, size=sample_size)
    b = rng.integers(0, n, size=sample_size)
    mask = a != b
    sampled_cosines = np.sum(context.embeddings[a[mask]] * context.embeddings[b[mask]], axis=1)
    singular_values = np.linalg.svd(context.embeddings, compute_uv=False)
    proportions = singular_values / max(float(singular_values.sum()), 1e-12)
    effective_rank = float(np.exp(-np.sum(proportions * np.log(np.maximum(proportions, 1e-12)))))
    nn_sample = rng.choice(n, size=min(750, n), replace=False)
    nearest = []
    for idx in nn_sample:
        scores = context.embedding_scores(int(idx))
        scores[int(idx)] = -np.inf
        nearest.append(float(np.max(scores)))
    nearest_array = np.asarray(nearest, dtype=np.float64)

    lines = [
        "# Diagnostic Sanity Checks",
        "",
        "## Duplicate Perfumes",
        "",
        f"- Duplicate `perfume_id` rows: {int(duplicate_ids):,}.",
        f"- Rows sharing exact lowercase brand/name: {duplicate_names:,}.",
        f"- Rows sharing lowercase brand/name plus identical sorted note pyramid: {highly_similar:,}.",
        "",
        "## Leakage Checks",
        "",
        *leakage_lines,
        "",
        "## Popularity Leakage",
        "",
    ]
    if popularity.empty:
        lines.append("- No rank/popularity correlations could be computed.")
    else:
        lines.append(markdown_table(popularity))
    lines.extend(
        [
            "",
            "## Embedding Collapse Checks",
            "",
            f"- Sampled pairwise cosine mean: {float(np.mean(sampled_cosines)):.6f}.",
            f"- Sampled pairwise cosine p95: {float(np.quantile(sampled_cosines, 0.95)):.6f}.",
            f"- Sampled nearest-neighbor cosine mean over {len(nearest_array):,} anchors: {float(np.mean(nearest_array)):.6f}.",
            f"- Sampled nearest-neighbor cosine p95: {float(np.quantile(nearest_array, 0.95)):.6f}.",
            f"- Sampled anchors with nearest-neighbor cosine >= 0.999: {int((nearest_array >= 0.999).sum()):,}.",
            f"- Effective rank from embedding singular values: {effective_rank:.2f} of {context.embeddings.shape[1]} dimensions.",
            "",
            "Pairwise and nearest-neighbor cosine diagnostics are sampled to avoid materializing the full 24k x 24k similarity matrix.",
        ]
    )
    return "\n".join(lines) + "\n"


def mine_brief_failure_examples(
    details: pd.DataFrame,
    context: ScoringContext,
    eval_edges: pd.DataFrame,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    positives = eval_edges.loc[eval_edges["wilson_score"] >= float(args.wilson_threshold)].copy()
    if details.empty or positives.empty:
        return []
    pivot = details.pivot_table(
        index=["source_idx", "target_idx", "source_id", "target_id"],
        columns="scorer",
        values="rank",
        aggfunc="first",
    ).reset_index()
    examples = []
    specs = [
        ("note succeeds, embedding fails", "layer_weighted_note_jaccard", "current_model_embeddings"),
        ("embedding succeeds, note fails", "current_model_embeddings", "layer_weighted_note_jaccard"),
        ("metadata succeeds, embedding fails", "metadata_composite", "current_model_embeddings"),
    ]
    for label, winner, loser in specs:
        if winner not in pivot.columns or loser not in pivot.columns:
            continue
        subset = pivot.loc[(pivot[winner] <= 10) & (pivot[loser] > 10)].copy()
        if subset.empty:
            continue
        subset["gap"] = subset[loser] - subset[winner]
        row = subset.sort_values("gap", ascending=False).iloc[0]
        feature = context.feature_frame_for_source(int(row.source_idx), [int(row.target_idx)]).iloc[0]
        source = context.metadata.iloc[int(row.source_idx)]
        target = context.metadata.iloc[int(row.target_idx)]
        examples.append(
            {
                "case": label,
                "anchor": row_title(source),
                "target": row_title(target),
                "embedding_rank": int(row.get("current_model_embeddings", -1)),
                "note_rank": int(row.get("layer_weighted_note_jaccard", -1)),
                "metadata_rank": int(row.get("metadata_composite", -1)),
                "cosine": float(feature["embedding_cosine"]),
                "note_jaccard": float(feature["layer_weighted_note_jaccard"]),
                "shared_notes": int(feature["shared_note_count"]),
            }
        )
    return examples


def render_diagnostic_report(
    summary: pd.DataFrame,
    dataset_stats: dict[str, Any],
    split_info: dict[str, Any],
    correlations: pd.DataFrame,
    bootstrap: pd.DataFrame,
    failure_examples: list[dict[str, Any]],
    figure_paths: list[Path],
) -> str:
    lines = [
        "# Embedding Diagnostic Report",
        "",
        "## Dataset",
        "",
        f"- Evaluated positive edges: {dataset_stats['evaluated_positive_edges']:,}",
        f"- Evaluated negative edges: {dataset_stats['evaluated_negative_edges']:,}",
        f"- Unique positive anchors: {dataset_stats['unique_anchors_positive_eval_edges']:,}",
        f"- Candidate perfumes: {dataset_stats['candidate_perfumes']:,}",
        f"- Split policy: {split_info.get('policy', 'unknown')}.",
        "",
        "## Baseline Metrics",
        "",
        markdown_table(summary[display_metric_columns(summary)]),
        "",
        "## Signal Correlations",
        "",
    ]
    if correlations.empty:
        lines.append("No correlations could be computed.")
    else:
        lines.append(markdown_table(correlations.head(12)))
    lines.extend(["", "## Bootstrap Confidence Intervals", ""])
    if bootstrap.empty:
        lines.append("Bootstrap confidence intervals were not available.")
    else:
        lines.append(markdown_table(bootstrap.loc[bootstrap["metric"].isin(["hit_at_10", "mrr", "ndcg_at_10"])].head(24)))
    lines.extend(["", "## Failure Examples", ""])
    if failure_examples:
        lines.append(markdown_table(pd.DataFrame(failure_examples)))
    else:
        lines.append("No compact failure examples were found in the recomputed detail table.")
    lines.extend(["", "## Figures", ""])
    lines.extend(f"- `{path}`" for path in figure_paths)
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Embedding cosine is useful as an inspectable learned similarity signal, but in the current local evaluation it is weaker than deterministic note and metadata baselines.",
            "- The strongest deterministic baseline uses note-pyramid overlap plus accord, brand, gender, year, and popularity fields.",
            "- This supports conservative framing: the project is a structured fragrance embedding and retrieval benchmark, not sensory-panel ground truth.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_audit(
    summary: pd.DataFrame,
    dataset_stats: dict[str, Any],
    split_info: dict[str, Any],
    correlations: pd.DataFrame,
    bootstrap: pd.DataFrame,
    failure_examples: list[dict[str, Any]],
    existing_outputs: dict[str, Any],
) -> str:
    lines = [
        "# Evaluation Audit",
        "",
        "## Existing Outputs Inspected",
        "",
    ]
    for path, status in existing_outputs.items():
        lines.append(f"- `{path}`: {status}")
    lines.extend(
        [
            "",
            "## Exact Baseline Metrics",
            "",
            markdown_table(summary[display_metric_columns(summary)]),
            "",
            "## Dataset Size",
            "",
            f"- Evaluated positive edges: {dataset_stats['evaluated_positive_edges']:,}.",
            f"- Evaluated negative edges: {dataset_stats['evaluated_negative_edges']:,}.",
            f"- Evaluated neutral edges: {dataset_stats['evaluated_neutral_edges']:,}.",
            f"- Unique anchors across evaluated edges: {dataset_stats['unique_anchors_all_eval_edges']:,}.",
            f"- Unique anchors across positive evaluated edges: {dataset_stats['unique_anchors_positive_eval_edges']:,}.",
            f"- Unique target perfumes across evaluated edges: {dataset_stats['unique_target_perfumes_all_eval_edges']:,}.",
            f"- Candidate perfumes: {dataset_stats['candidate_perfumes']:,}.",
            "",
            "## Split Policy",
            "",
            f"- Inferred policy: {split_info.get('policy', 'unknown')}.",
            f"- Split sizes: `{split_info.get('split_sizes', {})}`.",
            f"- Source overlaps: `{split_info.get('source_overlaps', {})}`.",
            f"- Edge overlaps: `{split_info.get('edge_overlaps', {})}`.",
            "- The available split files are `outputs/splits/reminds_me_train.csv`, `outputs/splits/reminds_me_val.csv`, and `outputs/splits/reminds_me_test.csv` when present.",
            "- The current stable export does not contain a manifest proving which edges were used during model training; possible train/test leakage through the exported model cannot be excluded from files alone.",
            "",
            "## Ranking Protocol",
            "",
            "- Positive edges are resolved local `reminds_me` edges with `wilson_score >= 0.5` by default.",
            "- Negative edges are rows with `wilson_score <= 0.25` or more `votes_no` than `votes_for`.",
            "- Each positive target is ranked against all exported candidate perfumes, with only the anchor row forced to `-inf`.",
            "- Known train positives are not removed from the candidate set by the current evaluator.",
            "- Metrics include Hit@K, MRR, NDCG@K, weighted MRR, weighted NDCG@10, score margins, and constraint-violation rate against explicit negatives.",
            "",
            "## Baseline Definitions",
            "",
            "- `random`: deterministic source-seeded random scores.",
            "- `popularity_rating`: min-max combination of log rating count and rating value.",
            "- `note_jaccard`: global listed-note Jaccard overlap.",
            "- `layer_weighted_note_jaccard`: top/heart/base note overlap with fixed layer weights.",
            "- `tfidf_layered_notes`: TF-IDF cosine over layer-prefixed note terms.",
            "- `accord_jaccard`: listed accord Jaccard overlap.",
            "- `metadata_composite`: fixed deterministic mixture of layer-weighted notes, accords, same brand, same gender, year proximity, and popularity.",
            "- `current_model_embeddings`: cosine similarity of the stable exported perfume embeddings.",
            "",
            "## Baseline Information Use",
            "",
            "- Note and accord baselines use note-pyramid and accord metadata available in the stable export.",
            "- `metadata_composite` also uses brand, gender, year, rating value, and rating count. These fields may be unavailable to a model trained only from note pyramids and community-pair supervision; the export files alone do not prove the exact model feature set.",
            "- No baseline uses external data, APIs, scraped updates, or fabricated labels in this audit.",
            "",
            "## Confidence Intervals",
            "",
        ]
    )
    if bootstrap.empty:
        lines.append("Bootstrap estimates could not be computed.")
    else:
        lines.append(markdown_table(bootstrap.loc[bootstrap["metric"].isin(["hit_at_10", "mrr", "ndcg_at_10"])].head(24)))
    lines.extend(["", "## Correlation Summary", ""])
    if correlations.empty:
        lines.append("No pair-feature correlations were available.")
    else:
        lines.append(markdown_table(correlations.head(12)))
    lines.extend(["", "## Failure Examples", ""])
    if failure_examples:
        lines.append(markdown_table(pd.DataFrame(failure_examples)))
    else:
        lines.append("Failure examples require detail rows; none were available.")
    lines.extend(
        [
            "",
            "## Audit Conclusion",
            "",
            "The dominant weakness is confirmed: embedding cosine underperforms simple note and metadata baselines on this proxy community-similarity retrieval task. The likely reason is that the label source rewards explicit note overlap, brand flankers, popularity, and catalog metadata, while the embedding compresses those sparse exact-match cues into a dense representation. Hybrid ranking should therefore be evaluated as a separate question rather than assumed from embedding quality.",
        ]
    )
    return "\n".join(lines) + "\n"


def inspect_existing_outputs() -> dict[str, str]:
    paths = [
        "outputs/evaluation/research_eval.json",
        "outputs/evaluation/research_eval_summary.csv",
        "outputs/evaluation/research_eval_report.md",
        "outputs/evaluation/contextual_transport_v1_eval_summary.csv",
        "outputs/experiments/contextual_transport_v1/reports/user_pair_metrics.csv",
    ]
    result = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            result[path] = "missing"
        else:
            result[path] = f"present ({p.stat().st_size:,} bytes)"
    return result


def display_metric_columns(summary: pd.DataFrame) -> list[str]:
    return [
        column
        for column in (
            "scorer",
            "hit_at_5",
            "hit_at_10",
            "mrr",
            "weighted_mrr",
            "ndcg_at_10",
            "weighted_ndcg_at_10",
            "positive_edges_evaluated",
            "negative_edges_evaluated",
            "median_rank",
            "mean_rank",
        )
        if column in summary.columns
    ]


def quantile_bucket(series: pd.Series, prefix: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if values.nunique() <= 1:
        return pd.Series([f"{prefix}:all"] * len(values), index=series.index)
    try:
        return pd.qcut(values, q=min(4, values.nunique()), duplicates="drop").astype(str)
    except ValueError:
        return pd.cut(values, bins=min(4, values.nunique()), duplicates="drop").astype(str)


def fixed_count_bucket(series: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce").fillna(0),
        bins=[-0.1, 4, 8, 12, np.inf],
        labels=["0-4", "5-8", "9-12", "13+"],
    ).astype(str)


def fixed_shared_bucket(series: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce").fillna(0),
        bins=[-0.1, 0, 1, 2, 4, np.inf],
        labels=["0", "1", "2", "3-4", "5+"],
    ).astype(str)


def year_bucket(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    labels = pd.cut(
        values.fillna(999),
        bins=[-0.1, 2, 10, 25, 50, np.inf],
        labels=["0-2", "3-10", "11-25", "26-50", "missing_or_50+"],
    ).astype(str)
    return labels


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
    parser.add_argument("--output-dir", default="outputs/evaluation/diagnostics")
    parser.add_argument("--edges", nargs="*", default=None)
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--layer-weight-top", type=float, default=0.25)
    parser.add_argument("--layer-weight-heart", type=float, default=0.35)
    parser.add_argument("--layer-weight-base", type=float, default=0.40)
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
