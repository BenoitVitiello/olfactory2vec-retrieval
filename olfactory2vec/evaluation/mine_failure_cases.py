"""Mine concrete retrieval failure cases across deterministic scorers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.diagnose_embeddings import label_edges, load_split_edges
from olfactory2vec.research import (
    different_notes,
    join_terms,
    load_research_export,
    row_title,
    shared_accords,
    shared_note_layers,
)
from olfactory2vec.scoring import ScoringContext, load_hybrid_weights, rank_of_target


SCORERS = ("embedding_cosine", "note_overlap", "metadata_composite", "hybrid")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = load_research_export(args.embeddings_dir)
    split_edges = load_split_edges(len(bundle.perfume_metadata))
    if "test" not in split_edges:
        raise SystemExit("Missing outputs/splits/reminds_me_test.csv for failure-case mining.")
    train_edges = split_edges.get("train", pd.DataFrame())
    test_edges = label_edges(split_edges["test"], args.wilson_threshold, args.negative_threshold)
    context = ScoringContext(
        bundle.perfume_metadata,
        bundle.perfume_embeddings,
        raw_embeddings=np.load(Path(args.embeddings_dir) / "perfume_embeddings.npy").astype(np.float32),
        train_edges=train_edges,
        positive_threshold=args.wilson_threshold,
    )
    weights = load_hybrid_weights(args.hybrid_weights)
    rank_frame = build_rank_frame(test_edges, context, weights)
    rank_frame.to_csv(output_path.with_suffix(".csv"), index=False)
    output_path.write_text(render_failure_report(rank_frame, context, args.max_cases), encoding="utf-8")
    print(f"saved failure cases: {output_path}")


def build_rank_frame(
    edges: pd.DataFrame,
    context: ScoringContext,
    hybrid_weights: dict[str, float],
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    relevant_edges = edges.loc[edges["target_label"].isin([0, 1])].copy()
    for source_idx, group in relevant_edges.groupby("source_idx", sort=False):
        source_idx = int(source_idx)
        score_vectors = {
            scorer: context.score_vector(source_idx, scorer, hybrid_weights)
            for scorer in SCORERS
        }
        for scores in score_vectors.values():
            scores[source_idx] = -np.inf
        candidates = group["target_idx"].astype(int).tolist()
        features = context.feature_frame_for_source(source_idx, candidates, include_rank=False).reset_index(drop=True)
        edge_part = group.reset_index(drop=True)
        combined = pd.concat([edge_part, features.drop(columns=["candidate_idx"])], axis=1)
        for scorer, scores in score_vectors.items():
            combined[f"{scorer}_rank"] = [
                rank_of_target(scores, int(target_idx)) for target_idx in combined["target_idx"]
            ]
            combined[f"{scorer}_score"] = [float(scores[int(target_idx)]) for target_idx in combined["target_idx"]]
        rows.append(combined)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def render_failure_report(rank_frame: pd.DataFrame, context: ScoringContext, max_cases: int) -> str:
    lines = [
        "# Retrieval Failure Cases",
        "",
        "Cases use local source-held-out test edges. Positive and negative labels are derived from the same Wilson-score thresholds as the evaluation.",
        "",
    ]
    if rank_frame.empty:
        lines.append("No labeled test edges were available.")
        return "\n".join(lines) + "\n"

    case_specs = [
        (
            "Note overlap succeeds but embedding fails",
            (rank_frame["target_label"] == 1)
            & (rank_frame["note_overlap_rank"] <= 10)
            & (rank_frame["embedding_cosine_rank"] > 10),
            lambda frame: frame.assign(gap=frame["embedding_cosine_rank"] - frame["note_overlap_rank"]).sort_values(
                "gap", ascending=False
            ),
        ),
        (
            "Embedding succeeds but note overlap fails",
            (rank_frame["target_label"] == 1)
            & (rank_frame["embedding_cosine_rank"] <= 10)
            & (rank_frame["note_overlap_rank"] > 10),
            lambda frame: frame.assign(gap=frame["note_overlap_rank"] - frame["embedding_cosine_rank"]).sort_values(
                "gap", ascending=False
            ),
        ),
        (
            "Metadata composite succeeds but embedding fails",
            (rank_frame["target_label"] == 1)
            & (rank_frame["metadata_composite_rank"] <= 10)
            & (rank_frame["embedding_cosine_rank"] > 10),
            lambda frame: frame.assign(gap=frame["embedding_cosine_rank"] - frame["metadata_composite_rank"]).sort_values(
                "gap", ascending=False
            ),
        ),
        (
            "Embedding ranks false positives with high cosine",
            rank_frame["target_label"] == 0,
            lambda frame: frame.sort_values(
                ["embedding_cosine_rank", "embedding_cosine"], ascending=[True, False]
            ),
        ),
        (
            "Positive pair has low cosine but high note overlap",
            rank_frame["target_label"] == 1,
            lambda frame: frame.assign(
                low_cosine_high_overlap=frame["layer_weighted_note_jaccard"] - frame["embedding_cosine"]
            ).sort_values("low_cosine_high_overlap", ascending=False),
        ),
        (
            "Positive pair has high cosine but low note overlap",
            rank_frame["target_label"] == 1,
            lambda frame: frame.assign(
                high_cosine_low_overlap=frame["embedding_cosine"] - frame["layer_weighted_note_jaccard"]
            ).sort_values("high_cosine_low_overlap", ascending=False),
        ),
    ]
    for title, mask, sorter in case_specs:
        subset = sorter(rank_frame.loc[mask].copy()).head(max_cases)
        lines.extend(["## " + title, ""])
        if subset.empty:
            lines.extend(["No examples found for this condition.", ""])
            continue
        for _, row in subset.iterrows():
            lines.extend(format_case(row, context))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_case(row: pd.Series, context: ScoringContext) -> list[str]:
    source = context.metadata.iloc[int(row["source_idx"])]
    target = context.metadata.iloc[int(row["target_idx"])]
    shared = shared_note_layers(source, target)
    accords = shared_accords(source, target)
    diffs = different_notes(source, target)
    label = "positive" if int(row["target_label"]) == 1 else "negative"
    lines = [
        f"### {row_title(source)} -> {row_title(target)}",
        "",
        f"- Edge label: {label}; Wilson score: {float(row['wilson_score']):.4f}; votes for/no: {float(row.get('votes_for', 0)):.0f}/{float(row.get('votes_no', 0)):.0f}.",
        f"- Ranks: embedding {int(row['embedding_cosine_rank'])}, note overlap {int(row['note_overlap_rank'])}, metadata {int(row['metadata_composite_rank'])}, hybrid {int(row['hybrid_rank'])}.",
        f"- Scores: cosine {float(row['embedding_cosine']):.4f}, layer-weighted note Jaccard {float(row['layer_weighted_note_jaccard']):.4f}, TF-IDF {float(row['tfidf_similarity']):.4f}, metadata {float(row['metadata_composite_score']):.4f}.",
        f"- Shared top notes: {join_terms(shared['top']) or 'none'}.",
        f"- Shared heart notes: {join_terms(shared['heart']) or 'none'}.",
        f"- Shared base notes: {join_terms(shared['base']) or 'none'}.",
        f"- Shared accords: {join_terms(accords) or 'none'}.",
        f"- Candidate-only notes: {join_terms(diffs, limit=12) or 'none'}.",
        f"- Likely failure mode: {failure_explanation(row, shared, accords)}",
    ]
    return lines


def failure_explanation(row: pd.Series, shared: dict[str, list[str]], accords: list[str]) -> str:
    shared_note_count = sum(len(values) for values in shared.values())
    if int(row["target_label"]) == 0 and int(row["embedding_cosine_rank"]) <= 25:
        return "embedding proximity ranks an explicit negative highly, suggesting dense similarity is not aligned with this community edge."
    if int(row["note_overlap_rank"]) <= 10 and int(row["embedding_cosine_rank"]) > 10:
        return "exact note-pyramid overlap is stronger than dense embedding proximity for this proxy label."
    if int(row["embedding_cosine_rank"]) <= 10 and int(row["note_overlap_rank"]) > 10:
        return "the embedding retrieves a positive with limited exact listed-note overlap, a case where dense representation may add signal."
    if shared_note_count == 0 and not accords:
        return "the pair has little metadata overlap, so a positive label may reflect unobserved context, popularity, or missing notes."
    return "ranking disagreement appears driven by different weighting of exact notes, accords, brand, and dense embedding similarity."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--output", default="outputs/evaluation/failure_cases.md")
    parser.add_argument("--hybrid-weights", default="outputs/evaluation/hybrid_ranker/hybrid_weights.json")
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--max-cases", type=int, default=5)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
