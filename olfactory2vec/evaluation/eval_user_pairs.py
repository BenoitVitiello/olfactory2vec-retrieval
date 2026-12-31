"""Compare current embeddings against local user-pair baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.evaluation.data import (
    DEFAULT_FRA_CSV_CANDIDATES,
    DEFAULT_REMINDS_ME_CANDIDATES,
    load_edges_table,
    load_evaluation_frame,
    require_existing_path,
)
from olfactory2vec.evaluation.metrics import evaluate_user_pair_ranking


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fra_csv = require_existing_path(args.fra_csv, DEFAULT_FRA_CSV_CANDIDATES, "fra_cleaned.csv")
    reminds_me = require_existing_path(
        args.reminds_me_jsonl,
        DEFAULT_REMINDS_ME_CANDIDATES,
        "reminds_me JSONL",
    )
    df = load_evaluation_frame(
        fra_csv=fra_csv,
        reminds_me_path=reminds_me,
        embeddings_dir=args.embeddings_dir,
        prefer_embedding_metadata=not args.ignore_embedding_metadata,
        augment_from_reminds_me=args.augment_from_reminds_me,
    )
    edges = load_edges_table(
        df,
        reminds_me,
        min_total_votes=args.min_total_votes,
        wilson_z=args.wilson_z,
        similarity_formula=args.similarity_formula,
        confidence_formula=args.confidence_formula,
        confidence_tau=args.confidence_tau,
        max_warnings=args.max_warnings,
    )
    if edges.empty:
        raise SystemExit("No resolved user-pair edges found for evaluation.")

    scorers = build_baseline_scorers(
        df,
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
            num_perfumes=len(df),
            wilson_threshold=args.wilson_threshold,
            negative_threshold=args.negative_threshold,
            scorer_name=scorer.name,
        )
        metrics = result.metrics
        metrics["coverage_notes_covered"] = _note_coverage(df)
        summary_rows.append(metrics)
        if not result.rows.empty:
            detail_frames.append(result.rows)

    summary = pd.DataFrame(summary_rows).sort_values("weighted_ndcg_at_10", ascending=False)
    summary_path = output_path.with_name(output_path.stem + "_summary.csv")
    details_path = output_path.with_name(output_path.stem + "_details.csv")
    summary.to_csv(summary_path, index=False)
    if detail_frames:
        pd.concat(detail_frames, ignore_index=True).to_csv(details_path, index=False)

    payload = {
        "config": {
            "embeddings_dir": str(args.embeddings_dir),
            "fra_csv": str(fra_csv),
            "reminds_me_jsonl": str(reminds_me),
            "min_total_votes": args.min_total_votes,
            "wilson_threshold": args.wilson_threshold,
            "negative_threshold": args.negative_threshold,
            "seed": args.seed,
        },
        "data": {
            "perfumes": int(len(df)),
            "resolved_edges": int(len(edges)),
            "positive_edges": int((edges["wilson_score"] >= args.wilson_threshold).sum()),
            "negative_edges": int(
                (
                    (edges["wilson_score"] <= args.negative_threshold)
                    | ((edges["votes_no"] > edges["votes_for"]) & (edges["votes_no"] > 0))
                ).sum()
            ),
            "notes_covered": int(_note_coverage(df)),
        },
        "summary": summary.to_dict(orient="records"),
        "summary_csv": str(summary_path),
        "details_csv": str(details_path) if detail_frames else "",
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"saved evaluation json: {output_path}")
    print(f"saved summary csv: {summary_path}")
    if detail_frames:
        print(f"saved details csv: {details_path}")


def _note_coverage(df: pd.DataFrame) -> int:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        for row_notes in df[column]:
            notes.update(row_notes or [])
    return len(notes)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--reminds-me-jsonl", default="data/fragrantica/fragrantica_flaresolverr.jsonl")
    parser.add_argument("--min-total-votes", type=float, default=3.0)
    parser.add_argument("--wilson-z", type=float, default=1.64)
    parser.add_argument(
        "--similarity-formula",
        choices=("wilson", "ratio", "ratio_confidence"),
        default="wilson",
    )
    parser.add_argument(
        "--confidence-formula",
        choices=("log", "sqrt", "bounded", "none"),
        default="log",
    )
    parser.add_argument("--confidence-tau", type=float, default=10.0)
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--layer-weight-top", type=float, default=0.25)
    parser.add_argument("--layer-weight-heart", type=float, default=0.35)
    parser.add_argument("--layer-weight-base", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-warnings", type=int, default=10)
    parser.add_argument("--ignore-embedding-metadata", action="store_true")
    parser.add_argument("--no-augment-from-reminds-me", dest="augment_from_reminds_me", action="store_false")
    parser.set_defaults(augment_from_reminds_me=True)
    parser.add_argument("--output", default="outputs/evaluation/user_pair_eval.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
