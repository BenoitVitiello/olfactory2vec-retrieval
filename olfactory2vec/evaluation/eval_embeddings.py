"""Research evaluation entry point for the stable embedding export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.evaluation.metrics import evaluate_user_pair_ranking
from olfactory2vec.research import all_notes, load_research_export


DEFAULT_EDGE_CANDIDATES = (
    Path("outputs/splits/reminds_me_test.csv"),
    Path("outputs/splits/reminds_me_val.csv"),
    Path("outputs/splits/reminds_me_train.csv"),
)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_name(output_path.stem + "_summary.csv")
    details_path = output_path.with_name(output_path.stem + "_details.csv")
    report_path = output_path.with_name(output_path.stem + "_report.md")

    try:
        bundle = load_research_export(args.embeddings_dir)
    except Exception as exc:
        payload = blocked_payload(args, f"Could not load stable export: {exc}")
        write_outputs(payload, pd.DataFrame(), pd.DataFrame(), output_path, summary_path, details_path, report_path)
        raise SystemExit(str(exc)) from exc

    edge_paths = resolve_edge_paths(args)
    if not edge_paths:
        payload = partial_payload(
            args=args,
            bundle=bundle,
            status="partial",
            message="No local reminds_me edge table was found. Retrieval metrics were not computed.",
            edge_paths=[],
        )
        write_outputs(payload, pd.DataFrame(), pd.DataFrame(), output_path, summary_path, details_path, report_path)
        print(f"wrote partial evaluation report: {report_path}")
        return

    edges = load_edges(edge_paths, num_perfumes=len(bundle.perfume_metadata))
    if edges.empty:
        payload = partial_payload(
            args=args,
            bundle=bundle,
            status="partial",
            message="Edge tables were found but no valid source/target index rows were usable.",
            edge_paths=edge_paths,
        )
        write_outputs(payload, pd.DataFrame(), pd.DataFrame(), output_path, summary_path, details_path, report_path)
        print(f"wrote partial evaluation report: {report_path}")
        return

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
        metrics = dict(result.metrics)
        metrics["coverage_notes_covered"] = note_coverage(bundle.perfume_metadata)
        summary_rows.append(metrics)
        if not result.rows.empty:
            detail_frames.append(result.rows)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty and "weighted_ndcg_at_10" in summary.columns:
        summary = summary.sort_values("weighted_ndcg_at_10", ascending=False)
    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()

    payload = {
        "status": "complete",
        "config": {
            "embeddings_dir": str(args.embeddings_dir),
            "edge_paths": [str(path) for path in edge_paths],
            "wilson_threshold": args.wilson_threshold,
            "negative_threshold": args.negative_threshold,
            "seed": args.seed,
        },
        "data": {
            "perfumes": int(len(bundle.perfume_metadata)),
            "export_notes": int(len(bundle.note_metadata)),
            "metadata_note_terms": int(note_coverage(bundle.perfume_metadata)),
            "embedding_dim": int(bundle.perfume_embeddings.shape[1]),
            "edges": int(len(edges)),
            "positive_edges": int((edges["wilson_score"] >= args.wilson_threshold).sum()),
            "negative_edges": int(
                (
                    (edges["wilson_score"] <= args.negative_threshold)
                    | ((edges["votes_no"] > edges["votes_for"]) & (edges["votes_no"] > 0))
                ).sum()
            ),
        },
        "summary": summary.to_dict(orient="records"),
        "summary_csv": str(summary_path),
        "details_csv": str(details_path) if not details.empty else "",
        "report_md": str(report_path),
    }
    write_outputs(payload, summary, details, output_path, summary_path, details_path, report_path)
    print(summary.to_string(index=False))
    print(f"saved evaluation json: {output_path}")
    print(f"saved summary csv: {summary_path}")
    print(f"saved report: {report_path}")


def resolve_edge_paths(args: argparse.Namespace) -> list[Path]:
    """Resolve local edge tables from arguments or default split outputs."""

    if args.edges:
        requested = [Path(path) for path in args.edges]
        return [path for path in requested if path.exists()]
    if args.all_splits:
        return [path for path in DEFAULT_EDGE_CANDIDATES if path.exists()]
    for path in DEFAULT_EDGE_CANDIDATES:
        if path.exists():
            return [path]
    return []


def load_edges(paths: list[Path], num_perfumes: int) -> pd.DataFrame:
    """Load and validate resolved edge split CSVs."""

    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        required = {"source_idx", "target_idx", "source_id", "target_id", "wilson_score"}
        missing = required.difference(frame.columns)
        if missing:
            continue
        if "votes_for" not in frame.columns:
            frame["votes_for"] = 0.0
        if "votes_no" not in frame.columns:
            frame["votes_no"] = 0.0
        if "edge_weight" not in frame.columns:
            frame["edge_weight"] = 1.0
        frame["source_idx"] = pd.to_numeric(frame["source_idx"], errors="coerce")
        frame["target_idx"] = pd.to_numeric(frame["target_idx"], errors="coerce")
        frame = frame.dropna(subset=["source_idx", "target_idx"]).copy()
        frame["source_idx"] = frame["source_idx"].astype(int)
        frame["target_idx"] = frame["target_idx"].astype(int)
        frame = frame[
            frame["source_idx"].between(0, num_perfumes - 1)
            & frame["target_idx"].between(0, num_perfumes - 1)
        ].copy()
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    edges = pd.concat(frames, ignore_index=True)
    edges = edges.drop_duplicates(subset=["source_idx", "target_idx", "wilson_score"])
    return edges


def note_coverage(df: pd.DataFrame) -> int:
    """Count distinct note terms in parsed metadata."""

    notes: set[str] = set()
    for _, row in df.iterrows():
        notes.update(all_notes(row))
    return len(notes)


def partial_payload(
    args: argparse.Namespace,
    bundle,
    status: str,
    message: str,
    edge_paths: list[Path],
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "config": {
            "embeddings_dir": str(args.embeddings_dir),
            "edge_paths": [str(path) for path in edge_paths],
            "wilson_threshold": args.wilson_threshold,
            "negative_threshold": args.negative_threshold,
            "seed": args.seed,
        },
        "data": {
            "perfumes": int(len(bundle.perfume_metadata)),
            "export_notes": int(len(bundle.note_metadata)),
            "metadata_note_terms": int(note_coverage(bundle.perfume_metadata)),
            "embedding_dim": int(bundle.perfume_embeddings.shape[1]),
            "edges": 0,
            "positive_edges": 0,
            "negative_edges": 0,
        },
        "summary": [],
    }


def blocked_payload(args: argparse.Namespace, message: str) -> dict[str, Any]:
    return {
        "status": "blocked",
        "message": message,
        "config": {"embeddings_dir": str(args.embeddings_dir)},
        "data": {},
        "summary": [],
    }


def write_outputs(
    payload: dict[str, Any],
    summary: pd.DataFrame,
    details: pd.DataFrame,
    output_path: Path,
    summary_path: Path,
    details_path: Path,
    report_path: Path,
) -> None:
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    summary.to_csv(summary_path, index=False)
    if not details.empty:
        details.to_csv(details_path, index=False)
    report_path.write_text(render_report(payload, summary), encoding="utf-8")


def render_report(payload: dict[str, Any], summary: pd.DataFrame) -> str:
    """Render a concise Markdown report."""

    lines = [
        "# Olfactory2Vec Research Evaluation",
        "",
        f"Status: `{payload.get('status', 'unknown')}`",
        "",
    ]
    if payload.get("message"):
        lines.extend([str(payload["message"]), ""])

    data = payload.get("data", {})
    if data:
        lines.extend(
            [
                "## Data",
                "",
                f"- Perfumes: {int(data.get('perfumes', 0)):,}",
                f"- Export notes: {int(data.get('export_notes', 0)):,}",
                f"- Metadata note terms: {int(data.get('metadata_note_terms', 0)):,}",
                f"- Embedding dimension: {int(data.get('embedding_dim', 0)):,}",
                f"- Evaluated edges: {int(data.get('edges', 0)):,}",
                f"- Positive edges: {int(data.get('positive_edges', 0)):,}",
                f"- Negative edges: {int(data.get('negative_edges', 0)):,}",
                "",
            ]
        )

    if not summary.empty:
        display_columns = [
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
            )
            if column in summary.columns
        ]
        lines.extend(["## Metrics", "", markdown_table(summary[display_columns]), ""])

    lines.extend(
        [
            "## Interpretation Notes",
            "",
            "- Metrics use local `reminds_me` community-similarity edges as proxy perceptual supervision.",
            "- These edges are noisy and may reflect popularity, clone relations, memory, and community bias.",
            "- This evaluation is not a sensory-panel study and should not be treated as sensory-panel ground truth.",
        ]
    )
    return "\n".join(lines) + "\n"


def markdown_table(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a GitHub-flavored Markdown table."""

    headers = [str(column) for column in df.columns]
    rows = []
    for _, row in df.iterrows():
        values = []
        for column in df.columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        rows.append(values)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for values in rows:
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--edges", nargs="*", default=None, help="Optional resolved edge CSV paths.")
    parser.add_argument("--all-splits", action="store_true", help="Evaluate on train, val, and test splits if present.")
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--layer-weight-top", type=float, default=0.25)
    parser.add_argument("--layer-weight-heart", type=float, default=0.35)
    parser.add_argument("--layer-weight-base", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/evaluation/research_eval.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
