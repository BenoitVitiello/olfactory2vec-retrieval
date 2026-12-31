"""Run the current-data Olfactory2Vec evaluation improvement pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir = Path("outputs/evaluation")
    splits_dir = Path("outputs/splits")
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    require_file(args.fra_csv, "fra_cleaned.csv")
    require_file(args.reminds_me_jsonl, "reminds_me JSONL")
    require_file(Path(args.base_embeddings_dir) / "perfume_embeddings.npy", "perfume embeddings")

    run(
        [
            "python3",
            "-m",
            "olfactory2vec.export.validate_export",
            "--embeddings-dir",
            args.base_embeddings_dir,
            "--expected-dim",
            str(args.expected_dim),
        ]
    )
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.evaluation.split_user_pairs",
            "--fra-csv",
            args.fra_csv,
            "--reminds-me-jsonl",
            args.reminds_me_jsonl,
            "--embeddings-dir",
            args.base_embeddings_dir,
            "--output-dir",
            str(splits_dir),
            "--split-mode",
            args.split_mode,
            "--seed",
            str(args.seed),
            "--min-total-votes",
            str(args.min_total_votes),
            "--max-warnings",
            "0",
        ]
    )
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.training.mine_hard_negatives",
            "--embeddings-dir",
            args.base_embeddings_dir,
            "--fra-csv",
            args.fra_csv,
            "--reminds-me-splits",
            str(splits_dir),
            "--output",
            str(splits_dir / "hard_negatives.csv"),
            "--max-negatives-per-positive",
            str(args.max_negatives_per_positive),
        ]
    )
    eval_json = evaluation_dir / f"{args.experiment_name}_eval.json"
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.evaluation.eval_user_pairs",
            "--embeddings-dir",
            args.base_embeddings_dir,
            "--fra-csv",
            args.fra_csv,
            "--reminds-me-jsonl",
            args.reminds_me_jsonl,
            "--min-total-votes",
            str(args.min_total_votes),
            "--wilson-threshold",
            str(args.wilson_threshold),
            "--output",
            str(eval_json),
            "--max-warnings",
            "0",
        ]
    )
    synthetic_json = evaluation_dir / f"{args.experiment_name}_synthetic_query_eval.json"
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.evaluation.eval_synthetic_queries",
            "--embeddings-dir",
            args.base_embeddings_dir,
            "--fra-csv",
            args.fra_csv,
            "--output",
            str(synthetic_json),
            "--max-queries",
            str(args.synthetic_queries),
            "--seed",
            str(args.seed),
        ]
    )
    report_path = output_dir / "report.md"
    write_report(
        report_path=report_path,
        args=args,
        eval_json=eval_json,
        synthetic_json=synthetic_json,
        splits_dir=splits_dir,
    )
    print(f"saved final report: {report_path}")


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def require_file(path: str | Path, label: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def write_report(
    report_path: Path,
    args: argparse.Namespace,
    eval_json: Path,
    synthetic_json: Path,
    splits_dir: Path,
) -> None:
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    synthetic_payload = json.loads(synthetic_json.read_text(encoding="utf-8"))
    split_summary = pd.read_csv(splits_dir / "reminds_me_split_summary.csv")
    hard_negatives = pd.read_csv(splits_dir / "hard_negatives.csv")
    baseline_summary = pd.DataFrame(eval_payload["summary"])
    lines = [
        f"# {args.experiment_name}",
        "",
        "## Scope",
        "",
        "Current-data evaluation improvement run. No scraping, downloads, APIs, or new datasets.",
        "This runner prepares the evaluation, splits, hard negatives, and diagnostics consumed by `scripts/train_contextual_perception_v3.sh`.",
        "",
        "## Data",
        "",
        f"- fra_csv: `{args.fra_csv}`",
        f"- reminds_me_jsonl: `{args.reminds_me_jsonl}`",
        f"- embeddings_dir: `{args.base_embeddings_dir}`",
        "",
        "## Split Counts",
        "",
        "```text",
        split_summary.to_string(index=False),
        "```",
        "",
        "## Hard Negatives",
        "",
        "```text",
        hard_negatives.groupby("negative_type").size().rename("count").reset_index().to_string(index=False),
        "```",
        "",
        "## Baseline Comparison",
        "",
        "```text",
        baseline_summary[
            [
                "scorer",
                "hit_at_10",
                "mrr",
                "weighted_mrr",
                "ndcg_at_10",
                "weighted_ndcg_at_10",
                "positive_negative_margin",
            ]
        ].to_string(index=False),
        "```",
        "",
        "## Synthetic Query Diagnostics",
        "",
        "```json",
        json.dumps(synthetic_payload["summary"], indent=2),
        "```",
        "",
        "## Known Limitations",
        "",
        "- User-pair labels are a community-similarity proxy, not sensory-panel ground truth.",
        "- Synthetic queries are generated from metadata and are diagnostic only.",
        "- Current export embeddings underperform simple metadata/note baselines on the full resolved user-pair table, so fine-tuning should use these baselines as a floor.",
        "- This runner does not launch the neural fine-tuning step; run `scripts/train_contextual_perception_v3.sh` after it completes.",
        "",
        "## Recommended Next Experiment",
        "",
        "Run `scripts/train_contextual_perception_v3.sh`, then compare its exported embeddings against the baseline table above before publishing.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--reminds-me-jsonl", default="data/fragrantica/fragrantica_flaresolverr.jsonl")
    parser.add_argument("--base-embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--experiment-name", default="contextual_transport_v2_current_data")
    parser.add_argument("--output-dir", default="outputs/experiments/contextual_transport_v2_current_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-dim", type=int, default=128)
    parser.add_argument("--split-mode", choices=("edge", "source"), default="source")
    parser.add_argument("--min-total-votes", type=float, default=3.0)
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--max-negatives-per-positive", type=int, default=10)
    parser.add_argument("--synthetic-queries", type=int, default=120)
    return parser.parse_args()


if __name__ == "__main__":
    main()
