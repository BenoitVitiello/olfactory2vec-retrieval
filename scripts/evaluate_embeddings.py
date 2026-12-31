"""Evaluate triplet embeddings and deterministic baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.triplet_experiment import (
    DEFAULT_RUN_DIR,
    evaluate_baseline_scorers,
    evaluate_embedding_matrix,
    load_perfume_frame,
    load_split_edges,
)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_perfume_frame(args.metadata)
    train_edges = load_split_edges(Path(args.splits_dir) / "reminds_me_train.csv", "train")
    eval_edges = load_split_edges(Path(args.splits_dir) / f"reminds_me_{args.split}.csv", args.split)

    metrics: list[pd.DataFrame] = []
    ranks: list[pd.DataFrame] = []
    embeddings = np.load(args.perfume_embeddings).astype(np.float32)
    model_result = evaluate_embedding_matrix(
        scorer_name=args.scorer_name,
        embeddings=embeddings,
        eval_edges=eval_edges,
        train_edges=train_edges,
        positive_threshold=args.positive_threshold,
        k_values=(1, 5, 10, 50),
    )
    metrics.append(pd.DataFrame([model_result.metrics]))
    ranks.append(model_result.ranks)

    if args.include_baselines:
        baseline_metrics, baseline_ranks = evaluate_baseline_scorers(
            df,
            eval_edges=eval_edges,
            train_edges=train_edges,
            embeddings_dir=args.baseline_embeddings_dir,
            seed=args.seed,
            positive_threshold=args.positive_threshold,
        )
        metrics.append(baseline_metrics)
        ranks.append(baseline_ranks)

    metrics_df = pd.concat(metrics, ignore_index=True)
    ranks_df = pd.concat([rank for rank in ranks if not rank.empty], ignore_index=True)
    metrics_path = output_dir / f"{args.split}_metrics.csv"
    ranks_path = output_dir / f"{args.split}_ranks.csv"
    metrics_df.to_csv(metrics_path, index=False)
    ranks_df.to_csv(ranks_path, index=False)
    print(f"metrics: {metrics_path}")
    print(f"ranks: {ranks_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--splits-dir", default="outputs/splits")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--perfume-embeddings", default=None)
    parser.add_argument("--scorer-name", default="triplet_embedding")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--baseline-embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-baselines", dest="include_baselines", action="store_false")
    parser.set_defaults(include_baselines=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if args.perfume_embeddings is None:
        exported = run_dir / "embeddings" / "perfume_embeddings.npy"
        model_output = run_dir / "model_outputs" / "perfume_embeddings.npy"
        args.perfume_embeddings = str(exported if exported.exists() else model_output)
    if args.output_dir is None:
        args.output_dir = str(run_dir / "evaluation")
    return args


if __name__ == "__main__":
    main()
