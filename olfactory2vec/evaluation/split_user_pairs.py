"""Create reproducible train/validation/test splits for local reminds_me edges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.data import (
    DEFAULT_FRA_CSV_CANDIDATES,
    DEFAULT_REMINDS_ME_CANDIDATES,
    load_edges_table,
    load_evaluation_frame,
    require_existing_path,
)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
        prefer_embedding_metadata=bool(args.embeddings_dir),
        augment_from_reminds_me=True,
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
        raise SystemExit("No resolved user-pair edges found for splitting.")

    split_edges = assign_splits(
        edges,
        seed=args.seed,
        split_mode=args.split_mode,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
    )
    for split_name in ("train", "val", "test"):
        path = output_dir / f"reminds_me_{split_name}.csv"
        split_edges.loc[split_edges["split"] == split_name].to_csv(path, index=False)
        print(f"saved {split_name}: {path}")
    summary_path = output_dir / "reminds_me_split_summary.csv"
    split_edges.groupby("split").agg(
        edges=("source_id", "count"),
        sources=("source_id", "nunique"),
        targets=("target_id", "nunique"),
        mean_wilson=("wilson_score", "mean"),
        mean_total_votes=("total_votes", "mean"),
    ).reset_index().to_csv(summary_path, index=False)
    print(f"saved summary: {summary_path}")


def assign_splits(
    edges: pd.DataFrame,
    seed: int,
    split_mode: str,
    train_fraction: float,
    val_fraction: float,
) -> pd.DataFrame:
    """Assign deterministic splits by edge row or by source perfume."""

    if train_fraction <= 0 or val_fraction < 0 or train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction and val_fraction must leave a non-empty test split")
    rng = np.random.default_rng(seed)
    output = edges.copy().reset_index(drop=True)
    if split_mode == "source":
        keys = output["source_id"].drop_duplicates().to_numpy()
        rng.shuffle(keys)
        split_map = _split_keys(keys, train_fraction, val_fraction)
        output["split"] = output["source_id"].map(split_map)
        return output
    if split_mode == "edge":
        indices = np.arange(len(output))
        rng.shuffle(indices)
        split_map = _split_keys(indices, train_fraction, val_fraction)
        output["split"] = [split_map[idx] for idx in range(len(output))]
        return output
    raise ValueError("split_mode must be 'edge' or 'source'")


def _split_keys(keys: np.ndarray, train_fraction: float, val_fraction: float) -> dict[object, str]:
    train_end = int(round(len(keys) * train_fraction))
    val_end = train_end + int(round(len(keys) * val_fraction))
    train_keys = set(keys[:train_end])
    val_keys = set(keys[train_end:val_end])
    return {
        key: "train" if key in train_keys else "val" if key in val_keys else "test"
        for key in keys
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--reminds-me-jsonl", default="data/fragrantica/fragrantica_flaresolverr.jsonl")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--output-dir", default="outputs/splits")
    parser.add_argument("--split-mode", choices=("edge", "source"), default="source")
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--val-fraction", type=float, default=0.10)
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-warnings", type=int, default=10)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
