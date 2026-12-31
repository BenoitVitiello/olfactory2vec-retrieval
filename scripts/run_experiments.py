"""Run mean-vs-transformer and dimension experiments."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "outputs" / "experiments"
REPORTS_DIR = ROOT / "outputs" / "reports"
MAIN_EMBEDDINGS_DIR = ROOT / "outputs" / "embeddings"


def main() -> None:
    args = parse_args()
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    dims = [int(dim.strip()) for dim in args.dims.split(",") if dim.strip()]
    configs: list[dict[str, object]] = []
    if args.include_mean:
        configs.append({"name": f"mean_d{args.mean_dim}", "model_type": "mean", "dim": args.mean_dim})
    for dim in dims:
        configs.append(
            {
                "name": f"transformer_causal_d{dim}",
                "model_type": "transformer",
                "dim": dim,
            }
        )

    rows = []
    for config in configs:
        rows.append(run_one(config, args))

    summary = pd.DataFrame(rows).sort_values("validation_loss", ascending=True)
    summary_path = REPORTS_DIR / "experiment_summary.csv"
    markdown_path = REPORTS_DIR / "experiment_summary.md"
    summary.to_csv(summary_path, index=False)
    markdown_path.write_text(
        "# Olfactory2Vec experiment summary\n\n"
        "```text\n"
        + summary.to_string(index=False)
        + "\n```\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"saved summary: {summary_path}")
    print(f"saved markdown: {markdown_path}")

    if args.promote_best and not summary.empty:
        best = summary.iloc[0]
        promote_experiment(Path(str(best["output_dir"])))
        print(f"promoted best experiment to outputs/embeddings: {best['run_name']}")


def run_one(config: dict[str, object], args: argparse.Namespace) -> dict[str, object]:
    run_name = str(config["name"])
    output_dir = EXPERIMENTS_DIR / run_name
    embeddings_dir = output_dir / "embeddings"
    print(f"\n=== {run_name} ===", flush=True)

    train_cmd = [
        "python3",
        "-m",
        "olfactory2vec.cli",
        "train",
        "--data",
        args.data,
        "--model-type",
        str(config["model_type"]),
        "--epochs",
        str(args.epochs),
        "--embedding-dim",
        str(config["dim"]),
        "--batch-size",
        str(args.batch_size),
        "--dropout",
        str(args.dropout),
        "--early-stopping-patience",
        str(args.patience),
        "--early-stopping-min-delta",
        str(args.min_delta),
        "--contrastive-weight",
        str(args.contrastive_weight),
        "--contrastive-temperature",
        str(args.contrastive_temperature),
        "--output-dir",
        str(output_dir),
    ]
    if config["model_type"] == "transformer":
        train_cmd.extend(
            [
                "--attention-mode",
                args.attention_mode,
                "--num-heads",
                str(args.num_heads),
                "--num-layers",
                str(args.num_layers),
            ]
        )

    run(train_cmd)
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.cli",
            "embed",
            "--data",
            args.data,
            "--embeddings-dir",
            str(embeddings_dir),
        ]
    )
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.cli",
            "evaluate",
            "--data",
            args.data,
            "--output-dir",
            str(output_dir),
            "--embeddings-dir",
            str(embeddings_dir),
        ]
    )
    run(
        [
            "python3",
            "-m",
            "olfactory2vec.cli",
            "diagnose-space",
            "--output-dir",
            str(output_dir),
            "--embeddings-dir",
            str(embeddings_dir),
            "--sample-pairs",
            str(args.sample_pairs),
            "--nn-sample",
            str(args.nn_sample),
        ]
    )

    eval_metrics = pd.read_csv(output_dir / "reports" / "evaluation_metrics.csv").iloc[0].to_dict()
    train_metrics = pd.read_csv(output_dir / "reports" / "training_metrics.csv")
    best_row = train_metrics.sort_values("val_loss", ascending=True).iloc[0].to_dict()
    return {
        "run_name": run_name,
        "model_type": config["model_type"],
        "embedding_dim": config["dim"],
        "best_epoch": int(best_row["epoch"]),
        "best_train_val_loss": float(best_row["val_loss"]),
        "validation_loss": float(eval_metrics["validation_loss"]),
        "hit_at_5": float(eval_metrics["hit_at_5"]),
        "hit_at_10": float(eval_metrics["hit_at_10"]),
        "output_dir": str(output_dir),
    }


def promote_experiment(output_dir: Path) -> None:
    src = output_dir / "embeddings"
    MAIN_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    for name in [
        "model.pt",
        "vocab.json",
        "perfume_embeddings.npy",
        "perfume_metadata.csv",
        "note_embeddings.npy",
        "note_metadata.csv",
    ]:
        shutil.copy2(src / name, MAIN_EMBEDDINGS_DIR / name)


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fra_cleaned.csv")
    parser.add_argument("--dims", default="64,128,256")
    parser.add_argument("--include-mean", action="store_true")
    parser.add_argument("--mean-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-mode", default="olfactory_causal")
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--sample-pairs", type=int, default=50000)
    parser.add_argument("--nn-sample", type=int, default=1000)
    parser.add_argument("--promote-best", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
