"""Train the first triplet structured fragrance embedding experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.triplet_experiment import DEFAULT_RUN_DIR, reset_directory, train_triplet_embedding


def main() -> None:
    args = parse_args()
    if args.overwrite:
        reset_directory(args.run_dir)
    result = train_triplet_embedding(
        run_dir=args.run_dir,
        metadata_path=args.metadata,
        splits_dir=args.splits_dir,
        hard_negatives_path=args.hard_negatives,
        seed=args.seed,
        input_dim=args.input_dim,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        margin=args.margin,
        temperature=args.temperature,
        loss_name=args.loss,
        positive_threshold=args.positive_threshold,
        random_negatives_per_positive=args.random_negatives_per_positive,
        hard_negatives_per_positive=args.hard_negatives_per_positive,
        max_triplets=args.max_triplets,
        device_name=args.device,
    )
    print(f"run_dir: {result.run_dir}")
    print(f"checkpoint: {result.checkpoint_path}")
    print(f"final_embeddings: {result.final_embeddings_path}")
    print(f"triplets: {result.triplets_path}")
    print(f"history: {result.history_path}")
    print(f"validation_ndcg_at_10: {result.validation_metrics.get('ndcg_at_10', 0.0)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--splits-dir", default="outputs/splits")
    parser.add_argument("--hard-negatives", default="outputs/splits/hard_negatives.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-dim", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.12)
    parser.add_argument(
        "--loss",
        default="triplet",
        choices=["triplet", "contrastive", "ranking", "bpr", "sampled_softmax", "ntxent", "supcon"],
    )
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--random-negatives-per-positive", type=int, default=1)
    parser.add_argument("--hard-negatives-per-positive", type=int, default=1)
    parser.add_argument("--max-triplets", type=int, default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
