"""Export a trained triplet embedding run without overwriting stable exports by default."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.triplet_experiment import DEFAULT_RUN_DIR, export_triplet_embeddings


def main() -> None:
    args = parse_args()
    export_dir = export_triplet_embeddings(
        run_dir=args.run_dir,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        publish_stable=args.publish_stable,
        stable_dir=args.stable_dir,
        device_name=args.device,
    )
    print(f"export_dir: {export_dir}")
    if args.publish_stable:
        print(f"stable_export: {args.stable_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--publish-stable", action="store_true")
    parser.add_argument("--stable-dir", default="outputs/embeddings")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


if __name__ == "__main__":
    main()
