"""Create a Markdown retrieval report for a triplet embedding run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.triplet_experiment import DEFAULT_RUN_DIR, write_retrieval_report


def main() -> None:
    args = parse_args()
    report = write_retrieval_report(
        run_dir=args.run_dir,
        metrics_path=args.metrics,
        ranks_path=args.ranks,
        output_path=args.output,
        top_rows=args.top_rows,
    )
    print(f"report: {report}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--ranks", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--top-rows", type=int, default=12)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if args.metrics is None:
        args.metrics = str(run_dir / "evaluation" / "test_metrics.csv")
    if args.ranks is None:
        candidate = run_dir / "evaluation" / "test_ranks.csv"
        args.ranks = str(candidate) if candidate.exists() else None
    return args


if __name__ == "__main__":
    main()
