#!/usr/bin/env python3
"""Build a small, source-checked table from the existing v2 validation runs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from olfactory2vec.analysis.validation_summary import load_validation_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=ROOT / "outputs/experiments/scientific_reset_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/academic/validation_summary.csv")
    args = parser.parse_args()
    summary = load_validation_summary(args.experiment_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False, float_format="%.12g")
    print(summary.iloc[:, :9].to_string(index=False))
    print(f"\nSaved {args.output}. Existing validation evidence only; no test evaluation.")


if __name__ == "__main__":
    main()
