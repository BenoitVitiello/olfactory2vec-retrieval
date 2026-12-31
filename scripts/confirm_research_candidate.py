#!/usr/bin/env python3
"""Freeze a candidate, or run its single held-out confirmation after freezing."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from olfactory2vec.experiments.final_confirmation import (
    freeze_candidate,
    confirm_frozen_candidate,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    freeze = actions.add_parser("freeze")
    freeze.add_argument("--model", type=Path, required=True)
    freeze.add_argument("--validation-dir", type=Path, required=True)
    freeze.add_argument("--name", required=True)
    freeze.add_argument("--description", required=True)
    freeze.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/research_20260906/final_confirmation",
    )
    confirm = actions.add_parser("confirm")
    confirm.add_argument("selection", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        path = freeze_candidate(
            args.model,
            args.validation_dir,
            ROOT
            / "outputs/research_20260906/baselines/metadata_composite_restored/validation",
            args.output_dir,
            model_name=args.name,
            model_description=args.description,
        )
        print("Frozen selection:", path)
    else:
        result = confirm_frozen_candidate(args.selection)
        print("Confirmed improvement:", result["confirmed_improvement"])
        print("Paired test comparisons:", result["comparisons"])


if __name__ == "__main__":
    main()
