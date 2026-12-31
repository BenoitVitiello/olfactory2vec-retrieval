"""Run the perception-oriented Olfactory2Vec research pipeline."""

from __future__ import annotations

import argparse

from olfactory2vec.perception import run_perception_research


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ml/perception_research.yaml")
    args = parser.parse_args()
    result = run_perception_research(args.config)
    print(f"saved perception run: {result['output_dir']}")
    print(f"best model: {result['best_model']}")
    print(f"best export: {result['best_export']['best_model']}")
    print(f"report: {result['report']}")


if __name__ == "__main__":
    main()
