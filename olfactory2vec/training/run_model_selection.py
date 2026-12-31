"""Config-driven olfactory model selection entrypoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from olfactory2vec.perception.pipeline import load_pipeline_config, run_perception_research


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_selection.yaml")
    args = parser.parse_args(argv)

    config = load_pipeline_config(args.config)
    output_dir = Path(
        config.get("output_dir")
        or config.get("export", {}).get("output_dir")
        or "outputs/experiments/model_selection"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    result = run_perception_research(args.config)
    print(f"saved model-selection run: {result['output_dir']}")
    print(f"best model: {result['best_model']}")
    print(f"best export: {result['best_export']['best_model']}")
    print(f"leaderboard: {result['comparison_csv']}")
    print(f"report: {result['report']}")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
