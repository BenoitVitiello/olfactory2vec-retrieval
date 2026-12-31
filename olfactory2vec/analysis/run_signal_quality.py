"""Run the signal-quality audit for local olfactory perception data.

Example:
    python -m olfactory2vec.analysis.run_signal_quality --config configs/signal_quality.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from olfactory2vec.analysis.signal_quality import run_signal_quality_audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/signal_quality.yaml")
    args = parser.parse_args(argv)

    result = run_signal_quality_audit(Path(args.config))
    logging.getLogger(__name__).info("signal-quality audit completed: %s", result["report_path"])
    print(f"Signal-quality report: {result['report_path']}")
    print(f"Output directory: {result['output_dir']}")


if __name__ == "__main__":
    main()
