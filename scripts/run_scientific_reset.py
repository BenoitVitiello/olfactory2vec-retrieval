#!/usr/bin/env python3
"""Run local, validation-only Scientific Reset v2 references or candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from olfactory2vec.evaluation.scientific_reset_runner import (
    REFERENCE_SYSTEMS,
    run_reference_validations,
)
from olfactory2vec.training.scientific_reset import (
    CANDIDATE_SYSTEMS,
    run_candidate_validation,
)


ALL_SYSTEMS = tuple(REFERENCE_SYSTEMS) + tuple(CANDIDATE_SYSTEMS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/scientific_reset_v2.yaml",
        help="Scientific Reset v2 YAML configuration.",
    )
    parser.add_argument(
        "--protocol",
        required=True,
        choices=("inductive", "transductive_catalog"),
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=None,
        choices=ALL_SYSTEMS,
        help="One or more systems (compatibility form).",
    )
    parser.add_argument(
        "--system",
        action="append",
        default=None,
        choices=ALL_SYSTEMS,
        help="System to run; repeat this option for multiple systems.",
    )
    parser.add_argument("--protocol-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--embeddings-dir", default=None)
    parser.add_argument(
        "--stage",
        default="validation",
        help="Only 'validation' is accepted; final test execution is locked.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = tuple(dict.fromkeys(args.system or args.systems or tuple(REFERENCE_SYSTEMS)))
    reference_names = [name for name in names if name in REFERENCE_SYSTEMS]
    candidate_names = [name for name in names if name in CANDIDATE_SYSTEMS]
    summaries: list[dict] = []
    if reference_names:
        summaries.extend(
            run_reference_validations(
                args.config,
                args.protocol,
                reference_names,
                protocol_root=args.protocol_root,
                output_root=args.output_root,
                embeddings_dir=args.embeddings_dir,
                stage=args.stage,
            )
        )
    for name in candidate_names:
        summaries.append(
            run_candidate_validation(
                args.config,
                args.protocol,
                name,
                protocol_root=args.protocol_root,
                output_root=args.output_root,
                stage=args.stage,
            )
        )
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
