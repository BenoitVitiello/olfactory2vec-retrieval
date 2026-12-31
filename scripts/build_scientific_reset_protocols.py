#!/usr/bin/env python3
"""Build deterministic, leakage-audited Scientific Reset v2 protocols."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from olfactory2vec.evaluation.scientific_reset_builder import build_protocol_package


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    relation_dir = Path(args.relations_dir)
    relation_paths = [
        relation_dir / "reminds_me_train.csv",
        relation_dir / "reminds_me_val.csv",
        relation_dir / "reminds_me_test.csv",
    ]
    missing = [str(path) for path in relation_paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing relation inputs: {missing}")
    result = build_protocol_package(
        config_path=args.config,
        metadata_path=args.metadata,
        relation_paths=relation_paths,
        output_root=args.output_root,
        repo_root=REPO_ROOT,
        allow_dirty_development=args.allow_dirty_development,
    )
    summary = {
        "output_root": result["output_root"],
        "canonical": result["canonical"],
        "protocols": {
            name: {
                "audit_passed": manifest["audit_passed"],
                "counts": manifest["counts"],
                "manifest_sha256": manifest["manifest_sha256"],
            }
            for name, manifest in result["protocols"].items()
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/scientific_reset_v2.yaml")
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--relations-dir", default="outputs/splits")
    parser.add_argument("--output-root", default="outputs/protocols/scientific_reset_v2")
    parser.add_argument(
        "--allow-dirty-development",
        action="store_true",
        help="Write non-canonical development artifacts from a dirty source tree.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
