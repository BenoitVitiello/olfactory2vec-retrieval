#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 -m olfactory2vec.cli perception-research \
  --config configs/ml/perception_research_smoke.yaml

python3 -m olfactory2vec.cli validate-export \
  --embeddings-dir outputs/experiments/perception_research_smoke/embeddings \
  --expected-dim 32

python3 -m pytest tests/test_perception_pipeline.py -q
