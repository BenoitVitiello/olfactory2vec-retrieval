#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATA_PATH="${OLFACTORY2VEC_DATA_PATH:-data/fra_cleaned.csv}"
PAIRS_PATH="${OLFACTORY2VEC_PAIRS_PATH:-data/fragrantica/fragrantica_flaresolverr.jsonl}"
OUTPUT_DIR="${OLFACTORY2VEC_OUTPUT_DIR:-outputs/experiments/contextual_perception_v3_hardneg}"
MAX_SCRAPED_PERFUMES="${OLFACTORY2VEC_MAX_SCRAPED_PERFUMES:-5000}"
HARD_NEGATIVES_PATH="${OLFACTORY2VEC_HARD_NEGATIVES_PATH:-outputs/splits/hard_negatives.csv}"
HARD_NEGATIVE_WEIGHT="${OLFACTORY2VEC_HARD_NEGATIVE_WEIGHT:-0.6}"
ALIGNMENT_WEIGHT="${OLFACTORY2VEC_ALIGNMENT_WEIGHT:-0.05}"
VALIDATION_RANKING_MAX_EDGES="${OLFACTORY2VEC_VALIDATION_RANKING_MAX_EDGES:-2000}"

if [[ ! -f "$DATA_PATH" ]]; then
  echo "missing data file: $DATA_PATH" >&2
  exit 1
fi
if [[ ! -f "$PAIRS_PATH" ]]; then
  echo "missing local scraped pairs file: $PAIRS_PATH" >&2
  exit 1
fi
if [[ ! -f "$HARD_NEGATIVES_PATH" ]]; then
  echo "missing hard negatives file: $HARD_NEGATIVES_PATH" >&2
  echo "run: python3 scripts/run_current_data_improvement.py" >&2
  exit 1
fi

python3 -m olfactory2vec.cli train-contextual-transformer \
  --data "$DATA_PATH" \
  --pairs "$PAIRS_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --init-checkpoint outputs/experiments/olfactory_lm_electra/embeddings/model.pt \
  --epochs 40 \
  --embedding-dim 128 \
  --batch-size 128 \
  --num-heads 4 \
  --num-layers 2 \
  --min-total-votes 3 \
  --similarity-formula wilson \
  --confidence-formula log \
  --confidence-tau 10 \
  --learning-rate 4e-4 \
  --distance-weight 1.0 \
  --ranking-weight 0.8 \
  --user-negative-weight 0.7 \
  --negative-threshold 0.25 \
  --negative-min-votes-no 3 \
  --negative-margin 0.05 \
  --negative-temperature 0.12 \
  --note-cooccurrence-weight 0.0 \
  --note-substitution-weight 0.25 \
  --hard-negatives-path "$HARD_NEGATIVES_PATH" \
  --hard-negative-weight "$HARD_NEGATIVE_WEIGHT" \
  --hard-negative-margin 0.12 \
  --hard-negative-temperature 0.12 \
  --hard-negative-samples 4 \
  --explicit-negative-multiplier 2.0 \
  --popularity-debiasing \
  --alignment-weight "$ALIGNMENT_WEIGHT" \
  --contextual-alignment-weight 0.0 \
  --contextual-transport-weight 0.30 \
  --transport-epsilon 0.08 \
  --transport-iterations 12 \
  --transport-layer-mismatch-penalty 0.15 \
  --transport-companion-penalty 0.25 \
  --context-negative-weight 0.3 \
  --replaced-note-weight 0.3 \
  --replacement-context-probability 0.8 \
  --negative-samples 16 \
  --augment-from-pairs \
  --train-scraped-only \
  --max-scraped-perfumes "$MAX_SCRAPED_PERFUMES" \
  --substitution-cooccurrence-max-rate 0.08 \
  --checkpoint-metric val_weighted_ndcg_at_10 \
  --validation-ranking-max-edges "$VALIDATION_RANKING_MAX_EDGES" \
  --early-stopping-patience 5

python3 -m olfactory2vec.cli evaluate-user-pairs \
  --data "$DATA_PATH" \
  --pairs "$PAIRS_PATH" \
  --embeddings-dir "$OUTPUT_DIR/embeddings" \
  --output-dir "$OUTPUT_DIR" \
  --min-total-votes 3 \
  --similarity-formula wilson \
  --confidence-formula log \
  --confidence-tau 10 \
  --augment-from-pairs \
  --scraped-only \
  --max-scraped-perfumes "$MAX_SCRAPED_PERFUMES"

python3 -m olfactory2vec.cli validate-export \
  --embeddings-dir "$OUTPUT_DIR/embeddings" \
  --expected-dim 128 \
  --write-manifest
