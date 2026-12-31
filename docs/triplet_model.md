> Document historique. Les résultats et choix de cette page précèdent le parcours académique actuel. Voir le [rapport v2](../reports/academic/report.md) pour les conclusions retenues ; les anciens scores ne sont pas directement comparables.

# Triplet Structured Fragrance Embedding Model

This experiment trains structured fragrance embeddings from note-pyramid
features, accord features, local `reminds_me` positives, and mined hard
negatives. It is a proxy perceptual supervision workflow, not a molecular,
formula-level, concentration, drydown, or sensory-panel model.

## Inputs

Default local inputs:

```bash
outputs/embeddings/perfume_metadata.csv
outputs/splits/reminds_me_train.csv
outputs/splits/reminds_me_val.csv
outputs/splits/reminds_me_test.csv
outputs/splits/hard_negatives.csv
```

The stable export files in `outputs/embeddings/` are read by default. They are
not overwritten unless `scripts/export_embeddings.py --publish-stable` is used.

## Train

```bash
python3 scripts/train_triplet_embedding.py \
  --run-dir outputs/experiments/triplet_embedding \
  --metadata outputs/embeddings/perfume_metadata.csv \
  --splits-dir outputs/splits \
  --hard-negatives outputs/splits/hard_negatives.csv \
  --loss triplet \
  --positive-threshold 0.5 \
  --epochs 8 \
  --batch-size 512 \
  --seed 42
```

For a fast smoke run:

```bash
python3 scripts/train_triplet_embedding.py \
  --run-dir outputs/experiments/triplet_embedding_smoke \
  --epochs 1 \
  --max-triplets 1024 \
  --batch-size 256 \
  --overwrite
```

## Export

Write a run-local export that preserves the stable export contract:

```bash
python3 scripts/export_embeddings.py \
  --run-dir outputs/experiments/triplet_embedding
```

This creates:

```text
outputs/experiments/triplet_embedding/embeddings/perfume_embeddings.npy
outputs/experiments/triplet_embedding/embeddings/perfume_metadata.csv
outputs/experiments/triplet_embedding/embeddings/note_embeddings.npy
outputs/experiments/triplet_embedding/embeddings/note_metadata.csv
```

Publish to the stable demo export only after reviewing evaluation results:

```bash
python3 scripts/export_embeddings.py \
  --run-dir outputs/experiments/triplet_embedding \
  --publish-stable
```

## Evaluate

```bash
python3 scripts/evaluate_embeddings.py \
  --run-dir outputs/experiments/triplet_embedding \
  --split test \
  --positive-threshold 0.5
```

The evaluator reports:

- `Hit@1`, `Hit@5`, `Hit@10`;
- `Recall@5`, `Recall@10`, `Recall@50`;
- `MRR`;
- `NDCG@10`;
- median positive rank;
- filtered ranking with train positives removed for the same source when present.

It also evaluates deterministic baselines:

- random;
- popularity/rating;
- note Jaccard;
- layer-weighted note Jaccard;
- TF-IDF layered notes;
- accord Jaccard;
- metadata composite;
- current stable export embeddings when available.

## Report

```bash
python3 scripts/make_retrieval_report.py \
  --run-dir outputs/experiments/triplet_embedding
```

The report is written to:

```text
outputs/experiments/triplet_embedding/reports/triplet_retrieval_report.md
```

## Model

The first version is intentionally simple:

```text
note-pyramid features + accord features
        |
  sparse feature matrix
        |
  deterministic SVD input projection
        |
  small PyTorch MLP projector
        |
  L2-normalized perfume embeddings
```

Training uses anchor-positive-negative triples:

- anchor and positive come from train `reminds_me` edges above the configured
  Wilson-score threshold;
- random negatives avoid known train positives for the same source;
- hard negatives use cached mined negatives when available, otherwise note and
  accord overlap mining is used.

## Limitations

- The supervision is a community-similarity signal and may encode popularity,
  brand, flanker, review-community, and note-overlap biases.
- The model does not use formula-level, molecular, concentration, drydown, or
  sensory-panel data.
- A better dense embedding is not guaranteed to beat metadata baselines; the
  evaluation should report deterministic baselines side by side.
- Review encoders, CLIP-style training, GNNs, diffusion models, MoE, and graph
  transformers are intentionally out of scope for this first experiment.
