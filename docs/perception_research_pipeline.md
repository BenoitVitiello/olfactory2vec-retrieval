> Document historique. Les résultats et choix de cette page précèdent le parcours académique actuel. Voir le [rapport v2](../reports/academic/report.md) pour les conclusions retenues ; les anciens scores ne sont pas directement comparables.

# Perception Research Pipeline

This pipeline trains and evaluates structured fragrance embeddings against local
`reminds_me` community-similarity edges. It is a proxy perceptual supervision
workflow, not a sensory-panel or molecular olfaction model.

## Run

Full local run:

```bash
python3 -m olfactory2vec.cli perception-research --config configs/ml/perception_research.yaml
```

Fast smoke run:

```bash
python3 -m olfactory2vec.cli perception-research --config configs/ml/perception_research_smoke.yaml
```

Smoke wrapper:

```bash
bash scripts/smoke_perception_metric_learning.sh
```

The pipeline uses local files only. In this checkout, the expected full
`data/fragrantica/fragrantica_flaresolverr.jsonl` file may be absent; when that
happens the code falls back to `data/fragrantica/fragrantica_partial.jsonl` and
writes TODO markers in the audit and research report.

## Outputs

Default output directory:

```text
outputs/experiments/perception_research/
  embeddings/
    perfume_embeddings.npy
    perfume_metadata.csv
    note_embeddings.npy
    note_metadata.csv
  versions/<model>/embeddings/
  reports/
    data_schema_report.md
    model_comparison.csv
    shortcut_ablation.csv
    nearest_neighbor_examples.csv
    perception_research_report.md
  similarity_dataset/
    weighted_similarity_edges.csv
    unresolved_mentions.csv
    positive_pairs.csv
  negative_sampling/
    hard_negatives.csv
    hard_negative_summary.csv
  splits/
    reminds_me_train.csv
    reminds_me_val.csv
    reminds_me_test.csv
```

The `embeddings/` directory is the selected best model for that run. It preserves
the stable export contract used by the demo and service code.

## Model Families

- `note_bag`: unweighted note overlap baseline.
- `weighted_notes`: note-pyramid representation with top/heart/base weighting.
- `accords`: main-accord feature baseline.
- `text_tfidf`: clean local text and structured text fields.
- `graph_svd`: directed graph spectral embedding over train `reminds_me` edges.
- `hybrid_feature_svd`: fused notes, accords, text, metadata, and graph features.
- `contrastive_hybrid`: PyTorch projector trained with positive `reminds_me`
  pairs and sampled negatives.
- `metric_contrastive`, `metric_triplet`, `metric_ntxent`,
  `metric_ranking`, `metric_bpr`: modular learned hybrid encoders trained with
  different metric-learning losses.
- `current_olfactory2vec`: aligned existing stable export, reported as an
  operational baseline and excluded from automatic selection by default because
  its original train/evaluation split is not proven here.

## Similarity Dataset

The canonical dataset builder writes:

- resolved weighted edges with `source_perfume_id`, `target_perfume_id`,
  `weight`, `rank_if_available`, `evidence_source`, and `confidence_score`;
- unresolved mentions for audit and alias-cleaning work;
- derived positive pairs from direct links, reciprocal links, co-mentioned
  targets, and exact duplicate brand/name candidates.

Same-brand perfumes are never automatically treated as positives.

## Hard Negatives And Losses

Negative strategies:

- random;
- same brand;
- same gender;
- note-overlap;
- accord-overlap;
- popularity-matched;
- metadata-similar without a resolved positive link.

Implemented losses:

- contrastive;
- triplet margin;
- supervised contrastive;
- InfoNCE / NT-Xent;
- pairwise ranking;
- BPR.

The modular hybrid encoder uses separate towers for notes, pyramid-aware notes,
accords, text, graph embeddings, and metadata, then combines them through a
learned gated fusion layer.

## Production Export

The selected run export preserves the service-compatible files:

```text
perfume_embeddings.npy
perfume_metadata.csv
note_embeddings.npy
note_metadata.csv
```

It also writes production metadata:

- `model_version`;
- `training_config_hash`;
- `export_timestamp_utc`;
- `evaluation_summary`;
- `perfume_embedding_vectors.jsonl.gz` with one record per perfume and its
  embedding vector.

## Publishing Stable Exports

`publish_stable` is `false` by default. The pipeline refuses to publish to
`outputs/embeddings` when the full local community-similarity source is missing
or fewer than the configured source threshold is available.

To publish after a complete local scrape and held-out evaluation:

```yaml
export:
  publish_stable: true
  min_sources_for_stable_publish: 5000
```

Do not publish a partial-data run as the stable web export unless the report
clearly marks it as provisional and the downstream consumer is intentionally
using that limited scope.
