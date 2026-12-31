> Document historique. Les résultats et choix de cette page précèdent le parcours académique actuel. Voir le [rapport v2](../reports/academic/report.md) pour les conclusions retenues ; les anciens scores ne sont pas directement comparables.

# Graph-Supervised Multi-View Contrastive Learning

This experiment learns structured fragrance embeddings from local perfume
views while making the `reminds_me` graph the dominant supervision source.
The task is fragrance similarity retrieval under proxy perceptual supervision,
not sensory-panel similarity.

Current production export: `graph_confidence_weighted_min020`, trained with
direct 1-hop graph positives, confidence-weighted positive weights, and no hard
negatives. It is exported under both:

```text
outputs/experiments/graph_confidence_weighted_min020/embeddings/
outputs/embeddings/
```

Views:

- note-pyramid representation;
- accord features when available;
- available metadata;
- train-only graph SVD features.

The model does not use formula-level, molecular, concentration, drydown, or
sensory-panel data.

## Objective

The training loss is:

```text
L = lambda_graph * L_graph_supcon
  + lambda_view  * L_view_alignment
  + lambda_recon * L_optional_reconstruction
  + lambda_reg   * L_regularization
```

`L_graph_supcon` is a supervised contrastive loss where graph positives are
direct `reminds_me` train edges. Edge weights are used when present; otherwise
edges are treated as unweighted. Optional two-hop positives can be included at a
lower weight. `L_view_alignment` is the existing same-perfume multi-view InfoNCE
loss and is intentionally lower-weighted in the graph-supervised recipe.

Experimental confidence-weighted modes can pass pair-specific positive weights
into `L_graph_supcon`. This keeps weak or suspicious positives in the candidate
set while reducing their influence. Confidence weighting is disabled unless a
confidence training mode or `--use-graph-confidence` is explicitly selected.

`lambda_recon` is accepted for experiment compatibility, but this first version
does not add a reconstruction head.

## Graph Positives

Relevant CLI arguments:

```text
--training-mode graph_pos_only
--graph-positive-weight
--two-hop-positive-weight
--use-two-hop-positives
--max-positive-pairs
--max-graph-triplets
```

`--max-graph-triplets` remains as a compatibility alias for capped graph
positive construction. If both caps are omitted, all train positives are used
for graph-positive supervision.

## Graph Confidence Weighting

Confidence-weighted graph cleanup is experimental. It scores each directed train
graph edge from reciprocal edges, note overlap, accord overlap, same-brand/name
signals, available edge strength, hub penalties, and metadata compatibility.
Scores are bounded to `[0, 1]`.

Relevant CLI arguments:

```text
--training-mode graph_confidence_weighted
--training-mode graph_confidence_pruned
--use-graph-confidence
--graph-confidence-min
--graph-confidence-temperature
--hub-penalty-strength
--drop-low-confidence-edges
```

Mode behavior:

- `graph_pos_only`: current production baseline, direct 1-hop positives, no
  confidence weighting, no hard negatives, no two-hop positives.
- `graph_confidence_weighted`: keeps train positives but multiplies graph
  positive weights by confidence. `--graph-confidence-min` floors the weight
  when pruning is disabled.
- `graph_confidence_pruned`: removes train edges below `--graph-confidence-min`
  before graph-positive pair construction.

In the original confidence grid, pruning did not improve
NDCG@10. Soft confidence weighting with a 0.20 floor did
improve over the previous stable export. The local export at the time was
`graph_confidence_weighted_min020`.

## Hard Negatives

Hard negatives can be mined from:

- note overlap;
- metadata overlap;
- embedding similarity;
- mixed round-robin sampling across those sources.

The sampler excludes direct graph neighbors, optional two-hop graph neighbors,
self candidates, and simple duplicate/flanker candidates when they can be
identified from local `brand` and `perfume_name` metadata.

Relevant CLI arguments:

```text
--num-hard-negatives
--hard-negative-source notes|metadata|embedding|mixed
--false-negative-hop-exclusion
--hard-negative-temperature
--embedding-negative-refresh-epochs
--max-hard-negative-pairs
--hard-negative-max-note-overlap
```

`--max-hard-negative-pairs` caps how many graph-positive rows are expanded into
explicit hard-negative rows per hard-negative ablation. The default is 1024 for
practical CPU runtime. The no-hard-negative graph-positive ablation still uses
the full graph-positive set.

## Train

No-confidence baseline run:

```bash
python3 scripts/train_multiview.py \
  --training-mode graph_pos_only \
  --metadata outputs/embeddings/perfume_metadata.csv \
  --splits-dir outputs/splits \
  --triplet-embeddings outputs/experiments/triplet_embedding/embeddings/perfume_embeddings.npy \
  --epochs 12 \
  --batch-size 512 \
  --latent-dim 256 \
  --lambda-graph 1.0 \
  --lambda-view 0.2 \
  --temperature 0.07 \
  --seed 42 \
  --overwrite
```

This writes `outputs/experiments/graph_pos_only_main/embeddings/`.

Conservative hard-negative retry:

```bash
python3 scripts/train_multiview.py \
  --training-mode conservative_hard_negative_retry \
  --metadata outputs/experiments/graph_pos_only_main/embeddings/perfume_metadata.csv \
  --splits-dir outputs/splits \
  --epochs 12 \
  --batch-size 512 \
  --latent-dim 256 \
  --lambda-graph 1.0 \
  --lambda-view 0.2 \
  --temperature 0.07 \
  --seed 42 \
  --overwrite
```

Confidence-weighted grid examples:

```bash
python3 scripts/train_multiview.py \
  --training-mode graph_confidence_weighted \
  --run-dir outputs/experiments/graph_confidence_weighted_min020 \
  --metadata outputs/embeddings/perfume_metadata.csv \
  --splits-dir outputs/splits \
  --epochs 12 \
  --batch-size 512 \
  --latent-dim 256 \
  --lambda-graph 1.0 \
  --lambda-view 0.2 \
  --temperature 0.07 \
  --graph-confidence-min 0.20 \
  --seed 42 \
  --overwrite

python3 scripts/train_multiview.py \
  --training-mode graph_confidence_pruned \
  --run-dir outputs/experiments/graph_confidence_pruned_min010 \
  --metadata outputs/embeddings/perfume_metadata.csv \
  --splits-dir outputs/splits \
  --epochs 12 \
  --batch-size 512 \
  --latent-dim 256 \
  --lambda-graph 1.0 \
  --lambda-view 0.2 \
  --temperature 0.07 \
  --graph-confidence-min 0.10 \
  --seed 42 \
  --overwrite
```

Smoke run:

```bash
python3 scripts/train_multiview.py \
  --run-dir outputs/experiments/graph_supervised_multiview_smoke \
  --epochs 1 \
  --batch-size 512 \
  --latent-dim 256 \
  --graph-dim 16 \
  --max-graph-triplets 512 \
  --lambda-graph 1.0 \
  --lambda-view 0.2 \
  --num-hard-negatives 8 \
  --hard-negative-source mixed \
  --overwrite
```

If `/usr/bin/python3` has no scientific Python dependencies, run the same
commands inside a project environment with `requirements.txt` installed.

## Ablations

The graph-supervised ablations are:

- `graph_pos_only`;
- `graph_pos_note_hard`;
- `graph_pos_metadata_hard`;
- `graph_pos_embedding_hard`;
- `graph_pos_mixed_hard`.

Production aliases:

- `graph_pos_only_main`;
- `conservative_hard_negative_retry`.

Confidence experiment aliases:

- `graph_confidence_weighted`;
- `graph_confidence_pruned`.

Legacy view-only ablations remain available by explicitly passing
`--ablations notes_only,notes_accords,notes_accords_metadata,notes_accords_graph,all_views`.

## Outputs

```text
outputs/experiments/graph_pos_only_main/
  checkpoints/
  embeddings/
    perfume_embeddings.npy
    perfume_metadata.csv
    note_embeddings.npy
    note_metadata.csv
    multiview_embeddings.npy
  evaluation/
    multiview_comparison.csv
    multiview_ranks.csv
  reports/
    multiview_experiment.md
    nearest_neighbor_examples.csv
    failure_cases.csv
```

The run-local export preserves the stable export contract. The current stable
`outputs/embeddings` export has been promoted from
`graph_confidence_weighted_min020` and validated at 24,280 perfumes, 1,679
notes, and 256 dimensions.

## Evaluation

The comparison table includes:

- `metadata_composite`;
- `note_jaccard`;
- `layer_weighted_note_jaccard`;
- `node2vec_graph_svd`;
- `triplet_embedding` when an aligned export is available;
- `multiview_all_views` when a previous aligned export is available;
- graph-supervised multiview ablations.

Metrics include `Hit@10`, `Recall@10`, `MRR`, `NDCG@10`, and median rank, plus
the existing Hit/Recall variants in the CSV.

Production comparison:

| scorer | Hit@10 | Recall@10 | MRR | NDCG@10 | Median Rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph_confidence_weighted_min020 | 0.521828 | 0.498569 | 0.271311 | 0.491159 | 9 |
| graph_pos_only_main | 0.516371 | 0.493805 | 0.268371 | 0.485676 | 9 |
| graph_pos_only_2hop_w005 | 0.474079 | 0.455719 | 0.234574 | 0.424929 | 12 |
| graph_pos_only_2hop_w010 | 0.473397 | 0.454855 | 0.235269 | 0.424612 | 12 |
| graph_pos_only_2hop_w015 | 0.473397 | 0.454266 | 0.231182 | 0.418919 | 12 |
| graph_pos_only_2hop_w025 | 0.471351 | 0.449853 | 0.229672 | 0.413491 | 13 |
| conservative_hard_negative_retry | 0.375853 | 0.362648 | 0.189947 | 0.330725 | 27 |
| graph_supervised_multiview | 0.370396 | 0.347535 | 0.186481 | 0.318014 | 27 |
| metadata_composite | 0.233970 | 0.266782 | 0.139088 | 0.258309 | 429 |
| node2vec_graph_svd | 0.271487 | 0.215629 | 0.121624 | 0.176784 | 61.5 |
| triplet_embedding | 0.119372 | 0.137180 | 0.077085 | 0.133709 | 2239.5 |
| multiview_all_views | 0.147340 | 0.150603 | 0.085936 | 0.142221 | 664.5 |

2-hop positives improved neither NDCG@10 nor Hit@10, so direct 1-hop positives
remain the main supervision source. The conservative hard-negative retry also
underperformed `graph_pos_only_main`, so hard negatives remain disabled for the
production model.

Confidence-weighted graph cleanup results:

| scorer | Hit@10 | Recall@10 | MRR | NDCG@10 | Median Rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph_confidence_weighted_min020 | 0.521828 | 0.498569 | 0.271311 | 0.491159 | 9 |
| graph_confidence_weighted_min010 | 0.521146 | 0.500505 | 0.270962 | 0.486880 | 9 |
| graph_confidence_weighted_min005 | 0.523192 | 0.501394 | 0.267808 | 0.486298 | 9 |
| graph_pos_only_main | 0.516371 | 0.493805 | 0.268371 | 0.485676 | 9 |
| graph_confidence_pruned_min010 | 0.511596 | 0.484549 | 0.257244 | 0.464187 | 10 |

The weighted 0.20 floor met the export rule and was promoted. Pruning did not
meet the export rule and remains disabled for production.

## Limitations

- The graph-supervised objective can learn community-similarity shortcuts,
  including popularity, brand, flanker, catalog, and metadata effects.
- Hard negatives are mined from local metadata and current/exported embeddings;
  they are not verified by sensory panels.
- The graph view is a simple train-only graph SVD feature, not a GNN or Graph
  Transformer.
- The default hard-negative pair cap is a runtime tradeoff. Increase
  `--max-hard-negative-pairs` for more exhaustive hard-negative ablations.
