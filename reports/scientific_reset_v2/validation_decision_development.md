# Scientific Reset v2 — Validation Decision

Date: 2026-08-27

Status: **development-only, no-go for final test**. All results below use local
validation artifacts. No final-test metric was loaded, no candidate was
selected, and the stable export was not modified.

## Primary inductive validation

The primary metric is macro query-level weighted NDCG@10 over 349 perfume-ID
queries and the complete 24,280-row catalog. Self-identity aliases are excluded.
The metadata composite is shortcut-sensitive and is reported as a transparent
reference rather than evidence of perceptual validity.

| System | Eligible | weighted NDCG@10 | Hit@10 | MRR | Median positive rank |
|---|---:|---:|---:|---:|---:|
| metadata composite | yes | 0.204724 | 0.361032 | 0.268747 | 1,660.0 |
| layered-note TF-IDF | yes | 0.165067 | 0.306590 | 0.235870 | 1,939.5 |
| graph-free note + accord | yes | 0.141040 | 0.257880 | 0.192689 | 2,374.0 |
| graph-aware note + accord, masked | yes | 0.099373 | 0.180516 | 0.136093 | 9,457.0 |
| legacy contaminated control | **no** | 0.625352 | 0.888252 | 0.616073 | 4.0 |

The best trained candidate is `graph_free_note_accord`, selected at epoch 3.
Against the strongest eligible deterministic reference (`metadata_composite`),
its paired validation deltas are:

| Metric | Delta | Paired bootstrap 95% interval |
|---|---:|---:|
| weighted NDCG@10 | -0.063684 | [-0.088272, -0.042232] |
| Hit@10 | -0.103152 | [-0.140473, -0.068768] |
| MRR | -0.076058 | [-0.105453, -0.050329] |

The graph-aware candidate is also below that reference: weighted-NDCG@10 delta
-0.105351 with paired 95% interval [-0.131772, -0.080200]. All intervals use
2,000 deterministic query-paired bootstrap replications with seed 42.

The legacy control is excluded from selection. Its unusually high validation
score is consistent with the unresolved contamination risk in the historical
embedding export and must not be interpreted as a valid v2 result.

## Separate transductive diagnostic

These values use 1,109 perfume-ID validation queries. They do not affect the
primary inductive decision.

| System | weighted NDCG@10 | Hit@10 | MRR | Median positive rank |
|---|---:|---:|---:|---:|
| graph-aware note + accord, masked | 0.230445 | 0.392245 | 0.216936 | 121.0 |
| graph-free note + accord | 0.180814 | 0.313796 | 0.175037 | 202.0 |
| metadata composite | 0.179312 | 0.275924 | 0.182021 | 818.0 |
| layered-note TF-IDF | 0.130695 | 0.193868 | 0.136460 | 1,467.0 |
| legacy contaminated control | 0.725264 | 0.908927 | 0.688414 | 2.0 |

The graph-aware candidate exceeds the metadata reference by 0.051133 weighted
NDCG@10, paired 95% interval [0.026221, 0.074580]. This gain is coverage-bound:

- graph available: 973 queries, weighted NDCG@10 = 0.252771;
- graph unavailable: 136 queries, weighted NDCG@10 = 0.070721;
- catalog graph coverage: 7,950 / 24,280 rows (32.74%).

This supports a narrow conclusion: the train-only graph helps reconstruct
catalog nodes with graph history. It does not demonstrate generalization to
held-out inductive anchors.

## Decision

No `selected_model.json` is written and the final test stays locked. Opening it
cannot rescue the current promotion case because both trained candidates
already regress on the primary inductive validation metric and on the Hit@10
and MRR guardrails. The stable export remains a legacy diagnostic control; the
metadata composite remains the strongest eligible validation reference, with
the caveat that it uses shortcut-sensitive fields.

## What currently limits progress

1. The graph-aware model depends strongly on graph exposure. All 349 inductive
   validation queries are graph-unavailable, so its training benefit does not
   transfer to the primary setting.
2. The graph-free note/accord alignment loss stays close to the random-batch
   scale while the supervised train loss falls, indicating weak cross-view
   alignment and likely over-specialization to the community-similarity signal.
3. Training currently uses positive relations with in-batch negatives but does
   not use the explicit retained negative relations. It therefore leaves useful
   local supervision unused.
4. Full transductive validation at every epoch is operationally expensive
   because every query is ranked against the complete catalog.
5. The protocol distinguishes identity groups from directional perfume-ID
   queries. Both counts are now explicit, but an identity-level sensitivity
   analysis would help quantify duplicate-catalog effects.
6. All artifacts remain `development_only` because the local source tree is not
   represented by a clean, reviewed revision.

## Recommended next bounded iteration

1. Add train-time graph dropout for graph-available nodes so the graph-aware
   encoder is explicitly optimized to retain useful note/accord embeddings when
   the graph view is absent.
2. Add direct, degree-balanced use of retained train negatives before any
   two-hop expansion or mined hard negatives.
3. Instrument note-to-accord retrieval, missing-view coverage, and gradient
   norms to diagnose the near-random cross-view alignment loss.
4. Optimize exact canonical evaluation by computing top-K and positive ranks
   without materializing a fully sorted pandas table for every query.
5. Repeat only the two fixed candidates on validation. Do not open final test
   unless a candidate first clears the deterministic baseline and guardrails.

## Verification

- 73 local tests pass.
- Both protocol directories are byte-identical across independent generations.
- All 10 validation run manifests and their declared files verify.
- The four stable export files match the captured baseline byte-for-byte.
- Stable export: 24,280 perfumes, 1,679 notes, embedding dimension 256.

The project still has no formula-level, molecular, concentration, drydown
time-series, or sensory-panel data. The target remains fragrance similarity
retrieval from note-pyramid metadata with community-similarity proxy
supervision, not objective olfactory similarity.
