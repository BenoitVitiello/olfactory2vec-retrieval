# Scientific Reset v2 — Development Protocol Audit

Date: 2026-08-27

Status: **development-only**. The protocol files are reproducible and pass all
declared leakage checks, but they are not canonical because the source tree is
not yet represented by a clean Git revision.

## Inputs

- Stable metadata rows: 24,280
- Canonical identity groups: 24,057
- Local directional community-similarity rows: 71,006
- Positive directional rows before protocol exclusions: 15,477
- Negative directional rows before protocol exclusions: 33,719
- Neutral directional rows: 21,810
- Rows belonging to label-conflicted relation groups: 711
- Self-identity relation rows: 70

No new data was acquired. The historical split labels were ignored and all
relations were repartitioned deterministically with seed 42.

## Inductive protocol

| Split | Rows | Relation groups | Positive rows | Identity anchors | Perfume queries |
|---|---:|---:|---:|---:|---:|
| Train | 28,051 | 21,661 | 10,598 | 3,315 | 3,327 |
| Validation | 2,704 | 2,387 | 788 | 347 | 349 |
| Test | 2,885 | 2,557 | 860 | 360 | 360 |

Excluded rows: 37,361. The declared anchor table contains 4,022 identities,
all of which retain at least one evaluable positive query relation. No
validation or test anchor is incident to a retained training relation.

Development manifest SHA-256:
`da8caab90454746e9ef4b69b1c9ac0a240c8e8ef4b70f01e3943b165efae6d6e`

## Transductive catalog protocol

| Split | Rows | Relation groups | Positive rows | Identity anchors | Perfume queries |
|---|---:|---:|---:|---:|---:|
| Train | 39,100 | 30,884 | 12,212 | 4,055 | 4,068 |
| Validation | 4,676 | 3,717 | 1,418 | 1,104 | 1,109 |
| Test | 4,913 | 3,868 | 1,550 | 1,214 | 1,216 |

Excluded rows: 22,312. Catalog identities may occur throughout this protocol,
but an undirected relation group and its reverse direction remain in exactly
one split.

Development manifest SHA-256:
`b6dd3697526cd4c306b1b5cc7686b5f68aed1ac8fa5a582e0bca98f37523a2a9`

## Blocking audits

Both protocols report zero failures for:

- undirected relation overlap across splits;
- reverse-direction overlap across splits;
- exact duplicate overlap across splits;
- duplicate canonical rows within a split;
- retained label conflicts;
- identities missing from the catalog;
- anchor identity overlap;
- declared anchors without an evaluable positive;
- held-out inductive anchors incident to a training relation.

Two independent generations produced byte-identical protocol directories and
identical manifest hashes. The full test suite passes: 73 tests.

## Scope and limitations

These protocols evaluate fragrance similarity retrieval from note-pyramid
metadata and community-similarity proxy supervision. They do not provide
formula-level, molecular, concentration, drydown, or sensory-panel evidence.
The inductive and transductive results must remain separate.

## Canonicalization blocker

The repository currently contains substantial untracked source, configuration,
test, and documentation files. Git staging was not authorized during this run.
Until that source is reviewed and committed, the builder correctly refuses a
canonical run and emits only artifacts marked `development_only: true`.
