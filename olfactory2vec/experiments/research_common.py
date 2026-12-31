"""One data split and evaluator shared by the September 2026 model search.

Hyperparameters use an identity-held-out subset of the original training data.
The official validation is reserved for family finalists. This module never reads
the final test, raw historical relations, or the legacy embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.scientific_reset_metrics import (
    EvaluationResult,
    RankingPolicy,
    QueryGroundTruth,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.evaluation.scientific_reset_runner import load_validation_inputs
from olfactory2vec.preprocessing import preprocess_perfumes

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "outputs/protocols/scientific_reset_v2/inductive"
SEARCH_ROOT = ROOT / "outputs/research_20260906"
INNER_SEED = 20260906


@dataclass
class ResearchData:
    catalog: pd.DataFrame
    train: pd.DataFrame
    inner_train: pd.DataFrame
    inner_validation: pd.DataFrame
    inner_queries: tuple[QueryGroundTruth, ...]
    validation_queries: tuple[QueryGroundTruth, ...]
    protocol_dir: Path
    protocol_manifest: dict
    inner_anchor_groups: tuple[str, ...]

    @property
    def queries(self):
        return self.validation_queries

    @property
    def id_to_index(self):
        return {str(value): i for i, value in enumerate(self.catalog.perfume_id)}


def split_training_relations(catalog, train, *, seed=INNER_SEED, fraction=0.20):
    """Hold out query identities and remove every incident relation from fitting."""
    if not 0 < fraction < 1:
        raise ValueError("Inner validation fraction must be between 0 and 1")
    identities = catalog.set_index("perfume_id").identity_group_id.astype(str).to_dict()
    frame = train.copy()
    source_groups = frame.source_id.astype(str).map(identities)
    target_groups = frame.target_id.astype(str).map(identities)
    if source_groups.isna().any() or target_groups.isna().any():
        raise ValueError("Train relations must have known catalog identities")
    eligible = frame.label_class.eq("positive")
    if "query_eligible" in frame:
        eligible &= frame.query_eligible.fillna(False).astype(bool)
    groups = sorted(set(source_groups[eligible]))
    if len(groups) < 2:
        raise ValueError("At least two positive query identities are needed")
    # Sorting hashes gives a fixed-size holdout without relying on Python's hash.
    groups.sort(
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
    )
    size = min(max(1, round(len(groups) * fraction)), len(groups) - 1)
    held_out = set(groups[:size])
    inner_train = frame.loc[
        ~source_groups.isin(held_out) & ~target_groups.isin(held_out)
    ].copy()
    inner_validation = frame.loc[source_groups.isin(held_out)].copy()
    if "query_eligible" in inner_validation:
        inner_validation = inner_validation.loc[
            inner_validation.query_eligible.fillna(False).astype(bool)
        ]
    inner_validation["query_eligible"] = True
    inner_train = inner_train.reset_index(drop=True)
    inner_validation = inner_validation.reset_index(drop=True)
    if inner_train.empty or not inner_train.label_class.eq("positive").any():
        raise ValueError("Inner training split has no positive supervision")
    return inner_train, inner_validation, tuple(sorted(held_out))


def load_research_data(protocol_dir: str | Path = DEFAULT_PROTOCOL) -> ResearchData:
    inputs = load_validation_inputs(protocol_dir)
    if inputs.protocol != "inductive":
        raise ValueError("The model search uses the primary inductive protocol")
    catalog = preprocess_perfumes(inputs.catalog.reset_index(drop=True))
    inner_train, inner_validation, groups = split_training_relations(
        catalog, inputs.train
    )
    return ResearchData(
        catalog=catalog,
        train=inputs.train,
        inner_train=inner_train,
        inner_validation=inner_validation,
        inner_queries=queries_from_relations(inner_validation, inner_train),
        validation_queries=queries_from_relations(inputs.validation, inputs.train),
        protocol_dir=Path(protocol_dir),
        protocol_manifest=dict(inputs.manifest),
        inner_anchor_groups=groups,
    )


def evaluate_scores(
    data: ResearchData, scorer, *, split="inner", name="model"
) -> EvaluationResult:
    """Score every eligible catalog row for each declared query."""
    if split not in {"inner", "validation"}:
        raise ValueError("Search evaluation permits inner or validation only")
    queries = data.inner_queries if split == "inner" else data.validation_queries
    lookup = data.id_to_index
    score = scorer.score if hasattr(scorer, "score") else scorer
    return evaluate_protocol(
        queries,
        lambda query: np.asarray(score(lookup[query]), dtype=np.float64),
        data.catalog,
        RankingPolicy("inductive"),
        scorer_name=name,
    )


def save_evaluation(result: EvaluationResult, directory: str | Path, *, metadata=None):
    """Keep query evidence beside aggregates; do not overwrite previous runs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result.rows.to_csv(directory / "queries.csv", index=False)
    payload = {
        "metrics": dict(result.metrics),
        "test_split_read": False,
        "development_only": True,
        "metadata": metadata or {},
    }
    write_json_atomic(directory / "metrics.json", payload)
    write_json_atomic(
        directory / "evidence.json",
        {
            "metrics_sha256": sha256_file(directory / "metrics.json"),
            "queries_sha256": sha256_file(directory / "queries.csv"),
            "test_split_read": False,
        },
    )
    return directory


def save_search_protocol(data: ResearchData, path: str | Path):
    """Record the inner split and original validation provenance before searching."""
    payload = {
        "seed": INNER_SEED,
        "inner_fraction": 0.20,
        "inner_train_rows": len(data.inner_train),
        "inner_validation_rows": len(data.inner_validation),
        "inner_queries": len(data.inner_queries),
        "official_validation_queries": len(data.validation_queries),
        "inner_anchor_groups": list(data.inner_anchor_groups),
        "protocol_manifest_sha256": data.protocol_manifest["manifest_sha256"],
        "inputs": {
            name: sha256_file(data.protocol_dir / name)
            for name in ("catalog.csv", "train.csv", "val.csv", "manifest.json")
        },
        "test_split_read": False,
        "stable_embeddings_used": False,
        "selection_metric": "weighted_ndcg_at_10",
        "guardrails": ["hit_at_10", "mrr"],
    }
    write_json_atomic(path, payload)
    return payload
