"""Freeze a validation-selected model before the single final confirmation.

The search helpers cannot read test.csv. This separate entry point requires a
frozen model and positive paired validation evidence, then records a one-use
receipt. It never fits a model or chooses parameters from test outcomes.
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from olfactory2vec._native_runtime import load_inference_pickle

from olfactory2vec.evaluation.scientific_reset_metrics import (
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
    paired_bootstrap_delta,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    read_and_verify_manifest,
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.experiments.research_common import DEFAULT_PROTOCOL, ROOT
from olfactory2vec.evaluation.scientific_reset_runner import load_validation_inputs


def source_fingerprints(root=ROOT):
    paths = (
        sorted((root / "olfactory2vec").rglob("*.py"))
        + sorted((root / "models").rglob("*.py"))
        + sorted((root / "scripts").rglob("*.py"))
    )
    # Parsing also reads this exact-alias table. A changed table must invalidate
    # the freeze just as changed Python code would.
    alias_path = root / "data/note_aliases.json"
    if alias_path.exists():
        paths.append(alias_path)
    for name in ("pyproject.toml", "requirements-research.lock"):
        dependency_path = root / name
        if dependency_path.exists():
            paths.append(dependency_path)
    return {str(path.relative_to(root)): sha256_file(path) for path in paths}


def validation_gate(candidate_rows, baseline_rows):
    comparisons = {
        metric: paired_bootstrap_delta(
            candidate_rows, baseline_rows, metric, n_bootstrap=5000, seed=42
        )
        for metric in ("weighted_ndcg_at_10", "hit_at_10", "mrr")
    }
    passes = comparisons["weighted_ndcg_at_10"]["ci_lower"] > 0 and all(
        comparisons[metric]["delta"] >= 0 for metric in ("hit_at_10", "mrr")
    )
    return bool(passes), comparisons


def freeze_candidate(
    model_path,
    candidate_validation_dir,
    baseline_validation_dir,
    directory,
    *,
    model_name,
    model_description,
    protocol_dir=DEFAULT_PROTOCOL,
):
    directory = Path(directory)
    freeze_path = directory / "selection.json"
    if freeze_path.exists():
        raise FileExistsError("Selection is already frozen")
    model_path = Path(model_path).resolve()
    candidate_path = Path(candidate_validation_dir) / "queries.csv"
    baseline_path = Path(baseline_validation_dir) / "queries.csv"
    candidate = pd.read_csv(candidate_path, dtype={"query_id": str})
    baseline = pd.read_csv(baseline_path, dtype={"query_id": str})
    passes, comparisons = validation_gate(candidate, baseline)
    if not passes:
        raise ValueError("Candidate does not clear the paired validation gate")
    # The two query tables must have identical candidate sets under the protocol.
    columns = ["query_id", "candidate_count", "positive_count"]
    pd.testing.assert_frame_equal(
        candidate[columns].sort_values("query_id").reset_index(drop=True),
        baseline[columns].sort_values("query_id").reset_index(drop=True),
    )
    protocol_dir = Path(protocol_dir).resolve()
    inputs = load_validation_inputs(protocol_dir)
    catalog = preprocess_perfumes(inputs.catalog)
    queries = queries_from_relations(inputs.validation, inputs.train)
    lookup = {str(value): i for i, value in enumerate(catalog.perfume_id)}
    model = load_inference_pickle(model_path)
    reproduced = evaluate_protocol(
        queries,
        lambda query: model.score(lookup[query]),
        catalog,
        RankingPolicy("inductive"),
        scorer_name=model_name,
    )
    ordered_saved = candidate.sort_values("query_id").reset_index(drop=True)
    ordered_reproduced = reproduced.rows.sort_values("query_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered_saved[columns], ordered_reproduced[columns])
    for metric in ("weighted_ndcg_at_10", "hit_at_10", "mrr"):
        np.testing.assert_allclose(
            ordered_saved[metric],
            ordered_reproduced[metric],
            atol=1e-12,
            rtol=1e-10,
            err_msg="Frozen model does not reproduce saved validation ranks",
        )
    protocol = read_and_verify_manifest(protocol_dir / "manifest.json")
    test_record = next(
        record for record in protocol["files"] if record["name"] == "test.csv"
    )
    payload = {
        "schema_version": "olfactory2vec_frozen_research_selection_v1",
        "name": model_name,
        "description": model_description,
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "validation_paths": {
            "candidate": str(candidate_path.resolve()),
            "baseline": str(baseline_path.resolve()),
        },
        "validation_sha256": {
            "candidate": sha256_file(candidate_path),
            "baseline": sha256_file(baseline_path),
        },
        "validation_comparisons": comparisons,
        "validation_gate_passed": True,
        "protocol_dir": str(protocol_dir),
        "protocol_manifest_sha256": protocol["manifest_sha256"],
        "expected_test_sha256": test_record["sha256"],
        "catalog_sha256": sha256_file(protocol_dir / "catalog.csv"),
        "train_sha256": sha256_file(protocol_dir / "train.csv"),
        "source_sha256": source_fingerprints(),
        "confirmation": {
            "metric": "weighted_ndcg_at_10",
            "bootstrap_iterations": 5000,
            "seed": 42,
            "success": "paired lower95>0 and nonnegative Hit@10/MRR point deltas",
            "references": ["metadata_composite_restored", "tfidf_layered_notes"],
            "test_uses_allowed": 1,
            "retraining_on_test": False,
        },
        "test_split_read": False,
        "development_only": True,
    }
    write_json_atomic(freeze_path, attach_manifest_hash(payload))
    reproduced.rows.to_csv(directory / "validation_reproduced.csv", index=False)
    return freeze_path


def confirm_frozen_candidate(selection_path):
    selection_path = Path(selection_path)
    selection = read_and_verify_manifest(selection_path)
    if selection.get(
        "schema_version"
    ) != "olfactory2vec_frozen_research_selection_v1" or not selection.get(
        "validation_gate_passed"
    ):
        raise ValueError("A valid frozen selection is required")
    root = selection_path.parent
    started = root / "test_opened.json"
    if started.exists():
        raise RuntimeError(
            "Final confirmation was already opened; do not tune or rerun on test"
        )
    model_path = Path(selection["model_path"])
    protocol_dir = Path(selection["protocol_dir"])
    if sha256_file(model_path) != selection["model_sha256"]:
        raise ValueError("Frozen model changed")
    if source_fingerprints() != selection["source_sha256"]:
        raise ValueError("Frozen source changed")
    for label, path in selection["validation_paths"].items():
        if sha256_file(path) != selection["validation_sha256"][label]:
            raise ValueError("Frozen validation evidence changed")
    protocol = read_and_verify_manifest(protocol_dir / "manifest.json")
    if protocol["manifest_sha256"] != selection["protocol_manifest_sha256"]:
        raise ValueError("Protocol changed")
    for name, key in [("catalog.csv", "catalog_sha256"), ("train.csv", "train_sha256")]:
        if sha256_file(protocol_dir / name) != selection[key]:
            raise ValueError(f"{name} changed")
    # Verify the model can predict before opening the held-out outcomes.
    catalog = preprocess_perfumes(pd.read_csv(protocol_dir / "catalog.csv"))
    train = pd.read_csv(protocol_dir / "train.csv")
    model = load_inference_pickle(model_path)
    probe = np.asarray(model.score(0))
    if probe.shape != (len(catalog),) or not np.isfinite(probe).all():
        raise ValueError("Invalid frozen model output")
    write_json_atomic(
        started,
        {
            "selection_sha256": selection["manifest_sha256"],
            "status": "opened",
            "test_uses": 1,
        },
    )
    test_path = protocol_dir / "test.csv"
    if sha256_file(test_path) != selection["expected_test_sha256"]:
        raise ValueError("Test split changed")
    test = pd.read_csv(test_path)
    queries = queries_from_relations(test, train)
    lookup = {str(value): i for i, value in enumerate(catalog.perfume_id)}
    baseline_scorers = {
        scorer.name: scorer for scorer in build_baseline_scorers(catalog)
    }
    methods = {
        selection["name"]: model.score,
        "metadata_composite_restored": baseline_scorers[
            "metadata_composite"
        ].score_for_source,
        "tfidf_layered_notes": baseline_scorers["tfidf_layered_notes"].score_for_source,
    }
    results = {}
    for name, score in methods.items():
        result = evaluate_protocol(
            queries,
            lambda query: score(lookup[query]),
            catalog,
            RankingPolicy("inductive"),
            scorer_name=name,
        )
        directory = root / "test" / name
        directory.mkdir(parents=True, exist_ok=True)
        result.rows.to_csv(directory / "queries.csv", index=False)
        write_json_atomic(
            directory / "metrics.json",
            {
                "metrics": dict(result.metrics),
                "test_split_read": True,
                "development_only": True,
            },
        )
        results[name] = result
    candidate = results[selection["name"]]
    baseline = results["metadata_composite_restored"]
    success, comparisons = validation_gate(candidate.rows, baseline.rows)
    receipt = attach_manifest_hash(
        {
            "selection_sha256": selection["manifest_sha256"],
            "model_sha256": selection["model_sha256"],
            "test_sha256": selection["expected_test_sha256"],
            "queries": len(queries),
            "metrics": {name: dict(result.metrics) for name, result in results.items()},
            "comparisons": comparisons,
            "confirmed_improvement": success,
            "test_split_read": True,
            "test_uses": 1,
            "development_only": True,
            "stable_export_modified": False,
        }
    )
    write_json_atomic(root / "confirmation.json", receipt)
    return receipt
