#!/usr/bin/env python3
"""Install a local model pointer with its measured validation and test status.

This command reproduces saved validation ranks without training or reading test
relations. A confirmation receipt must refer to the exact frozen evidence.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    read_and_verify_manifest,
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.evaluation.scientific_reset_metrics import (
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_runner import load_validation_inputs
from olfactory2vec.experiments.final_confirmation import (
    source_fingerprints,
    validation_gate,
)
from olfactory2vec.serving.recommender import OlfactoryRecommender


def verify_validation_rows(recommender, rows, inputs):
    """Reject metrics from another model, query population or candidate policy."""
    if inputs.catalog.perfume_id.astype(str).tolist() != recommender.ids.tolist():
        raise ValueError("Validation and selected catalogs do not align")
    reproduced = evaluate_protocol(
        queries_from_relations(inputs.validation, inputs.train),
        lambda query: recommender.model.score(recommender.index[query]),
        recommender.catalog,
        RankingPolicy("inductive"),
        scorer_name="selected_validation_reproduction",
    ).rows
    saved = rows.sort_values("query_id").reset_index(drop=True)
    reproduced = reproduced.sort_values("query_id").reset_index(drop=True)
    columns = ["query_id", "candidate_count", "positive_count"]
    pd.testing.assert_frame_equal(saved[columns], reproduced[columns])
    for metric in ("weighted_ndcg_at_10", "hit_at_10", "mrr"):
        np.testing.assert_allclose(
            saved[metric],
            reproduced[metric],
            atol=1e-12,
            rtol=1e-10,
            err_msg="Selected model does not reproduce saved validation ranks",
        )


def verify_confirmation(
    receipt_path, model_hash, catalog_hash, validation_hash, baseline_hash, sources
):
    """Bind a receipt to its frozen selection, without opening test outcomes."""
    receipt = read_and_verify_manifest(receipt_path)
    frozen = read_and_verify_manifest(Path(receipt_path).parent / "selection.json")
    if frozen.get(
        "schema_version"
    ) != "olfactory2vec_frozen_research_selection_v1" or not frozen.get(
        "validation_gate_passed"
    ):
        raise ValueError("A valid frozen selection is required")
    if receipt["model_sha256"] != model_hash or frozen["model_sha256"] != model_hash:
        raise ValueError("Confirmation receipt belongs to a different model")
    if receipt["selection_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("Confirmation receipt belongs to a different frozen selection")
    if frozen["catalog_sha256"] != catalog_hash:
        raise ValueError("Confirmed catalog changed")
    if frozen["validation_sha256"]["candidate"] != validation_hash:
        raise ValueError("Confirmed validation evidence changed")
    if frozen["validation_sha256"]["baseline"] != baseline_hash:
        raise ValueError("Confirmed reference evidence changed")
    if receipt["test_sha256"] != frozen["expected_test_sha256"]:
        raise ValueError("Confirmation receipt belongs to different test outcomes")
    if frozen["source_sha256"] != sources:
        raise ValueError("Confirmed source changed")
    if receipt.get("test_split_read") is not True or receipt.get("test_uses") != 1:
        raise ValueError("A completed one-use confirmation receipt is required")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--validation-queries", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/recommender/selection.json"
    )
    args = parser.parse_args()

    catalog_path = ROOT / "outputs/protocols/scientific_reset_v2/inductive/catalog.csv"
    baseline_path = (
        ROOT
        / "outputs/research_20260906/baselines/metadata_composite_restored/validation/queries.csv"
    )
    rows = pd.read_csv(args.validation_queries, dtype={"query_id": str})
    baseline = pd.read_csv(baseline_path, dtype={"query_id": str})
    gate_passed, comparisons = validation_gate(rows, baseline)
    columns = ["query_id", "candidate_count", "positive_count"]
    pd.testing.assert_frame_equal(
        rows[columns].sort_values("query_id").reset_index(drop=True),
        baseline[columns].sort_values("query_id").reset_index(drop=True),
    )
    model_hash = sha256_file(args.model)
    catalog_hash = sha256_file(catalog_path)
    validation_hash = sha256_file(args.validation_queries)
    baseline_hash = sha256_file(baseline_path)
    sources = source_fingerprints()
    status = "validation_only"
    label = "Modèle de développement évalué sur validation ; amélioration non confirmée sur test final."
    confirmation_hash = None
    if args.confirmation:
        receipt = verify_confirmation(
            args.confirmation,
            model_hash,
            catalog_hash,
            validation_hash,
            baseline_hash,
            sources,
        )
        confirmation_hash = sha256_file(args.confirmation)
        if receipt["confirmed_improvement"]:
            if not gate_passed:
                raise ValueError(
                    "A confirmed candidate must also pass its validation gate"
                )
            status = "confirmed_on_heldout_test"
            label = "Amélioration confirmée sur le test final local de similarité communautaire."
        else:
            status = "test_improvement_not_confirmed"
            label = "Le test final ne confirme pas une amélioration sur la référence corrigée."

    def local_path(path):
        return str(Path(path).resolve().relative_to(ROOT))

    payload = attach_manifest_hash(
        {
            "schema_version": "olfactory2vec_recommender_selection_v1",
            "name": args.name,
            "description": args.description,
            "status": status,
            "status_label": label,
            "model_path": local_path(args.model),
            "model_sha256": model_hash,
            "catalog_path": local_path(catalog_path),
            "catalog_sha256": catalog_hash,
            "validation_queries": local_path(args.validation_queries),
            "validation_sha256": validation_hash,
            "baseline_validation_queries": local_path(baseline_path),
            "baseline_validation_sha256": baseline_hash,
            "source_sha256": sources,
            "validation_metrics": {
                name: float(rows[name].mean())
                for name in ("weighted_ndcg_at_10", "hit_at_10", "mrr")
            },
            "validation_query_count": len(rows),
            "validation_gate_passed": gate_passed,
            "validation_comparisons": comparisons,
            "confirmation_path": local_path(args.confirmation)
            if args.confirmation
            else None,
            "confirmation_sha256": confirmation_hash,
            "target": "community-similarity signal",
            "personalized_preferences": False,
            "development_only": True,
            "stable_export_modified": False,
        }
    )
    # Validate the pointer and an actual recommendation before replacing the
    # application's selection. A failed probe leaves its old selection intact.
    probe_path = args.output.with_suffix(".pending.json")
    write_json_atomic(probe_path, payload)
    try:
        recommender = OlfactoryRecommender.load(probe_path)
        recommender.recommend(recommender.ids[0], top_k=3)
        verify_validation_rows(
            recommender, rows, load_validation_inputs(catalog_path.parent)
        )
        write_json_atomic(args.output, payload)
    finally:
        probe_path.unlink(missing_ok=True)
    print(args.output)
    print(label)


if __name__ == "__main__":
    main()
