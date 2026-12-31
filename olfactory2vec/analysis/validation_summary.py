"""Read the saved validation evidence used in the report and notebook.

This is a consistency check of existing runs, not a new model evaluation.
Only validation directories are read; the final test is never needed here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.scientific_reset_provenance import (
    read_and_verify_manifest,
    sha256_file,
    sha256_json,
)

PROTOCOLS = ("inductive", "transductive_catalog")
SYSTEMS = (
    "metadata_composite",
    "tfidf_notes",
    "graph_free_note_accord",
    "graph_aware_note_accord_masked",
    "legacy_contaminated_control",
)
REPORTED_METRICS = ("weighted_ndcg_at_10", "hit_at_10", "mrr")


def read_validation_run(run_dir: str | Path) -> dict:
    """Check a run's hashes and recompute its reported query-level averages."""
    run_dir = Path(run_dir)
    if run_dir.name != "validation":
        raise ValueError("This summary accepts validation directories only")
    manifest = read_and_verify_manifest(run_dir / "manifest.json")
    if manifest.get("stage") != "validation" or manifest.get("test_split_read") is not False:
        raise ValueError(f"Run is not a validation-only result: {run_dir}")

    records = {record["name"]: record for record in manifest["files"]}
    for name in ("metrics.json", "queries.csv"):
        path = run_dir / name
        if name not in records or sha256_file(path) != records[name]["sha256"]:
            raise ValueError(f"Saved validation file does not match its manifest: {path}")

    payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    if payload["stage"] != "validation" or payload["protocol"] not in PROTOCOLS:
        raise ValueError(f"Unexpected validation scope: {run_dir}")
    for field in ("metrics", "protocol", "system", "development_only"):
        if payload[field] != manifest[field]:
            raise ValueError(f"metrics.json and manifest disagree on {field}: {run_dir}")
    if payload.get("candidate_policy") != manifest.get("candidate_policy"):
        raise ValueError(f"Candidate policy differs between metrics and manifest: {run_dir}")

    queries = pd.read_csv(run_dir / "queries.csv", dtype={"query_id": str})
    if queries.empty or queries["query_id"].isna().any() or queries["query_id"].duplicated().any():
        raise ValueError(f"Query IDs must be present and unique: {run_dir}")
    if len(queries) != metrics["evaluated_queries"]:
        raise ValueError(f"Query count differs from the saved aggregate: {run_dir}")
    if int(queries["positive_count"].sum()) != metrics["positive_relations"]:
        raise ValueError(f"Positive count differs from the saved aggregate: {run_dir}")

    for metric in REPORTED_METRICS:
        values = queries[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any((values < -1e-12) | (values > 1 + 1e-12)):
            raise ValueError(f"Invalid {metric} values: {run_dir}")
        # Each query has one vote in the macro average, regardless of its degree.
        if not np.isclose(values.mean(), metrics[metric], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Query mean does not reproduce {metric}: {run_dir}")

    system = payload["system"]
    query_scope = queries[["query_id", "candidate_count", "positive_count"]].sort_values("query_id")
    candidate_policy = payload.get("candidate_policy")
    return {
        "protocol": payload["protocol"],
        "system": system["name"],
        "eligible_for_selection": system["eligible_for_selection"],
        "development_only": payload["development_only"],
        "queries": len(queries),
        "catalog_size": metrics["catalog_size"],
        **{metric: metrics[metric] for metric in REPORTED_METRICS},
        "metrics_sha256": records["metrics.json"]["sha256"],
        "queries_sha256": records["queries.csv"]["sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "protocol_manifest_sha256": manifest["protocol_manifest_sha256"],
        "query_scope_sha256": sha256_json(query_scope.to_dict("records")),
        "candidate_policy_sha256": (
            sha256_json(candidate_policy) if candidate_policy is not None else None
        ),
    }


def load_validation_summary(experiment_root: str | Path) -> pd.DataFrame:
    """Read the two declared protocols, keeping controls and candidates separate."""
    root = Path(experiment_root)
    rows = []
    for protocol in PROTOCOLS:
        for system in SYSTEMS:
            run_dir = root / protocol / system / "validation"
            if not run_dir.is_dir():
                raise FileNotFoundError(f"TODO: restore the local validation run: {run_dir}")
            row = read_validation_run(run_dir)
            if row["protocol"] != protocol or row["system"] != system:
                raise ValueError(f"Run metadata disagrees with its directory: {run_dir}")
            row["source"] = f"{protocol}/{system}/validation/metrics.json"
            rows.append(row)
    summary = pd.DataFrame(rows)
    for _, protocol_rows in summary.groupby("protocol"):
        for field in ("queries", "catalog_size", "protocol_manifest_sha256", "query_scope_sha256"):
            if protocol_rows[field].nunique() != 1:
                raise ValueError(f"Systems are not comparable on {field}")
        # Older trained runs omit the policy field. Their observed query scope
        # is checked above, but an absent policy cannot be independently compared.
        if protocol_rows["candidate_policy_sha256"].dropna().nunique() > 1:
            raise ValueError("Systems are not comparable on candidate_policy")
    return summary
