#!/usr/bin/env python3
"""Export fitted LambdaRank trees in isolated processes and verify every val score.

Original fitted pickles remain unchanged. No fitting, hyperparameter selection,
test relation or historical embedding enters this compatibility conversion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT / "outputs/research_20260906/numpy_rankers"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def convert(entry, output, limit=None):
    # This worker never imports a neural module. Importing native LightGBM is
    # deliberate here; the parent and final serving model do not need it.
    print(f"PID {os.getpid()} {entry['name']}", flush=True)
    import pickle
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from olfactory2vec.experiments.numpy_ranker import NumericalRanker, PortablePairRanker
    from olfactory2vec.evaluation.scientific_reset_metrics import (
        RankingPolicy, evaluate_protocol, queries_from_relations,
    )

    directory = ROOT / entry["validation"]
    source = directory / "model.pkl"
    with source.open("rb") as handle:
        model = pickle.load(handle)
    if "torch" in sys.modules:
        raise RuntimeError("Native tree conversion must run without importing PyTorch")
    if getattr(model, "scaler", None) is not None:
        raise ValueError("Unexpected feature scaler on a LambdaRank finalist")
    source_hash = sha256(source)
    portable = PortablePairRanker(
        model.features, NumericalRanker.from_dump(model.estimator.booster_.dump_model()),
        dict(model.config), dict(model.training_summary or {}),
        model.features.catalog.perfume_id.astype(str).tolist(), source_hash,
    )
    saved = pd.read_csv(directory / "queries.csv", dtype={"query_id": str})
    query_ids = saved.query_id.tolist()
    if limit is not None:
        query_ids = query_ids[:limit]
    lookup = {value: i for i, value in enumerate(portable.perfume_ids)}
    target = output / entry["name"]
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / "validation_scores.pending.npy"
    scores = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64,
                                      shape=(len(query_ids), len(lookup)))
    with threadpool_limits(limits=2):
        for row, query_id in enumerate(query_ids):
            values = model.features.for_source(lookup[query_id], model.config["features"])
            native = np.asarray(model.predict_features(values), dtype=np.float64)
            converted = portable.predict_features(values)
            np.testing.assert_array_equal(converted, native,
                                          err_msg=f"Tree conversion changed {query_id}")
            if not np.isfinite(converted).all():
                raise ValueError("Non-finite score in converted model")
            scores[row] = converted
            if row == 0 or (row + 1) % 50 == 0:
                print(f"{entry['name']}: {row + 1}/{len(query_ids)} exact", flush=True)
    scores.flush()
    protocol = ROOT / "outputs/protocols/scientific_reset_v2/inductive"
    queries = queries_from_relations(pd.read_csv(protocol / "val.csv"),
                                    pd.read_csv(protocol / "train.csv"))
    query_rows = {query: row for row, query in enumerate(query_ids)}
    reproduced = evaluate_protocol(
        [query for query in queries if query.query_id in query_rows],
        lambda query: scores[query_rows[query]], model.features.catalog,
        RankingPolicy("inductive"), scorer_name=entry["name"],
    ).rows.sort_values("query_id").reset_index(drop=True)
    expected = saved.loc[saved.query_id.isin(query_ids)].sort_values("query_id").reset_index(drop=True)
    for column in ("candidate_count", "positive_count", "hit_at_10", "mrr", "weighted_ndcg_at_10"):
        np.testing.assert_allclose(reproduced[column], expected[column], rtol=1e-10, atol=1e-12)
    reproduced.to_csv(target / "queries.csv", index=False)
    target_model = target / "model.pkl"
    with target_model.open("wb") as handle:
        pickle.dump(portable, handle, protocol=pickle.HIGHEST_PROTOCOL)
    del scores
    temporary.replace(target / "validation_scores.npy")
    (target / "validation_query_ids.json").write_text(json.dumps(query_ids) + "\n")
    (target / "catalog_ids.json").write_text(json.dumps(portable.perfume_ids) + "\n")
    manifest = {
        "name": entry["name"], "source_model": str(source.relative_to(ROOT)),
        "source_model_sha256": source_hash, "model_sha256": sha256(target_model),
        "source_validation_sha256": sha256(directory / "queries.csv"),
        "validation_scores_sha256": sha256(target / "validation_scores.npy"),
        "query_ids_sha256": sha256(target / "validation_query_ids.json"),
        "catalog_ids_sha256": sha256(target / "catalog_ids.json"),
        "validation_query_count": len(query_ids), "catalog_count": len(lookup),
        "exact_score_count": len(query_ids) * len(lookup), "maximum_absolute_error": 0.0,
        "all_saved_validation_rows_reproduced": limit is None,
        "tree_count": len(portable.estimator.trees), "native_runtime_required": False,
        "test_split_read": False, "original_model_modified": False,
        "export_source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in
            (ROOT / "olfactory2vec/experiments/numpy_ranker.py", Path(__file__).resolve())
        },
    }
    if sha256(source) != source_hash:
        raise ValueError("Original model changed during conversion")
    (target / "conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"name": entry["name"], "exact_scores": manifest["exact_score_count"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "reports/research_20260906/model_registry.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--worker-name")
    parser.add_argument("--limit", type=int, help="QA probe only; incomplete conversions cannot be packaged")
    args = parser.parse_args()
    entries = [entry for entry in json.loads(args.registry.read_text())["models"]
               if "ranker" in entry["family"] or entry["family"] == "graded_monotone"]
    if args.worker_name:
        entry = next(entry for entry in entries if entry["name"] == args.worker_name)
        convert(entry, args.output, args.limit)
        return
    args.output.mkdir(parents=True, exist_ok=True)

    def run(entry):
        command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()),
                   "--registry", str(args.registry), "--output", str(args.output),
                   "--worker-name", entry["name"]]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           MPLCONFIGDIR="/tmp/olfactory2vec-matplotlib")
        with (args.output / f"{entry['name']}.log").open("w") as log:
            result = subprocess.run(command, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=3600)
        if result.returncode:
            raise RuntimeError(f"Conversion failed for {entry['name']}; see its log")
        print(f"Verified: {entry['name']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, entries))


if __name__ == "__main__":
    main()
