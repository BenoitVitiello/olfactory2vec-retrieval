#!/usr/bin/env python3
"""Fixed inner-split search, followed by one finalist per information regime."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/olfactory2vec-matplotlib")

import numpy as np
import pandas as pd

from olfactory2vec.experiments.pair_ranker import PairFeatures, fit_pair_ranker, sample_training_pairs
from olfactory2vec.experiments.research_common import load_research_data, evaluate_scores, save_evaluation


def fixed_grid() -> list[dict]:
    grids = []
    settings = [
        {"family": "logistic", "C": 0.1},
        {"family": "logistic", "C": 10.0},
        {"family": "extra_trees", "min_leaf": 12},
        {"family": "extra_trees", "min_leaf": 40},
        {"family": "hist_gradient", "leaves": 15, "l2": 10},
        {"family": "hist_gradient", "leaves": 31, "l2": 30},
        {"family": "lightgbm", "leaves": 15, "min_leaf": 80, "l2": 10},
        {"family": "lightgbm", "leaves": 31, "min_leaf": 120, "l2": 30},
        {"family": "lambdarank", "leaves": 15, "min_leaf": 80, "l2": 10},
        {"family": "lambdarank", "leaves": 31, "min_leaf": 120, "l2": 30},
    ]
    for mode in ("notes", "metadata", "name"):
        for index, setting in enumerate(settings):
            grids.append({"name": f"pair_{mode}_{setting['family']}_{index:02d}", "features": mode,
                          "seed": 42, "reverse": True, "random_per_anchor": 8,
                          "hard_per_anchor": 8, "unknown_weight": 0.15, "negative_weight": 0.5,
                          **setting})
    return grids


def graph_grid() -> list[dict]:
    configs = []
    for family in ("lightgbm", "lambdarank"):
        for leaves, min_leaf, l2 in ((15, 80, 10), (31, 120, 30)):
            configs.append({"name": f"pair_metadata_graph_{family}_{leaves}", "features": "metadata_graph",
                            "family": family, "leaves": leaves, "min_leaf": min_leaf, "l2": l2,
                            "seed": 42, "reverse": True, "random_per_anchor": 8, "hard_per_anchor": 8,
                            "unknown_weight": 0.15, "negative_weight": 0.5})
    return configs


def hard_grid() -> list[dict]:
    configs = []
    for kind in ("monotone", "nearest_unobserved"):
        for family in ("lightgbm", "lambdarank"):
            configs.append({"name": f"pair_metadata_{kind}_{family}", "features": "metadata",
                            "family": family, "leaves": 15, "min_leaf": 80, "l2": 10,
                            "seed": 42, "reverse": True, "random_per_anchor": 8,
                            "hard_per_anchor": 16 if kind == "nearest_unobserved" else 8,
                            "unknown_weight": 0.05 if kind == "nearest_unobserved" else 0.15,
                            "negative_weight": 0.5, "monotone": kind == "monotone",
                            "hard_strategy": "nearest" if kind == "nearest_unobserved" else "shared_note"})
    return configs


def cache_inner_finalist(data, features, config: dict, directory: Path):
    """Keep the selected inner model and exact scores for later ensembling."""
    score_path = directory / "inner_scores.npy"
    model_path = directory / "model.pkl"
    if score_path.exists() and model_path.exists():
        return
    print(f"CACHE INNER FINALIST {config['name']}", flush=True)
    if config.get("features") == "metadata_graph":
        features.fit_graph_degrees(data.inner_train)
    rows = sample_training_pairs(features, data.inner_train, config)
    model = fit_pair_ranker(features, rows, config)
    temporary = directory / "inner_scores.partial.npy"
    scores = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64,
                                      shape=(len(data.inner_queries), len(data.catalog)))
    query_ids = [query.query_id for query in data.inner_queries]
    lookup = data.id_to_index
    for i, query_id in enumerate(query_ids):
        scores[i] = model.score(lookup[query_id])
        if (i + 1) % 150 == 0:
            print(f"CACHE {config['name']} {i+1}/{len(query_ids)}", flush=True)
    scores.flush()
    position = {lookup[query_id]: i for i, query_id in enumerate(query_ids)}
    result = evaluate_scores(data, lambda index: scores[position[index]], split="inner", name=config["name"])
    expected = json.loads((directory / "metrics.json").read_text())["metrics"]
    for key in ("weighted_ndcg_at_10", "hit_at_10", "mrr"):
        if not np.isclose(result.metrics[key], expected[key], rtol=0, atol=1e-10):
            raise ValueError(f"Reconstructed inner model changed {key}: {result.metrics[key]} != {expected[key]}")
    del scores
    temporary.replace(score_path)
    with (directory / "model.partial.pkl").open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    (directory / "model.partial.pkl").replace(model_path)
    (directory / "inner_query_ids.json").write_text(json.dumps(query_ids) + "\n")
    (directory / "inner_catalog_ids.json").write_text(json.dumps(data.catalog.perfume_id.astype(str).tolist()) + "\n")
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (directory / "cache_manifest.json").write_text(json.dumps({"split": "inner", "training": model.training_summary,
                                                              "score_dtype": "float64", "query_count": len(query_ids),
                                                              "catalog_size": len(data.catalog), "reconstructed_metrics_match": True}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/research_20260906/ranker"))
    parser.add_argument("--features", choices=["notes", "metadata", "name"])
    parser.add_argument("--skip-finalists", action="store_true")
    parser.add_argument("--graph-extension", action="store_true")
    parser.add_argument("--hard-extension", action="store_true")
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--cache-finalists", action="store_true")
    args = parser.parse_args()
    if args.graph_extension and args.hard_extension:
        parser.error("Run each separately frozen extension separately")
    out = args.output_dir / "graph_extension" if args.graph_extension else args.output_dir / "hard_extension" if args.hard_extension else args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    grid = graph_grid() if args.graph_extension else hard_grid() if args.hard_extension else fixed_grid()
    plan_path = out / "search_plan.json"
    plan = {"grid": grid, "selection_metric": "weighted_ndcg_at_10", "finalists": "One best inner model for each of notes, metadata and names",
            "test_split_read": False, "full_catalog_scoring": True, "threads": 2,
            "unknown_pairs": "Not verified negatives; weight 0.15; endpoints restricted to training identities",
            "names_branch": "Product-family/lexical diagnostic; cannot be described as purely olfactory"}
    if args.graph_extension:
        plan["finalists"] = "One best inner model with candidate relation-popularity features"
        plan["graph_features"] = {"source": "Fitting relations only", "candidate_only": True,
                                  "training_encoding": "Leave one canonical relation out for observed training pairs",
                                  "features": ["positive_degree", "negative_degree", "total_degree", "positive_confidence", "positive_fraction"]}
    if args.hard_extension:
        plan["finalists"] = "One best inner model from the monotonicity and nearest-unobserved extension"
        plan["motivation"] = "Inner metadata classifiers underperform the fixed metadata reference; test stronger inductive bias and more difficult unjudged pairs"
        plan["unknown_pairs"] = "Monotone models use weight 0.15; descriptor-nearest models use 0.05; only fitting endpoints are sampled"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The fixed search plan differs from the saved plan")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    if args.freeze_plan:
        return
    data = load_research_data()
    features = PairFeatures(data.catalog)
    if args.graph_extension:
        features.fit_graph_degrees(data.inner_train)
    print(json.dumps({"inner_queries": len(data.inner_queries), "validation_queries": len(data.validation_queries),
                      "catalog": len(data.catalog), "accords_available": sum(bool(x) for x in data.catalog.accords)}), flush=True)
    rows = sample_training_pairs(features, data.inner_train, grid[0])
    (out / "training_summary.json").write_text(json.dumps({"inner_rows": len(rows), "origins": rows.origin.value_counts().to_dict(),
                                                         "positive_rows": int(rows.label.sum())}, indent=2))
    records = []
    for mode in dict.fromkeys(item["features"] for item in grid):
        if args.features and args.features != mode:
            continue
        x = features.training_pairs(rows, mode)
        sampling_keys = ("reverse", "random_per_anchor", "hard_per_anchor", "unknown_weight", "negative_weight", "hard_strategy")
        sampling_signature = tuple(grid[0].get(key) for key in sampling_keys)
        for config in [item for item in grid if item["features"] == mode]:
            name = config["name"]
            target = out / "inner" / name
            if (target / "metrics.json").exists():
                metrics = json.loads((target / "metrics.json").read_text())["metrics"]
                records.append({**config, **metrics})
                continue
            started = time.time()
            print(f"FIT {name}", flush=True)
            signature = tuple(config.get(key) for key in sampling_keys)
            if signature != sampling_signature:
                rows = sample_training_pairs(features, data.inner_train, config)
                x = features.training_pairs(rows, mode)
                sampling_signature = signature
            model = fit_pair_ranker(features, rows, config, x)
            print(f"EVAL {name} fit_seconds={time.time()-started:.1f}", flush=True)
            count = 0
            def score(index):
                nonlocal count
                value = model.score(index)
                count += 1
                if count % 150 == 0:
                    print(f"PROGRESS {name} queries={count}/{len(data.inner_queries)} seconds={time.time()-started:.1f}", flush=True)
                return value
            result = evaluate_scores(data, score, split="inner", name=name)
            elapsed = time.time() - started
            save_evaluation(result, target, metadata={"config": config, "training": model.training_summary, "elapsed_seconds": elapsed})
            record = {**config, **result.metrics, "elapsed_seconds": elapsed}
            records.append(record)
            print(json.dumps(record), flush=True)
        mode_records = [record for record in records if record["features"] == mode]
        best = max(mode_records, key=lambda item: (float(item["weighted_ndcg_at_10"]), float(item.get("mrr", 0))))
        config = next(item for item in grid if item["name"] == best["name"])
        if args.cache_finalists:
            cache_inner_finalist(data, features, config, out / "inner" / config["name"])
        final_dir = out / "validation" / config["name"]
        if args.skip_finalists or (final_dir / "metrics.json").exists():
            continue
        print(f"REFIT FINALIST {config['name']}", flush=True)
        if args.graph_extension:
            features.fit_graph_degrees(data.train)
        full_rows = sample_training_pairs(features, data.train, config)
        model = fit_pair_ranker(features, full_rows, config)
        result = evaluate_scores(data, model, split="validation", name=config["name"])
        save_evaluation(result, final_dir, metadata={"config": config, "training": model.training_summary,
                                                   "selection": "Highest inner weighted_ndcg_at_10 in this information regime"})
        (final_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        with (final_dir / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("FINALIST " + json.dumps({**config, **result.metrics}), flush=True)
        feature_names = features.feature_names[mode]
        if hasattr(model.estimator, "feature_importances_"):
            importance = model.estimator.feature_importances_
        elif hasattr(model.estimator, "coef_"):
            importance = model.estimator.coef_[0]
        else:
            importance = None
        if importance is not None:
            pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values("importance", ascending=False).to_csv(final_dir / "feature_importance.csv", index=False)
    all_records = []
    for path in sorted((out / "inner").glob("*/metrics.json")):
        payload = json.loads(path.read_text())
        all_records.append({**payload["metadata"]["config"], **payload["metrics"]})
    pd.DataFrame(all_records).sort_values("weighted_ndcg_at_10", ascending=False).to_csv(out / "inner_search.csv", index=False)


if __name__ == "__main__":
    main()
