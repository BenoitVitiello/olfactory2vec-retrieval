"""Evaluate content-conditioned propagation without held-out query edges."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(key, "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from olfactory2vec.experiments.content_models import build_content_model
from olfactory2vec.experiments.graph_diffusion import (
    GraphDiffusion,
    TrainingGraph,
    mix_diffusion,
    predefined_diffusion_grid,
    unit_scale,
)
from olfactory2vec.experiments.research_common import (
    evaluate_scores,
    load_research_data,
    save_evaluation,
)
from olfactory2vec.experiments.transparent_hybrid import BM25_CONFIG

OUTPUT = ROOT / "outputs/research_20260906/diffusion"


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def name_for(config):
    return (
        "diffusion_"
        + config["base"]
        + "_"
        + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    )


def raw_scores(data, base, split):
    queries = data.inner_queries if split == "inner" else data.validation_queries
    lookup = data.id_to_index
    indices = [lookup[query.query_id] for query in queries]
    values = np.asarray([unit_scale(base.score(index)) for index in indices])
    return values, indices, {index: row for row, index in enumerate(indices)}


def graph_scores(model, base_values, indices):
    positive = np.zeros_like(base_values)
    negative = np.zeros_like(base_values)
    for row, index in enumerate(indices):
        _, positive[row], negative[row] = model.components(index, base_values[row])
    return positive, negative


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    grid = predefined_diffusion_grid()
    plan = {
        "configurations": grid,
        "selection_split": "inner",
        "selection_metric": "weighted_ndcg_at_10",
        "validation_policy": "one frozen winner per base, with graph refitted using full train only",
        "inner_graph": "inner_train",
        "official_validation_graph": "train",
        "test_read": False,
        "metadata_base": "transparent/normalized/finalists/transparent_metadata_889e5f0372/model.pkl",
        "content_base_config": BM25_CONFIG,
        "seeds": "top content-scoring training endpoints only, excluding query identity",
        "edges": "positive/negative protocol labels, edge_weight, symmetric, row normalized",
        "degree_correction": "positive weighted candidate degree raised to minus degree_power",
        "score": "(1-mix)*unit_scaled_base + mix*(unit_scaled_positive - negative_penalty*unit_scaled_negative)",
        "development_history": "Distinct family proposed after content, transparent and normalized finalists; all its configuration selection uses inner metrics only.",
    }
    plan_path = OUTPUT / "grid.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The saved diffusion grid differs from the requested grid")
    write_json(plan_path, plan)
    data = load_research_data()
    with (ROOT / "outputs/research_20260906" / plan["metadata_base"]).open(
        "rb"
    ) as handle:
        metadata_base = pickle.load(handle)
    bases = {
        "content": build_content_model(data.catalog, BM25_CONFIG),
        "metadata": metadata_base,
    }
    graph = TrainingGraph.from_relations(data.catalog, data.inner_train)
    graph.assert_unseen_queries([query.query_id for query in data.inner_queries])
    write_json(OUTPUT / "inner_graph_provenance.json", graph.provenance)
    write_json(
        OUTPUT / "catalog_ids.json", data.catalog.perfume_id.astype(str).tolist()
    )
    for split, queries in (
        ("inner", data.inner_queries),
        ("validation", data.validation_queries),
    ):
        write_json(
            OUTPUT / f"{split}_query_ids.json", [query.query_id for query in queries]
        )
    records = []
    current_base = None
    current_kernel = None
    for number, config in enumerate(grid):
        name = name_for(config)
        directory = OUTPUT / "inner" / name
        metrics_path = directory / "metrics.json"
        start = perf_counter()
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())["metrics"]
        else:
            if current_base != config["base"]:
                base_values, indices, row_by_index = raw_scores(
                    data, bases[config["base"]], "inner"
                )
                current_base = config["base"]
                current_kernel = None
            kernel = (config["base"], config["seed_count"], config["degree_power"])
            if kernel != current_kernel:
                model = GraphDiffusion(bases[config["base"]], graph, config)
                positive, negative = graph_scores(model, base_values, indices)
                current_kernel = kernel
            values = mix_diffusion(base_values, positive, negative, config)
            result = evaluate_scores(
                data,
                lambda index: values[row_by_index[index]],
                split="inner",
                name=name,
            )
            save_evaluation(
                result,
                directory,
                metadata={
                    "config": config,
                    "graph_fit": "inner_train",
                    "seconds": perf_counter() - start,
                },
            )
            metrics = dict(result.metrics)
        records.append({"name": name, **config, **metrics})
        if number % 6 == 0 or number == len(grid) - 1:
            best = max(records, key=lambda record: record["weighted_ndcg_at_10"])
            print(
                f"{number + 1}/{len(grid)} {config['base']}: best inner weighted NDCG@10={best['weighted_ndcg_at_10']:.6f} {best['name']}",
                flush=True,
            )
            pd.DataFrame(records).to_csv(OUTPUT / "inner_leaderboard.csv", index=False)
    winners = {}
    for record in sorted(
        records, key=lambda record: (-record["weighted_ndcg_at_10"], record["name"])
    ):
        winners.setdefault(record["base"], record)
    write_json(OUTPUT / "selected_configs.json", winners)
    final_graph = TrainingGraph.from_relations(data.catalog, data.train)
    final_graph.assert_unseen_queries(
        [query.query_id for query in data.validation_queries]
    )
    write_json(OUTPUT / "validation_graph_provenance.json", final_graph.provenance)
    finalists = []
    for base, selected in sorted(winners.items()):
        name = selected["name"]
        config = {key: selected[key] for key in grid[0]}
        directory = OUTPUT / "finalists" / name
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "config.json", config)
        for split, fitted_graph in (("inner", graph), ("validation", final_graph)):
            model = GraphDiffusion(bases[base], fitted_graph, config)
            base_values, indices, rows = raw_scores(data, bases[base], split)
            positive, negative = graph_scores(model, base_values, indices)
            scores = mix_diffusion(base_values, positive, negative, config)
            np.save(directory / f"{split}_scores.npy", scores)
            write_json(
                directory / f"{split}_query_ids.json",
                json.loads((OUTPUT / f"{split}_query_ids.json").read_text()),
            )
            model_path = directory / (
                "model.pkl" if split == "validation" else "inner_model.pkl"
            )
            with model_path.open("wb") as handle:
                pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
            # The inner pickle uses the inner graph; model.pkl uses full train.
            for source in indices[:3]:
                np.testing.assert_allclose(
                    model.score(source), scores[rows[source]], rtol=0, atol=1e-15
                )
            if split == "validation":
                metrics_path = directory / "validation/metrics.json"
                if not metrics_path.exists():
                    result = evaluate_scores(
                        data,
                        lambda index: scores[rows[index]],
                        split="validation",
                        name=name,
                    )
                    save_evaluation(
                        result,
                        directory / "validation",
                        metadata={
                            "config": config,
                            "graph_fit": "train",
                            "selected_on": "inner",
                        },
                    )
                metrics = json.loads(metrics_path.read_text())["metrics"]
                finalists.append(
                    {
                        "name": name,
                        **config,
                        "inner_weighted_ndcg_at_10": selected["weighted_ndcg_at_10"],
                        **metrics,
                    }
                )
                print(
                    f"FINAL {name}: validation weighted NDCG@10={metrics['weighted_ndcg_at_10']:.6f}",
                    flush=True,
                )
    write_json(OUTPUT / "finalists.json", finalists)
    pd.DataFrame(finalists).to_csv(OUTPUT / "validation_finalists.csv", index=False)


if __name__ == "__main__":
    main()
