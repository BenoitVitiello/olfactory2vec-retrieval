#!/usr/bin/env python3
"""Choose score fusion on inner queries, then evaluate one finalist per scope."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse, itertools, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from olfactory2vec._native_runtime import load_inference_pickle
from olfactory2vec.experiments.ensemble import ScoreEnsemble, normalize_scores
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    SEARCH_ROOT,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    sha256_file,
    sha256_json,
    write_json_atomic,
)
from olfactory2vec.experiments.final_confirmation import source_fingerprints


def cached_matrix(path, signature, shape, row_provider):
    """Commit a complete matrix, so an interrupted run cannot reuse its zeros."""
    manifest_path = path.with_suffix(".json")
    if path.exists() and manifest_path.exists():
        evidence = json.loads(manifest_path.read_text())
        if evidence.get("signature") == signature and evidence.get(
            "sha256"
        ) == sha256_file(path):
            scores = np.load(path, mmap_mode="r", allow_pickle=False)
            if scores.shape == shape and np.isfinite(scores).all():
                return scores
    temporary = path.with_suffix(".pending.npy")
    target = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float64, shape=shape
    )
    try:
        for i in range(shape[0]):
            row = np.asarray(row_provider(i), dtype=np.float64)
            if row.shape != (shape[1],) or not np.isfinite(row).all():
                raise ValueError(f"Invalid cache row {i}: {path}")
            target[i] = row
        target.flush()
        del target
        temporary.replace(path)
        write_json_atomic(
            manifest_path, {"signature": signature, "sha256": sha256_file(path)}
        )
    finally:
        temporary.unlink(missing_ok=True)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def score_matrix(spec, split, data, cache_dir):
    queries = sorted(
        data.inner_queries if split == "inner" else data.validation_queries,
        key=lambda q: q.query_id,
    )
    expected = [q.query_id for q in queries]
    expected_catalog = data.catalog.perfume_id.astype(str).tolist()
    path = spec.get(f"{split}_scores")
    if path:
        path = Path(path)
        if path.suffix == ".npz":
            loaded = np.load(path, allow_pickle=False)
            scores = loaded["scores"]
            ids = loaded["query_ids"].tolist()
            if (
                "perfume_ids" not in loaded
                or loaded["perfume_ids"].tolist() != expected_catalog
            ):
                raise ValueError(f"Catalog column alignment mismatch: {spec['name']}")
        else:
            scores = np.load(path, mmap_mode="r", allow_pickle=False)
            ids = json.loads(Path(spec[f"{split}_query_ids"]).read_text())
            catalog_ids = json.loads(Path(spec[f"{split}_perfume_ids"]).read_text())
            if catalog_ids != expected_catalog:
                raise ValueError(f"Catalog column alignment mismatch: {spec['name']}")
    else:
        cached = cache_dir / f"{spec['name']}_{split}_scores.npy"
        model = load_inference_pickle(spec[f"{split}_model"])
        if (
            list(map(str, getattr(model, "perfume_ids", expected_catalog)))
            != expected_catalog
        ):
            raise ValueError(f"Model catalog order mismatch: {spec['name']}")
        signature = sha256_json(
            {
                "model": sha256_file(spec[f"{split}_model"]),
                "queries": expected,
                "catalog": expected_catalog,
                "source": source_fingerprints(),
            }
        )
        scores = cached_matrix(
            cached,
            signature,
            (len(queries), len(data.catalog)),
            lambda i: model.score(data.id_to_index[queries[i].query_id]),
        )
        ids = expected
    if ids != expected:
        raise ValueError(f"Query alignment mismatch: {spec['name']} {split}")
    if (
        scores.shape != (len(expected), len(data.catalog))
        or not np.isfinite(scores).all()
    ):
        raise ValueError(f"Invalid score matrix: {spec['name']}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=SEARCH_ROOT / "ensemble")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    registry = json.loads(args.registry.read_text())
    specs = registry["models"]
    by_name = {s["name"]: s for s in specs}
    if len(by_name) != len(specs):
        raise ValueError("Model names must be unique in the ensemble registry")
    data = load_research_data()
    ids = data.catalog.perfume_id.to_numpy(str)
    query_indices = [
        data.id_to_index[q.query_id]
        for q in sorted(data.inner_queries, key=lambda q: q.query_id)
    ]
    query_lookup = {idx: i for i, idx in enumerate(query_indices)}
    grid = []
    for scope in ("without_names", "with_names"):
        eligible = [
            s["name"]
            for s in specs
            if scope == "with_names" or s.get("regime") != "names"
        ]
        for name in eligible:
            grid.append(
                {"scope": scope, "names": [name], "weights": [1.0], "mode": "minmax"}
            )
        for pair in itertools.combinations(eligible, 2):
            for mode, weight in itertools.product(
                ("minmax", "rrf60"), (0.25, 0.5, 0.75)
            ):
                grid.append(
                    {
                        "scope": scope,
                        "names": list(pair),
                        "weights": [weight, 1 - weight],
                        "mode": mode,
                    }
                )
    plan = {
        "registry": registry,
        "grid": grid,
        "selection": "inner weighted_ndcg_at_10",
        "official_validation": "one finalist per name scope",
        "test_split_read": False,
        "pair_and_single_unique_configurations": len(
            {
                (tuple(config["names"]), tuple(config["weights"]), config["mode"])
                for config in grid
            }
        ),
        "triple_extension": {
            "seed": "best inner pair per scope",
            "additional_component_weights": [0.1, 0.25, 0.5],
            "normalization": "same as seed pair",
            "selection": "compare singles, pairs and greedy triples before official validation",
        },
        "source_sha256": source_fingerprints(),
        "input_sha256": {
            value: sha256_file(value)
            for spec in specs
            for key, value in spec.items()
            if key.endswith(("_scores", "_query_ids", "_perfume_ids", "_model"))
        },
    }
    plan_path = out / "search_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Ensemble plan changed")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    cache_dir = out / "cache"
    cache_dir.mkdir(exist_ok=True)
    matrices = {s["name"]: score_matrix(s, "inner", data, cache_dir) for s in specs}
    normalized = {}
    for name, matrix in matrices.items():
        for mode in ("minmax", "rrf60"):
            path = cache_dir / f"{name}_{mode}.npy"
            signature = sha256_json({"plan": plan, "name": name, "mode": mode})
            normalized[name, mode] = cached_matrix(
                path,
                signature,
                matrix.shape,
                lambda i: normalize_scores(matrix[i], mode, ids),
            )
    records = []
    winners = {}
    best_pairs = {}
    evaluated = {}
    for index, config in enumerate(grid):
        name = f"ensemble_{index:04d}"
        key = (tuple(config["names"]), tuple(config["weights"]), config["mode"])
        if key not in evaluated:
            scores = sum(
                weight * normalized[component, config["mode"]]
                for component, weight in zip(config["names"], config["weights"])
            )
            evaluated[key] = evaluate_scores(
                data, lambda idx: scores[query_lookup[idx]], name=name
            )
        result = evaluated[key]
        records.append({"name": name, **config, **result.metrics})
        scope = config["scope"]
        metric = result.metrics["weighted_ndcg_at_10"]
        if scope not in winners or metric > winners[scope][0]:
            winners[scope] = (metric, name, config, result)
        if len(config["names"]) == 2 and (
            scope not in best_pairs or metric > best_pairs[scope][0]
        ):
            best_pairs[scope] = (metric, config)
        if index % 20 == 0:
            print(
                "FUSION",
                index,
                "/",
                len(grid),
                {k: round(v[0], 6) for k, v in winners.items()},
                flush=True,
            )
    # This extension was declared in the plan. It adds a third component to
    # each scope's best pair using three fixed weights, entirely on inner data.
    triples = []
    for scope, (_, pair) in best_pairs.items():
        eligible = [
            spec["name"]
            for spec in specs
            if (scope == "with_names" or spec.get("regime") != "names")
            and spec["name"] not in pair["names"]
        ]
        for component, weight in itertools.product(eligible, (0.1, 0.25, 0.5)):
            triples.append(
                {
                    "scope": scope,
                    "names": pair["names"] + [component],
                    "weights": [(1 - weight) * value for value in pair["weights"]]
                    + [weight],
                    "mode": pair["mode"],
                }
            )
    write_json_atomic(
        out / "generated_triples.json", {"configs": triples, "test_split_read": False}
    )
    for offset, config in enumerate(triples):
        name = f"ensemble_{len(grid) + offset:04d}"
        key = (tuple(config["names"]), tuple(config["weights"]), config["mode"])
        if key not in evaluated:
            scores = sum(
                weight * normalized[component, config["mode"]]
                for component, weight in zip(config["names"], config["weights"])
            )
            evaluated[key] = evaluate_scores(
                data, lambda idx: scores[query_lookup[idx]], name=name
            )
        result = evaluated[key]
        records.append({"name": name, **config, **result.metrics})
        scope = config["scope"]
        metric = result.metrics["weighted_ndcg_at_10"]
        if metric > winners[scope][0]:
            winners[scope] = (metric, name, config, result)
        if offset % 20 == 0:
            print(
                "TRIPLES",
                offset,
                "/",
                len(triples),
                {key: round(value[0], 6) for key, value in winners.items()},
                flush=True,
            )
    pd.DataFrame(records).to_csv(out / "inner_search.csv", index=False)
    write_json_atomic(
        out / "search_counts.json",
        {
            "scope_rows": len(records),
            "unique_configurations": len(evaluated),
            "components": len(specs),
            "official_finalists": len(winners),
        },
    )
    (out / "selected_configs.json").write_text(
        json.dumps({k: v[2] for k, v in winners.items()}, indent=2) + "\n"
    )
    for scope, (_, name, config, inner_result) in winners.items():
        directory = out / "finalists" / name
        directory.mkdir(parents=True, exist_ok=True)
        save_evaluation(inner_result, directory / "inner", metadata=config)
        components = []
        for component in config["names"]:
            components.append(load_inference_pickle(by_name[component]["validation_model"]))
        model = ScoreEnsemble(
            components, config["weights"], ids, config["mode"], tuple(config["names"])
        )
        result = evaluate_scores(data, model, split="validation", name=name)
        save_evaluation(result, directory / "validation", metadata=config)
        with (directory / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        print("FINAL", name, config, dict(result.metrics), flush=True)


if __name__ == "__main__":
    main()
