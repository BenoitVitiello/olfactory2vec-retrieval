"""Select explicit score mixtures using only the shared inner holdout."""

from __future__ import annotations

import argparse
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

from olfactory2vec.experiments.research_common import (
    evaluate_scores,
    load_research_data,
    save_evaluation,
)
from olfactory2vec.experiments.transparent_hybrid import (
    BM25_CONFIG,
    COMPONENTS,
    COSINE_CONFIG,
    HybridComponents,
    TransparentHybrid,
    predefined_hybrid_grid,
    weighted_sum,
)


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def config_name(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
        :10
    ]
    return f"transparent_{config['regime']}_{digest}"


def component_cache(data, components, output, split):
    queries = data.inner_queries if split == "inner" else data.validation_queries
    query_ids = [query.query_id for query in queries]
    lookup = data.id_to_index
    indices = [lookup[query_id] for query_id in query_ids]
    array_path = output / f"{split}_components.npy"
    ready_path = output / f"{split}_components_ready.json"
    expected = {
        "query_ids": query_ids,
        "component_names": list(COMPONENTS),
        "catalog_ids": data.catalog.perfume_id.astype(str).tolist(),
    }
    if ready_path.exists():
        if json.loads(ready_path.read_text()) != expected:
            raise ValueError("Cached component scores belong to another data order")
        values = np.load(array_path, mmap_mode="r")
    else:
        values = np.lib.format.open_memmap(
            array_path,
            mode="w+",
            dtype=np.float64,
            shape=(len(COMPONENTS), len(queries), len(data.catalog)),
        )
        for row, source_idx in enumerate(indices):
            values[:, row, :] = components.score_components(source_idx)
        values.flush()
        write_json(ready_path, expected)
    write_json(output / f"{split}_query_ids.json", query_ids)
    return values, {source_idx: row for row, source_idx in enumerate(indices)}


def normalization_diagnostics(
    data, model, directory, output, cache, row_by_index, validation_scores
):
    """Describe dependence on brand; these checks do not select another model."""
    weights = model.weights.copy()
    weights[COMPONENTS.index("same_brand")] = 0
    scores = weighted_sum(weights, cache)
    result = evaluate_scores(
        data,
        lambda index: scores[row_by_index[index]],
        split="inner",
        name="diagnostic_inner_brand_removed",
    )
    save_evaluation(
        result,
        output / "diagnostics/inner_brand_removed",
        metadata={
            "diagnostic_only": True,
            "retrained": False,
            "removed_component": "same_brand",
            "official_validation_ablation_run": False,
        },
    )
    candidate = pd.read_csv(directory / "validation/queries.csv").set_index("query_id")
    reference_path = (
        ROOT
        / "outputs/research_20260906/baselines/metadata_composite_restored/validation/queries.csv"
    )
    if not reference_path.exists():
        write_json(
            output / "diagnostics/validation_brand_groups.json",
            {"TODO": "Corrected reference query evidence is unavailable"},
        )
        return
    reference = pd.read_csv(reference_path).set_index("query_id")
    lookup = data.id_to_index
    brands = model.components.metadata["brand"]
    perfume_ids = data.catalog.perfume_id.astype(str).to_numpy()
    identities = data.catalog.identity_group_id.astype(str).to_numpy()
    order = np.argsort(perfume_ids, kind="stable")
    records = []
    for row, query in enumerate(data.validation_queries):
        source = lookup[query.query_id]
        positive_indices = [lookup[value] for value in query.positive_ids]
        same_brand_positive = bool(brands[source]) and any(
            brands[index] == brands[source] for index in positive_indices
        )
        candidates = order[identities[order] != identities[source]]
        ranking = candidates[
            np.argsort(-validation_scores[row, candidates], kind="stable")[:10]
        ]
        same_brand_share = (
            float(np.mean(brands[ranking] == brands[source])) if brands[source] else 0.0
        )
        records.append(
            {
                "query_id": query.query_id,
                "has_same_brand_positive": same_brand_positive,
                "top10_same_brand_share": same_brand_share,
                "candidate_weighted_ndcg_at_10": float(
                    candidate.loc[query.query_id, "weighted_ndcg_at_10"]
                ),
                "reference_weighted_ndcg_at_10": float(
                    reference.loc[query.query_id, "weighted_ndcg_at_10"]
                ),
            }
        )
    frame = pd.DataFrame(records)
    frame["delta_weighted_ndcg_at_10"] = (
        frame.candidate_weighted_ndcg_at_10 - frame.reference_weighted_ndcg_at_10
    )
    frame.to_csv(output / "diagnostics/validation_brand_queries.csv", index=False)
    grouped = frame.groupby("has_same_brand_positive").agg(
        queries=("query_id", "size"),
        mean_delta=("delta_weighted_ndcg_at_10", "mean"),
        candidate_ndcg=("candidate_weighted_ndcg_at_10", "mean"),
        reference_ndcg=("reference_weighted_ndcg_at_10", "mean"),
        top10_same_brand_share=("top10_same_brand_share", "mean"),
    )
    write_json(
        output / "diagnostics/validation_brand_groups.json",
        {
            "diagnostic_only": True,
            "used_to_tune": False,
            "groups": grouped.reset_index().to_dict("records"),
            "brand_weight": float(model.weights[COMPONENTS.index("same_brand")]),
            "inner_brand_removed_weighted_ndcg_at_10": float(
                result.metrics["weighted_ndcg_at_10"]
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/research_20260906/transparent"
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="Repeat only the metadata grid with canonical brands and normalized gender strings",
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    grid = predefined_hybrid_grid()
    if args.normalized:
        grid = [
            dict(config, normalize_brand=True, normalize_gender=True)
            for config in grid
            if config["regime"] == "metadata"
        ]
    declaration = {
        "configurations": grid,
        "components": list(COMPONENTS),
        "selection_split": "inner",
        "selection_metric": "weighted_ndcg_at_10",
        "official_validation": "one frozen winner per regime",
        "seed": 20260906,
        "uses_names": False,
        "uses_rating_count": False,
        "content_cosine_config": COSINE_CONFIG,
        "content_bm25_config": BM25_CONFIG,
        "content_configs_selected_on": "earlier inner content search",
        "development_history": "This distinct family was proposed after the initial content finalists had been evaluated. Its weights use only inner metrics.",
    }
    if args.normalized:
        declaration["normalize_brand"] = True
        declaration["normalize_gender"] = True
        declaration["development_history"] = (
            "Normalization extension declared after the raw-label hybrid; same metadata weights and search range, selected only on inner metrics."
        )
    grid_path = output / "grid.json"
    if grid_path.exists() and json.loads(grid_path.read_text()) != declaration:
        raise ValueError("Existing declared grid differs from the requested experiment")
    write_json(grid_path, declaration)
    data = load_research_data()
    components = HybridComponents.from_catalog(
        data.catalog, normalize_brand=args.normalized, normalize_gender=args.normalized
    )
    write_json(
        output / "catalog_ids.json", data.catalog.perfume_id.astype(str).tolist()
    )
    cache, row_by_index = component_cache(data, components, output, "inner")
    records = []
    for number, config in enumerate(grid):
        name = config_name(config)
        directory = output / "inner" / name
        metrics_file = directory / "metrics.json"
        start = perf_counter()
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text())["metrics"]
        else:
            scores = weighted_sum(config["weights"], cache)
            result = evaluate_scores(
                data,
                lambda index: scores[row_by_index[index]],
                split="inner",
                name=name,
            )
            metrics = dict(result.metrics)
            save_evaluation(
                result,
                directory,
                metadata={"config": config, "seconds": perf_counter() - start},
            )
        records.append({"name": name, **config, **metrics})
        if number % 8 == 0 or number == len(grid) - 1:
            best = max(records, key=lambda record: record["weighted_ndcg_at_10"])
            print(
                f"{number + 1}/{len(grid)} {config['regime']}; best inner weighted NDCG@10={best['weighted_ndcg_at_10']:.6f} {best['name']}",
                flush=True,
            )
            pd.DataFrame(records).drop(columns="weights").to_csv(
                output / "inner_leaderboard.csv", index=False
            )
    winners = {}
    for record in sorted(
        records, key=lambda record: (-record["weighted_ndcg_at_10"], record["name"])
    ):
        winners.setdefault(record["regime"], record)
    write_json(output / "selected_configs.json", winners)
    validation_cache, validation_rows = component_cache(
        data, components, output, "validation"
    )
    finalists = []
    for regime, selected in sorted(winners.items()):
        name = selected["name"]
        directory = output / "finalists" / name
        directory.mkdir(parents=True, exist_ok=True)
        config = {
            "weights": selected["weights"],
            "regime": regime,
            "components": list(COMPONENTS),
        }
        if args.normalized:
            config.update(normalize_brand=True, normalize_gender=True)
        write_json(directory / "config.json", config)
        model = TransparentHybrid(components, np.asarray(selected["weights"]), regime)
        with (directory / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        inner_scores = weighted_sum(model.weights, cache)
        validation_scores = weighted_sum(model.weights, validation_cache)
        np.save(directory / "inner_scores.npy", inner_scores)
        np.save(directory / "validation_scores.npy", validation_scores)
        for split in ("inner", "validation"):
            write_json(
                directory / f"{split}_query_ids.json",
                json.loads((output / f"{split}_query_ids.json").read_text()),
            )
        metrics_file = directory / "validation/metrics.json"
        if not metrics_file.exists():
            result = evaluate_scores(
                data,
                lambda index: validation_scores[validation_rows[index]],
                split="validation",
                name=name,
            )
            save_evaluation(
                result,
                directory / "validation",
                metadata={"config": config, "selected_on": "inner"},
            )
        metrics = json.loads(metrics_file.read_text())["metrics"]
        finalists.append(
            {
                "name": name,
                "regime": regime,
                "inner_weighted_ndcg_at_10": selected["weighted_ndcg_at_10"],
                **metrics,
                "weights": selected["weights"],
            }
        )
        print(
            f"FINAL {name}: validation weighted NDCG@10={metrics['weighted_ndcg_at_10']:.6f}",
            flush=True,
        )
        for query in data.validation_queries[:3]:
            source = data.id_to_index[query.query_id]
            np.testing.assert_allclose(
                model.score(source),
                validation_scores[validation_rows[source]],
                rtol=0,
                atol=0,
            )
        if args.normalized:
            normalization_diagnostics(
                data, model, directory, output, cache, row_by_index, validation_scores
            )
    write_json(output / "finalists.json", finalists)
    pd.DataFrame(finalists).drop(columns="weights").to_csv(
        output / "validation_finalists.csv", index=False
    )


if __name__ == "__main__":
    main()
