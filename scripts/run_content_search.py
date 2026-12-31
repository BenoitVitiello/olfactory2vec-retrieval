"""Run the catalogue-only content model comparison on the shared inner split."""

from __future__ import annotations

import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from olfactory2vec.experiments.content_models import (
    ContentFeatures,
    build_content_model,
    predefined_content_grid,
    predefined_ppmi_grid,
)
from olfactory2vec.experiments.research_common import (
    evaluate_scores,
    load_research_data,
    save_evaluation,
)


def config_name(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
        :10
    ]
    return f"content_{config['family']}_{digest}"


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def export_scores(data, model, directory, split):
    queries = data.inner_queries if split == "inner" else data.validation_queries
    ids = [query.query_id for query in queries]
    lookup = data.id_to_index
    scores = np.lib.format.open_memmap(
        directory / f"{split}_scores.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(ids), len(data.catalog)),
    )
    for index, query in enumerate(ids):
        scores[index] = model.score(lookup[query])
    scores.flush()
    write_json(directory / f"{split}_query_ids.json", ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/research_20260906/content"
    )
    parser.add_argument("--grid", choices=("content", "ppmi"), default="content")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    grid = (
        predefined_content_grid() if args.grid == "content" else predefined_ppmi_grid()
    )
    manifest_path = output / "grid.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["configurations"] != grid:
            raise ValueError("An existing search has a different preregistered grid")
    else:
        write_json(
            manifest_path,
            {
                "configurations": grid,
                "selection_metric": "weighted_ndcg_at_10",
                "selection_split": "inner",
                "official_validation_policy": "one winner per family, chosen on inner queries",
                "metadata_inputs": [
                    "top_notes",
                    "heart_notes",
                    "base_notes",
                    "accords",
                ],
                "uses_relation_labels": False,
                "reads_test": False,
            },
        )
    data = load_research_data()
    features = ContentFeatures.from_catalog(data.catalog)
    if features.accords.shape[1] == 0:
        raise ValueError(
            "Catalogue accords are empty; check preservation in data preprocessing"
        )
    write_json(
        output / "catalog_ids.json", data.catalog.perfume_id.astype(str).tolist()
    )
    write_json(
        output / "features.json",
        {
            "note_count": features.notes.shape[1],
            "layer_note_count": features.layers.shape[1],
            "accord_count": features.accords.shape[1],
            "catalogue_size": len(data.catalog),
        },
    )
    records = []
    svd_cache = {}
    for number, config in enumerate(grid):
        name = config_name(config)
        folder = output / "inner" / name
        if (folder / "metrics.json").exists():
            payload = json.loads((folder / "metrics.json").read_text())
            records.append(
                {
                    "name": name,
                    "family": config["family"],
                    **payload["metrics"],
                    "config": config,
                }
            )
            continue
        start = perf_counter()
        if config["family"] in {"svd", "ppmi"}:
            base_config = {
                key: value for key, value in config.items() if key != "semantic_mix"
            }
            cache_key = json.dumps(base_config, sort_keys=True)
            if cache_key not in svd_cache:
                svd_cache[cache_key] = build_content_model(
                    data.catalog, config, features=features
                )
            model = copy(svd_cache[cache_key])
            model.config = dict(config)
        else:
            model = build_content_model(data.catalog, config, features=features)
        result = evaluate_scores(data, model, split="inner", name=name)
        seconds = perf_counter() - start
        save_evaluation(
            result,
            folder,
            metadata={"config": config, "seconds": seconds, **model.information},
        )
        records.append(
            {
                "name": name,
                "family": config["family"],
                **result.metrics,
                "config": config,
            }
        )
        print(
            f"{number + 1}/{len(grid)} {name} inner weighted NDCG@10={result.metrics['weighted_ndcg_at_10']:.6f} ({seconds:.1f}s)",
            flush=True,
        )
        pd.DataFrame(records).drop(columns="config").to_csv(
            output / "inner_leaderboard.csv", index=False
        )
    records.sort(key=lambda record: (-record["weighted_ndcg_at_10"], record["name"]))
    winners = {}
    for record in records:
        winners.setdefault(record["family"], record)
    # Freeze the winner list before the first official validation evaluation.
    write_json(output / "selected_configs.json", winners)
    final_records = []
    for family, selected in sorted(winners.items()):
        name, config = selected["name"], selected["config"]
        model = build_content_model(data.catalog, config, features=features)
        folder = output / "finalists" / name
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "config.json", config)
        metrics_path = folder / "validation" / "metrics.json"
        if not metrics_path.exists():
            result = evaluate_scores(data, model, split="validation", name=name)
            save_evaluation(
                result,
                folder / "validation",
                metadata={
                    "config": config,
                    "selected_on": "inner",
                    **model.information,
                },
            )
        else:
            result = None
        metrics = (
            dict(result.metrics)
            if result is not None
            else json.loads(metrics_path.read_text())["metrics"]
        )
        print(
            f"FINAL {name}: validation weighted NDCG@10={metrics['weighted_ndcg_at_10']:.6f}",
            flush=True,
        )
        for split in ("inner", "validation"):
            export_scores(data, model, folder, split)
        final_records.append(
            {
                "name": name,
                "family": family,
                "inner_weighted_ndcg_at_10": selected["weighted_ndcg_at_10"],
                **metrics,
                "config": config,
            }
        )
    write_json(output / "finalists.json", final_records)
    pd.DataFrame(final_records).drop(columns="config").to_csv(
        output / "validation_finalists.csv", index=False
    )


if __name__ == "__main__":
    main()
