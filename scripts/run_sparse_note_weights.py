"""Fit sparse note importance on train pairs and select mixtures internally."""

from __future__ import annotations

from copy import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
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
from olfactory2vec.experiments.pair_ranker import PairFeatures, sample_training_pairs
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
)
from olfactory2vec.experiments.sparse_note_weights import (
    NoteFeatureSpace,
    fit_sparse_note_weights,
    predefined_sparse_note_grid,
)
from olfactory2vec.experiments.transparent_hybrid import BM25_CONFIG

OUTPUT = ROOT / "outputs/research_20260906/sparse_note_weights"
SAMPLING = dict(
    seed=42,
    reverse=True,
    random_per_anchor=8,
    hard_per_anchor=8,
    unknown_weight=0.15,
    negative_weight=0.5,
)


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def name_for(config):
    return (
        "sparse_notes_"
        + config["regime"]
        + "_"
        + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    )


def pair_provenance(data, rows, split):
    sources = rows.source_idx.to_numpy(dtype=int)
    targets = rows.target_idx.to_numpy(dtype=int)
    identities = data.catalog.identity_group_id.astype(str).to_numpy()
    endpoints = sorted(set(sources) | set(targets))
    queries = data.inner_queries if split == "inner" else data.validation_queries
    lookup = data.id_to_index
    held_out = {identities[lookup[query.query_id]] for query in queries}
    if held_out.intersection(identities[endpoints]):
        raise ValueError("Sparse note training pairs include held-out query identities")
    return {
        "split": split,
        "rows": len(rows),
        "endpoint_ids": data.catalog.perfume_id.iloc[endpoints].astype(str).tolist(),
        "pair_rows_sha256": hashlib.sha256(
            rows.to_csv(index=False).encode()
        ).hexdigest(),
        "origins": rows.origin.value_counts().to_dict(),
        "sampling": SAMPLING,
    }


def save_scores(data, model, directory, split):
    queries = data.inner_queries if split == "inner" else data.validation_queries
    lookup = data.id_to_index
    ids = [query.query_id for query in queries]
    values = np.lib.format.open_memmap(
        directory / f"{split}_scores.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(ids), len(data.catalog)),
    )
    for row, query in enumerate(ids):
        values[row] = model.score(lookup[query])
    values.flush()
    write_json(directory / f"{split}_query_ids.json", ids)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    grid = predefined_sparse_note_grid()
    plan = {
        "configurations": grid,
        "selection_split": "inner",
        "selection_metric": "weighted_ndcg_at_10",
        "official_validation": "one frozen finalist per regime, refitted on full train",
        "features": "elementwise products of exact atomic global/layered note and accord TF-IDF features; no SVD",
        "metadata_features": [
            "same_brand",
            "same_gender",
            "year_proximity",
            "target_rating",
        ],
        "sampling": SAMPLING,
        "normalization": "per-query minmax of learned logits and fixed base scores",
        "uses_names": False,
        "test_read": False,
        "development_history": "Separate late family declared after earlier validation results; no hyperparameter uses official validation.",
        "motivation": "Test discriminative weights for individual shared descriptors without the SVD bottleneck used by previous learned encoders.",
    }
    path = OUTPUT / "grid.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Saved sparse-note plan differs from the requested experiment")
    write_json(path, plan)
    snapshots = OUTPUT / "source_snapshot"
    if not snapshots.exists():
        snapshots.mkdir()
        paths = [
            Path(__file__),
            ROOT / "olfactory2vec/experiments/sparse_note_weights.py",
            ROOT / "olfactory2vec/experiments/pair_ranker.py",
            ROOT / "olfactory2vec/experiments/research_common.py",
        ]
        for source in paths:
            shutil.copyfile(source, snapshots / source.name)
        write_json(
            OUTPUT / "source_fingerprints.json",
            {
                str(source.relative_to(ROOT)): hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
                for source in paths
            },
        )
    data = load_research_data()
    features = NoteFeatureSpace.from_catalog(data.catalog)
    sampler = PairFeatures(data.catalog)
    rows = sample_training_pairs(sampler, data.inner_train, SAMPLING)
    write_json(
        OUTPUT / "inner_training_provenance.json", pair_provenance(data, rows, "inner")
    )
    write_json(
        OUTPUT / "catalog_ids.json", data.catalog.perfume_id.astype(str).tolist()
    )
    with (
        ROOT
        / "outputs/research_20260906/transparent/normalized/finalists/transparent_metadata_889e5f0372/model.pkl"
    ).open("rb") as handle:
        metadata_base = pickle.load(handle)
    bases = {
        "content": build_content_model(data.catalog, BM25_CONFIG),
        "metadata": metadata_base,
    }
    records, fitted = [], {}
    for number, config in enumerate(grid):
        name = name_for(config)
        directory = OUTPUT / "inner" / name
        key = (config["regime"], config["C"])
        start = perf_counter()
        if key not in fitted:
            fitted[key] = fit_sparse_note_weights(
                features, rows, bases[config["regime"]], config
            )
        model = copy(fitted[key])
        model.config = dict(config)
        if (directory / "metrics.json").exists():
            metrics = json.loads((directory / "metrics.json").read_text())["metrics"]
        else:
            result = evaluate_scores(data, model, split="inner", name=name)
            save_evaluation(
                result,
                directory,
                metadata={
                    "config": config,
                    "training": model.training_summary,
                    "seconds": perf_counter() - start,
                },
            )
            metrics = dict(result.metrics)
        records.append({"name": name, **config, **metrics})
        print(
            f"{number + 1}/{len(grid)} {name}: inner weighted NDCG@10={metrics['weighted_ndcg_at_10']:.6f}; {perf_counter() - start:.1f}s",
            flush=True,
        )
        pd.DataFrame(records).to_csv(OUTPUT / "inner_leaderboard.csv", index=False)
    winners = {}
    for record in sorted(
        records, key=lambda record: (-record["weighted_ndcg_at_10"], record["name"])
    ):
        winners.setdefault(record["regime"], record)
    write_json(OUTPUT / "selected_configs.json", winners)
    full_rows = sample_training_pairs(sampler, data.train, SAMPLING)
    write_json(
        OUTPUT / "validation_training_provenance.json",
        pair_provenance(data, full_rows, "validation"),
    )
    finalists = []
    for regime, selected in sorted(winners.items()):
        config = {key: selected[key] for key in grid[0]}
        name = selected["name"]
        directory = OUTPUT / "finalists" / name
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "config.json", config)
        inner_model = copy(fitted[(regime, config["C"])])
        inner_model.config = dict(config)
        with (directory / "inner_model.pkl").open("wb") as handle:
            pickle.dump(inner_model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        save_scores(data, inner_model, directory, "inner")
        model = fit_sparse_note_weights(features, full_rows, bases[regime], config)
        with (directory / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        save_scores(data, model, directory, "validation")
        pd.DataFrame(
            {"feature": features.names(regime), "coefficient": model.coefficients}
        ).sort_values("coefficient", ascending=False).to_csv(
            directory / "feature_weights.csv", index=False
        )
        if not (directory / "validation/metrics.json").exists():
            result = evaluate_scores(data, model, split="validation", name=name)
            save_evaluation(
                result,
                directory / "validation",
                metadata={
                    "config": config,
                    "training": model.training_summary,
                    "selected_on": "inner",
                },
            )
        metrics = json.loads((directory / "validation/metrics.json").read_text())[
            "metrics"
        ]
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
