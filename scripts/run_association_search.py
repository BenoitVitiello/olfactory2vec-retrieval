#!/usr/bin/env python3
"""Fixed internal search for content-to-neighbor ridge maps."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
import sys, json, pickle, time, itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from olfactory2vec.experiments.research_common import (
    load_research_data,
    evaluate_scores,
    save_evaluation,
    SEARCH_ROOT,
)
from olfactory2vec.experiments.association_models import (
    descriptor_basis,
    fit_association_model,
)


def main():
    out = SEARCH_ROOT / "association"
    out.mkdir(exist_ok=True, parents=True)
    grid = [
        dict(dimension=d, ridge=r, negative_weight=n, mixture=m, symmetric=s)
        for d, r, n, m, s in itertools.product(
            (96, 192), (1.0, 10.0, 100.0), (0.0, 0.25), (0.25, 0.5, 0.75), (False, True)
        )
    ]
    plan = {
        "grid": grid,
        "selection": "inner weighted_ndcg_at_10",
        "official_validation": "one finalist only",
        "test_split_read": False,
    }
    plan_file = out / "search_plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Search plan changed")
    plan_file.write_text(json.dumps(plan, indent=2) + "\n")
    data = load_research_data()
    lookup = data.id_to_index
    query_ids = [
        q.query_id for q in sorted(data.inner_queries, key=lambda q: q.query_id)
    ]
    indices = np.array([lookup[q] for q in query_ids])
    cache_lookup = {idx: i for i, idx in enumerate(indices)}
    rows = []
    best_score = -1
    best = None
    best_inner = None
    best_inner_scores = None
    counter = 0
    for dimension in (96, 192):
        features = descriptor_basis(data.catalog, dimension)
        lexical = (features[0][indices] @ features[0].T).toarray().astype(np.float32)
        for ridge, negative in itertools.product((1.0, 10.0, 100.0), (0.0, 0.25)):
            start = time.time()
            seed_config = dict(
                dimension=dimension, ridge=ridge, negative_weight=negative
            )
            model = fit_association_model(
                data.catalog, data.inner_train, seed_config, features=features
            )
            forward = model.predicted[indices] @ model.basis.T
            reverse = model.basis[indices] @ model.predicted.T
            for mixture, symmetric in itertools.product(
                (0.25, 0.5, 0.75), (False, True)
            ):
                config = dict(**seed_config, mixture=mixture, symmetric=symmetric)
                name = f"association_{counter:03d}"
                counter += 1
                semantic = (forward + reverse) / 2 if symmetric else forward
                scores = (1 - mixture) * lexical + mixture * semantic
                result = evaluate_scores(
                    data, lambda idx: scores[cache_lookup[idx]], name=name
                )
                save_evaluation(
                    result,
                    out / "inner" / name,
                    metadata={"config": config, "split": "inner"},
                )
                row = {"name": name, **config, **result.metrics}
                rows.append(row)
                if result.metrics["weighted_ndcg_at_10"] > best_score:
                    best_score = result.metrics["weighted_ndcg_at_10"]
                    best = config
                    best_inner = result
                    best_inner_scores = scores.copy()
                print(
                    name,
                    round(row["weighted_ndcg_at_10"], 6),
                    "best",
                    round(best_score, 6),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(out / "inner_search.csv", index=False)
    final_dir = out / "finalist"
    final_dir.mkdir(exist_ok=True)
    (final_dir / "config.json").write_text(json.dumps(best, indent=2) + "\n")
    save_evaluation(
        best_inner, final_dir / "inner", metadata={"config": best, "split": "inner"}
    )
    np.savez_compressed(
        final_dir / "inner_scores.npz",
        scores=best_inner_scores,
        query_ids=query_ids,
        perfume_ids=data.catalog.perfume_id.to_numpy(str),
    )
    model = fit_association_model(data.catalog, data.train, best)
    result = evaluate_scores(
        data, model, name="association_finalist", split="validation"
    )
    save_evaluation(
        result,
        final_dir / "validation",
        metadata={"config": best, "split": "validation"},
    )
    with (final_dir / "model.pkl").open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    val_queries = sorted(data.validation_queries, key=lambda q: q.query_id)
    scores = np.array(
        [model.score(lookup[q.query_id]) for q in val_queries], dtype=np.float32
    )
    np.savez_compressed(
        final_dir / "validation_scores.npz",
        scores=scores,
        query_ids=[q.query_id for q in val_queries],
        perfume_ids=data.catalog.perfume_id.to_numpy(str),
    )
    print("FINAL", best, dict(result.metrics), flush=True)


if __name__ == "__main__":
    main()
