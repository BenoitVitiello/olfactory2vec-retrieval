"""Check the declared fusion search and its cache reuse on invented scores."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.scientific_reset_metrics import queries_from_relations
from scripts import run_ensemble_search


class FusionFixture:
    def __init__(self, ids, matrix):
        self.perfume_ids = list(ids)
        self.matrix = np.asarray(matrix, dtype=np.float64)

    def score(self, index):
        return self.matrix[index]


def test_declared_pairs_triples_name_scope_and_cache_reuse(tmp_path, monkeypatch):
    ids = ["q0", "q1", "p0", "p1", "d0", "d1"]
    catalog = pd.DataFrame({"perfume_id": ids, "identity_group_id": ids})
    relations = pd.DataFrame(
        [
            {"source_id": "q0", "target_id": "p0", "label_class": "positive"},
            {"source_id": "q1", "target_id": "p1", "label_class": "positive"},
        ]
    )
    queries = queries_from_relations(relations)
    data = SimpleNamespace(
        catalog=catalog,
        inner_queries=queries,
        validation_queries=queries,
        id_to_index={value: index for index, value in enumerate(ids)},
    )
    specs = []
    for name, relevance in {
        "content": (0.9, 0.1),
        "metadata": (0.1, 0.9),
        "commercial_names": (1.0, 1.0),
    }.items():
        directory = tmp_path / name
        directory.mkdir()
        matrix = np.zeros((len(ids), len(ids)))
        matrix[0, 2], matrix[1, 3] = relevance
        matrix[0, 4] = matrix[1, 5] = 0.8
        model = FusionFixture(ids, matrix)
        model_path = directory / "model.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(model, handle)
        np.save(directory / "scores.npy", matrix[:2])
        (directory / "query_ids.json").write_text(json.dumps(["q0", "q1"]))
        (directory / "perfume_ids.json").write_text(json.dumps(ids))
        specs.append(
            {
                "name": name,
                "regime": "names"
                if name == "commercial_names"
                else "metadata_or_content",
                "inner_scores": str(directory / "scores.npy"),
                "inner_query_ids": str(directory / "query_ids.json"),
                "inner_perfume_ids": str(directory / "perfume_ids.json"),
                "validation_model": str(model_path),
            }
        )
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"models": specs}))
    output = tmp_path / "fusion"
    monkeypatch.setattr(run_ensemble_search, "load_research_data", lambda: data)
    monkeypatch.setattr(run_ensemble_search, "source_fingerprints", lambda: {})
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_ensemble_search",
            "--registry",
            str(registry),
            "--output-dir",
            str(output),
        ],
    )
    evaluate = run_ensemble_search.evaluate_scores
    calls = []

    def record_evaluation(*args, **kwargs):
        calls.append(kwargs.get("split", "inner"))
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(run_ensemble_search, "evaluate_scores", record_evaluation)
    run_ensemble_search.main()
    plan = json.loads((output / "search_plan.json").read_text())
    triples = json.loads((output / "generated_triples.json").read_text())["configs"]
    counts = json.loads((output / "search_counts.json").read_text())
    selections = json.loads((output / "selected_configs.json").read_text())
    assert plan["triple_extension"]["additional_component_weights"] == [0.1, 0.25, 0.5]
    assert len(plan["grid"]) == 29
    assert plan["pair_and_single_unique_configurations"] == 21
    assert len(triples) == 3
    assert counts == {
        "scope_rows": 32,
        "unique_configurations": 24,
        "components": 3,
        "official_finalists": 2,
    }
    assert calls.count("inner") == 24
    assert calls.count("validation") == 2
    for config in plan["grid"] + triples + list(selections.values()):
        if config["scope"] == "without_names":
            assert "commercial_names" not in config["names"]
        assert len(set(config["names"])) == len(config["names"])
        np.testing.assert_allclose(sum(config["weights"]), 1.0)

    # An identical restart reuses committed normalized matrices and reproduces
    # the selection; it does not create extra configurations or new candidates.
    caches = list((output / "cache").glob("*.npy"))
    assert len(caches) == 6
    timestamps = {path: path.stat().st_mtime_ns for path in caches}
    calls.clear()
    run_ensemble_search.main()
    assert timestamps == {path: path.stat().st_mtime_ns for path in caches}
    assert json.loads((output / "selected_configs.json").read_text()) == selections
    assert json.loads((output / "search_counts.json").read_text()) == counts
    assert calls.count("inner") == 24
    assert calls.count("validation") == 2
