import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.run_ensemble_search import cached_matrix, score_matrix


def test_incomplete_or_modified_cache_is_rebuilt(tmp_path):
    path = tmp_path / "scores.npy"
    np.save(path, np.zeros((2, 3)))
    expected = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(
        cached_matrix(path, "same-input", (2, 3), lambda i: expected[i]), expected
    )
    np.save(path, np.zeros((2, 3)))
    np.testing.assert_array_equal(
        cached_matrix(path, "same-input", (2, 3), lambda i: expected[i]), expected
    )


def test_interrupted_cache_is_not_published(tmp_path):
    path = tmp_path / "scores.npy"

    def interrupted(index):
        if index == 1:
            raise RuntimeError("simulated interruption")
        return np.zeros(3)

    with pytest.raises(RuntimeError, match="interruption"):
        cached_matrix(path, "input", (2, 3), interrupted)
    assert not path.exists()
    assert not path.with_suffix(".json").exists()
    assert not path.with_suffix(".pending.npy").exists()


def test_external_scores_must_match_catalog_column_order(tmp_path):
    path = tmp_path / "scores.npy"
    queries = tmp_path / "queries.json"
    ids = tmp_path / "ids.json"
    np.save(path, np.zeros((1, 2)))
    queries.write_text(json.dumps(["q"]))
    ids.write_text(json.dumps(["b", "a"]))
    data = SimpleNamespace(
        inner_queries=[SimpleNamespace(query_id="q")],
        catalog=pd.DataFrame({"perfume_id": ["a", "b"]}),
    )
    spec = {
        "name": "fixture",
        "inner_scores": str(path),
        "inner_query_ids": str(queries),
        "inner_perfume_ids": str(ids),
    }
    with pytest.raises(ValueError, match="column alignment"):
        score_matrix(spec, "inner", data, tmp_path)
