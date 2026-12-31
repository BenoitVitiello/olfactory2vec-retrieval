import numpy as np
import pandas as pd
import pytest

from olfactory2vec.experiments.final_confirmation import (
    validation_gate,
    confirm_frozen_candidate,
    source_fingerprints,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    write_json_atomic,
)


def metric_rows(values):
    return pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(len(values))],
            "weighted_ndcg_at_10": values,
            "hit_at_10": values,
            "mrr": values,
        }
    )


def test_final_gate_requires_uncertainty_clearance_and_all_guardrails():
    baseline = metric_rows(np.full(20, 0.25))
    candidate = metric_rows(np.full(20, 0.75))
    assert validation_gate(candidate, baseline)[0]
    assert not validation_gate(baseline, baseline)[0]
    candidate["mrr"] = 0.1
    assert not validation_gate(candidate, baseline)[0]


def test_final_gate_refuses_changed_query_population():
    with pytest.raises(ValueError, match="same query IDs"):
        validation_gate(metric_rows([0.8, 0.9]), metric_rows([0.3]))


def test_confirmation_requires_a_frozen_selection_before_reading_any_data(tmp_path):
    path = tmp_path / "selection.json"
    write_json_atomic(path, attach_manifest_hash({"validation_gate_passed": False}))
    with pytest.raises(ValueError, match="frozen selection"):
        confirm_frozen_candidate(path)


def test_confirmation_cannot_reopen_previously_used_test(tmp_path):
    path = tmp_path / "selection.json"
    write_json_atomic(
        path,
        attach_manifest_hash(
            {
                "schema_version": "olfactory2vec_frozen_research_selection_v1",
                "validation_gate_passed": True,
            }
        ),
    )
    (tmp_path / "test_opened.json").write_text("{}")
    with pytest.raises(RuntimeError, match="already opened"):
        confirm_frozen_candidate(path)


def test_frozen_source_includes_the_external_note_alias_table(tmp_path):
    original = source_fingerprints(tmp_path)
    path = tmp_path / "data/note_aliases.json"
    path.parent.mkdir()
    path.write_text('{"aliases": {}}')
    first = source_fingerprints(tmp_path)
    assert first != original
    path.write_text('{"aliases": {"oud": "agarwood"}}')
    assert source_fingerprints(tmp_path) != first
