"""Evidence and catalog checks use only invented models and temporary files."""

from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.evaluation.scientific_reset_metrics import (
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.experiments.ensemble import check_model_catalog
from olfactory2vec.experiments.final_confirmation import source_fingerprints
from olfactory2vec.serving.recommender import OlfactoryRecommender
from scripts import diagnose_selected_recommender, prepare_ensemble_registry
from scripts.select_recommender import verify_confirmation, verify_validation_rows


class EvidenceFixtureModel:
    perfume_ids = ["q", "p", "d"]

    def score(self, index):
        return np.array([1.0, 0.8, 0.2])


def test_installation_requires_reproduction_of_saved_validation():
    catalog = pd.DataFrame(
        {"perfume_id": ["q", "p", "d"], "identity_group_id": ["q", "p", "d"]}
    )
    train = pd.DataFrame(columns=["source_id", "target_id", "label_class"])
    validation = pd.DataFrame(
        [{"source_id": "q", "target_id": "p", "label_class": "positive"}]
    )
    inputs = SimpleNamespace(catalog=catalog, train=train, validation=validation)
    selected = OlfactoryRecommender(EvidenceFixtureModel(), catalog)
    rows = evaluate_protocol(
        queries_from_relations(validation),
        lambda query: selected.model.score(0),
        catalog,
        RankingPolicy("inductive"),
    ).rows
    verify_validation_rows(selected, rows, inputs)
    wrong_model_rows = rows.copy()
    wrong_model_rows["weighted_ndcg_at_10"] = 0.5
    with pytest.raises(AssertionError, match="does not reproduce"):
        verify_validation_rows(selected, wrong_model_rows, inputs)
    wrong_policy_rows = rows.copy()
    wrong_policy_rows["candidate_count"] += 1
    with pytest.raises(AssertionError, match="candidate_count"):
        verify_validation_rows(selected, wrong_policy_rows, inputs)


def test_confirmation_is_bound_to_frozen_model_catalog_validation_and_source(tmp_path):
    sources = {"scripts/select_recommender.py": "fixture-source-hash"}
    frozen = attach_manifest_hash(
        {
            "schema_version": "olfactory2vec_frozen_research_selection_v1",
            "validation_gate_passed": True,
            "model_sha256": "model",
            "catalog_sha256": "catalog",
            "validation_sha256": {"candidate": "validation", "baseline": "baseline"},
            "expected_test_sha256": "unread-test-hash",
            "source_sha256": sources,
        }
    )
    write_json_atomic(tmp_path / "selection.json", frozen)
    receipt_path = tmp_path / "confirmation.json"
    receipt = attach_manifest_hash(
        {
            "selection_sha256": frozen["manifest_sha256"],
            "model_sha256": "model",
            "test_sha256": "unread-test-hash",
            "test_split_read": True,
            "test_uses": 1,
            "confirmed_improvement": True,
        }
    )
    write_json_atomic(receipt_path, receipt)
    assert (
        verify_confirmation(
            receipt_path, "model", "catalog", "validation", "baseline", sources
        )
        == receipt
    )
    for model_hash, catalog_hash, validation_hash, baseline_hash, fingerprints in (
        ("other-model", "catalog", "validation", "baseline", sources),
        ("model", "other-catalog", "validation", "baseline", sources),
        ("model", "catalog", "other-validation", "baseline", sources),
        ("model", "catalog", "validation", "other-baseline", sources),
        ("model", "catalog", "validation", "baseline", {}),
    ):
        with pytest.raises(ValueError):
            verify_confirmation(
                receipt_path,
                model_hash,
                catalog_hash,
                validation_hash,
                baseline_hash,
                fingerprints,
            )
    receipt["selection_sha256"] = "other-frozen-selection"
    write_json_atomic(receipt_path, attach_manifest_hash(receipt))
    with pytest.raises(ValueError, match="different frozen selection"):
        verify_confirmation(
            receipt_path, "model", "catalog", "validation", "baseline", sources
        )


def test_diagnostics_reject_changed_evidence_and_incomplete_query_population(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        diagnose_selected_recommender, "source_fingerprints", lambda: {}
    )
    rows = pd.DataFrame(
        {
            "query_id": ["001", "002"],
            "candidate_count": [3, 3],
            "positive_count": [1, 1],
        }
    )
    queries = [SimpleNamespace(query_id=value) for value in rows.query_id]
    candidate = tmp_path / "candidate.csv"
    baseline = tmp_path / "baseline.csv"
    rows.to_csv(candidate, index=False)
    rows.to_csv(baseline, index=False)
    info = {
        "source_sha256": {},
        "validation_queries": str(candidate),
        "validation_sha256": sha256_file(candidate),
        "baseline_validation_queries": str(baseline),
        "baseline_validation_sha256": sha256_file(baseline),
    }
    loaded = diagnose_selected_recommender.load_diagnostic_rows(
        info, queries, root=tmp_path
    )
    assert loaded[2].query_id.tolist() == ["001", "002"]
    candidate.write_text(candidate.read_text() + "\n")
    with pytest.raises(ValueError, match="evidence changed"):
        diagnose_selected_recommender.load_diagnostic_rows(info, queries, root=tmp_path)
    rows.iloc[:1].to_csv(candidate, index=False)
    info["validation_sha256"] = sha256_file(candidate)
    with pytest.raises(ValueError, match="query population"):
        diagnose_selected_recommender.load_diagnostic_rows(info, queries, root=tmp_path)


def test_nested_base_model_cannot_hide_a_different_catalog():
    nested = SimpleNamespace(
        perfume_ids=["a", "b"], base_model=SimpleNamespace(perfume_ids=["b", "a"])
    )
    with pytest.raises(ValueError, match="order differ"):
        check_model_catalog(nested, ["a", "b"])


def test_packaging_checks_nested_ids_before_attaching_catalog_ids(
    tmp_path, monkeypatch
):
    from olfactory2vec.experiments import content_models

    finalist = tmp_path / "finalist"
    (finalist / "validation").mkdir(parents=True)
    (finalist / "config.json").write_text(json.dumps({"family": "cosine"}))
    monkeypatch.setattr(
        content_models,
        "build_content_model",
        lambda *args: SimpleNamespace(models=[SimpleNamespace(perfume_ids=["b", "a"])]),
    )
    entry = {
        "name": "fixture",
        "family": "content",
        "validation": str(finalist / "validation"),
    }
    data = SimpleNamespace(catalog=pd.DataFrame({"perfume_id": ["a", "b"]}))
    with pytest.raises(ValueError, match="order differ"):
        prepare_ensemble_registry.package_model(entry, data, tmp_path)
    assert not (tmp_path / "fixture.pkl").exists()


def test_source_hash_covers_search_scripts_but_never_relation_files(tmp_path):
    script = tmp_path / "scripts" / "search.py"
    script.parent.mkdir()
    script.write_text("grid = [1]\n")
    first = source_fingerprints(tmp_path)
    assert "scripts/search.py" in first
    (tmp_path / "test.csv").write_text("invented,unused\n")
    assert source_fingerprints(tmp_path) == first
    script.write_text("grid = [1, 2]\n")
    assert source_fingerprints(tmp_path) != first


@pytest.mark.parametrize("name", ["pyproject.toml", "requirements-research.lock"])
def test_source_hash_covers_dependency_declarations_when_present(tmp_path, name):
    original = source_fingerprints(tmp_path)
    path = tmp_path / name
    path.write_text("fixture dependency declaration\n")
    first = source_fingerprints(tmp_path)
    assert first != original
    assert first[name] == sha256_file(path)
    path.write_text("modified fixture dependency declaration\n")
    assert source_fingerprints(tmp_path) != first
