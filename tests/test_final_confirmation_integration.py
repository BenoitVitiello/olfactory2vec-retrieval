"""Exercise the one-use confirmation entirely on invented temporary data."""

from pathlib import Path
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.evaluation.scientific_reset_metrics import (
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    read_and_verify_manifest,
    sha256_file,
    write_json_atomic,
)
from olfactory2vec.experiments import final_confirmation
from olfactory2vec.preprocessing import preprocess_perfumes


class PerfectFixtureModel:
    """Pickleable fixture whose scores are fixed before evaluation."""

    def __init__(self, perfume_ids):
        self.perfume_ids = list(perfume_ids)
        self.target_indices = {
            self.perfume_ids.index(f"q{i}"): self.perfume_ids.index(f"t{i}")
            for i in range(8)
        }

    def score(self, source_idx):
        scores = np.zeros(len(self.perfume_ids), dtype=np.float64)
        if source_idx in self.target_indices:
            scores[self.target_indices[source_idx]] = 1.0
        return scores


def test_freeze_then_confirm_reads_synthetic_test_once(tmp_path, monkeypatch):
    protocol_dir = tmp_path / "protocol"
    protocol_dir.mkdir()
    rows = []
    for prefix in ("q", "t", "d"):
        for i in range(8):
            is_target = prefix == "t"
            rows.append(
                {
                    "perfume_id": f"{prefix}{i}",
                    "identity_group_id": f"identity_{prefix}{i}",
                    "perfume_name": f"Fixture {prefix}{i}",
                    "brand": "Target" if is_target else "Query",
                    "gender": "unisex",
                    "year": 2000,
                    "rating_value": 4.0,
                    "rating_count": 10,
                    "top_notes": "musk" if is_target else "rose",
                    "heart_notes": "musk" if is_target else "rose",
                    "base_notes": "musk" if is_target else "rose",
                    "accords": "woody" if is_target else "floral",
                }
            )
    raw_catalog = pd.DataFrame(rows)
    train = pd.DataFrame(columns=["source_id", "target_id", "label_class"])
    relations = pd.DataFrame(
        [
            {"source_id": f"q{i}", "target_id": f"t{i}", "label_class": "positive"}
            for i in range(8)
        ]
    )
    validation = relations.iloc[:4].copy()
    invented_test = relations.iloc[4:].copy()
    for name, frame in {
        "catalog": raw_catalog,
        "train": train,
        "validation": validation,
        "test": invented_test,
    }.items():
        frame.to_csv(protocol_dir / f"{name}.csv", index=False)
    test_path = (protocol_dir / "test.csv").resolve()
    expected_hashes = {
        name: sha256_file(protocol_dir / f"{name}.csv")
        for name in ("catalog", "train", "validation", "test")
    }
    protocol = attach_manifest_hash(
        {
            "files": [
                {"name": f"{name}.csv", "sha256": digest}
                for name, digest in expected_hashes.items()
            ]
        }
    )
    write_json_atomic(protocol_dir / "manifest.json", protocol)

    catalog = preprocess_perfumes(raw_catalog)
    model = PerfectFixtureModel(catalog.perfume_id)
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)
    model_hash = sha256_file(model_path)
    queries = queries_from_relations(validation, train)
    lookup = {value: i for i, value in enumerate(catalog.perfume_id)}
    baseline = next(
        scorer
        for scorer in build_baseline_scorers(catalog)
        if scorer.name == "metadata_composite"
    )
    evidence_dirs = {}
    for name, score in {
        "fixture_candidate": model.score,
        "metadata_composite_restored": baseline.score_for_source,
    }.items():
        evidence_dirs[name] = tmp_path / "validation" / name
        evidence_dirs[name].mkdir(parents=True)
        result = evaluate_protocol(
            queries,
            lambda query: score(lookup[query]),
            catalog,
            RankingPolicy("inductive"),
            scorer_name=name,
        )
        result.rows.to_csv(evidence_dirs[name] / "queries.csv", index=False)

    def load_fixture_inputs(path):
        assert Path(path) == protocol_dir
        return SimpleNamespace(catalog=raw_catalog, train=train, validation=validation)

    monkeypatch.setattr(
        final_confirmation, "load_validation_inputs", load_fixture_inputs
    )
    # Isolate this test from concurrent edits elsewhere in a shared checkout.
    fixture_source = tmp_path / "fixture_source.py"
    fixture_source.write_text("fixture_version = 1\n", encoding="utf-8")
    source_hashes = {"fixture_source.py": sha256_file(fixture_source)}
    monkeypatch.setattr(
        final_confirmation,
        "source_fingerprints",
        lambda: {"fixture_source.py": sha256_file(fixture_source)},
    )
    original_read_csv = pd.read_csv
    original_path_open = Path.open
    phase = "freeze"
    test_csv_reads = []
    test_file_reads = []

    def monitored_read_csv(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == "test.csv":
            assert Path(path).resolve() == test_path, "A real test file was requested"
            assert phase == "confirm", "Freeze tried to read test outcomes"
            test_csv_reads.append(phase)
        return original_read_csv(path, *args, **kwargs)

    def monitored_path_open(path, mode="r", *args, **kwargs):
        if path.resolve() == test_path and "r" in mode:
            assert phase == "confirm", "Freeze tried to read test bytes"
            test_file_reads.append(phase)
        return original_path_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", monitored_read_csv)
    monkeypatch.setattr(Path, "open", monitored_path_open)
    selection_path = final_confirmation.freeze_candidate(
        model_path,
        evidence_dirs["fixture_candidate"],
        evidence_dirs["metadata_composite_restored"],
        tmp_path / "frozen",
        model_name="fixture_candidate",
        model_description="Invented scores for the confirmation integration test",
        protocol_dir=protocol_dir,
    )
    selection = read_and_verify_manifest(selection_path)
    assert test_csv_reads == test_file_reads == []
    assert not (selection_path.parent / "test_opened.json").exists()
    assert selection["test_split_read"] is False
    assert selection["validation_gate_passed"] is True
    assert selection["model_sha256"] == model_hash
    assert selection["source_sha256"] == source_hashes
    assert selection["expected_test_sha256"] == expected_hashes["test"]
    assert selection["catalog_sha256"] == expected_hashes["catalog"]
    assert selection["train_sha256"] == expected_hashes["train"]
    assert selection["protocol_manifest_sha256"] == protocol["manifest_sha256"]
    for label, path in selection["validation_paths"].items():
        assert selection["validation_sha256"][label] == sha256_file(path)

    phase = "confirm"
    receipt = final_confirmation.confirm_frozen_candidate(selection_path)
    assert test_csv_reads == ["confirm"]
    assert test_file_reads == ["confirm"]  # The one expected checksum read.
    assert receipt == read_and_verify_manifest(
        selection_path.parent / "confirmation.json"
    )
    assert receipt["selection_sha256"] == selection["manifest_sha256"]
    assert receipt["model_sha256"] == model_hash
    assert receipt["test_sha256"] == expected_hashes["test"]
    assert receipt["queries"] == 4
    assert receipt["confirmed_improvement"] is True
    assert receipt["test_split_read"] is True
    assert receipt["test_uses"] == 1
    assert receipt["stable_export_modified"] is False
    assert set(receipt["metrics"]) == {
        "fixture_candidate",
        "metadata_composite_restored",
        "tfidf_layered_notes",
    }
    assert receipt["metrics"]["fixture_candidate"]["weighted_ndcg_at_10"] == 1.0
    assert receipt["comparisons"]["weighted_ndcg_at_10"]["ci_lower"] > 0
    marker = json.loads((selection_path.parent / "test_opened.json").read_text())
    assert marker == {
        "selection_sha256": selection["manifest_sha256"],
        "status": "opened",
        "test_uses": 1,
    }

    phase = "second_confirm"
    with pytest.raises(RuntimeError, match="already opened"):
        final_confirmation.confirm_frozen_candidate(selection_path)
    assert test_csv_reads == ["confirm"]
    assert test_file_reads == ["confirm"]
