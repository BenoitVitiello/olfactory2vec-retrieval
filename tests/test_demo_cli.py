"""Synthetic catalogues exercise the public demo entry point."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from demo.query_cli import note_query_results, parse_args, perfume_neighbors
from olfactory2vec.research import load_research_export
from olfactory2vec.scoring import ScoringContext


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def export_directory(tmp_path: Path) -> Path:
    metadata = pd.DataFrame([
        {"perfume_id": "p1", "brand": "Maison Test", "perfume_name": "Iris Etude",
         "top_notes": "bergamot", "heart_notes": "iris", "base_notes": "cedar",
         "accords": "woody", "year": 2020, "gender": "unisex", "rating_count": 10,
         "rating_value": 4.0},
        {"perfume_id": "p2", "brand": "Maison Test", "perfume_name": "Bois Etude",
         "top_notes": "bergamot", "heart_notes": "iris", "base_notes": "cedar",
         "accords": "woody", "year": 2020, "gender": "unisex", "rating_count": 10,
         "rating_value": 4.0},
        {"perfume_id": "p3", "brand": "Autre Test", "perfume_name": "Rose Etude",
         "top_notes": "rose", "heart_notes": "rose", "base_notes": "musk",
         "accords": "floral", "year": 2000, "gender": "female", "rating_count": 10,
         "rating_value": 4.0},
    ])
    notes = pd.DataFrame({"note": ["bergamot", "iris", "cedar", "rose", "musk"]})
    metadata.to_csv(tmp_path / "perfume_metadata.csv", index=False)
    notes.to_csv(tmp_path / "note_metadata.csv", index=False)
    np.save(tmp_path / "perfume_embeddings.npy", np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32))
    np.save(tmp_path / "note_embeddings.npy", np.ones((len(notes), 2), dtype=np.float32))
    return tmp_path


def test_cli_runs_from_another_directory_and_exports_metadata_ranking(export_directory: Path) -> None:
    output_path = export_directory / "result.csv"
    result = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; sys.modules['streamlit'] = None; "
         "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
         str(ROOT / "demo/query_cli.py"),
         "--embeddings-dir", str(export_directory), "--query", "Iris",
         "--top-k", "10", "--output", str(output_path)],
        cwd=export_directory, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    rows = pd.read_csv(output_path)
    assert rows["perfume_id"].tolist() == ["p2", "p3"]
    assert rows["scorer"].eq("metadata_composite").all()
    assert "probabilité" in result.stdout


def test_note_search_excludes_zero_scores_and_resolves_ties(export_directory: Path) -> None:
    bundle = load_research_export(export_directory)
    terms, rows = note_query_results(bundle.perfume_metadata, bundle.note_metadata, "bergamot", 10)
    assert terms == ["bergamot"]
    assert rows["perfume_id"].tolist() == ["p1", "p2"]
    assert rows["score"].gt(0).all()
    with pytest.raises(ValueError, match="Aucune note"):
        note_query_results(bundle.perfume_metadata, bundle.note_metadata, "zzzzzzzz", 3)


def test_note_query_can_export_and_unknown_perfume_fails_cleanly(export_directory: Path) -> None:
    output_path = export_directory / "notes.csv"
    common = [sys.executable, str(ROOT / "demo/query_cli.py"), "--embeddings-dir", str(export_directory)]
    result = subprocess.run(
        common + ["--query-notes", "rose", "--output", str(output_path)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert pd.read_csv(output_path)["perfume_id"].tolist() == ["p3"]
    missing = subprocess.run(common + ["--query", "zzzzzz"], capture_output=True, text=True, check=False)
    assert missing.returncode != 0
    assert "Aucun parfum trouvé" in missing.stderr
    assert "Traceback" not in missing.stderr


def test_top_k_must_be_positive() -> None:
    for value in ("0", "-2", "abc"):
        with pytest.raises(SystemExit) as exc:
            parse_args(["--top-k", value])
        assert exc.value.code == 2


def test_single_perfume_has_no_neighbors(export_directory: Path) -> None:
    bundle = load_research_export(export_directory)
    context = ScoringContext(bundle.perfume_metadata.iloc[:1], bundle.perfume_embeddings[:1])
    with pytest.raises(ValueError, match="au moins deux parfums"):
        perfume_neighbors(context, 0, 3)
