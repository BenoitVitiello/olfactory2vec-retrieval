"""Fresh checkout behavior and the boundary with private model artifacts."""

from pathlib import Path

import pandas as pd
import pytest

from demo import catalog, query_cli


def test_empty_clone_starts_without_writing_exports(tmp_path, monkeypatch, capsys):
    export = tmp_path / "outputs" / "embeddings"
    monkeypatch.setattr(query_cli, "DEFAULT_EXPORT", export)
    csv_path = tmp_path / "results.csv"
    query_cli.main(["--output", str(csv_path), "--top-k", "3"])
    output = capsys.readouterr().out
    assert catalog.SAMPLE_NOTICE in output
    assert catalog.SAMPLE_QUERY in output
    assert not export.parent.exists()
    rows = pd.read_csv(csv_path)
    assert rows.source.eq("synthetic_demo").all()
    assert rows.perfume_id.tolist() == ["demo-02", "demo-03", "demo-04"]
    assert rows.score.is_monotonic_decreasing
    assert "cosine_similarity" not in rows


def test_explicit_and_partial_exports_never_fall_back(tmp_path, monkeypatch):
    folder = tmp_path / "broken"
    with pytest.raises(SystemExit, match="Missing stable export"):
        query_cli.main(["--embeddings-dir", str(folder)])
    monkeypatch.setattr(query_cli, "DEFAULT_EXPORT", folder)
    folder.mkdir()
    (folder / "note_metadata.csv").write_text("note\niris\n")
    with pytest.raises(SystemExit, match="perfume_embeddings.npy"):
        query_cli.main([])
    query_cli.main(["--sample", "--query-notes", "iris", "--output", str(tmp_path / "notes.csv")])
    notes = pd.read_csv(tmp_path / "notes.csv")
    assert notes.source.eq("synthetic_demo").all()
    assert notes.heart_notes.str.contains("iris").all()


@pytest.mark.parametrize("scorer", sorted(query_cli.EXPERIMENTAL_SCORERS))
def test_sample_cannot_impersonate_embeddings(scorer):
    with pytest.raises(SystemExit, match="export local avec embeddings"):
        query_cli.main(["--sample", "--scorer", scorer])


def test_streamlit_demo_explores_perfumes_and_notes(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(catalog, "DEFAULT_EXPORT", tmp_path / "absent")
    app = Path(__file__).resolve().parents[1] / "demo" / "app.py"
    ui = testing.AppTest.from_file(str(app), default_timeout=20).run()
    assert not ui.exception and not ui.error
    assert catalog.SAMPLE_NOTICE in [notice.value for notice in ui.info]
    assert len(ui.dataframe[0].value) == 5
    assert len(ui.selectbox(key="scorer").options) == 2
    ui.selectbox(key="scorer").set_value("note_overlap").run()
    ui.slider[0].set_value(2).run()
    assert len(ui.dataframe[0].value) == 2
    ui.text_input(key="note_query").input("rose")
    ui.button[0].click().run()
    assert not ui.exception and not ui.error
    assert ui.dataframe[1].value["Cœur"].str.contains("rose").all()
    ui.toggle[0].set_value(False).run()
    assert ui.error and not ui.exception
    ui.toggle[0].set_value(True).run()
    assert not ui.exception and not ui.error
