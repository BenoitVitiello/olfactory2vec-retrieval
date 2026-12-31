"""Data and ML audit reports for the olfactory pipeline."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.config import ACCORD_COLUMNS, DEFAULT_REPORTS_DIR, LAYER_COLUMNS, NOTE_COLUMNS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.entities import EntityVocabulary, note_layer_distribution
from olfactory2vec.preprocessing import normalize_note, preprocess_perfumes
from olfactory2vec.taxonomy import family_for_term


def audit_ml_pipeline(
    data_path: str | Path,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    min_note_freq: int = 2,
    min_accord_freq: int = 1,
    top_pairs: int = 5000,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Write data-quality diagnostics and return a summary dictionary."""

    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_perfume_csv(data_path)
    if max_rows and max_rows > 0:
        raw_df = raw_df.head(int(max_rows)).copy()
    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    vocab = EntityVocabulary.build(
        df,
        min_note_freq=min_note_freq,
        min_accord_freq=min_accord_freq,
    )

    note_distribution = _note_distribution(df)
    accord_distribution = _accord_distribution(df)
    layer_distribution = note_layer_distribution(df)
    note_pairs = _note_note_cooccurrence(df, limit=top_pairs)
    note_accord_pairs = _note_accord_cooccurrence(df, limit=top_pairs)
    duplicate_rows = _duplicate_perfumes(raw_df)
    rare_notes = note_distribution[note_distribution["count"] < min_note_freq].copy()
    centrality = note_centrality(note_pairs)

    note_distribution["family"] = note_distribution["note"].apply(family_for_term)
    note_distribution["centrality"] = note_distribution["note"].map(centrality).fillna(0.0)
    accord_distribution["family"] = accord_distribution["accord"].apply(family_for_term)

    note_distribution.to_csv(output_dir / "note_distribution.csv", index=False)
    accord_distribution.to_csv(output_dir / "accord_distribution.csv", index=False)
    layer_distribution.to_csv(output_dir / "note_layer_distribution.csv", index=False)
    note_pairs.to_csv(output_dir / "note_note_cooccurrence.csv", index=False)
    note_accord_pairs.to_csv(output_dir / "note_accord_cooccurrence.csv", index=False)
    duplicate_rows.to_csv(output_dir / "duplicate_perfumes.csv", index=False)
    rare_notes.to_csv(output_dir / "rare_notes.csv", index=False)
    vocab.save(output_dir / "entity_vocabulary.json")

    summary = {
        "perfumes": int(len(df)),
        "brands": int(df["brand"].replace("", pd.NA).nunique(dropna=True)),
        "notes_total": int(len(note_distribution)),
        "notes_in_vocab": int(len(vocab.id_to_note)),
        "accords_total": int(len(accord_distribution)),
        "accords_in_vocab": int(len(vocab.id_to_accord)),
        "rare_notes": int(len(rare_notes)),
        "duplicate_name_brand_rows": int(len(duplicate_rows)),
        "empty_note_pyramids": int(_empty_pyramid_mask(df).sum()),
        "top_reports_dir": str(output_dir),
    }
    _write_audit_markdown(output_dir / "ml_audit.md", summary, note_distribution, accord_distribution)
    return summary


def note_centrality(note_pairs: pd.DataFrame) -> dict[str, float]:
    """Compute weighted degree centrality from note cooccurrences."""

    scores: Counter[str] = Counter()
    if note_pairs.empty:
        return {}
    for row in note_pairs.itertuples(index=False):
        weight = float(getattr(row, "count", 0.0))
        scores[str(row.note_a)] += weight
        scores[str(row.note_b)] += weight
    if not scores:
        return {}
    max_score = max(scores.values())
    return {note: float(score / max_score) for note, score in scores.items()}


def _note_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    perfume_counts: Counter[str] = Counter()
    for _, row in df.iterrows():
        row_notes: set[str] = set()
        for column in NOTE_COLUMNS:
            for note in row.get(column, []) or []:
                normalized = normalize_note(note)
                if normalized:
                    counts[normalized] += 1
                    row_notes.add(normalized)
        for note in row_notes:
            perfume_counts[note] += 1
    rows = [
        {
            "note": note,
            "count": int(count),
            "perfume_count": int(perfume_counts[note]),
            "rarity": 1.0 - min(perfume_counts[note] / max(len(df), 1), 1.0),
        }
        for note, count in counts.items()
    ]
    return pd.DataFrame(rows).sort_values(["count", "note"], ascending=[False, True])


def _accord_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    for accords in df.get("accords", []):
        counts.update(normalize_note(accord) for accord in accords or [] if normalize_note(accord))
    rows = [
        {
            "accord": accord,
            "count": int(count),
            "rarity": 1.0 - min(count / max(len(df), 1), 1.0),
        }
        for accord, count in counts.items()
    ]
    return pd.DataFrame(rows).sort_values(["count", "accord"], ascending=[False, True])


def _note_note_cooccurrence(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    counts: Counter[tuple[str, str]] = Counter()
    for _, row in df.iterrows():
        notes = sorted(
            {
                normalize_note(note)
                for column in NOTE_COLUMNS
                for note in (row.get(column, []) or [])
                if normalize_note(note)
            }
        )
        for left, right in combinations(notes, 2):
            counts[(left, right)] += 1
    rows = [
        {"note_a": left, "note_b": right, "count": int(count)}
        for (left, right), count in counts.most_common(limit)
    ]
    return pd.DataFrame(rows)


def _note_accord_cooccurrence(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    counts: Counter[tuple[str, str]] = Counter()
    for _, row in df.iterrows():
        notes = {
            normalize_note(note)
            for column in NOTE_COLUMNS
            for note in (row.get(column, []) or [])
            if normalize_note(note)
        }
        accords = {normalize_note(accord) for accord in row.get("accords", []) or [] if normalize_note(accord)}
        for note in notes:
            for accord in accords:
                counts[(note, accord)] += 1
    rows = [
        {"note": note, "accord": accord, "count": int(count)}
        for (note, accord), count in counts.most_common(limit)
    ]
    return pd.DataFrame(rows)


def _duplicate_perfumes(df: pd.DataFrame) -> pd.DataFrame:
    name_column = "perfume_name" if "perfume_name" in df.columns else "Perfume"
    brand_column = "brand" if "brand" in df.columns else "Brand"
    if name_column not in df.columns or brand_column not in df.columns:
        return pd.DataFrame()
    frame = df.copy()
    frame["_name_key"] = frame[name_column].fillna("").astype(str).str.lower().str.strip()
    frame["_brand_key"] = frame[brand_column].fillna("").astype(str).str.lower().str.strip()
    duplicated = frame.duplicated(["_name_key", "_brand_key"], keep=False)
    return frame.loc[duplicated].drop(columns=["_name_key", "_brand_key"]).reset_index(drop=True)


def _empty_pyramid_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for column in NOTE_COLUMNS:
        mask &= df[column].apply(lambda values: len(values or []) == 0)
    return mask


def _write_audit_markdown(
    path: Path,
    summary: dict[str, Any],
    note_distribution: pd.DataFrame,
    accord_distribution: pd.DataFrame,
) -> None:
    top_notes = note_distribution.head(20)
    top_accords = accord_distribution.head(20)
    lines = [
        "# Olfactory2Vec ML/NLP audit",
        "",
        "## Current pipeline limits",
        "",
        "- The legacy default export is a learned vector index, but the web service only requires four files: `perfume_embeddings.npy`, `note_embeddings.npy`, `perfume_metadata.csv`, and `note_metadata.csv`.",
        "- The older vocabulary models notes only; accords, brands, genders, layer ids, and perfume ids are not first-class entities in the export.",
        "- The original parser splits note fields mostly by comma and exact aliases. It misses accents, Unicode dashes, some plurals, and many common olfactory synonyms.",
        "- Existing evaluation is centered on masked-note accuracy and a few qualitative queries. It does not systematically check citrus/vanilla/musk/rose/oud neighborhoods, retrieval overlap, accord prediction, or clustering quality.",
        "- Current embeddings are partly learned when `model.pt` is present, but the site can also run from heuristic fallback note-set similarity when no full export is available.",
        "",
        "## Dataset summary",
        "",
    ]
    for key, value in summary.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Top notes", ""])
    for row in top_notes.itertuples(index=False):
        lines.append(f"- {row.note}: {int(row.count)} ({row.family})")
    lines.extend(["", "## Top accords", ""])
    for row in top_accords.itertuples(index=False):
        lines.append(f"- {row.accord}: {int(row.count)} ({row.family})")
    lines.extend(
        [
            "",
            "## Generated diagnostic files",
            "",
            "- `note_distribution.csv`",
            "- `accord_distribution.csv`",
            "- `note_layer_distribution.csv`",
            "- `note_note_cooccurrence.csv`",
            "- `note_accord_cooccurrence.csv`",
            "- `rare_notes.csv`",
            "- `duplicate_perfumes.csv`",
            "- `entity_vocabulary.json`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
