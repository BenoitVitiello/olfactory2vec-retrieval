"""Local data discovery and audit reporting for perception experiments."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from olfactory2vec.config import DEFAULT_DATA_PATH, NOTE_COLUMNS, PROJECT_ROOT
from olfactory2vec.data import augment_with_scraped_perfumes, load_perfume_csv
from olfactory2vec.preprocessing import normalize_note, preprocess_perfumes


DEFAULT_REMINDS_ME_CANDIDATES = (
    PROJECT_ROOT / "data" / "fragrantica" / "fragrantica_flaresolverr.jsonl",
    PROJECT_ROOT / "data" / "fragrantica" / "fragrantica_partial.jsonl",
    PROJECT_ROOT / "data" / "fragrantica" / "fragrantica_partial.csv",
)


@dataclass(frozen=True)
class ResearchData:
    """Loaded local data and source provenance."""

    raw_df: pd.DataFrame
    df: pd.DataFrame
    perfume_csv: Path
    reminds_me_path: Path | None
    source_notes: list[str]


def discover_reminds_me_path(requested: str | Path | None = None) -> tuple[Path | None, list[str]]:
    """Resolve a local reminds-me source without downloading anything."""

    notes: list[str] = []
    if requested:
        requested_path = Path(requested)
        if requested_path.exists():
            return requested_path, notes
        notes.append(f"TODO: requested reminds_me file is missing: `{requested_path}`.")

    for candidate in DEFAULT_REMINDS_ME_CANDIDATES:
        if candidate.exists():
            if candidate.name != "fragrantica_flaresolverr.jsonl":
                notes.append(
                    "TODO: full local `fragrantica_flaresolverr.jsonl` was not found; "
                    f"using `{candidate}` as the best available community-similarity source."
                )
            return candidate, notes
    notes.append("TODO: no local reminds_me JSONL/CSV source was found.")
    return None, notes


def load_research_data(
    perfume_csv: str | Path | None = None,
    reminds_me_path: str | Path | None = None,
    augment_from_reminds_me: bool = True,
    max_rows: int = 0,
) -> ResearchData:
    """Load the local perfume table and optional local community edges."""

    data_path = Path(perfume_csv) if perfume_csv else DEFAULT_DATA_PATH
    raw_df = load_perfume_csv(data_path)
    source_notes: list[str] = []
    resolved_reminds_me, discover_notes = discover_reminds_me_path(reminds_me_path)
    source_notes.extend(discover_notes)

    if augment_from_reminds_me and resolved_reminds_me is not None:
        before = len(raw_df)
        raw_df = augment_with_scraped_perfumes(raw_df, resolved_reminds_me)
        added = len(raw_df) - before
        source_notes.append(
            f"Augmented perfume table with {added:,} local scraped rows from `{resolved_reminds_me}`."
        )

    if max_rows and max_rows > 0:
        raw_df = raw_df.head(int(max_rows)).copy()
        source_notes.append(f"TODO: run is capped at max_rows={max_rows:,}; this is not a full-data result.")

    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    return ResearchData(
        raw_df=raw_df.reset_index(drop=True),
        df=df,
        perfume_csv=data_path,
        reminds_me_path=resolved_reminds_me,
        source_notes=source_notes,
    )


def write_schema_audit(
    data: ResearchData,
    reports_dir: str | Path,
    edges: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Write CSV/Markdown audit artifacts and return a compact summary."""

    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df = data.raw_df
    df = data.df
    edges = edges if edges is not None else pd.DataFrame()

    schema = _schema_frame(raw_df)
    missing = raw_df.isna().sum().sort_values(ascending=False).reset_index()
    missing.columns = ["column", "missing_rows"]
    duplicates = _duplicate_candidates(df)
    notes = _note_frequency_frame(df)
    brands = _brand_frequency_frame(df)
    noisy_notes = notes.loc[notes["frequency"] <= 1].copy()

    schema.to_csv(output_dir / "data_schema.csv", index=False)
    missing.to_csv(output_dir / "missing_values.csv", index=False)
    duplicates.to_csv(output_dir / "duplicate_perfume_candidates.csv", index=False)
    notes.to_csv(output_dir / "normalized_note_frequencies.csv", index=False)
    brands.to_csv(output_dir / "brand_frequencies.csv", index=False)
    noisy_notes.head(200).to_csv(output_dir / "rare_note_candidates.csv", index=False)

    summary: dict[str, Any] = {
        "perfume_rows": int(len(df)),
        "raw_columns": int(len(raw_df.columns)),
        "unique_brands": int(df["brand"].replace("", pd.NA).nunique(dropna=True))
        if "brand" in df.columns
        else 0,
        "unique_notes": int(notes["note"].nunique()) if not notes.empty else 0,
        "duplicate_name_brand_candidates": int(len(duplicates)),
        "reminds_me_edges_resolved": int(len(edges)),
        "reminds_me_sources_resolved": int(edges["source_id"].nunique()) if not edges.empty else 0,
        "source_notes": data.source_notes,
    }
    (output_dir / "data_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown_report(output_dir / "data_schema_report.md", data, summary, schema, missing, edges)
    return summary


def _schema_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in raw_df.columns:
        series = raw_df[column]
        example = ""
        non_null = series.dropna()
        if not non_null.empty:
            example = str(non_null.iloc[0])[:180]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "missing_rows": int(series.isna().sum()),
                "missing_fraction": float(series.isna().mean()),
                "unique_values": int(series.dropna().map(_hashable_text).nunique(dropna=True)),
                "example": example,
            }
        )
    return pd.DataFrame(rows)


def _duplicate_candidates(df: pd.DataFrame) -> pd.DataFrame:
    if not {"perfume_name", "brand"}.issubset(df.columns):
        return pd.DataFrame(columns=["brand", "perfume_name", "count", "perfume_ids"])
    work = df.copy()
    work["_name"] = work["perfume_name"].fillna("").astype(str).map(normalize_note)
    work["_brand"] = work["brand"].fillna("").astype(str).map(normalize_note)
    grouped = (
        work.groupby(["_brand", "_name"], dropna=False)
        .agg(
            count=("perfume_id", "count"),
            brand=("brand", "first"),
            perfume_name=("perfume_name", "first"),
            perfume_ids=("perfume_id", lambda values: ", ".join(map(str, values[:10]))),
        )
        .reset_index(drop=True)
    )
    return grouped.loc[grouped["count"] > 1].sort_values(["count", "brand"], ascending=[False, True])


def _note_frequency_frame(df: pd.DataFrame) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    layer_counts = {column: Counter() for column in NOTE_COLUMNS}
    for column in NOTE_COLUMNS:
        for notes in df.get(column, []):
            normalized = [normalize_note(note) for note in (notes or []) if normalize_note(note)]
            counts.update(normalized)
            layer_counts[column].update(normalized)
    rows = []
    for note, count in counts.most_common():
        rows.append(
            {
                "note": note,
                "frequency": int(count),
                "top_count": int(layer_counts["top_notes"].get(note, 0)),
                "heart_count": int(layer_counts["heart_notes"].get(note, 0)),
                "base_count": int(layer_counts["base_notes"].get(note, 0)),
            }
        )
    return pd.DataFrame(rows)


def _brand_frequency_frame(df: pd.DataFrame) -> pd.DataFrame:
    if "brand" not in df.columns:
        return pd.DataFrame(columns=["brand", "frequency"])
    counts = df["brand"].fillna("").astype(str).str.strip().value_counts()
    return counts.rename_axis("brand").reset_index(name="frequency")


def _write_markdown_report(
    path: Path,
    data: ResearchData,
    summary: dict[str, Any],
    schema: pd.DataFrame,
    missing: pd.DataFrame,
    edges: pd.DataFrame,
) -> None:
    lines = [
        "# Data Schema Audit",
        "",
        "This audit uses local files only. Community-similarity edges are proxy perceptual supervision, not sensory-panel labels.",
        "",
        "## Sources",
        "",
        f"- perfume_csv: `{data.perfume_csv}`",
        f"- reminds_me: `{data.reminds_me_path}`" if data.reminds_me_path else "- reminds_me: TODO missing local source",
        "",
    ]
    if data.source_notes:
        lines.extend(["## Source Notes", ""])
        lines.extend(f"- {note}" for note in data.source_notes)
        lines.append("")

    lines.extend(
        [
            "## Summary",
            "",
            f"- perfume rows: {summary['perfume_rows']:,}",
            f"- raw columns: {summary['raw_columns']:,}",
            f"- unique brands: {summary['unique_brands']:,}",
            f"- unique normalized notes: {summary['unique_notes']:,}",
            f"- duplicate brand/name candidates: {summary['duplicate_name_brand_candidates']:,}",
            f"- resolved reminds_me edges: {summary['reminds_me_edges_resolved']:,}",
            f"- resolved reminds_me source perfumes: {summary['reminds_me_sources_resolved']:,}",
            "",
            "## Fields",
            "",
            _frame_as_markdown(schema[["column", "dtype", "missing_rows", "unique_values"]]),
            "",
            "## Highest Missing Counts",
            "",
            _frame_as_markdown(missing.head(20)),
            "",
            "## Limitations",
            "",
            "- No formula-level, molecular, concentration, drydown, or sensory-panel data is present.",
            "- The note pyramid and accords are metadata-derived representations.",
            "- `reminds_me` edges are community-similarity signals and can be sparse, noisy, and popularity-biased.",
        ]
    )
    if edges.empty:
        lines.append("- TODO: no resolved `reminds_me` edges were available for supervised retrieval evaluation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _frame_as_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = [str(row[column]).replace("|", "\\|") for column in frame.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _hashable_text(value: object) -> str:
    if isinstance(value, (list, tuple, set)):
        return json.dumps(list(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)
