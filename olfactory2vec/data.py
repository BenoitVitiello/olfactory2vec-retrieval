"""CSV loading and schema normalization."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


COLUMN_RENAMES = {
    "Perfume": "perfume_name",
    "Brand": "brand",
    "Gender": "gender",
    "Rating Value": "rating_value",
    "Rating Count": "rating_count",
    "Year": "year",
    "Top": "top_notes",
    "Middle": "heart_notes",
    "Base": "base_notes",
}

REQUIRED_COLUMNS = {
    "url",
    "Perfume",
    "Brand",
    "Gender",
    "Rating Value",
    "Rating Count",
    "Year",
    "Top",
    "Middle",
    "Base",
}


def load_perfume_csv(path: str | Path) -> pd.DataFrame:
    """Load the local Fragrantica-derived CSV and normalize core column names.

    The loader never scrapes or calls external APIs. It expects the local CSV to use
    cp1252 encoding, semicolon separators, and comma decimal separators.
    """

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place the local CSV there or pass --data PATH."
        )

    df = pd.read_csv(csv_path, encoding="cp1252", sep=";", decimal=",")
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    df = df.drop_duplicates().reset_index(drop=True)
    df = df.rename(columns=COLUMN_RENAMES)

    for column in ("rating_value", "rating_count", "year"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "perfume_id" not in df.columns:
        df.insert(0, "perfume_id", _make_stable_perfume_ids(df))

    return df


def augment_with_scraped_perfumes(df: pd.DataFrame, scraped_path: str | Path) -> pd.DataFrame:
    """Append locally scraped perfumes that have pyramid notes and are not in df.

    The scraper export is used only as a local file. Rows without top, heart, or
    base notes are skipped because they cannot produce meaningful note-derived
    perfume embeddings.
    """

    path = Path(scraped_path)
    if not path.exists():
        raise FileNotFoundError(f"Scraped perfume file not found: {path}")

    existing_ids = {_safe_text(value) for value in df.get("perfume_id", pd.Series(dtype=object))}
    existing_fragrantica_ids = {
        fragrantica_id
        for fragrantica_id in (_extract_fragrantica_id(value) for value in df.get("url", []))
        if fragrantica_id
    }
    rows: list[dict[str, object]] = []

    for payload in _iter_scraped_rows(path):
        fragrantica_id = _safe_text(payload.get("perfume_id"))
        if not fragrantica_id:
            continue
        if fragrantica_id in existing_ids or fragrantica_id in existing_fragrantica_ids:
            continue

        top_notes = payload.get("top_notes") or []
        heart_notes = payload.get("heart_notes") or []
        base_notes = payload.get("base_notes") or []
        if not (top_notes or heart_notes or base_notes):
            continue

        rows.append(
            {
                "perfume_id": fragrantica_id,
                "url": _safe_text(payload.get("url")),
                "perfume_name": _safe_text(payload.get("name") or payload.get("perfume_name")),
                "brand": _safe_text(payload.get("brand")),
                "Country": "",
                "gender": "",
                "rating_value": pd.NA,
                "rating_count": pd.NA,
                "year": pd.NA,
                "top_notes": top_notes,
                "heart_notes": heart_notes,
                "base_notes": base_notes,
                "Perfumer1": "",
                "Perfumer2": "",
                "mainaccord1": "",
                "mainaccord2": "",
                "mainaccord3": "",
                "mainaccord4": "",
                "mainaccord5": "",
            }
        )

    if not rows:
        return df.reset_index(drop=True)

    augmented = pd.concat([df, pd.DataFrame(rows)], ignore_index=True, sort=False)
    return augmented.drop_duplicates(subset=["perfume_id"], keep="first").reset_index(drop=True)


@dataclass(frozen=True)
class CleanScrapedPerfume:
    """Local scraped source perfume with usable notes and user-similarity signal."""

    perfume_id: str
    reminds_count: int
    total_votes: float


def clean_scraped_perfume_ids(
    scraped_path: str | Path,
    max_perfumes: int | None = None,
) -> list[str]:
    """Return clean scraped source perfume ids ranked by user-vote signal.

    A clean scraped source has:
    - a Fragrantica perfume id;
    - at least one top, heart, or base note;
    - a non-empty local ``reminds_me`` list.

    Ranking by total reminds-me votes keeps the most informative sources when a
    smaller training subset is requested.
    """

    rows: dict[str, CleanScrapedPerfume] = {}
    for payload in _iter_scraped_rows(Path(scraped_path)):
        perfume_id = _safe_text(payload.get("perfume_id"))
        if not perfume_id:
            continue
        reminds_me = payload.get("reminds_me") or []
        if not isinstance(reminds_me, list) or not reminds_me:
            continue
        top_notes = payload.get("top_notes") or []
        heart_notes = payload.get("heart_notes") or []
        base_notes = payload.get("base_notes") or []
        if not (top_notes or heart_notes or base_notes):
            continue

        total_votes = 0.0
        valid_items = 0
        for item in reminds_me:
            if not isinstance(item, dict):
                continue
            valid_items += 1
            total_votes += _safe_float(
                item.get("for_count", item.get("votes_for", item.get("vote_for_count", 0)))
            )
            total_votes += _safe_float(
                item.get(
                    "against_count",
                    item.get("votes_no", item.get("vote_no_count", 0)),
                )
            )
        if valid_items == 0:
            continue

        candidate = CleanScrapedPerfume(
            perfume_id=perfume_id,
            reminds_count=valid_items,
            total_votes=total_votes,
        )
        current = rows.get(perfume_id)
        if current is None or (candidate.total_votes, candidate.reminds_count) > (
            current.total_votes,
            current.reminds_count,
        ):
            rows[perfume_id] = candidate

    ranked = sorted(
        rows.values(),
        key=lambda row: (row.total_votes, row.reminds_count, row.perfume_id),
        reverse=True,
    )
    if max_perfumes is not None and max_perfumes > 0:
        ranked = ranked[: int(max_perfumes)]
    return [row.perfume_id for row in ranked]


def filter_to_clean_scraped_perfumes(
    df: pd.DataFrame,
    scraped_path: str | Path,
    max_perfumes: int | None = None,
) -> pd.DataFrame:
    """Keep only perfumes whose Fragrantica id is a clean scraped source."""

    selected_ids = set(clean_scraped_perfume_ids(scraped_path, max_perfumes=max_perfumes))
    if not selected_ids:
        raise ValueError(f"No clean scraped perfumes found in {scraped_path}")

    def row_fragrantica_id(row: pd.Series) -> str:
        perfume_id = _safe_text(row.get("perfume_id"))
        if perfume_id in selected_ids:
            return perfume_id
        return _extract_fragrantica_id(row.get("url"))

    mask = df.apply(lambda row: row_fragrantica_id(row) in selected_ids, axis=1)
    filtered = df.loc[mask].copy().reset_index(drop=True)
    if filtered.empty:
        raise ValueError(
            "No local dataset perfumes matched the clean scraped subset. "
            "Use --augment-from-pairs when training on scraped-only data."
        )
    return filtered


def _iter_scraped_rows(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("items", [])
        for row in rows:
            if isinstance(row, dict):
                yield row
        return
    yield from pd.read_csv(path).to_dict(orient="records")


def _extract_fragrantica_id(value: object) -> str:
    text = _safe_text(value)
    if not text:
        return ""
    match = re.search(r"-(\d+)\.(?:html?|json)(?:$|[?#])", text)
    return match.group(1) if match else ""


def _make_stable_perfume_ids(df: pd.DataFrame) -> list[str]:
    ids: list[str] = []
    seen: dict[str, int] = {}

    for row_idx, row in df.iterrows():
        url = _safe_text(row.get("url"))
        if url:
            key = url
        else:
            key = "|".join(
                [
                    _safe_text(row.get("brand")),
                    _safe_text(row.get("perfume_name")),
                    _safe_text(row.get("year")),
                    str(row_idx),
                ]
            )

        digest = hashlib.sha1(key.lower().encode("utf-8")).hexdigest()[:12]
        duplicate_idx = seen.get(digest, 0)
        seen[digest] = duplicate_idx + 1
        ids.append(f"p_{digest}" if duplicate_idx == 0 else f"p_{digest}_{duplicate_idx + 1}")

    return ids


def _safe_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _safe_float(value: object) -> float:
    try:
        if value is None or pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0
