"""Note and accord cleaning utilities."""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import pandas as pd

from olfactory2vec.config import ACCORD_COLUMNS, DEFAULT_NOTE_ALIASES_PATH, NOTE_COLUMNS
from olfactory2vec.taxonomy import canonicalize_label, normalize_label


SYNONYMS = {
    "tonka": "tonka bean",
    "oud": "agarwood",
    "agarwood (oud)": "agarwood",
    "woodsy notes": "woody notes",
    "citruses": "citrus",
    "fruity notes": "fruity notes",
    "vanila": "vanilla",
    "vanille": "vanilla",
    "vanilla husk": "vanilla",
    "black vanilla husk": "vanilla",
    "wild lavender": "lavender",
    "cinammon": "cinnamon",
    "cardamon": "cardamom",
    "vetyver": "vetiver",
    "sandalowood": "sandalwood",
}

def normalize_note_surface(note: object) -> str:
    """Normalize spelling, spacing, and punctuation without alias merging."""

    text = normalize_label(note, merge_aliases=False)
    return SYNONYMS.get(text, text)


def normalize_note(note: object, canonicalize: bool = True) -> str:
    """Normalize a single note or accord label."""

    text = normalize_note_surface(note)
    if not canonicalize or not text:
        return text
    return canonicalize_note(text)


def canonicalize_note(note: object) -> str:
    """Map exact aliases to a canonical note token."""

    text = normalize_note_surface(note)
    if not text:
        return ""
    return get_note_alias_lookup().get(text, canonicalize_label(text))


@lru_cache(maxsize=8)
def get_note_alias_lookup(path: str | Path | None = None) -> dict[str, str]:
    """Load exact note alias mappings from JSON."""

    alias_path = Path(path) if path is not None else DEFAULT_NOTE_ALIASES_PATH
    if not alias_path.exists():
        return {}

    payload = json.loads(alias_path.read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}
    raw_aliases = payload.get("aliases", {})
    if not isinstance(raw_aliases, dict):
        raise ValueError(f"note alias file has invalid 'aliases' mapping: {alias_path}")

    for raw_alias, raw_canonical in raw_aliases.items():
        alias = normalize_note_surface(raw_alias)
        canonical = normalize_note_surface(raw_canonical)
        if alias and canonical:
            aliases[alias] = canonical
    return aliases


def parse_note_list(value: object, canonicalize: bool = True) -> list[str]:
    """Parse a comma-separated note column into normalized note labels."""

    if value is None or (not isinstance(value, Iterable) and pd.isna(value)):
        return []

    if isinstance(value, str):
        raw_notes = value.split(",")
    elif isinstance(value, Iterable):
        raw_notes = list(value)
    else:
        raw_notes = [value]

    notes: list[str] = []
    for raw_note in raw_notes:
        note = normalize_note(raw_note, canonicalize=canonicalize)
        if note:
            notes.append(note)
    return notes


def preprocess_perfumes(df: pd.DataFrame, canonicalize_notes: bool = True) -> pd.DataFrame:
    """Return a cleaned perfume DataFrame with parsed note and accord lists."""

    cleaned = df.copy()

    for column in NOTE_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = None
        cleaned[column] = cleaned[column].apply(
            lambda value: parse_note_list(value, canonicalize=canonicalize_notes)
        )

    accord_columns = [column for column in ACCORD_COLUMNS if column in cleaned.columns]
    cleaned["accords"] = cleaned.apply(
        lambda row: parse_accords(row, accord_columns, canonicalize=canonicalize_notes),
        axis=1,
    )

    for column in ("perfume_name", "brand", "gender", "url"):
        if column not in cleaned.columns:
            cleaned[column] = ""
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()

    return cleaned


def parse_accords(
    row: pd.Series,
    accord_columns: list[str] | None = None,
    canonicalize: bool = True,
) -> list[str]:
    """Preserve exported accords and merge optional raw mainaccord columns.

    Exported catalogs already have an `accords` column. Reading only mainaccord1
    through mainaccord5 silently emptied that column on a second preprocessing.
    """

    columns = accord_columns if accord_columns is not None else list(ACCORD_COLUMNS)
    accords = parse_note_list(row.get("accords"), canonicalize=canonicalize)
    for column in columns:
        if column in row:
            accords.extend(parse_note_list(row[column], canonicalize=canonicalize))
    return list(dict.fromkeys(accords))
