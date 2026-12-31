"""Text normalization and API-safe formatting helpers."""

from __future__ import annotations

from collections.abc import Iterable
import re

import numpy as np
import pandas as pd

from olfactory2vec.preprocessing import normalize_note


def split_terms(value: object) -> list[str]:
    """Split local list-like or comma-separated note metadata into clean terms."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        raw_terms = value
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return []
        raw_terms = re.split(r"[,;|/]+", text)

    terms: list[str] = []
    seen: set[str] = set()
    for item in raw_terms:
        term = str(item).strip().strip("'\"[]")
        if not term:
            continue
        key = normalize_search_text(term)
        if key and key not in seen:
            seen.add(key)
            terms.append(clean_title(term))
    return terms


def terms_from_row(row: pd.Series, columns: Iterable[str]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for column in columns:
        for term in split_terms(row.get(column)):
            normalized = normalize_note(term)
            if normalized and normalized not in seen:
                seen.add(normalized)
                terms.append(normalized)
    return terms


def join_terms(values: Iterable[object]) -> str:
    terms: list[str] = []
    for value in values:
        terms.extend(split_terms(value))
    return ", ".join(terms)


def normalize_search_text(value: object) -> str:
    """Normalize user-facing search text."""

    text = str(value or "").lower()
    text = re.sub(r"[-_/\\]+", " ", text)
    text = re.sub(r"[^a-z0-9à-ÿ' ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_value(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def clean_title(value: object) -> str:
    text = clean_value(value)
    if not text:
        return ""
    if text.islower() or "-" in text:
        text = text.replace("-", " ")
        return " ".join(part.capitalize() if not part.isupper() else part for part in text.split())
    return text


def clean_year(value: object) -> str:
    text = clean_value(value)
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def clean_float(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def clean_int(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return str(int(number))
