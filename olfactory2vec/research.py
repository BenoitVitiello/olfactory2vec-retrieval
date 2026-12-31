"""Utilities for research demos, reports, and deterministic explanations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.preprocessing import parse_note_list
from olfactory2vec.scoring import ScoringContext, rank_order


NOTE_COLUMNS = ("top_notes", "heart_notes", "base_notes")
LAYER_LABELS = {
    "top_notes": "top",
    "heart_notes": "heart",
    "base_notes": "base",
}


@dataclass(frozen=True)
class ExportBundle:
    """Stable embedding export loaded for local research workflows."""

    embeddings_dir: Path
    perfume_embeddings: np.ndarray
    perfume_metadata: pd.DataFrame
    note_embeddings: np.ndarray
    note_metadata: pd.DataFrame


def load_research_export(embeddings_dir: str | Path) -> ExportBundle:
    """Load and validate the stable embedding export contract."""

    root = Path(embeddings_dir)
    required = {
        "perfume_embeddings": root / "perfume_embeddings.npy",
        "perfume_metadata": root / "perfume_metadata.csv",
        "note_embeddings": root / "note_embeddings.npy",
        "note_metadata": root / "note_metadata.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing stable export files:\n"
            + "\n".join(f"- {path}" for path in missing)
            + "\nExpected perfume_embeddings.npy, perfume_metadata.csv, "
            "note_embeddings.npy, and note_metadata.csv."
        )

    perfume_embeddings = normalize_rows(np.load(required["perfume_embeddings"]).astype(np.float32))
    note_embeddings = normalize_rows(np.load(required["note_embeddings"]).astype(np.float32))
    perfume_metadata = normalize_export_metadata(pd.read_csv(required["perfume_metadata"]))
    note_metadata = pd.read_csv(required["note_metadata"])

    if len(perfume_metadata) != perfume_embeddings.shape[0]:
        raise ValueError(
            "perfume_metadata.csv row count does not match perfume_embeddings.npy: "
            f"{len(perfume_metadata)} != {perfume_embeddings.shape[0]}"
        )
    if len(note_metadata) != note_embeddings.shape[0]:
        raise ValueError(
            "note_metadata.csv row count does not match note_embeddings.npy: "
            f"{len(note_metadata)} != {note_embeddings.shape[0]}"
        )
    if perfume_embeddings.shape[1] != note_embeddings.shape[1]:
        raise ValueError(
            "Perfume and note embedding dimensions differ: "
            f"{perfume_embeddings.shape[1]} != {note_embeddings.shape[1]}"
        )

    return ExportBundle(
        embeddings_dir=root,
        perfume_embeddings=perfume_embeddings,
        perfume_metadata=perfume_metadata,
        note_embeddings=note_embeddings,
        note_metadata=note_metadata,
    )


def normalize_rows(values: np.ndarray) -> np.ndarray:
    """Return row-wise L2-normalized vectors."""

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def normalize_export_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Parse note and accord columns while preserving the stable export schema."""

    cleaned = df.copy()
    for column in ("perfume_id", "perfume_name", "brand", "gender", "url"):
        if column not in cleaned.columns:
            cleaned[column] = ""
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()

    for column in NOTE_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = ""
        cleaned[column] = cleaned[column].apply(parse_export_terms)

    if "accords" not in cleaned.columns:
        cleaned["accords"] = [[] for _ in range(len(cleaned))]
    else:
        cleaned["accords"] = cleaned["accords"].apply(parse_export_terms)

    for column in ("rating_value", "rating_count", "year"):
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    return cleaned


def parse_export_terms(value: object) -> list[str]:
    """Parse comma-separated export values or list-like values into normalized terms."""

    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return []
        return parse_note_list(text)
    if isinstance(value, Iterable):
        return parse_note_list(list(value))
    return parse_note_list(value)


def parse_query_terms(value: object, known_terms: Iterable[str] | None = None) -> list[str]:
    """Parse a simple note/accord query, supporting comma or space-separated terms.

    When a known-term vocabulary is supplied, multi-word notes such as
    ``orange blossom`` are matched greedily before falling back to whitespace
    tokens. This remains deterministic metadata search, not full natural-language
    understanding.
    """

    text = str(value or "").strip()
    if not text:
        return []
    if "," in text:
        return parse_export_terms(text)

    normalized_text = " ".join(text.lower().replace("/", " ").replace("-", " ").split())
    matches: list[tuple[int, str]] = []
    occupied = [False] * len(normalized_text)
    if known_terms is not None:
        candidates = sorted({term for term in known_terms if term}, key=lambda term: (-len(term), term))
        for term in candidates:
            start = normalized_text.find(term)
            if start < 0:
                continue
            end = start + len(term)
            left_ok = start == 0 or not normalized_text[start - 1].isalnum()
            right_ok = end == len(normalized_text) or not normalized_text[end].isalnum()
            if left_ok and right_ok and not any(occupied[start:end]):
                matches.append((start, term))
                for pos in range(start, end):
                    occupied[pos] = True
    if matches:
        return [term for _, term in sorted(matches)]

    terms: list[str] = []
    for token in normalized_text.split():
        terms.extend(parse_note_list(token))
    return terms


def known_metadata_terms(df: pd.DataFrame, note_metadata: pd.DataFrame | None = None) -> set[str]:
    """Return known note and accord terms for query parsing."""

    terms: set[str] = set()
    if note_metadata is not None and "note" in note_metadata.columns:
        terms.update(str(value) for value in note_metadata["note"].dropna().tolist())
    for _, row in df.iterrows():
        terms.update(all_notes(row))
        terms.update(row.get("accords", []) or [])
    return {term for term in terms if term and term != "<unk>"}


def row_title(row: pd.Series) -> str:
    """Return a compact brand/perfume title."""

    brand = str(row.get("brand", "") or "").strip()
    name = str(row.get("perfume_name", "") or "").strip()
    if brand and name:
        return f"{brand} - {name}"
    return name or brand or str(row.get("perfume_id", ""))


def all_notes(row: pd.Series) -> set[str]:
    """Return all top, heart, and base notes for one row."""

    terms: set[str] = set()
    for column in NOTE_COLUMNS:
        terms.update(row.get(column, []) or [])
    return terms


def shared_note_layers(anchor: pd.Series, candidate: pd.Series) -> dict[str, list[str]]:
    """Return sorted shared note terms by pyramid layer."""

    return {
        "top": sorted(set(anchor.get("top_notes", []) or []) & set(candidate.get("top_notes", []) or [])),
        "heart": sorted(
            set(anchor.get("heart_notes", []) or []) & set(candidate.get("heart_notes", []) or [])
        ),
        "base": sorted(set(anchor.get("base_notes", []) or []) & set(candidate.get("base_notes", []) or [])),
    }


def shared_accords(anchor: pd.Series, candidate: pd.Series) -> list[str]:
    """Return sorted shared accord terms."""

    return sorted(set(anchor.get("accords", []) or []) & set(candidate.get("accords", []) or []))


def different_notes(anchor: pd.Series, candidate: pd.Series) -> list[str]:
    """Return candidate notes not listed on the anchor."""

    return sorted(all_notes(candidate) - all_notes(anchor))


def top_cosine_indices(
    embeddings: np.ndarray,
    query_index: int,
    top_k: int = 10,
    exclude_self: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearest row indices and cosine scores for a query index."""

    if query_index < 0 or query_index >= embeddings.shape[0]:
        raise IndexError(f"query_index out of range: {query_index}")
    scores = embeddings @ embeddings[query_index]
    ordered = rank_order(scores, top_k, exclude_idx=query_index if exclude_self else None)
    return ordered, scores[ordered].astype(float)


def build_neighbor_rows(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    query_index: int,
    top_k: int,
) -> list[dict[str, object]]:
    """Build nearest-neighbor rows with deterministic metadata evidence."""

    anchor = df.iloc[query_index]
    indices, scores = top_cosine_indices(embeddings, query_index, top_k=top_k)
    rows: list[dict[str, object]] = []
    for rank, (neighbor_idx, score) in enumerate(zip(indices, scores, strict=True), start=1):
        neighbor = df.iloc[int(neighbor_idx)]
        shared = shared_note_layers(anchor, neighbor)
        accords = shared_accords(anchor, neighbor)
        diffs = different_notes(anchor, neighbor)
        rows.append(
            {
                "rank": rank,
                "perfume_id": neighbor.get("perfume_id", ""),
                "perfume": neighbor.get("perfume_name", ""),
                "brand": neighbor.get("brand", ""),
                "cosine_similarity": float(score),
                "shared_top_notes": ", ".join(shared["top"]),
                "shared_heart_notes": ", ".join(shared["heart"]),
                "shared_base_notes": ", ".join(shared["base"]),
                "shared_accords": ", ".join(accords),
                "rating_value": maybe_number(neighbor.get("rating_value", "")),
                "rating_count": maybe_number(neighbor.get("rating_count", "")),
                "year": maybe_year(neighbor.get("year", "")),
                "explanation": build_evidence_explanation(shared, accords, diffs),
            }
        )
    return rows


def build_scored_neighbor_rows(
    context: ScoringContext,
    query_index: int,
    top_k: int,
    scorer: str = "embedding_cosine",
    hybrid_weights: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Build nearest-neighbor rows for any supported deterministic scorer."""

    df = context.metadata
    anchor = df.iloc[query_index]
    scores = context.score_vector(query_index, scorer=scorer, hybrid_weights=hybrid_weights)
    cosine_scores = context.embedding_scores(query_index)
    ordered = rank_order(scores, top_k=top_k, exclude_idx=query_index)
    rows: list[dict[str, object]] = []
    for rank, neighbor_idx in enumerate(ordered, start=1):
        neighbor = df.iloc[int(neighbor_idx)]
        shared = shared_note_layers(anchor, neighbor)
        accords = shared_accords(anchor, neighbor)
        diffs = different_notes(anchor, neighbor)
        rows.append(
            {
                "rank": rank,
                "perfume_id": neighbor.get("perfume_id", ""),
                "perfume": neighbor.get("perfume_name", ""),
                "brand": neighbor.get("brand", ""),
                "score": float(scores[neighbor_idx]),
                "cosine_similarity": float(cosine_scores[neighbor_idx]),
                "shared_top_notes": ", ".join(shared["top"]),
                "shared_heart_notes": ", ".join(shared["heart"]),
                "shared_base_notes": ", ".join(shared["base"]),
                "shared_accords": ", ".join(accords),
                "rating_value": maybe_number(neighbor.get("rating_value", "")),
                "rating_count": maybe_number(neighbor.get("rating_count", "")),
                "year": maybe_year(neighbor.get("year", "")),
                "explanation": build_evidence_explanation(shared, accords, diffs),
            }
        )
    return rows


def build_evidence_explanation(
    shared_layers: dict[str, list[str]],
    accords: list[str],
    diffs: list[str],
) -> str:
    """Create a deterministic, non-LLM explanation from metadata overlap."""

    evidence: list[str] = []
    for layer in ("top", "heart", "base"):
        terms = shared_layers.get(layer, [])
        if terms:
            evidence.append(f"{layer} notes: {', '.join(terms[:4])}")
    if accords:
        evidence.append(f"accords: {', '.join(accords[:4])}")
    if evidence:
        text = "Shared listed " + "; ".join(evidence) + "."
    else:
        text = "No exact overlap in the listed notes or accords."
    if diffs:
        text += " Differs by " + ", ".join(diffs[:6]) + "."
    return text


def search_perfumes(df: pd.DataFrame, query: str, limit: int = 50) -> list[int]:
    """Return row indices whose perfume or brand text matches the query."""

    query_norm = " ".join(str(query).lower().split())
    if not query_norm:
        return list(range(min(limit, len(df))))
    haystack = (
        df["brand"].fillna("").astype(str).str.lower()
        + " "
        + df["perfume_name"].fillna("").astype(str).str.lower()
    )
    matches = df.index[haystack.str.contains(query_norm, regex=False)].tolist()
    return [int(idx) for idx in matches[:limit]]


def note_overlap_query_scores(df: pd.DataFrame, query_terms: list[str]) -> np.ndarray:
    """Score perfumes by deterministic note/accord overlap for free-text terms."""

    query_set = set(query_terms)
    scores = np.zeros(len(df), dtype=np.float64)
    if not query_set:
        return scores
    for idx, row in df.iterrows():
        notes = all_notes(row)
        accords = set(row.get("accords", []) or [])
        note_hits = len(query_set & notes)
        accord_hits = len(query_set & accords)
        coverage = (note_hits + 0.5 * accord_hits) / max(len(query_set), 1)
        specificity = (note_hits + accord_hits) / max(len(notes) + len(accords), 1)
        scores[int(idx)] = 0.8 * coverage + 0.2 * specificity
    return scores


def maybe_number(value: object) -> object:
    """Return a compact numeric value or blank for missing values."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return round(number, 4)


def maybe_year(value: object) -> object:
    """Return integer year or blank for missing values."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return int(number)


def join_terms(terms: Iterable[str], limit: int | None = None) -> str:
    """Format a term list for Markdown or tables."""

    values = list(terms)
    if limit is not None:
        values = values[:limit]
    return ", ".join(values)
