"""Shared data helpers for local evaluation workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from olfactory2vec.data import augment_with_scraped_perfumes, load_perfume_csv
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.similarity import UserSimilarityEdge, load_user_similarity_edges


DEFAULT_FRA_CSV_CANDIDATES = (
    Path("data/fra_cleaned.csv"),
)
DEFAULT_REMINDS_ME_CANDIDATES = (
    Path("data/fragrantica/fragrantica_flaresolverr.jsonl"),
)


def require_existing_path(path: str | Path, candidates: Iterable[Path], label: str) -> Path:
    """Return an existing local path or raise a clear data-location error."""

    requested = Path(path)
    if requested.exists():
        return requested
    existing = [candidate for candidate in candidates if candidate.exists()]
    lines = [
        f"{label} not found: {requested}",
        "Expected one of:",
        *[f"- {candidate}" for candidate in candidates],
    ]
    if existing:
        lines.extend(["Existing local alternatives:", *[f"- {candidate}" for candidate in existing]])
    raise FileNotFoundError("\n".join(lines))


def load_evaluation_frame(
    fra_csv: str | Path,
    reminds_me_path: str | Path | None = None,
    embeddings_dir: str | Path | None = None,
    prefer_embedding_metadata: bool = True,
    augment_from_reminds_me: bool = True,
) -> pd.DataFrame:
    """Load a preprocessed perfume frame aligned with the export when possible."""

    if embeddings_dir is not None and prefer_embedding_metadata:
        metadata_path = Path(embeddings_dir) / "perfume_metadata.csv"
        if metadata_path.exists():
            return preprocess_perfumes(pd.read_csv(metadata_path)).reset_index(drop=True)

    fra_path = require_existing_path(fra_csv, DEFAULT_FRA_CSV_CANDIDATES, "fra_cleaned.csv")
    raw_df = load_perfume_csv(fra_path)
    if augment_from_reminds_me and reminds_me_path is not None:
        reminds_path = require_existing_path(
            reminds_me_path,
            DEFAULT_REMINDS_ME_CANDIDATES,
            "reminds_me JSONL",
        )
        raw_df = augment_with_scraped_perfumes(raw_df, reminds_path)
    return preprocess_perfumes(raw_df).reset_index(drop=True)


def load_edges_table(
    df: pd.DataFrame,
    reminds_me_path: str | Path,
    min_total_votes: float = 3.0,
    wilson_z: float = 1.64,
    similarity_formula: str = "wilson",
    confidence_formula: str = "log",
    confidence_tau: float = 10.0,
    max_warnings: int = 25,
) -> pd.DataFrame:
    """Resolve local user edges and return a reproducible tabular representation."""

    reminds_path = require_existing_path(
        reminds_me_path,
        DEFAULT_REMINDS_ME_CANDIDATES,
        "reminds_me JSONL",
    )
    edges = load_user_similarity_edges(
        df,
        reminds_path,
        min_total_votes=min_total_votes,
        wilson_z=wilson_z,
        similarity_formula=similarity_formula,
        confidence_formula=confidence_formula,
        confidence_tau=confidence_tau,
        max_warnings=max_warnings,
    )
    return edges_to_frame(edges, df)


def edges_to_frame(edges: list[UserSimilarityEdge], df: pd.DataFrame) -> pd.DataFrame:
    """Convert resolved edge dataclasses to a CSV-friendly DataFrame."""

    rows = []
    for edge in edges:
        total_votes = float(edge.votes_for + edge.votes_no)
        rows.append(
            {
                "source_idx": int(edge.source_idx),
                "target_idx": int(edge.target_idx),
                "source_id": str(edge.source_id),
                "target_id": str(edge.target_id),
                "source_name": str(df.iloc[edge.source_idx].get("perfume_name", "")),
                "source_brand": str(df.iloc[edge.source_idx].get("brand", "")),
                "target_name": str(df.iloc[edge.target_idx].get("perfume_name", "")),
                "target_brand": str(df.iloc[edge.target_idx].get("brand", "")),
                "votes_for": float(edge.votes_for),
                "votes_no": float(edge.votes_no),
                "total_votes": total_votes,
                "wilson_score": float(edge.empirical_similarity),
                "empirical_similarity": float(edge.empirical_similarity),
                "empirical_distance": float(edge.empirical_distance),
                "edge_weight": float(edge.confidence_weight),
            }
        )
    return pd.DataFrame(rows)


def note_terms_by_layer(row: pd.Series) -> dict[str, set[str]]:
    """Return normalized note terms grouped by olfactory layer."""

    return {
        "top": set(row.get("top_notes", []) or []),
        "heart": set(row.get("heart_notes", []) or []),
        "base": set(row.get("base_notes", []) or []),
    }


def all_note_terms(row: pd.Series) -> set[str]:
    """Return all top, heart, and base notes as one set."""

    terms: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        terms.update(row.get(column, []) or [])
    return terms


def accord_terms(row: pd.Series) -> set[str]:
    """Return accord terms as a set."""

    return set(row.get("accords", []) or [])
