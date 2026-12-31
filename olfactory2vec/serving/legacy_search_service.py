"""Legacy embedding search service over exported Olfactory2Vec embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, UNK_TOKEN
from olfactory2vec.preprocessing import normalize_note
from olfactory2vec.search import parse_note_query


EMBED_COMMAND = "python3 -m olfactory2vec.cli embed --data data/fra_cleaned.csv"


@dataclass(frozen=True)
class MatchCandidate:
    """Perfume candidate resolved from a free-text perfume query."""

    index: int
    perfume_id: str
    perfume_name: str
    brand: str
    year: str


class EmbeddingSearchService:
    """In-memory vector search service for the web app."""

    def __init__(self, embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR) -> None:
        self.embeddings_dir = Path(embeddings_dir)
        self.perfume_embeddings: np.ndarray
        self.note_embeddings: np.ndarray
        self.perfume_metadata: pd.DataFrame
        self.note_metadata: pd.DataFrame
        self.note_lookup: dict[str, int]
        self._load()

    def health(self) -> dict[str, Any]:
        """Return loaded index status."""

        return {
            "status": "ok",
            "num_perfumes": int(self.perfume_embeddings.shape[0]),
            "num_notes": int(self.note_embeddings.shape[0]),
        }

    def search_by_notes(self, query: str, top_k: int = 10) -> dict[str, Any]:
        """Search perfumes using note algebra like 'lemon + coconut - tobacco'."""

        positives, negatives = parse_note_query(query)
        if not positives and not negatives:
            raise ValueError("Enter a note query such as 'lemon + coconut'.")

        query_vector = np.zeros(self.note_embeddings.shape[1], dtype=np.float32)
        missing: list[str] = []

        for note in positives:
            note_idx = self.note_lookup.get(note)
            if note_idx is None:
                missing.append(note)
                continue
            query_vector += self.note_embeddings[note_idx]

        for note in negatives:
            note_idx = self.note_lookup.get(note)
            if note_idx is None:
                missing.append(note)
                continue
            query_vector -= self.note_embeddings[note_idx]

        if np.linalg.norm(query_vector) <= 1e-12:
            unknown = ", ".join(sorted(set(missing))) or query
            raise ValueError(f"No query notes were found in the embedding vocabulary: {unknown}")

        scores = cosine_similarity(query_vector, self.perfume_embeddings)
        indices = top_indices(scores, top_k)
        return {
            "query": query,
            "positive_notes": positives,
            "negative_notes": negatives,
            "missing_notes": sorted(set(missing)),
            "results": self._perfume_results(indices, scores),
        }

    def search_by_perfume(self, query: str, top_k: int = 10) -> dict[str, Any]:
        """Search perfumes similar to the best approximate perfume-name match."""

        candidates = self.resolve_perfume_candidates(query, limit=5)
        if not candidates:
            raise ValueError(f"No perfume match found for: {query}")

        selected = candidates[0]
        scores = cosine_similarity(self.perfume_embeddings[selected.index], self.perfume_embeddings)
        scores[selected.index] = -np.inf
        indices = top_indices(scores, top_k)
        return {
            "query": query,
            "selected_perfume": {
                "perfume_id": selected.perfume_id,
                "perfume_name": selected.perfume_name,
                "brand": selected.brand,
                "year": selected.year,
            },
            "candidates": [candidate.__dict__ for candidate in candidates],
            "results": self._perfume_results(indices, scores),
        }

    def similar_notes(self, query: str, top_k: int = 10) -> dict[str, Any]:
        """Search notes nearest to a note query."""

        normalized = normalize_note(query)
        note_idx = self.note_lookup.get(normalized)
        candidates: list[dict[str, Any]] = []

        if note_idx is None:
            candidates = self.note_suggestions(query, limit=5)
            if len(candidates) == 1:
                note_idx = int(candidates[0]["note_id"])
            else:
                raise ValueError(f"Note not found in vocabulary: {query}")

        scores = cosine_similarity(self.note_embeddings[note_idx], self.note_embeddings)
        scores[note_idx] = -np.inf
        unk_idx = self.note_lookup.get(UNK_TOKEN)
        if unk_idx is not None:
            scores[unk_idx] = -np.inf

        indices = top_indices(scores, top_k)
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(indices, start=1):
            row = self.note_metadata.iloc[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "score": round(float(scores[int(idx)]), 4),
                    "note_id": int(row["note_id"]),
                    "note": str(row["note"]),
                    "frequency": int(row.get("frequency", 0)),
                }
            )

        selected_row = self.note_metadata.iloc[int(note_idx)]
        return {
            "query": query,
            "selected_note": str(selected_row["note"]),
            "candidates": candidates,
            "results": results,
        }

    def perfume_suggestions(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return perfume autocomplete suggestions."""

        candidates = self.resolve_perfume_candidates(query, limit=limit)
        return [
            {
                "perfume_id": candidate.perfume_id,
                "perfume_name": candidate.perfume_name,
                "brand": candidate.brand,
                "year": candidate.year,
            }
            for candidate in candidates
        ]

    def note_suggestions(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return note autocomplete suggestions."""

        normalized = normalize_note(query)
        if not normalized:
            rows = self.note_metadata[self.note_metadata["note"].astype(str) != UNK_TOKEN].head(limit)
        else:
            notes = self.note_metadata["note"].fillna("").astype(str)
            normalized_notes = notes.apply(normalize_note)
            starts = normalized_notes.str.startswith(normalized)
            contains = normalized_notes.str.contains(re.escape(normalized), regex=True)
            rows = self.note_metadata[starts | contains].copy()
            rows["_starts"] = starts[starts | contains].to_numpy()
            rows = rows.sort_values(["_starts", "frequency"], ascending=[False, False]).head(limit)

        suggestions: list[dict[str, Any]] = []
        for _, row in rows.iterrows():
            suggestions.append(
                {
                    "note_id": int(row["note_id"]),
                    "note": str(row["note"]),
                    "frequency": int(row.get("frequency", 0)),
                }
            )
        return suggestions

    def resolve_perfume_candidates(self, query: str, limit: int = 5) -> list[MatchCandidate]:
        """Resolve a perfume id/name query to ranked metadata candidates."""

        query = str(query).strip()
        if not query:
            return []

        ids = self.perfume_metadata["perfume_id"].fillna("").astype(str)
        exact_id = self.perfume_metadata.index[ids == query].tolist()
        if exact_id:
            return [self._candidate(int(exact_id[0]))]

        names = self.perfume_metadata["perfume_name"].fillna("").astype(str)
        brands = self.perfume_metadata["brand"].fillna("").astype(str)
        normalized_query = normalize_search_text(query)
        normalized_names = names.apply(normalize_search_text)
        normalized_brands = brands.apply(normalize_search_text)
        query_tokens = [token for token in normalized_query.split(" ") if token]

        exact_name = normalized_names == normalized_query
        contains_name = normalized_names.str.contains(re.escape(normalized_query), regex=True)
        token_match = pd.Series(False, index=self.perfume_metadata.index)
        if query_tokens:
            token_match = normalized_names.apply(
                lambda name: all(token in name for token in query_tokens)
            )
        brand_token_match = pd.Series(False, index=self.perfume_metadata.index)
        if query_tokens:
            brand_token_match = normalized_brands.apply(
                lambda brand: any(token in brand for token in query_tokens)
            )

        mask = exact_name | contains_name | token_match | (token_match & brand_token_match)
        candidate_indices = self.perfume_metadata.index[mask].tolist()

        if not candidate_indices and query_tokens:
            first_token = re.escape(query_tokens[0])
            candidate_indices = self.perfume_metadata.index[
                normalized_names.str.contains(first_token, regex=True)
                | normalized_brands.str.contains(first_token, regex=True)
            ].tolist()

        if not candidate_indices and query_tokens:
            any_token = "|".join(re.escape(token) for token in query_tokens)
            candidate_indices = self.perfume_metadata.index[
                normalized_names.str.contains(any_token, regex=True)
                | normalized_brands.str.contains(any_token, regex=True)
            ].tolist()

        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            name = normalized_names.iloc[int(idx)]
            brand = normalized_brands.iloc[int(idx)]
            score = 0.0
            if name == normalized_query:
                score += 100.0
            if normalized_query in name:
                score += 50.0
            if query_tokens:
                if query_tokens[0] in name:
                    score += 16.0
                if query_tokens[0] in brand:
                    score += 8.0
                score += 6.0 * sum(token in name for token in query_tokens)
                score += 2.0 * sum(token in brand for token in query_tokens)
                if not any(token in name for token in query_tokens if not token.isdigit()):
                    score -= 8.0
            rating_count = self._numeric_value(idx, "rating_count")
            score += min(math.log1p(max(rating_count, 0.0)), 10.0) / 10.0
            scored.append((score, int(idx)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._candidate(idx) for _, idx in scored[:limit]]

    def _load(self) -> None:
        required = {
            "perfume_embeddings": self.embeddings_dir / "perfume_embeddings.npy",
            "perfume_metadata": self.embeddings_dir / "perfume_metadata.csv",
            "note_embeddings": self.embeddings_dir / "note_embeddings.npy",
            "note_metadata": self.embeddings_dir / "note_metadata.csv",
        }
        missing = [path for path in required.values() if not path.exists()]
        if missing:
            missing_text = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                "Missing embedding artifacts. Run "
                f"`{EMBED_COMMAND}` before launching the web app. Missing: {missing_text}"
            )

        self.perfume_embeddings = l2_normalize(np.load(required["perfume_embeddings"]).astype(np.float32))
        self.note_embeddings = l2_normalize(np.load(required["note_embeddings"]).astype(np.float32))
        self.perfume_metadata = pd.read_csv(required["perfume_metadata"])
        self.note_metadata = pd.read_csv(required["note_metadata"])

        if len(self.perfume_metadata) != self.perfume_embeddings.shape[0]:
            raise ValueError("Perfume metadata row count does not match perfume embeddings.")
        if len(self.note_metadata) != self.note_embeddings.shape[0]:
            raise ValueError("Note metadata row count does not match note embeddings.")

        self.note_lookup = {
            normalize_note(row["note"]): int(row["note_id"])
            for _, row in self.note_metadata.iterrows()
        }

    def _perfume_results(self, indices: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(indices, start=1):
            row = self.perfume_metadata.iloc[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "score": round(float(scores[int(idx)]), 4),
                    "perfume_id": clean_value(row.get("perfume_id")),
                    "perfume_name": clean_value(row.get("perfume_name")),
                    "brand": clean_value(row.get("brand")),
                    "gender": clean_value(row.get("gender")),
                    "year": clean_year(row.get("year")),
                    "rating_value": clean_number(row.get("rating_value"), digits=2),
                    "rating_count": clean_int(row.get("rating_count")),
                    "top_notes": split_list(row.get("top_notes")),
                    "heart_notes": split_list(row.get("heart_notes")),
                    "base_notes": split_list(row.get("base_notes")),
                    "accords": split_list(row.get("accords")),
                    "url": clean_value(row.get("url")),
                }
            )
        return results

    def _candidate(self, idx: int) -> MatchCandidate:
        row = self.perfume_metadata.iloc[int(idx)]
        return MatchCandidate(
            index=int(idx),
            perfume_id=str(clean_value(row.get("perfume_id"))),
            perfume_name=str(clean_value(row.get("perfume_name"))),
            brand=str(clean_value(row.get("brand"))),
            year=clean_year(row.get("year")),
        )

    def _numeric_value(self, idx: int, column: str) -> float:
        value = self.perfume_metadata.iloc[int(idx)].get(column, 0)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if math.isnan(number) else number


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity against a normalized matrix."""

    query = np.asarray(query, dtype=np.float32).reshape(1, -1)
    query = l2_normalize(query)
    return (matrix @ query.T).ravel()


def top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Return top-k finite score indices."""

    top_k = max(1, min(int(top_k), 50))
    finite = np.where(np.isfinite(scores))[0]
    if finite.size == 0:
        return np.array([], dtype=int)
    if finite.size <= top_k:
        ranked = finite[np.argsort(scores[finite])[::-1]]
        return ranked
    partial = finite[np.argpartition(scores[finite], -top_k)[-top_k:]]
    return partial[np.argsort(scores[partial])[::-1]]


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 2D array."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def split_list(value: object) -> list[str]:
    """Split CSV metadata list strings into clean API arrays."""

    if value is None or pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def clean_value(value: object) -> str:
    """Convert pandas scalar values to JSON-safe strings."""

    if value is None or pd.isna(value):
        return ""
    return str(value)


def clean_year(value: object) -> str:
    """Format years without decimal noise."""

    if value is None or pd.isna(value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if number.is_integer() else str(value)


def clean_number(value: object, digits: int = 2) -> str:
    """Format numeric metadata for display."""

    if value is None or pd.isna(value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}f}"


def clean_int(value: object) -> str:
    """Format integer-like metadata for display."""

    if value is None or pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def normalize_search_text(value: object) -> str:
    """Normalize perfume search text."""

    text = str(value).lower()
    text = re.sub(r"[-_/\\]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
