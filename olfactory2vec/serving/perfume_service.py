"""Reusable perfume exploration service.

The service prefers exported Olfactory2Vec embeddings when they are available.
If no complete embedding export is found, it falls back to local note-set
similarity over the source CSV so a UI remains usable.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from olfactory2vec.config import DEFAULT_DATA_PATH, DEFAULT_EMBEDDINGS_DIR, LAYER_WEIGHTS, UNK_TOKEN
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.preprocessing import normalize_note
from olfactory2vec.search import parse_note_query
from olfactory2vec.serving.embedding_projection import PCAProjection, as_coordinate
from olfactory2vec.serving.note_matching import NoteMatchScorer
from olfactory2vec.serving.price_service import PriceComparisonService
from olfactory2vec.serving.product_services import ArticleService
from olfactory2vec.serving.text import clean_float, clean_int, clean_title, clean_value, clean_year
from olfactory2vec.serving.text import join_terms, normalize_search_text, split_terms, terms_from_row
from olfactory2vec.serving.vector_index import cosine_similarity, is_complete_embeddings_dir
from olfactory2vec.serving.vector_index import load_vector_artifacts, top_indices


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOTE_COLUMNS = ("top_notes", "heart_notes", "base_notes")
ACCORD_COLUMNS = ("accords", "mainaccord1", "mainaccord2", "mainaccord3", "mainaccord4", "mainaccord5")
PUBLIC_FAMILY_NAMES = {
    "citrus": "Citrus",
    "vanilla_gourmand": "Gourmand",
    "musk": "Musk",
    "woody": "Woody",
    "floral": "Floral",
    "aquatic": "Aquatic",
    "spicy": "Spicy",
    "fresh_aromatic": "Aromatic",
}


def _public_family_name(family: str) -> str:
    return PUBLIC_FAMILY_NAMES.get(family, clean_title(family.replace("_", " ")))


def _is_debug_experiment(path: Path) -> bool:
    experiment_name = path.parent.name.lower()
    return any(marker in experiment_name for marker in ("debug", "smoke", "test", "tmp"))


@dataclass(frozen=True)
class DataSource:
    """Describe the data source currently backing the UI."""

    mode: str
    path: Path
    message: str = ""


class PerfumeService:
    """High-level API for perfume search, detail, filters, and similarity."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        embeddings_dir: str | Path | None = None,
        data_path: str | Path = DEFAULT_DATA_PATH,
        image_assets_dir: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root or PROJECT_ROOT)
        self.data_path = Path(data_path)
        self.explicit_embeddings_dir = Path(embeddings_dir) if embeddings_dir else None
        self.image_assets_dir = Path(image_assets_dir) if image_assets_dir else (
            self.project_root / "data" / "assets" / "perfume_images"
        )

        self.data_source: DataSource
        self.perfume_metadata: pd.DataFrame
        self.image_manifest: pd.DataFrame = pd.DataFrame()
        self.image_by_perfume_id: dict[str, dict[str, Any]] = {}
        self.note_metadata: pd.DataFrame = pd.DataFrame(columns=["note_id", "note", "frequency"])
        self.perfume_embeddings: np.ndarray | None = None
        self.note_embeddings: np.ndarray | None = None
        self.note_lookup: dict[str, int] = {}
        self.id_to_index: dict[str, int] = {}
        self.note_sets: list[set[str]] = []
        self.note_matcher = NoteMatchScorer()
        self.price_service = PriceComparisonService(project_root=self.project_root)
        self.article_service = ArticleService()
        self._note_projection: PCAProjection | None = None
        self._load()

    def health(self) -> dict[str, Any]:
        """Return app health and index counts."""

        return {
            "status": "ok",
            "mode": self.data_source.mode,
            "source": str(self.data_source.path),
            "message": self.data_source.message,
            "num_perfumes": int(len(self.perfume_metadata)),
            "num_notes": int(len(self.note_metadata)),
            "num_images": int(len(self.image_by_perfume_id)),
        }

    def featured(self, limit: int = 8) -> dict[str, Any]:
        """Return a deterministic opening set for the empty UI state."""

        df = self._filtered_frame()
        df = df.sort_values(["rating_count_num", "rating_value_num"], ascending=[False, False])
        return {"results": self._records_from_indices(df.index[:limit], include_scores=False)}

    def filters(self, limit: int = 80) -> dict[str, Any]:
        """Return available filter options derived from local metadata."""

        return {
            "notes": self._top_terms_from_columns(NOTE_COLUMNS, limit=limit),
            "accords": self._top_terms_from_columns(("accords",), limit=limit),
            "brands": self._top_terms_from_column("brand", limit=limit),
        }

    def brands(self, limit: int = 80) -> dict[str, Any]:
        """Return brand summaries for a future brand explorer."""

        brands = self._top_terms_from_column("brand", limit=limit)
        return {"results": brands, "count": len(brands)}

    def brand_suggestions(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Return brand suggestions for global search and brand routing."""

        normalized_query = normalize_search_text(query)
        raw_counts = (
            self.perfume_metadata["brand"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .value_counts()
        )
        brand_counts: dict[str, int] = {}
        brand_labels: dict[str, str] = {}
        for brand, count in raw_counts.items():
            label = clean_title(brand)
            key = normalize_search_text(label)
            if not key:
                continue
            brand_counts[key] = brand_counts.get(key, 0) + int(count)
            brand_labels.setdefault(key, label)

        results: list[dict[str, Any]] = []
        ranked_brands = sorted(brand_counts.items(), key=lambda item: (-item[1], brand_labels[item[0]]))
        for normalized_brand, count in ranked_brands:
            if normalized_query and normalized_query not in normalized_brand:
                continue
            brand = brand_labels[normalized_brand]
            score = 40.0
            if normalized_query:
                if normalized_brand == normalized_query:
                    score = 140.0
                elif normalized_brand.startswith(normalized_query):
                    score = 104.0
                else:
                    score = 72.0
            results.append(
                {
                    "type": "brand",
                    "label": brand,
                    "subtitle": f"{int(count):,} perfumes",
                    "brand": brand,
                    "count": int(count),
                    "score": score,
                    "url": f"/brands/{brand}",
                }
            )
            if len(results) >= self._limit(limit, max_limit=50) and not normalized_query:
                break
        return sorted(results, key=lambda item: (-float(item["score"]), item["label"]))[
            : self._limit(limit, max_limit=50)
        ]

    def global_search(self, query: str, limit: int = 8) -> dict[str, Any]:
        """Search across perfumes and brands for the header command bar."""

        normalized_query = normalize_search_text(query)
        if not normalized_query:
            return {"query": query, "results": []}

        results: list[dict[str, Any]] = []
        for item in self.search_perfumes(query=query, limit=limit).get("results", []):
            normalized_name = normalize_search_text(item.get("perfume_name"))
            normalized_brand = normalize_search_text(item.get("brand"))
            score = 58.0
            if normalized_name == normalized_query:
                score = 132.0
            elif normalized_name.startswith(normalized_query):
                score = 108.0
            elif normalized_query in normalized_name:
                score = 86.0
            elif normalized_brand == normalized_query:
                score = 62.0
            elif normalized_query in normalized_brand:
                score = 48.0
            results.append(
                {
                    "type": "perfume",
                    "label": item.get("perfume_name", ""),
                    "subtitle": item.get("brand", ""),
                    "perfume_id": item.get("perfume_id", ""),
                    "brand": item.get("brand", ""),
                    "score": score,
                    "url": f"/perfumes/{item.get('perfume_id', '')}",
                }
            )

        results.extend(self.brand_suggestions(query=query, limit=limit))
        ranked = sorted(
            [item for item in results if item.get("label")],
            key=lambda item: (-float(item.get("score", 0)), item.get("type") != "brand", item["label"]),
        )
        return {"query": query, "results": ranked[: self._limit(limit, max_limit=25)]}

    def brand_perfumes(self, brand: str, limit: int = 24) -> dict[str, Any]:
        """Return perfumes for one brand using the current catalog index."""

        df = self._filtered_frame(brand=brand)
        ranked = df.sort_values(
            ["rating_count_num", "rating_value_num"],
            ascending=[False, False],
        ).index[: self._limit(limit)]
        return {
            "brand": clean_title(brand),
            "results": self._records_from_indices(ranked, include_scores=False),
            "count": int(len(ranked)),
        }

    def price_comparison(self, perfume_id: str) -> dict[str, Any]:
        """Return local-first retailer price offers for a perfume."""

        idx = self.id_to_index.get(str(perfume_id))
        if idx is None:
            raise KeyError(f"Perfume not found: {perfume_id}")
        perfume = self._record_from_index(idx)
        return self.price_service.offers_for_perfume(
            str(perfume_id),
            perfume_name=str(perfume.get("perfume_name") or ""),
            brand=str(perfume.get("brand") or ""),
        )

    def articles(self) -> dict[str, Any]:
        """Return mock-ready editorial articles."""

        return self.article_service.list_articles()

    def article(self, slug: str) -> dict[str, Any]:
        """Return one mock-ready editorial article."""

        return self.article_service.get_article(slug)

    def embedding_space(self, perfume_id: str) -> dict[str, Any]:
        """Return projected note vectors and a composed perfume vector for visualization."""

        idx = self.id_to_index.get(str(perfume_id))
        if idx is None:
            raise KeyError(f"Perfume not found: {perfume_id}")
        if self.note_embeddings is None:
            raise RuntimeError("Note embeddings are unavailable for this data source.")

        projection = self._projection_model()
        perfume = self._record_from_index(idx)
        note_vectors, combined_vector, total_weight = self._project_perfume_notes(perfume, projection)
        if not note_vectors:
            raise RuntimeError("No note embeddings are available for this perfume.")

        combined_coordinates = projection.project(combined_vector)[0]
        model_coordinates = None
        if self.perfume_embeddings is not None:
            model_coordinates = projection.project(self.perfume_embeddings[idx])[0]

        return {
            "perfume": {
                "perfume_id": perfume["perfume_id"],
                "perfume_name": perfume["perfume_name"],
                "brand": perfume["brand"],
            },
            "projection": {
                **projection.metadata(),
                "source": str(self.data_source.path),
                "note_count": int(len(self.note_metadata)),
            },
            "combination": {
                "method": "weighted_sum_note_embeddings",
                "description": "Projected weighted sum of the perfume note embeddings.",
                "layer_weights": {key: float(value) for key, value in LAYER_WEIGHTS.items()},
                "total_weight": round(float(total_weight), 6),
            },
            "notes": note_vectors,
            "perfume_vector": {
                "label": "Perfume embedding",
                "coordinates": as_coordinate(combined_coordinates),
                "source": "weighted_sum_note_embeddings",
                "note_count": len(note_vectors),
                "norm": round(float(np.linalg.norm(combined_vector)), 6),
            },
            "model_perfume_vector": (
                {
                    "label": "Exported model perfume vector",
                    "coordinates": as_coordinate(model_coordinates),
                    "source": "perfume_embeddings.npy",
                    "norm": round(float(np.linalg.norm(self.perfume_embeddings[idx])), 6),
                }
                if model_coordinates is not None and self.perfume_embeddings is not None
                else None
            ),
            "legend": ["Citrus", "Floral", "Woody", "Gourmand", "Musk", "Aquatic", "Aromatic", "Spicy"],
        }

    def note_embedding_space(self, query: str, limit: int = 8) -> dict[str, Any]:
        """Return PCA-projected vectors for selected notes only."""

        if self.note_embeddings is None:
            raise RuntimeError("Note embeddings are unavailable for this data source.")

        projection = self._projection_model()
        selected_notes = self._positive_note_terms(query)[: self._limit(limit, max_limit=16)]
        note_vectors: list[dict[str, Any]] = []
        missing: list[str] = []
        seen: set[str] = set()

        for normalized in selected_notes:
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            note_idx = self._note_embedding_index(normalized)
            if note_idx is None:
                missing.append(normalized)
                continue

            vector = self.note_embeddings[note_idx].astype(np.float32)
            coordinates = projection.project(vector)[0]
            row = self.note_metadata.iloc[note_idx] if note_idx < len(self.note_metadata) else {}
            note_label = clean_title(row.get("note")) if hasattr(row, "get") else clean_title(normalized)
            note_vectors.append(
                {
                    "note": note_label or clean_title(normalized),
                    "normalized_note": normalized,
                    "family": self._note_family(normalized),
                    "layers": ["Selected"],
                    "weight": 1.0,
                    "frequency": clean_int(row.get("frequency")) if hasattr(row, "get") else 0,
                    "coordinates": as_coordinate(coordinates),
                    "norm": round(float(np.linalg.norm(vector)), 6),
                }
            )

        if not note_vectors:
            raise RuntimeError("No note embeddings are available for the selected notes.")

        return {
            "selection": {
                "query": query,
                "notes": [item["note"] for item in note_vectors],
                "missing_notes": sorted({clean_title(note) for note in missing if note}),
            },
            "projection": {
                **projection.metadata(),
                "source": str(self.data_source.path),
                "note_count": int(len(self.note_metadata)),
            },
            "notes": note_vectors,
            "legend": ["Citrus", "Floral", "Woody", "Gourmand", "Musk", "Aquatic", "Aromatic", "Spicy"],
        }

    def search_perfumes(
        self,
        query: str = "",
        limit: int = 12,
        note: str = "",
        accord: str = "",
        brand: str = "",
    ) -> dict[str, Any]:
        """Search perfumes by name/brand and optional metadata filters."""

        df = self._filtered_frame(note=note, accord=accord, brand=brand)
        normalized_query = normalize_search_text(query)

        if normalized_query:
            tokens = [token for token in normalized_query.split(" ") if token]
            scores = pd.Series(0.0, index=df.index)
            names = df.loc[df.index, "name_search"]
            brands = df.loc[df.index, "brand_search"]

            exact_name = names == normalized_query
            contains_name = names.str.contains(re.escape(normalized_query), regex=True)
            contains_brand = brands.str.contains(re.escape(normalized_query), regex=True)
            scores += exact_name.astype(float) * 120.0
            scores += contains_name.astype(float) * 55.0
            scores += contains_brand.astype(float) * 20.0
            for idx, token in enumerate(tokens):
                token_pattern = re.escape(token)
                token_weight = 16.0 if idx == 0 else 8.0
                scores += names.str.contains(token_pattern, regex=True).astype(float) * token_weight
                scores += brands.str.contains(token_pattern, regex=True).astype(float) * 4.0

            scores += self._quality_bonus(df)
            matched = df.loc[scores > 0].copy()
            if matched.empty:
                return {"query": query, "results": [], "count": 0}
            ranked = scores.loc[matched.index].sort_values(ascending=False).index[: self._limit(limit)]
        else:
            ranked = df.sort_values(
                ["rating_count_num", "rating_value_num"],
                ascending=[False, False],
            ).index[: self._limit(limit)]

        return {
            "query": query,
            "results": self._records_from_indices(ranked, include_scores=False),
            "count": int(len(ranked)),
        }

    def get_perfume(self, perfume_id: str) -> dict[str, Any]:
        """Return one perfume record."""

        idx = self.id_to_index.get(str(perfume_id))
        if idx is None:
            raise KeyError(f"Perfume not found: {perfume_id}")
        return self._record_from_index(idx)

    def find_similar(
        self,
        perfume_id: str,
        k: int = 10,
        note: str = "",
        boost_notes: str = "",
        note_weight: float = 0.42,
        accord: str = "",
        brand: str = "",
    ) -> dict[str, Any]:
        """Find perfumes nearest to a selected perfume."""

        idx = self.id_to_index.get(str(perfume_id))
        if idx is None:
            raise KeyError(f"Perfume not found: {perfume_id}")

        boosted_terms = self._positive_note_terms(boost_notes)
        missing_terms: list[str] = []
        if self.perfume_embeddings is not None:
            query_vector = self.perfume_embeddings[idx]
            if boosted_terms and self.note_embeddings is not None:
                note_vectors: list[np.ndarray] = []
                for term in boosted_terms:
                    note_idx = self._note_embedding_index(term)
                    if note_idx is None:
                        missing_terms.append(term)
                        continue
                    note_vectors.append(self.note_embeddings[note_idx].astype(np.float32))
                if note_vectors:
                    mean_note = np.mean(np.vstack(note_vectors), axis=0).astype(np.float32)
                    query_vector = query_vector + float(note_weight) * mean_note
            scores = cosine_similarity(query_vector, self.perfume_embeddings)
        else:
            scores = self._jaccard_scores(idx)
            if boosted_terms:
                note_scores = self._note_text_scores(boosted_terms, [])
                max_score = float(np.max(note_scores)) if len(note_scores) else 0.0
                if max_score > 1e-9:
                    note_scores = note_scores / max_score
                    blend = min(max(float(note_weight), 0.0), 1.0) * 0.55
                    scores = scores * (1.0 - blend) + note_scores * blend

        scores = np.asarray(scores, dtype=np.float32)
        scores[idx] = -np.inf
        ranked = self._rank_filtered_scores(scores, k, note=note, accord=accord, brand=brand)
        return {
            "selected": self._record_from_index(idx),
            "augmentation": {
                "notes": [clean_title(term) for term in boosted_terms],
                "missing_notes": sorted(set(missing_terms)),
                "note_weight": round(float(note_weight), 3),
                "mode": "embedding_blend" if boosted_terms and self.perfume_embeddings is not None else "base_similarity",
            },
            "results": self._records_from_indices(ranked, scores=scores),
        }

    def search_by_note(
        self,
        query: str,
        k: int = 12,
        filter_note: str = "",
        accord: str = "",
        brand: str = "",
    ) -> dict[str, Any]:
        """Search perfumes by a note or simple note algebra."""

        positives, negatives = parse_note_query(query)
        normalized_query = normalize_note(query)
        missing: list[str] = []

        if self.note_embeddings is not None and self.perfume_embeddings is not None:
            query_vector = np.zeros(self.note_embeddings.shape[1], dtype=np.float32)
            for note in positives or [normalized_query]:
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

            if np.linalg.norm(query_vector) > 1e-12:
                scores = cosine_similarity(query_vector, self.perfume_embeddings)
                ranked = self._rank_filtered_scores(
                    scores,
                    k,
                    note=filter_note,
                    accord=accord,
                    brand=brand,
                )
                return {
                    "query": query,
                    "positive_notes": positives,
                    "negative_notes": negatives,
                    "missing_notes": sorted(set(missing)),
                    "results": self._records_from_indices(ranked, scores=scores),
                }

        scores = self._note_text_scores(positives or [normalized_query], negatives)
        ranked = self._rank_filtered_scores(scores, k, note=filter_note, accord=accord, brand=brand)
        return {
            "query": query,
            "positive_notes": positives,
            "negative_notes": negatives,
            "missing_notes": sorted(set(missing)),
            "results": self._records_from_indices(ranked, scores=scores),
        }

    def similar_notes(self, query: str, k: int = 10) -> dict[str, Any]:
        """Return note suggestions nearest to or matching a query note."""

        normalized = normalize_note(query)
        if self.note_embeddings is not None and normalized in self.note_lookup:
            idx = self.note_lookup[normalized]
            scores = cosine_similarity(self.note_embeddings[idx], self.note_embeddings)
            scores[idx] = -np.inf
            unk_idx = self.note_lookup.get(UNK_TOKEN)
            if unk_idx is not None:
                scores[unk_idx] = -np.inf
            ranked = top_indices(scores, k)
            results = []
            for rank, note_idx in enumerate(ranked, start=1):
                row = self.note_metadata.iloc[int(note_idx)]
                results.append(
                    {
                        "rank": rank,
                        "note_id": int(row.get("note_id", note_idx)),
                        "note": clean_value(row.get("note")),
                        "frequency": clean_int(row.get("frequency")),
                        "score": clean_float(scores[int(note_idx)], digits=4),
                    }
                )
            return {"query": query, "selected_note": query, "results": results}

        suggestions = self.note_suggestions(query, limit=k)
        return {"query": query, "selected_note": query, "results": suggestions}

    def perfume_suggestions(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Autocomplete perfume names and brands."""

        result = self.search_perfumes(query=query, limit=limit)
        return [
            {
                "perfume_id": item["perfume_id"],
                "perfume_name": item["perfume_name"],
                "brand": item["brand"],
                "year": item["year"],
            }
            for item in result["results"]
        ]

    def note_suggestions(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Autocomplete notes."""

        normalized = normalize_note(query)
        rows = self.note_metadata.copy()
        if normalized:
            normalized_notes = rows["note"].fillna("").astype(str).apply(normalize_note)
            starts = normalized_notes.str.startswith(normalized)
            contains = normalized_notes.str.contains(re.escape(normalized), regex=True)
            rows = rows.loc[starts | contains].copy()
            rows["_starts"] = starts.loc[starts | contains].to_numpy()
            rows = rows.sort_values(["_starts", "frequency"], ascending=[False, False])
        else:
            rows = rows.sort_values("frequency", ascending=False)

        suggestions: list[dict[str, Any]] = []
        for _, row in rows.head(self._limit(limit, max_limit=25)).iterrows():
            suggestions.append(
                {
                    "note_id": int(row.get("note_id", len(suggestions))),
                    "note": clean_value(row.get("note")),
                    "frequency": clean_int(row.get("frequency")),
                }
            )
        return suggestions

    def _load(self) -> None:
        embeddings_dir = self._resolve_embeddings_dir()
        if embeddings_dir:
            self._load_embeddings(embeddings_dir)
            self.data_source = DataSource("embeddings", embeddings_dir)
        else:
            self._load_dataset_fallback()
            self.data_source = DataSource(
                "fallback",
                self.data_path,
                "No complete embedding export found; using local note-set similarity.",
            )

        self._prepare_metadata()
        self._load_image_manifest()

    def _resolve_embeddings_dir(self) -> Path | None:
        env_dir = os.environ.get("OLFACTORY2VEC_EMBEDDINGS_DIR")
        preferred = [
            Path(env_dir) if env_dir else None,
            self.explicit_embeddings_dir,
            self.project_root / "outputs" / "experiments" / "best" / "embeddings",
            DEFAULT_EMBEDDINGS_DIR,
            self.project_root
            / "outputs"
            / "experiments"
            / "contextual_transport_v2_fullsignal"
            / "embeddings",
        ]
        for path in preferred:
            if path and is_complete_embeddings_dir(path):
                return path

        experiments = [
            path
            for path in (self.project_root / "outputs" / "experiments").glob("*/embeddings")
            if is_complete_embeddings_dir(path) and not _is_debug_experiment(path)
        ]
        if experiments:
            return max(experiments, key=lambda path: path.stat().st_mtime)

        old_default = self.project_root / "outputs" / "old" / "embeddings"
        return old_default if is_complete_embeddings_dir(old_default) else None

    def _load_embeddings(self, embeddings_dir: Path) -> None:
        artifacts = load_vector_artifacts(embeddings_dir)
        self.perfume_embeddings = artifacts.perfume_embeddings
        self.note_embeddings = artifacts.note_embeddings
        self.perfume_metadata = artifacts.perfume_metadata
        self.note_metadata = artifacts.note_metadata

    def _load_dataset_fallback(self) -> None:
        self.perfume_metadata = load_perfume_csv(self.data_path)

    def _prepare_metadata(self) -> None:
        df = self.perfume_metadata.copy().reset_index(drop=True)
        if "perfume_id" not in df.columns:
            df.insert(0, "perfume_id", [f"p_{idx}" for idx in range(len(df))])
        if "accords" not in df.columns:
            df["accords"] = df.apply(lambda row: join_terms(row.get(col) for col in ACCORD_COLUMNS), axis=1)
        for column in ("perfume_name", "brand", "gender", "year", "url", *NOTE_COLUMNS, "accords"):
            if column not in df.columns:
                df[column] = ""

        df["perfume_id"] = df["perfume_id"].fillna("").astype(str)
        df["perfume_name"] = df["perfume_name"].fillna("").astype(str)
        df["brand"] = df["brand"].fillna("").astype(str)
        df["rating_value_num"] = pd.to_numeric(df.get("rating_value"), errors="coerce").fillna(0.0)
        df["rating_count_num"] = pd.to_numeric(df.get("rating_count"), errors="coerce").fillna(0.0)
        df["name_search"] = df["perfume_name"].apply(normalize_search_text)
        df["brand_search"] = df["brand"].apply(normalize_search_text)
        df["note_search"] = df.apply(lambda row: normalize_search_text(join_terms(row.get(col) for col in NOTE_COLUMNS)), axis=1)
        df["accord_search"] = df["accords"].apply(normalize_search_text)
        df["note_terms"] = df.apply(lambda row: terms_from_row(row, NOTE_COLUMNS), axis=1)
        df["accord_terms"] = df["accords"].apply(split_terms)

        self.perfume_metadata = df
        self.id_to_index = {str(row["perfume_id"]): int(idx) for idx, row in df.iterrows()}
        self.note_sets = [set(row) for row in df["note_terms"]]

        if self.note_metadata.empty:
            self.note_metadata = self._build_note_metadata_from_perfumes()
        else:
            self.note_metadata["note"] = self.note_metadata["note"].fillna("").astype(str)
            self.note_metadata["frequency"] = pd.to_numeric(
                self.note_metadata.get("frequency"),
                errors="coerce",
            ).fillna(0).astype(int)
        self.note_lookup = {
            normalize_note(row["note"]): int(row.get("note_id", idx))
            for idx, row in self.note_metadata.iterrows()
        }

    def _load_image_manifest(self) -> None:
        """Load local perfume image metadata if the asset pipeline has run."""

        try:
            # Image downloads and parsing belong to the optional assets extra.
            from olfactory2vec.assets.perfume_images import read_manifest

            manifest = read_manifest(self.image_assets_dir)
        except Exception:
            manifest = pd.DataFrame()
        self.image_manifest = manifest
        self.image_by_perfume_id = {}
        if manifest.empty:
            return

        for _, row in manifest.iterrows():
            if str(row.get("status") or "") != "ok":
                continue
            perfume_id = clean_value(row.get("perfume_id"))
            if not perfume_id:
                continue
            image_url = self._public_image_url(row.get("image_path"))
            thumbnail_url = self._public_image_url(row.get("thumbnail_path"))
            if not image_url or not thumbnail_url:
                continue
            self.image_by_perfume_id[perfume_id] = {
                "image_url": image_url,
                "thumbnail_url": thumbnail_url,
                "image_source": clean_value(row.get("source_domain")) or clean_value(row.get("provider")),
                "image_attribution": self._image_attribution(row),
            }

    def _public_image_url(self, path_value: Any) -> str:
        raw = clean_value(path_value)
        if not raw:
            return ""
        path = Path(raw)
        if path.is_absolute():
            try:
                path = path.relative_to(self.image_assets_dir)
            except ValueError:
                return ""
        parts = path.parts
        prefix = ("data", "assets", "perfume_images")
        if len(parts) >= len(prefix) and parts[: len(prefix)] == prefix:
            path = Path(*parts[len(prefix) :])
        if path.is_absolute() or ".." in path.parts:
            return ""
        candidate = self.image_assets_dir / path
        if not candidate.exists():
            return ""
        return f"/static/perfume_images/{path.as_posix()}"

    def _image_attribution(self, row: pd.Series) -> str:
        author = clean_value(row.get("author"))
        license_name = clean_value(row.get("license"))
        source = clean_value(row.get("source_domain"))
        parts = [part for part in (author, license_name, source) if part]
        return " / ".join(parts)

    def _build_note_metadata_from_perfumes(self) -> pd.DataFrame:
        counts: dict[str, int] = {}
        for terms in self.note_sets:
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
        rows = [
            {"note_id": idx, "note": note, "frequency": count}
            for idx, (note, count) in enumerate(
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            )
        ]
        return pd.DataFrame(rows)

    def _filtered_frame(self, note: str = "", accord: str = "", brand: str = "") -> pd.DataFrame:
        df = self.perfume_metadata
        mask = pd.Series(True, index=df.index)
        normalized_note = normalize_search_text(note)
        normalized_accord = normalize_search_text(accord)
        normalized_brand = normalize_search_text(brand)
        if normalized_note:
            mask &= df["note_search"].str.contains(re.escape(normalized_note), regex=True)
        if normalized_accord:
            mask &= df["accord_search"].str.contains(re.escape(normalized_accord), regex=True)
        if normalized_brand:
            mask &= df["brand_search"].str.contains(re.escape(normalized_brand), regex=True)
        return df.loc[mask]

    def _rank_filtered_scores(
        self,
        scores: np.ndarray,
        k: int,
        note: str = "",
        accord: str = "",
        brand: str = "",
    ) -> np.ndarray:
        df = self._filtered_frame(note=note, accord=accord, brand=brand)
        filtered_scores = np.full_like(scores, -np.inf, dtype=np.float32)
        filtered_scores[df.index.to_numpy(dtype=int)] = scores[df.index.to_numpy(dtype=int)]
        return top_indices(filtered_scores, self._limit(k))

    def _jaccard_scores(self, query_idx: int) -> np.ndarray:
        query_terms = self.note_sets[query_idx]
        scores = np.zeros(len(self.note_sets), dtype=np.float32)
        for idx, terms in enumerate(self.note_sets):
            if not query_terms and not terms:
                scores[idx] = 0.0
                continue
            union = query_terms | terms
            scores[idx] = len(query_terms & terms) / max(len(union), 1)
        return scores

    def _note_text_scores(self, positives: Iterable[str], negatives: Iterable[str]) -> np.ndarray:
        scores = self.note_matcher.scores_for_rows(
            selected_notes=positives,
            note_rows=self.perfume_metadata["note_terms"],
            accord_rows=self.perfume_metadata["accord_terms"],
            negative_notes=negatives,
        )
        scores += self.perfume_metadata["rating_count_num"].to_numpy(dtype=np.float32) / 100000.0
        return scores

    def _positive_note_terms(self, query: str) -> list[str]:
        normalized_query = str(query or "").replace(",", " + ")
        positives, _ = parse_note_query(normalized_query)
        terms = positives or ([normalize_note(normalized_query)] if normalize_note(normalized_query) else [])
        unique_terms: list[str] = []
        for term in terms:
            if term and term not in unique_terms:
                unique_terms.append(term)
        return unique_terms

    def _projection_model(self) -> PCAProjection:
        if self.note_embeddings is None:
            raise RuntimeError("Note embeddings are unavailable.")
        if self._note_projection is None:
            valid_indices = [
                int(idx)
                for idx, row in self.note_metadata.iterrows()
                if normalize_note(row.get("note")) != normalize_note(UNK_TOKEN)
                and int(idx) < len(self.note_embeddings)
            ]
            if len(valid_indices) < 3:
                valid_indices = list(range(len(self.note_embeddings)))
            vectors = self.note_embeddings[np.asarray(valid_indices, dtype=int)]
            self._note_projection = PCAProjection.fit(vectors, dimensions=3)
        return self._note_projection

    def _project_perfume_notes(
        self,
        perfume: dict[str, Any],
        projection: PCAProjection,
    ) -> tuple[list[dict[str, Any]], np.ndarray, float]:
        if self.note_embeddings is None:
            raise RuntimeError("Note embeddings are unavailable.")

        entries: dict[str, dict[str, Any]] = {}
        combined = np.zeros(self.note_embeddings.shape[1], dtype=np.float32)
        total_weight = 0.0
        layers = (
            ("top", "Top", perfume.get("top_notes") or []),
            ("heart", "Heart", perfume.get("heart_notes") or []),
            ("base", "Base", perfume.get("base_notes") or []),
        )

        for layer_key, layer_label, notes in layers:
            weight = float(LAYER_WEIGHTS.get(layer_key, 1.0))
            for note in notes:
                normalized = normalize_note(note)
                note_idx = self._note_embedding_index(normalized)
                if note_idx is None:
                    continue
                vector = self.note_embeddings[note_idx].astype(np.float32)
                combined += vector * weight
                total_weight += weight

                if normalized not in entries:
                    coordinates = projection.project(vector)[0]
                    row = self.note_metadata.iloc[note_idx] if note_idx < len(self.note_metadata) else {}
                    entries[normalized] = {
                        "note": clean_title(note),
                        "normalized_note": normalized,
                        "family": self._note_family(normalized),
                        "layers": [],
                        "weight": 0.0,
                        "frequency": clean_int(row.get("frequency")) if hasattr(row, "get") else 0,
                        "coordinates": as_coordinate(coordinates),
                        "norm": round(float(np.linalg.norm(vector)), 6),
                    }
                entries[normalized]["layers"].append(layer_label)
                entries[normalized]["weight"] = round(
                    float(entries[normalized]["weight"]) + weight,
                    6,
                )

        if total_weight <= 1e-12:
            return [], combined, total_weight
        return list(entries.values()), combined, total_weight

    def _note_embedding_index(self, normalized_note: str) -> int | None:
        if self.note_embeddings is None:
            return None
        note_idx = self.note_lookup.get(normalized_note)
        if note_idx is not None and 0 <= int(note_idx) < len(self.note_embeddings):
            return int(note_idx)

        normalized_notes = self.note_metadata["note"].fillna("").astype(str).apply(normalize_note)
        matches = self.note_metadata.index[normalized_notes == normalized_note].tolist()
        if not matches:
            return None
        idx = int(matches[0])
        return idx if 0 <= idx < len(self.note_embeddings) else None

    def _note_family(self, normalized_note: str) -> str:
        family = self.note_matcher.family_by_note.get(normalized_note)
        if family:
            return _public_family_name(family)

        for canonical, aliases in self.note_matcher.synonyms.items():
            if normalized_note in aliases:
                family = self.note_matcher.family_by_note.get(canonical)
                if family:
                    return _public_family_name(family)

        if any(term in normalized_note for term in ("lemon", "bergamot", "orange", "mandarin", "citrus", "grapefruit", "lime")):
            return "Citrus"
        if any(term in normalized_note for term in ("rose", "jasmine", "iris", "violet", "flower", "blossom")):
            return "Floral"
        if any(term in normalized_note for term in ("cedar", "sandal", "wood", "oud", "agarwood", "patchouli", "vetiver")):
            return "Woody"
        if any(term in normalized_note for term in ("vanilla", "tonka", "caramel", "honey", "almond", "chocolate", "praline")):
            return "Gourmand"
        if "musk" in normalized_note:
            return "Musk"
        if any(term in normalized_note for term in ("aqua", "aquatic", "marine", "water", "sea", "ozonic")):
            return "Aquatic"
        if any(term in normalized_note for term in ("lavender", "mint", "basil", "sage", "rosemary", "aromatic", "herbal")):
            return "Aromatic"
        if any(term in normalized_note for term in ("pepper", "cinnamon", "cardamom", "saffron", "clove", "spice")):
            return "Spicy"
        return "Other"

    def _records_from_indices(
        self,
        indices: Iterable[int],
        scores: np.ndarray | None = None,
        include_scores: bool = True,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for rank, idx in enumerate(indices, start=1):
            record = self._record_from_index(int(idx))
            record["rank"] = rank
            if include_scores and scores is not None:
                score = float(scores[int(idx)])
                record["similarity"] = clean_float(score, digits=4)
                record["distance"] = clean_float(1.0 - score, digits=4)
            records.append(record)
        return records

    def _record_from_index(self, idx: int) -> dict[str, Any]:
        row = self.perfume_metadata.iloc[int(idx)]
        top_notes = split_terms(row.get("top_notes"))
        heart_notes = split_terms(row.get("heart_notes"))
        base_notes = split_terms(row.get("base_notes"))
        accords = split_terms(row.get("accords"))
        note_preview = (top_notes + heart_notes + base_notes)[:5]
        record = {
            "perfume_id": clean_value(row.get("perfume_id")),
            "perfume_name": clean_title(row.get("perfume_name")),
            "brand": clean_title(row.get("brand")),
            "gender": clean_value(row.get("gender")),
            "year": clean_year(row.get("year")),
            "rating_value": clean_float(row.get("rating_value_num"), digits=2),
            "rating_count": clean_int(row.get("rating_count_num")),
            "top_notes": top_notes,
            "heart_notes": heart_notes,
            "base_notes": base_notes,
            "accords": accords,
            "note_preview": note_preview,
            "url": clean_value(row.get("url")),
        }
        record.update(
            self.image_by_perfume_id.get(
                record["perfume_id"],
                {
                    "image_url": "",
                    "thumbnail_url": "",
                    "image_source": "",
                    "image_attribution": "",
                },
            )
        )
        return record

    def _top_terms_from_columns(self, columns: Iterable[str], limit: int) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for _, row in self.perfume_metadata.iterrows():
            for column in columns:
                for term in split_terms(row.get(column)):
                    counts[term] = counts.get(term, 0) + 1
        return [
            {"value": term, "count": count}
            for term, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
        ]

    def _top_terms_from_column(self, column: str, limit: int) -> list[dict[str, Any]]:
        counts = (
            self.perfume_metadata[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .value_counts()
            .head(limit)
        )
        return [{"value": clean_title(value), "count": int(count)} for value, count in counts.items()]

    def _quality_bonus(self, df: pd.DataFrame) -> pd.Series:
        popularity = np.log1p(df["rating_count_num"])
        max_popularity = float(popularity.max()) if len(popularity) else 0.0
        if max_popularity > 0:
            popularity = popularity / max_popularity
        rating = np.clip(df["rating_value_num"] / 5.0, 0.0, 1.0)
        return 1.2 * popularity + 0.8 * rating

    @staticmethod
    def _limit(value: int, max_limit: int = 50) -> int:
        return max(1, min(int(value), max_limit))
