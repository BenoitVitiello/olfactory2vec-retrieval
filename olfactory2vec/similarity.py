"""User-similarity supervision utilities.

The loader is intentionally local-file only. It accepts a normalized edge table
or a row-wise "reminds me" export and resolves perfume identifiers against the
already loaded perfume DataFrame.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from olfactory2vec.preprocessing import normalize_note


@dataclass(frozen=True)
class UserSimilarityEdge:
    """Resolved empirical similarity edge between two perfumes."""

    source_idx: int
    target_idx: int
    votes_for: float
    votes_no: float
    empirical_similarity: float
    empirical_distance: float
    confidence_weight: float
    source_id: str
    target_id: str


def load_user_similarity_edges(
    df: pd.DataFrame,
    path: str | Path,
    min_total_votes: float = 1.0,
    wilson_z: float = 1.64,
    similarity_formula: str = "wilson",
    confidence_formula: str = "log",
    confidence_tau: float = 10.0,
    max_warnings: int = 25,
) -> list[UserSimilarityEdge]:
    """Load and resolve user "reminds me" edges from a local CSV/JSON/JSONL file."""

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"User-similarity file not found: {input_path}")

    raw = _read_table(input_path)
    if raw.empty:
        return []

    resolver = PerfumeResolver(df)
    long_df = _to_long_edges(raw, resolver=resolver)
    edges: list[UserSimilarityEdge] = []
    unresolved = 0

    for row_idx, row in long_df.iterrows():
        source_idx = resolver.resolve(row.get("source_id"), row.get("source_name"), row.get("source_brand"))
        if source_idx is None:
            unresolved += 1
            if unresolved <= max_warnings:
                print(f"warning: could not resolve similarity edge row {row_idx}", file=sys.stderr)
            continue

        target_idx = resolver.resolve(row.get("target_id"), row.get("target_name"), row.get("target_brand"))
        if target_idx is None or source_idx == target_idx:
            unresolved += 1
            if unresolved <= max_warnings:
                print(f"warning: could not resolve similarity edge row {row_idx}", file=sys.stderr)
            continue

        votes_for = _safe_float(row.get("votes_for"), default=1.0)
        votes_no = _safe_float(row.get("votes_no"), default=0.0)
        total = votes_for + votes_no
        if total < min_total_votes:
            continue

        similarity = empirical_similarity(
            votes_for,
            total,
            formula=similarity_formula,
            wilson_z=wilson_z,
            confidence_tau=confidence_tau,
        )
        distance = 1.0 - similarity
        confidence = confidence_weight(
            total,
            formula=confidence_formula,
            confidence_tau=confidence_tau,
        )
        edges.append(
            UserSimilarityEdge(
                source_idx=int(source_idx),
                target_idx=int(target_idx),
                votes_for=float(votes_for),
                votes_no=float(votes_no),
                empirical_similarity=float(similarity),
                empirical_distance=float(distance),
                confidence_weight=float(confidence),
                source_id=str(df.iloc[int(source_idx)]["perfume_id"]),
                target_id=str(df.iloc[int(target_idx)]["perfume_id"]),
            )
        )

    if unresolved > max_warnings:
        print(
            f"warning: {unresolved - max_warnings} additional similarity edges were not resolved",
            file=sys.stderr,
        )
    return edges


def wilson_lower_bound(positive: float, total: float, z: float = 1.64) -> float:
    """Return a conservative positive-rate estimate in [0, 1]."""

    if total <= 0:
        return 0.0
    phat = max(0.0, min(1.0, positive / total))
    denom = 1.0 + z * z / total
    center = phat + z * z / (2.0 * total)
    margin = z * math.sqrt(phat * (1.0 - phat) / total + z * z / (4.0 * total * total))
    return max(0.0, min(1.0, (center - margin) / denom))


def empirical_similarity(
    positive: float,
    total: float,
    formula: str = "wilson",
    wilson_z: float = 1.64,
    confidence_tau: float = 10.0,
) -> float:
    """Convert user votes to an empirical similarity target in [0, 1].

    ``wilson`` is conservative for sparse votes. ``ratio_confidence`` follows
    the product style often used for "reminds me" votes: the positive ratio is
    damped when only a few users voted.
    """

    if total <= 0:
        return 0.0
    ratio = max(0.0, min(1.0, positive / total))
    normalized = formula.strip().lower().replace("-", "_")
    if normalized == "wilson":
        return wilson_lower_bound(positive, total, z=wilson_z)
    if normalized in {"ratio", "positive_ratio"}:
        return ratio
    if normalized in {"ratio_confidence", "positive_ratio_confidence"}:
        tau = max(float(confidence_tau), 1e-6)
        return ratio * (1.0 - math.exp(-float(total) / tau))
    raise ValueError(
        "similarity_formula must be one of: wilson, ratio, ratio_confidence"
    )


def confidence_weight(
    total: float,
    formula: str = "log",
    confidence_tau: float = 10.0,
) -> float:
    """Return the training weight attached to a voted edge."""

    total = max(float(total), 0.0)
    normalized = formula.strip().lower().replace("-", "_")
    if normalized in {"none", "constant", "flat"}:
        return 1.0
    if normalized in {"log", "log1p"}:
        return math.log1p(total)
    if normalized == "sqrt":
        return math.sqrt(total)
    if normalized in {"bounded", "saturating"}:
        tau = max(float(confidence_tau), 1e-6)
        return 1.0 - math.exp(-total / tau)
    raise ValueError("confidence_formula must be one of: log, sqrt, bounded, none")


class PerfumeResolver:
    """Resolve local or external perfume ids to DataFrame row indices."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.cache: dict[tuple[str, str, str], int | None] = {}
        self.by_id: dict[str, int] = {}
        for idx, row in self.df.iterrows():
            for key in _candidate_ids(row):
                if key and key not in self.by_id:
                    self.by_id[key] = int(idx)
        self.names = self.df["perfume_name"].fillna("").astype(str).map(_normalize_text)
        self.brands = self.df["brand"].fillna("").astype(str).map(_normalize_text)

    def resolve(
        self,
        perfume_id: object = None,
        name: object = None,
        brand: object = None,
    ) -> int | None:
        """Resolve by stable id, Fragrantica numeric id, URL, or approximate name."""

        cache_key = (str(perfume_id), str(name), str(brand))
        if cache_key in self.cache:
            return self.cache[cache_key]

        for key in _candidate_id_values(perfume_id):
            if key in self.by_id:
                self.cache[cache_key] = self.by_id[key]
                return self.by_id[key]

        normalized_name = _normalize_text(name)
        if not normalized_name:
            self.cache[cache_key] = None
            return None
        normalized_brand = _normalize_text(brand)
        tokens = [token for token in normalized_name.split(" ") if token]

        exact = self.names == normalized_name
        contains = self.names.str.contains(normalized_name, regex=False)
        token_match = self.names.map(lambda value: all(token in value for token in tokens))
        mask = exact | contains | token_match
        if normalized_brand:
            brand_mask = self.brands.str.contains(normalized_brand, regex=False)
            if (mask & brand_mask).any():
                mask = mask & brand_mask

        indices = self.df.index[mask].tolist()
        if not indices:
            self.cache[cache_key] = None
            return None

        def score(idx: int) -> tuple[float, float]:
            row_name = self.names.iloc[idx]
            row_brand = self.brands.iloc[idx]
            value = 0.0
            if row_name == normalized_name:
                value += 100.0
            if normalized_name in row_name:
                value += 40.0
            value += 8.0 * sum(token in row_name for token in tokens)
            if normalized_brand and normalized_brand in row_brand:
                value += 25.0
            rating_count = pd.to_numeric(
                pd.Series([self.df.iloc[idx].get("rating_count", 0)]), errors="coerce"
            ).fillna(0).iloc[0]
            return value, float(rating_count)

        resolved = int(max(indices, key=score))
        self.cache[cache_key] = resolved
        return resolved


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252")


def _to_long_edges(raw: pd.DataFrame, resolver: PerfumeResolver | None = None) -> pd.DataFrame:
    columns = {_normalize_column(column): column for column in raw.columns}
    nested_col = _first_existing(
        columns,
        [
            "ce_parfum_me_rappelle",
            "reminds_me",
            "reminds_me_ids",
            "similar_perfumes",
            "similar_perfume_ids",
        ],
    )
    source_id_col = _first_existing(
        columns,
        ["perfume_id", "id_du_parfum", "id", "source_id", "query_id", "perfume_id_a"],
    )
    if nested_col and source_id_col and not _has_target_columns(columns):
        return _expand_nested_edges(
            raw,
            source_id_col=source_id_col,
            nested_col=nested_col,
            resolver=resolver,
        )

    return pd.DataFrame(
        {
            "source_id": _series(raw, columns, ["perfume_id_a", "source_id", "query_id", "id_a"]),
            "target_id": _series(raw, columns, ["perfume_id_b", "target_id", "reminds_me_id", "id_b"]),
            "source_name": _series(raw, columns, ["perfume_a", "perfume_a_name", "source_name"]),
            "target_name": _series(raw, columns, ["perfume_b", "perfume_b_name", "target_name"]),
            "source_brand": _series(raw, columns, ["brand_a", "perfume_a_brand", "source_brand"]),
            "target_brand": _series(raw, columns, ["brand_b", "perfume_b_brand", "target_brand"]),
            "votes_for": _series(
                raw,
                columns,
                ["votes_for", "vote_for_count", "votes_yes", "for_count", "upvotes", "likes"],
                default=raw.get("weight", 1.0),
            ),
            "votes_no": _series(
                raw,
                columns,
                ["votes_no", "vote_no_count", "votes_against", "no_count", "downvotes", "dislikes"],
                default=0.0,
            ),
        }
    )


def _expand_nested_edges(
    raw: pd.DataFrame,
    source_id_col: str,
    nested_col: str,
    resolver: PerfumeResolver | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        source_id = row.get(source_id_col)
        source_name = row.get("perfume_name", row.get("Perfume", row.get("name", "")))
        source_brand = row.get("brand", row.get("Brand", ""))
        if resolver is not None and resolver.resolve(source_id, source_name, source_brand) is None:
            continue
        row_votes_for = _row_first(
            row,
            ["votes_for", "vote_for_count", "votes_yes", "for_count", "upvotes", "likes"],
            default=1.0,
        )
        row_votes_no = _row_first(
            row,
            ["votes_no", "vote_no_count", "votes_against", "no_count", "downvotes", "dislikes"],
            default=0.0,
        )
        for item in _parse_nested_items(row.get(nested_col)):
            rows.append(
                {
                    "source_id": source_id,
                    "target_id": item.get("target_id"),
                    "source_name": source_name,
                    "target_name": item.get("target_name"),
                    "source_brand": source_brand,
                    "target_brand": item.get("target_brand"),
                    "votes_for": _coalesce(item.get("votes_for"), row_votes_for),
                    "votes_no": _coalesce(item.get("votes_no"), row_votes_no),
                }
            )
    return pd.DataFrame(rows)


def _parse_nested_items(value: object) -> list[dict[str, Any]]:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return []
    parsed: Any = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = [item.strip() for item in re.split(r"[,;|]", text) if item.strip()]

    if isinstance(parsed, dict):
        parsed = parsed.get("items", parsed.get("reminds_me", list(parsed.values())))
    if not isinstance(parsed, list):
        parsed = [parsed]

    items: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            items.append(
                {
                    "target_id": _dict_first(
                        item,
                        ["target_id", "perfume_id", "id_du_parfum", "id", "reminds_me_id"],
                    ),
                    "target_name": _dict_first(
                        item,
                        ["target_name", "perfume_name", "name", "perfume"],
                    ),
                    "target_brand": _dict_first(item, ["target_brand", "brand"]),
                    "votes_for": _dict_first(
                        item,
                        ["votes_for", "vote_for_count", "vote_for", "for_count", "upvotes"],
                    ),
                    "votes_no": _dict_first(
                        item,
                        [
                            "votes_no",
                            "vote_no_count",
                            "vote_no",
                            "against_count",
                            "no_count",
                            "downvotes",
                        ],
                    ),
                }
            )
        else:
            items.append({"target_id": item})
    return items


def _candidate_ids(row: pd.Series) -> list[str]:
    values = [row.get("perfume_id"), row.get("url")]
    url_id = _extract_fragrantica_id(row.get("url"))
    if url_id:
        values.append(url_id)
    return [key for value in values for key in _candidate_id_values(value)]


def _candidate_id_values(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    values = {text, text.lower()}
    url_id = _extract_fragrantica_id(text)
    if url_id:
        values.add(url_id)
    return [value for value in values if value]


def _extract_fragrantica_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    match = re.search(r"-(\d+)\.(?:html?|json)(?:$|\?)", str(value))
    return match.group(1) if match else ""


def _has_target_columns(columns: dict[str, str]) -> bool:
    return any(key in columns for key in ("perfume_id_b", "target_id", "reminds_me_id", "id_b"))


def _series(
    raw: pd.DataFrame,
    columns: dict[str, str],
    candidates: list[str],
    default: object = "",
) -> object:
    column = _first_existing(columns, candidates)
    if column:
        return raw[column]
    return default


def _first_existing(columns: dict[str, str], candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return ""


def _row_first(row: pd.Series, candidates: list[str], default: object) -> object:
    columns = {_normalize_column(column): column for column in row.index}
    column = _first_existing(columns, candidates)
    return row.get(column, default) if column else default


def _dict_first(item: dict[str, Any], candidates: list[str]) -> object:
    columns = {_normalize_column(column): column for column in item.keys()}
    column = _first_existing(columns, candidates)
    return item.get(column) if column else None


def _coalesce(value: object, fallback: object) -> object:
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    return value


def _normalize_column(column: object) -> str:
    text = normalize_note(column).replace("+", "plus").replace("-", "_")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _normalize_text(value: object) -> str:
    text = normalize_note(value).replace("_", " ").replace("/", " ")
    return " ".join(text.replace("-", " ").split())


def _safe_float(value: object, default: float) -> float:
    try:
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        if value is None or pd.isna(value):
            return default
        if isinstance(value, str):
            value = value.replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return default
