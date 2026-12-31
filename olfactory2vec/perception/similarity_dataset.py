"""Canonical community-similarity dataset construction.

This module turns local ``reminds_me`` exports into a resolved edge table plus
an unresolved-mention table. It keeps the raw evidence separate from derived
positive-pair semantics so training can be audited.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olfactory2vec.similarity import PerfumeResolver, confidence_weight, empirical_similarity


@dataclass(frozen=True)
class SimilarityDataset:
    """Resolved weighted edges and unresolved local community mentions."""

    edges: pd.DataFrame
    positives: pd.DataFrame
    unresolved: pd.DataFrame
    stats: dict[str, int | float]


def build_similarity_dataset(
    df: pd.DataFrame,
    reminds_me_path: str | Path | None,
    min_total_votes: float = 1.0,
    wilson_z: float = 1.64,
    similarity_formula: str = "wilson",
    confidence_formula: str = "log",
    confidence_tau: float = 10.0,
    positive_threshold: float = 0.5,
    reciprocal_bonus: float = 0.20,
    co_mention_bonus: float = 0.10,
    duplicate_bonus: float = 0.15,
) -> SimilarityDataset:
    """Build resolved edge, positive-pair, and unresolved mention tables."""

    if reminds_me_path is None:
        empty = pd.DataFrame()
        return SimilarityDataset(empty, empty, empty, _stats(empty, empty, empty))

    raw = _read_raw(Path(reminds_me_path))
    resolver = PerfumeResolver(df)
    mentions = _extract_mentions(raw)
    resolved_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []

    for mention in mentions:
        source_idx = resolver.resolve(
            mention.get("source_id"),
            mention.get("source_name"),
            mention.get("source_brand"),
        )
        target_idx = resolver.resolve(
            mention.get("target_id"),
            mention.get("target_name"),
            mention.get("target_brand"),
        )
        if source_idx is None or target_idx is None or source_idx == target_idx:
            unresolved_rows.append(
                {
                    **mention,
                    "resolution_failure": "source" if source_idx is None else "target",
                    "source_resolved": source_idx is not None,
                    "target_resolved": target_idx is not None,
                }
            )
            continue

        votes_for = _safe_float(mention.get("votes_for"), 1.0)
        votes_no = _safe_float(mention.get("votes_no"), 0.0)
        total = votes_for + votes_no
        if total < float(min_total_votes):
            continue
        score = empirical_similarity(
            votes_for,
            total,
            formula=similarity_formula,
            wilson_z=wilson_z,
            confidence_tau=confidence_tau,
        )
        conf = confidence_weight(total, formula=confidence_formula, confidence_tau=confidence_tau)
        rank = mention.get("rank_if_available")
        rank_weight = 1.0 / np.log2(float(rank) + 2.0) if rank not in (None, "") else 1.0
        resolved_rows.append(
            {
                "source_idx": int(source_idx),
                "target_idx": int(target_idx),
                "source_perfume_id": str(df.iloc[int(source_idx)].get("perfume_id", "")),
                "target_perfume_id": str(df.iloc[int(target_idx)].get("perfume_id", "")),
                "source_id": str(df.iloc[int(source_idx)].get("perfume_id", "")),
                "target_id": str(df.iloc[int(target_idx)].get("perfume_id", "")),
                "source_name": str(df.iloc[int(source_idx)].get("perfume_name", "")),
                "source_brand": str(df.iloc[int(source_idx)].get("brand", "")),
                "target_name": str(df.iloc[int(target_idx)].get("perfume_name", "")),
                "target_brand": str(df.iloc[int(target_idx)].get("brand", "")),
                "votes_for": float(votes_for),
                "votes_no": float(votes_no),
                "total_votes": float(total),
                "wilson_score": float(score),
                "empirical_similarity": float(score),
                "empirical_distance": float(1.0 - score),
                "edge_weight": float(conf * rank_weight),
                "weight": float(score * conf * rank_weight),
                "rank_if_available": int(rank) if rank not in (None, "") else pd.NA,
                "evidence_source": str(mention.get("evidence_source", "reminds_me")),
                "confidence_score": float(conf),
                "raw_source_id": mention.get("source_id", ""),
                "raw_target_id": mention.get("target_id", ""),
            }
        )

    edges = pd.DataFrame(resolved_rows)
    unresolved = pd.DataFrame(unresolved_rows)
    if not edges.empty:
        edges = _dedupe_edges(edges)
    positives = build_positive_pairs(
        df= df,
        edges=edges,
        positive_threshold=positive_threshold,
        reciprocal_bonus=reciprocal_bonus,
        co_mention_bonus=co_mention_bonus,
        duplicate_bonus=duplicate_bonus,
    )
    return SimilarityDataset(edges, positives, unresolved, _stats(edges, positives, unresolved))


def build_positive_pairs(
    df: pd.DataFrame,
    edges: pd.DataFrame,
    positive_threshold: float = 0.5,
    reciprocal_bonus: float = 0.20,
    co_mention_bonus: float = 0.10,
    duplicate_bonus: float = 0.15,
) -> pd.DataFrame:
    """Derive carefully weighted positive pairs from resolved evidence."""

    if edges.empty:
        return pd.DataFrame()
    positives = edges.loc[edges["wilson_score"] >= float(positive_threshold)].copy()
    if positives.empty:
        positives = edges.sort_values("weight", ascending=False).head(max(1, min(100, len(edges)))).copy()
    positives["positive_type"] = "direct_reminds_me"
    positives["positive_weight"] = positives["weight"].astype(float)

    pair_index = {
        (int(row.source_idx), int(row.target_idx)): idx
        for idx, row in enumerate(positives.itertuples(index=False))
    }
    rows = [dict(row._asdict()) for row in positives.itertuples(index=False)]

    # Reciprocal links get a small confidence lift. This is not same-brand logic.
    direct_pairs = set((int(row.source_idx), int(row.target_idx)) for row in edges.itertuples(index=False))
    for row in edges.itertuples(index=False):
        src, tgt = int(row.source_idx), int(row.target_idx)
        if (tgt, src) not in direct_pairs:
            continue
        key = (src, tgt)
        if key in pair_index:
            rows[pair_index[key]]["positive_type"] = "reciprocal_reminds_me"
            rows[pair_index[key]]["positive_weight"] = float(rows[pair_index[key]]["positive_weight"]) * (1.0 + reciprocal_bonus)

    # Co-mentioned targets from the same source are weak positives only when both
    # have direct positive evidence from that source.
    for _, group in positives.groupby("source_idx"):
        if len(group) < 2:
            continue
        group = group.sort_values("positive_weight", ascending=False).head(6)
        records = list(group.itertuples(index=False))
        for left_idx, left in enumerate(records):
            for right in records[left_idx + 1 :]:
                for src, tgt in ((int(left.target_idx), int(right.target_idx)), (int(right.target_idx), int(left.target_idx))):
                    if src == tgt or (src, tgt) in pair_index:
                        continue
                    source_row = df.iloc[src]
                    target_row = df.iloc[tgt]
                    base_weight = min(float(left.positive_weight), float(right.positive_weight)) * co_mention_bonus
                    rows.append(
                        {
                            "source_idx": src,
                            "target_idx": tgt,
                            "source_perfume_id": str(source_row.get("perfume_id", "")),
                            "target_perfume_id": str(target_row.get("perfume_id", "")),
                            "source_id": str(source_row.get("perfume_id", "")),
                            "target_id": str(target_row.get("perfume_id", "")),
                            "source_name": str(source_row.get("perfume_name", "")),
                            "source_brand": str(source_row.get("brand", "")),
                            "target_name": str(target_row.get("perfume_name", "")),
                            "target_brand": str(target_row.get("brand", "")),
                            "votes_for": 0.0,
                            "votes_no": 0.0,
                            "total_votes": 0.0,
                            "wilson_score": float(min(left.wilson_score, right.wilson_score)),
                            "empirical_similarity": float(min(left.wilson_score, right.wilson_score)),
                            "empirical_distance": float(1.0 - min(left.wilson_score, right.wilson_score)),
                            "edge_weight": float(base_weight),
                            "weight": float(base_weight),
                            "rank_if_available": pd.NA,
                            "evidence_source": "co_mentioned_reminds_me",
                            "confidence_score": float(base_weight),
                            "raw_source_id": "",
                            "raw_target_id": "",
                            "positive_type": "co_mentioned",
                            "positive_weight": float(base_weight),
                        }
                    )
                    pair_index[(src, tgt)] = len(rows) - 1

    duplicate_pairs = _duplicate_positive_pairs(df, existing=set(pair_index), bonus=duplicate_bonus)
    rows.extend(duplicate_pairs)
    output = pd.DataFrame(rows)
    if not output.empty:
        output = _dedupe_positive_pairs(output)
    return output


def _extract_mentions(raw: pd.DataFrame) -> list[dict[str, Any]]:
    mentions: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        source_id = row.get("perfume_id", row.get("id", row.get("source_id", "")))
        source_name = row.get("perfume_name", row.get("Perfume", row.get("name", "")))
        source_brand = row.get("brand", row.get("Brand", ""))
        nested = row.get("reminds_me", row.get("similar_perfumes", row.get("reminds_me_ids", [])))
        row_votes_for = row.get("reminds_me_for_count", row.get("votes_for", 1.0))
        row_votes_no = row.get("reminds_me_against_count", row.get("votes_no", 0.0))
        for rank, item in enumerate(_parse_nested_items(nested), start=1):
            mentions.append(
                {
                    "source_id": source_id,
                    "source_name": source_name,
                    "source_brand": source_brand,
                    "target_id": item.get("target_id"),
                    "target_name": item.get("target_name"),
                    "target_brand": item.get("target_brand"),
                    "votes_for": item.get("votes_for", row_votes_for),
                    "votes_no": item.get("votes_no", row_votes_no),
                    "rank_if_available": item.get("rank_if_available", rank),
                    "evidence_source": "reminds_me",
                }
            )
    return mentions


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
                parsed = [item.strip() for item in text.split(",") if item.strip()]
    if isinstance(parsed, dict):
        parsed = parsed.get("items", parsed.get("reminds_me", list(parsed.values())))
    if not isinstance(parsed, list):
        parsed = [parsed]

    items: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            items.append(
                {
                    "target_id": item.get("target_id", item.get("perfume_id", item.get("id"))),
                    "target_name": item.get("target_name", item.get("perfume_name", item.get("name", item.get("perfume")))),
                    "target_brand": item.get("target_brand", item.get("brand")),
                    "votes_for": item.get("votes_for", item.get("for_count", item.get("upvotes"))),
                    "votes_no": item.get("votes_no", item.get("against_count", item.get("downvotes"))),
                    "rank_if_available": item.get("rank", item.get("rank_if_available")),
                }
            )
        else:
            items.append({"target_id": item})
    return items


def _duplicate_positive_pairs(
    df: pd.DataFrame,
    existing: set[tuple[int, int]],
    bonus: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not {"perfume_name", "brand"}.issubset(df.columns):
        return rows
    work = df.reset_index().copy()
    work["_name"] = work["perfume_name"].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    work["_brand"] = work["brand"].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    for _, group in work.groupby(["_brand", "_name"], dropna=False):
        if len(group) < 2:
            continue
        indices = group["index"].astype(int).tolist()
        for src in indices:
            for tgt in indices:
                if src == tgt or (src, tgt) in existing:
                    continue
                source_row = df.iloc[src]
                target_row = df.iloc[tgt]
                rows.append(
                    {
                        "source_idx": int(src),
                        "target_idx": int(tgt),
                        "source_perfume_id": str(source_row.get("perfume_id", "")),
                        "target_perfume_id": str(target_row.get("perfume_id", "")),
                        "source_id": str(source_row.get("perfume_id", "")),
                        "target_id": str(target_row.get("perfume_id", "")),
                        "source_name": str(source_row.get("perfume_name", "")),
                        "source_brand": str(source_row.get("brand", "")),
                        "target_name": str(target_row.get("perfume_name", "")),
                        "target_brand": str(target_row.get("brand", "")),
                        "votes_for": 0.0,
                        "votes_no": 0.0,
                        "total_votes": 0.0,
                        "wilson_score": 0.55,
                        "empirical_similarity": 0.55,
                        "empirical_distance": 0.45,
                        "edge_weight": float(bonus),
                        "weight": float(bonus),
                        "rank_if_available": pd.NA,
                        "evidence_source": "exact_duplicate_name_brand",
                        "confidence_score": float(bonus),
                        "raw_source_id": "",
                        "raw_target_id": "",
                        "positive_type": "duplicate_name_brand",
                        "positive_weight": float(bonus),
                    }
                )
    return rows


def _dedupe_edges(edges: pd.DataFrame) -> pd.DataFrame:
    return (
        edges.sort_values(["weight", "confidence_score"], ascending=False)
        .groupby(["source_idx", "target_idx"], as_index=False)
        .agg(
            {
                "source_perfume_id": "first",
                "target_perfume_id": "first",
                "source_id": "first",
                "target_id": "first",
                "source_name": "first",
                "source_brand": "first",
                "target_name": "first",
                "target_brand": "first",
                "votes_for": "sum",
                "votes_no": "sum",
                "total_votes": "sum",
                "wilson_score": "max",
                "empirical_similarity": "max",
                "empirical_distance": "min",
                "edge_weight": "max",
                "weight": "max",
                "rank_if_available": "min",
                "evidence_source": lambda values: "+".join(sorted(set(map(str, values)))),
                "confidence_score": "max",
                "raw_source_id": "first",
                "raw_target_id": "first",
            }
        )
    )


def _dedupe_positive_pairs(positives: pd.DataFrame) -> pd.DataFrame:
    return (
        positives.sort_values(["positive_weight", "wilson_score"], ascending=False)
        .drop_duplicates(["source_idx", "target_idx"], keep="first")
        .reset_index(drop=True)
    )


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".jsonl":
        return pd.read_json(path, lines=True)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252")


def _safe_float(value: object, default: float) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        if isinstance(value, str):
            value = value.replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return default


def _stats(edges: pd.DataFrame, positives: pd.DataFrame, unresolved: pd.DataFrame) -> dict[str, int | float]:
    return {
        "resolved_edges": int(len(edges)),
        "positive_pairs": int(len(positives)),
        "unresolved_mentions": int(len(unresolved)),
        "resolved_sources": int(edges["source_idx"].nunique()) if not edges.empty else 0,
        "resolved_targets": int(edges["target_idx"].nunique()) if not edges.empty else 0,
        "mean_confidence_score": float(edges["confidence_score"].mean()) if not edges.empty else 0.0,
    }
