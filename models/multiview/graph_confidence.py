"""Confidence scoring for local `reminds_me` graph edges."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd


def score_graph_confidence(
    df: pd.DataFrame,
    edges: pd.DataFrame,
    hub_penalty_strength: float = 0.25,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """Return graph edges with bounded confidence scores in [0, 1]."""

    if edges.empty:
        output = edges.copy()
        output["graph_confidence"] = []
        return output

    scored = edges.copy().reset_index(drop=True)
    note_sets = [perfume_note_set(row) for _, row in df.iterrows()]
    accord_sets = [set(str(value) for value in (row.get("accords", []) or []) if str(value)) for _, row in df.iterrows()]
    reciprocal_pairs = edge_pair_set(scored)
    hub_scores = build_hub_scores(scored)
    edge_strengths = normalized_edge_strength(scored)

    rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(scored.itertuples(index=False)):
        source_idx = int(row.source_idx)
        target_idx = int(row.target_idx)
        if not (0 <= source_idx < len(df) and 0 <= target_idx < len(df)):
            confidence = 0.0
            features = empty_feature_payload()
        else:
            source = df.iloc[source_idx]
            target = df.iloc[target_idx]
            reciprocal = (target_idx, source_idx) in reciprocal_pairs
            note_overlap = set_jaccard(note_sets[source_idx], note_sets[target_idx])
            accord_overlap = set_jaccard(accord_sets[source_idx], accord_sets[target_idx])
            same_brand = same_nonempty(source.get("brand", ""), target.get("brand", ""))
            name_sim = name_similarity(source.get("perfume_name", ""), target.get("perfume_name", ""))
            metadata = metadata_compatibility(source, target)
            hub_penalty = float(hub_penalty_strength) * max(
                hub_scores.get(source_idx, 0.0),
                hub_scores.get(target_idx, 0.0),
            )
            flanker_penalty = 0.10 if same_brand and name_sim >= 0.75 and max(note_overlap, accord_overlap) < 0.25 else 0.0
            raw = (
                0.20 * float(edge_strengths[row_idx])
                + 0.20 * float(reciprocal)
                + 0.20 * note_overlap
                + 0.15 * accord_overlap
                + 0.10 * metadata
                + 0.05 * float(same_brand)
                + 0.10 * name_sim
            )
            confidence = calibrate_confidence(raw - hub_penalty - flanker_penalty, temperature=temperature)
            features = {
                "confidence_edge_strength": float(edge_strengths[row_idx]),
                "confidence_reciprocal": bool(reciprocal),
                "confidence_note_overlap": note_overlap,
                "confidence_accord_overlap": accord_overlap,
                "confidence_same_brand": bool(same_brand),
                "confidence_name_similarity": name_sim,
                "confidence_metadata_compatibility": metadata,
                "confidence_hub_penalty": hub_penalty,
                "confidence_flanker_penalty": flanker_penalty,
            }
        rows.append({"graph_confidence": confidence, **features})

    feature_frame = pd.DataFrame(rows)
    return pd.concat([scored, feature_frame], axis=1)


def apply_confidence_to_edges(
    scored_edges: pd.DataFrame,
    min_confidence: float = 0.0,
    drop_low_confidence: bool = False,
) -> pd.DataFrame:
    """Apply confidence scores to edge weights, optionally pruning weak edges."""

    if "graph_confidence" not in scored_edges.columns:
        return scored_edges.copy()
    output = scored_edges.copy()
    confidence = output["graph_confidence"].astype(float).clip(lower=0.0, upper=1.0)
    min_confidence = float(min_confidence)
    if bool(drop_low_confidence) and min_confidence > 0:
        output = output.loc[confidence >= min_confidence].copy()
        confidence = output["graph_confidence"].astype(float).clip(lower=0.0, upper=1.0)
    elif min_confidence > 0:
        confidence = confidence.clip(lower=min_confidence)
    if "edge_weight" in output.columns:
        base_source = output["edge_weight"]
    elif "wilson_score" in output.columns:
        base_source = output["wilson_score"]
    else:
        base_source = pd.Series(1.0, index=output.index)
    base_weight = pd.to_numeric(base_source, errors="coerce").fillna(1.0)
    output["edge_weight"] = base_weight.astype(float).clip(lower=1e-6) * confidence.to_numpy(dtype=np.float64)
    output["edge_weight"] = output["edge_weight"].clip(lower=1e-6)
    return output.reset_index(drop=True)


def retained_dropped_counts(scored_edges: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    if "graph_confidence" not in scored_edges.columns:
        return pd.DataFrame()
    confidences = scored_edges["graph_confidence"].astype(float)
    rows = []
    for threshold in thresholds:
        retained = int((confidences >= float(threshold)).sum())
        rows.append(
            {
                "threshold": float(threshold),
                "retained_edges": retained,
                "dropped_edges": int(len(scored_edges) - retained),
                "retained_fraction": retained / max(len(scored_edges), 1),
            }
        )
    return pd.DataFrame(rows)


def edge_pair_set(edges: pd.DataFrame) -> set[tuple[int, int]]:
    return {
        (int(row.source_idx), int(row.target_idx))
        for row in edges.itertuples(index=False)
        if hasattr(row, "source_idx") and hasattr(row, "target_idx")
    }


def build_hub_scores(edges: pd.DataFrame) -> dict[int, float]:
    nodes = pd.concat([edges["source_idx"].astype(int), edges["target_idx"].astype(int)], ignore_index=True)
    degree = nodes.value_counts()
    if degree.empty:
        return {}
    values = degree.to_numpy(dtype=np.float64)
    p90 = float(np.percentile(values, 90))
    p99 = float(np.percentile(values, 99))
    scale = max(p99 - p90, 1.0)
    return {
        int(idx): float(np.clip((float(count) - p90) / scale, 0.0, 1.0))
        for idx, count in degree.items()
    }


def normalized_edge_strength(edges: pd.DataFrame) -> np.ndarray:
    wilson = pd.to_numeric(edges.get("wilson_score", pd.Series(0.0, index=edges.index)), errors="coerce").fillna(0.0)
    weights = pd.to_numeric(edges.get("edge_weight", wilson), errors="coerce").fillna(0.0)
    p95 = float(np.percentile(weights.to_numpy(dtype=np.float64), 95)) if len(weights) else 1.0
    weight_scaled = np.clip(weights.to_numpy(dtype=np.float64) / max(p95, 1e-6), 0.0, 1.0)
    wilson_scaled = np.clip(wilson.to_numpy(dtype=np.float64), 0.0, 1.0)
    components = [weight_scaled, wilson_scaled]
    for column in ("source_count", "edge_frequency", "frequency", "votes_for", "total_votes"):
        if column not in edges.columns:
            continue
        counts = pd.to_numeric(edges[column], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        count_p95 = float(np.percentile(counts, 95)) if len(counts) else 1.0
        components.append(np.clip(counts / max(count_p95, 1e-6), 0.0, 1.0))
    return np.maximum.reduce(components)


def metadata_compatibility(source: pd.Series, target: pd.Series) -> float:
    values: list[float] = []
    source_gender = normalize_text(source.get("gender", ""))
    target_gender = normalize_text(target.get("gender", ""))
    if source_gender and target_gender:
        values.append(float(source_gender == target_gender))
    source_year = parse_year(source.get("year"))
    target_year = parse_year(target.get("year"))
    if source_year is not None and target_year is not None:
        values.append(max(0.0, 1.0 - abs(source_year - target_year) / 25.0))
    if same_nonempty(source.get("brand", ""), target.get("brand", "")):
        values.append(0.75)
    return float(np.mean(values)) if values else 0.0


def perfume_note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(str(note) for note in (row.get(column, []) or []) if str(note))
    return notes


def set_jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left.intersection(right)) / max(len(left.union(right)), 1)


def same_nonempty(left: object, right: object) -> bool:
    left_text = normalize_text(left)
    right_text = normalize_text(right)
    return bool(left_text and left_text == right_text)


def name_similarity(left: object, right: object) -> float:
    return float(SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio())


def normalize_text(value: object) -> str:
    return " ".join(str(value).lower().replace("-", " ").replace("_", " ").split())


def parse_year(value: object) -> int | None:
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return None
    return year if year > 0 else None


def calibrate_confidence(raw_score: float, temperature: float) -> float:
    clipped = float(np.clip(raw_score, 1e-6, 1.0 - 1e-6))
    temperature = max(float(temperature), 1e-6)
    if abs(temperature - 1.0) < 1e-9:
        return float(np.clip(clipped, 0.0, 1.0))
    logit = np.log(clipped / (1.0 - clipped))
    calibrated = 1.0 / (1.0 + np.exp(-logit / temperature))
    return float(np.clip(calibrated, 0.0, 1.0))


def empty_feature_payload() -> dict[str, Any]:
    return {
        "confidence_edge_strength": 0.0,
        "confidence_reciprocal": False,
        "confidence_note_overlap": 0.0,
        "confidence_accord_overlap": 0.0,
        "confidence_same_brand": False,
        "confidence_name_similarity": 0.0,
        "confidence_metadata_compatibility": 0.0,
        "confidence_hub_penalty": 0.0,
        "confidence_flanker_penalty": 0.0,
    }
