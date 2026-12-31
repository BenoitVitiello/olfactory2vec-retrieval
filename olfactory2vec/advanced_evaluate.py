"""Robust evaluation for advanced olfactory embedding exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from olfactory2vec.advanced_export import load_advanced_export
from olfactory2vec.preprocessing import normalize_note, parse_note_list
from olfactory2vec.taxonomy import family_for_term


SANITY_PROBES: dict[str, list[str]] = {
    "lemon": ["bergamot", "orange", "citrus", "lime", "grapefruit"],
    "vanilla": ["tonka bean", "benzoin", "caramel", "praline"],
    "rose": ["peony", "geranium", "jasmine"],
    "agarwood": ["oud", "woody notes", "incense", "sandalwood"],
    "musk": ["white musk", "clean", "skin", "powdery notes"],
}


def evaluate_run(
    run: str | Path,
    output_dir: str | Path | None = None,
    top_k: int = 10,
    sample_perfumes: int = 500,
    seed: int = 42,
) -> tuple[dict[str, Any], Path]:
    """Evaluate a run or embeddings directory and write human-readable reports."""

    export = load_advanced_export(run)
    embeddings_dir = Path(export["embeddings_dir"])
    reports_dir = Path(output_dir) if output_dir else embeddings_dir.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    perfume_embeddings = export["perfume_embeddings"]
    note_embeddings = export["note_embeddings"]
    accord_embeddings = export["accord_embeddings"]
    perfume_metadata = export["perfume_metadata"].copy()
    note_metadata = export["note_metadata"].copy()
    accord_metadata = export["accord_metadata"].copy()

    note_lookup = _lookup(note_metadata, "note")
    accord_lookup = _lookup(accord_metadata, "accord")
    note_neighbors, sanity = _evaluate_note_neighbors(
        note_embeddings,
        note_metadata,
        note_lookup,
        top_k=top_k,
    )
    retrieval, perfume_neighbors = _evaluate_perfume_retrieval(
        perfume_embeddings,
        perfume_metadata,
        sample_perfumes=sample_perfumes,
        top_k=top_k,
        rng=rng,
    )
    masked = _evaluate_masked_note_prediction(
        perfume_metadata,
        note_embeddings,
        note_lookup,
        top_k=top_k,
        sample_perfumes=sample_perfumes,
        rng=rng,
    )
    accord = _evaluate_accord_prediction(
        perfume_metadata,
        note_embeddings,
        accord_embeddings,
        note_lookup,
        accord_lookup,
        top_k=top_k,
        sample_perfumes=sample_perfumes,
        rng=rng,
    )
    clustering = _evaluate_clustering(
        perfume_embeddings,
        perfume_metadata,
        sample_perfumes=sample_perfumes,
        rng=rng,
    )

    summary: dict[str, Any] = {
        "embeddings_dir": str(embeddings_dir),
        "num_perfumes": int(perfume_embeddings.shape[0]),
        "num_notes": int(note_embeddings.shape[0]),
        "num_accords": int(accord_embeddings.shape[0]),
        "dimension": int(perfume_embeddings.shape[1]),
        "note_sanity": sanity,
        "perfume_retrieval": retrieval,
        "masked_note_prediction": masked,
        "accord_prediction": accord,
        "clustering": clustering,
    }

    note_neighbors.to_csv(reports_dir / "note_neighbor_sanity.csv", index=False)
    perfume_neighbors.to_csv(reports_dir / "perfume_neighbor_examples.csv", index=False)
    summary_path = reports_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = reports_dir / "ml_evaluation.md"
    _write_markdown_report(report_path, summary, note_neighbors, perfume_neighbors)

    # Keep a copy inside embeddings for portable exports.
    portable_summary = embeddings_dir / "evaluation_summary.json"
    portable_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, report_path


def _evaluate_note_neighbors(
    note_embeddings: np.ndarray,
    note_metadata: pd.DataFrame,
    note_lookup: dict[str, int],
    top_k: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hits = 0
    evaluated = 0
    for query, expected in SANITY_PROBES.items():
        normalized_query = normalize_note(query)
        query_idx = note_lookup.get(normalized_query)
        if query_idx is None:
            rows.append({"query": query, "status": "missing_query"})
            continue
        scores = note_embeddings @ note_embeddings[query_idx]
        scores[query_idx] = -np.inf
        unk_idx = note_lookup.get("<unk>")
        if unk_idx is not None:
            scores[unk_idx] = -np.inf
        ranked = _top_indices(scores, top_k)
        neighbor_notes = [str(note_metadata.iloc[idx]["note"]) for idx in ranked]
        expected_normalized = {normalize_note(item) for item in expected}
        hit = bool(expected_normalized.intersection({normalize_note(item) for item in neighbor_notes}))
        hits += int(hit)
        evaluated += 1
        for rank, idx in enumerate(ranked, start=1):
            rows.append(
                {
                    "query": normalized_query,
                    "rank": rank,
                    "neighbor": str(note_metadata.iloc[idx]["note"]),
                    "score": float(scores[idx]),
                    "expected_hit_in_top_k": hit,
                }
            )
    summary = {
        "evaluated_queries": evaluated,
        "queries_with_expected_neighbor": hits,
        "hit_rate": float(hits / max(evaluated, 1)),
    }
    return pd.DataFrame(rows), summary


def _evaluate_perfume_retrieval(
    perfume_embeddings: np.ndarray,
    perfume_metadata: pd.DataFrame,
    sample_perfumes: int,
    top_k: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if len(perfume_metadata) == 0:
        return {"status": "empty"}, pd.DataFrame()
    indices = _sample_indices(len(perfume_metadata), sample_perfumes, rng)
    rows: list[dict[str, Any]] = []
    note_jaccards: list[float] = []
    accord_overlaps: list[float] = []
    same_brand_rates: list[float] = []
    for idx in indices:
        scores = perfume_embeddings @ perfume_embeddings[idx]
        scores[idx] = -np.inf
        ranked = _top_indices(scores, top_k)
        query_notes = _row_note_set(perfume_metadata.iloc[idx])
        query_accords = _row_accord_set(perfume_metadata.iloc[idx])
        query_brand = str(perfume_metadata.iloc[idx].get("brand", "")).strip().lower()
        brand_hits = 0
        for rank, neighbor_idx in enumerate(ranked, start=1):
            neighbor = perfume_metadata.iloc[neighbor_idx]
            neighbor_notes = _row_note_set(neighbor)
            neighbor_accords = _row_accord_set(neighbor)
            jaccard = _jaccard(query_notes, neighbor_notes)
            accord_overlap = _overlap_rate(query_accords, neighbor_accords)
            same_brand = bool(query_brand and query_brand == str(neighbor.get("brand", "")).strip().lower())
            note_jaccards.append(jaccard)
            accord_overlaps.append(accord_overlap)
            brand_hits += int(same_brand)
            if len(rows) < 200:
                rows.append(
                    {
                        "query_perfume_id": perfume_metadata.iloc[idx].get("perfume_id", ""),
                        "query": _perfume_label(perfume_metadata.iloc[idx]),
                        "rank": rank,
                        "neighbor": _perfume_label(neighbor),
                        "score": float(scores[neighbor_idx]),
                        "note_jaccard": jaccard,
                        "accord_overlap": accord_overlap,
                        "same_brand": same_brand,
                    }
                )
        same_brand_rates.append(brand_hits / max(len(ranked), 1))
    summary = {
        "sampled_perfumes": int(len(indices)),
        "mean_topk_note_jaccard": float(np.mean(note_jaccards)) if note_jaccards else 0.0,
        "mean_topk_accord_overlap": float(np.mean(accord_overlaps)) if accord_overlaps else 0.0,
        "mean_same_brand_rate": float(np.mean(same_brand_rates)) if same_brand_rates else 0.0,
    }
    return summary, pd.DataFrame(rows)


def _evaluate_masked_note_prediction(
    perfume_metadata: pd.DataFrame,
    note_embeddings: np.ndarray,
    note_lookup: dict[str, int],
    top_k: int,
    sample_perfumes: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    indices = _sample_indices(len(perfume_metadata), sample_perfumes, rng)
    hits5 = 0
    hitsk = 0
    total = 0
    for idx in indices:
        notes = sorted(_row_note_set(perfume_metadata.iloc[idx]))
        note_ids = [note_lookup[note] for note in notes if note in note_lookup]
        if len(note_ids) < 2:
            continue
        target_position = int(rng.integers(0, len(note_ids)))
        target_id = note_ids[target_position]
        context_ids = [note_id for pos, note_id in enumerate(note_ids) if pos != target_position]
        query = note_embeddings[np.asarray(context_ids, dtype=int)].mean(axis=0)
        scores = note_embeddings @ (query / max(float(np.linalg.norm(query)), 1e-12))
        scores[context_ids] = -np.inf
        ranked = _top_indices(scores, max(top_k, 10))
        hits5 += int(target_id in ranked[:5])
        hitsk += int(target_id in ranked[:top_k])
        total += 1
    return {
        "examples": int(total),
        "hit_at_5": float(hits5 / max(total, 1)),
        f"hit_at_{top_k}": float(hitsk / max(total, 1)),
    }


def _evaluate_accord_prediction(
    perfume_metadata: pd.DataFrame,
    note_embeddings: np.ndarray,
    accord_embeddings: np.ndarray,
    note_lookup: dict[str, int],
    accord_lookup: dict[str, int],
    top_k: int,
    sample_perfumes: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if accord_embeddings.size == 0 or not accord_lookup:
        return {"status": "skipped", "reason": "No accord embeddings available."}
    indices = _sample_indices(len(perfume_metadata), sample_perfumes, rng)
    hits = 0
    total = 0
    reciprocal_ranks: list[float] = []
    for idx in indices:
        notes = [note_lookup[note] for note in _row_note_set(perfume_metadata.iloc[idx]) if note in note_lookup]
        accords = [accord_lookup[accord] for accord in _row_accord_set(perfume_metadata.iloc[idx]) if accord in accord_lookup]
        if not notes or not accords:
            continue
        query = note_embeddings[np.asarray(notes, dtype=int)].mean(axis=0)
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        scores = accord_embeddings @ query
        order = np.argsort(scores)[::-1]
        total += 1
        first_rank = None
        for accord_id in accords:
            rank = int(np.where(order == accord_id)[0][0]) + 1
            first_rank = rank if first_rank is None else min(first_rank, rank)
        if first_rank is not None:
            hits += int(first_rank <= top_k)
            reciprocal_ranks.append(1.0 / first_rank)
    return {
        "examples": int(total),
        f"hit_at_{top_k}": float(hits / max(total, 1)),
        "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
    }


def _evaluate_clustering(
    perfume_embeddings: np.ndarray,
    perfume_metadata: pd.DataFrame,
    sample_perfumes: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if len(perfume_metadata) < 20:
        return {"status": "skipped", "reason": "Not enough perfumes."}
    indices = _sample_indices(len(perfume_metadata), sample_perfumes, rng)
    labels = []
    for idx in indices:
        accords = sorted(_row_accord_set(perfume_metadata.iloc[idx]))
        if accords:
            labels.append(accords[0])
        else:
            notes = sorted(_row_note_set(perfume_metadata.iloc[idx]))
            labels.append(family_for_term(notes[0]) if notes else "unknown")
    labels_array = np.asarray(labels)
    valid = labels_array != "unknown"
    unique, counts = np.unique(labels_array[valid], return_counts=True)
    keep = {label for label, count in zip(unique, counts, strict=False) if count >= 5}
    valid = valid & np.asarray([label in keep for label in labels_array])
    if valid.sum() < 20 or len(keep) < 2:
        return {
            "status": "skipped",
            "reason": "Not enough repeated accord/family labels.",
            "labels": int(len(keep)),
        }
    score = silhouette_score(perfume_embeddings[indices][valid], labels_array[valid], metric="cosine")
    return {
        "status": "ok",
        "sampled_perfumes": int(valid.sum()),
        "labels": int(len(keep)),
        "silhouette_cosine": float(score),
    }


def _write_markdown_report(
    path: Path,
    summary: dict[str, Any],
    note_neighbors: pd.DataFrame,
    perfume_neighbors: pd.DataFrame,
) -> None:
    lines = [
        "# Advanced Olfactory2Vec evaluation",
        "",
        "## Summary",
        "",
        f"- embeddings_dir: {summary['embeddings_dir']}",
        f"- perfumes: {summary['num_perfumes']}",
        f"- notes: {summary['num_notes']}",
        f"- accords: {summary['num_accords']}",
        f"- dimension: {summary['dimension']}",
        "",
        "## Metrics",
        "",
        f"- note sanity hit rate: {summary['note_sanity'].get('hit_rate', 0):.4f}",
        f"- retrieval mean note Jaccard: {summary['perfume_retrieval'].get('mean_topk_note_jaccard', 0):.4f}",
        f"- retrieval mean accord overlap: {summary['perfume_retrieval'].get('mean_topk_accord_overlap', 0):.4f}",
        f"- masked note hit@5: {summary['masked_note_prediction'].get('hit_at_5', 0):.4f}",
        f"- accord MRR: {summary['accord_prediction'].get('mrr', 0):.4f}"
        if "mrr" in summary["accord_prediction"]
        else "- accord prediction: skipped",
        "",
        "## Note-neighbor sanity examples",
        "",
    ]
    for query, group in note_neighbors.groupby("query"):
        if query == "":
            continue
        preview = ", ".join(group.sort_values("rank")["neighbor"].head(8).astype(str).tolist())
        lines.append(f"- {query}: {preview}")
    lines.extend(["", "## Perfume retrieval examples", ""])
    for _, row in perfume_neighbors.head(20).iterrows():
        lines.append(
            f"- {row['query']} -> {row['neighbor']} "
            f"(score={float(row['score']):.3f}, notes={float(row['note_jaccard']):.3f})"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _lookup(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame.columns:
        return {}
    id_column = f"{column}_id"
    lookup: dict[str, int] = {}
    for idx, row in frame.iterrows():
        value = normalize_note(row.get(column))
        if not value:
            continue
        lookup[value] = int(row.get(id_column, idx))
    return lookup


def _top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    finite = np.where(np.isfinite(scores))[0]
    if finite.size == 0:
        return np.array([], dtype=int)
    top_k = max(1, min(int(top_k), len(finite)))
    partial = finite[np.argpartition(scores[finite], -top_k)[-top_k:]]
    return partial[np.argsort(scores[partial])[::-1]]


def _row_note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(parse_note_list(row.get(column)))
    return notes


def _row_accord_set(row: pd.Series) -> set[str]:
    return set(parse_note_list(row.get("accords")))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / max(len(left | right), 1)


def _overlap_rate(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _sample_indices(size: int, sample_size: int, rng: np.random.Generator) -> np.ndarray:
    if size <= 0:
        return np.array([], dtype=int)
    if sample_size <= 0 or sample_size >= size:
        return np.arange(size, dtype=int)
    return np.sort(rng.choice(size, size=sample_size, replace=False))


def _perfume_label(row: pd.Series) -> str:
    brand = str(row.get("brand", "") or "").strip()
    name = str(row.get("perfume_name", "") or "").strip()
    return f"{brand} - {name}".strip(" -")
