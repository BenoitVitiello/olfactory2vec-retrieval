"""Synthetic query diagnostics from current perfume metadata.

This benchmark is a proxy diagnostic, not a human-labeled evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.data import DEFAULT_FRA_CSV_CANDIDATES, load_evaluation_frame, require_existing_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fra_csv = require_existing_path(args.fra_csv, DEFAULT_FRA_CSV_CANDIDATES, "fra_cleaned.csv")
    df = load_evaluation_frame(
        fra_csv=fra_csv,
        embeddings_dir=args.embeddings_dir,
        prefer_embedding_metadata=True,
        augment_from_reminds_me=False,
    )
    perfume_embeddings, note_embeddings, note_to_idx = load_embedding_export(args.embeddings_dir, len(df))
    queries = build_synthetic_queries(df, max_queries=args.max_queries, seed=args.seed)
    rows = [
        evaluate_query(query, df, perfume_embeddings, note_embeddings, note_to_idx, args.top_k)
        for query in queries
    ]
    frame = pd.DataFrame(rows)
    summary = {
        "benchmark": "synthetic_query_diagnostic",
        "warning": "Proxy benchmark generated from current metadata; not human-labeled.",
        "queries": int(len(frame)),
        "recall_at_10": float(frame["recall_at_10"].mean()) if not frame.empty else 0.0,
        "recall_at_50": float(frame["recall_at_50"].mean()) if not frame.empty else 0.0,
        "ndcg_at_10": float(frame["ndcg_at_10"].mean()) if not frame.empty else 0.0,
        "constraint_violation_rate": float(frame["constraint_violation_rate"].mean())
        if not frame.empty
        else 0.0,
        "by_type": frame.groupby("query_type").agg(
            queries=("query", "count"),
            recall_at_10=("recall_at_10", "mean"),
            recall_at_50=("recall_at_50", "mean"),
            ndcg_at_10=("ndcg_at_10", "mean"),
            constraint_violation_rate=("constraint_violation_rate", "mean"),
        ).reset_index().to_dict(orient="records")
        if not frame.empty
        else [],
    }
    details_path = output_path.with_name(output_path.stem + "_details.csv")
    frame.to_csv(details_path, index=False)
    output_path.write_text(
        json.dumps({"summary": summary, "details_csv": str(details_path)}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"saved synthetic eval: {output_path}")
    print(f"saved details: {details_path}")


def load_embedding_export(embeddings_dir: str | Path, expected_rows: int):
    directory = Path(embeddings_dir)
    perfume_embeddings = np.load(directory / "perfume_embeddings.npy").astype(np.float32)
    if perfume_embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Embedding rows do not match metadata rows: {perfume_embeddings.shape[0]} != {expected_rows}"
        )
    perfume_embeddings = perfume_embeddings / np.maximum(
        np.linalg.norm(perfume_embeddings, axis=1, keepdims=True),
        1e-12,
    )
    note_embeddings = np.load(directory / "note_embeddings.npy").astype(np.float32)
    note_embeddings = note_embeddings / np.maximum(np.linalg.norm(note_embeddings, axis=1, keepdims=True), 1e-12)
    note_metadata = pd.read_csv(directory / "note_metadata.csv")
    note_to_idx = {str(row.note): int(row.note_id) for row in note_metadata.itertuples(index=False)}
    return perfume_embeddings, note_embeddings, note_to_idx


def build_synthetic_queries(df: pd.DataFrame, max_queries: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    note_counts: Counter[str] = Counter()
    for _, row in df.iterrows():
        for column in ("top_notes", "heart_notes", "base_notes"):
            note_counts.update(row.get(column, []) or [])
    common_notes = {note for note, count in note_counts.items() if count >= 50}
    candidates = df.index.to_numpy().copy()
    rng.shuffle(candidates)
    queries: list[dict[str, object]] = []
    for idx in candidates:
        row = df.iloc[int(idx)]
        top = [note for note in row.get("top_notes", []) or [] if note in common_notes]
        heart = [note for note in row.get("heart_notes", []) or [] if note in common_notes]
        base = [note for note in row.get("base_notes", []) or [] if note in common_notes]
        all_notes = list(dict.fromkeys(top + heart + base))
        if len(all_notes) >= 3:
            notes = all_notes[:3]
            queries.append({"query_type": "note_query", "query": " ".join(notes), "positive_notes": notes})
        if top and heart and base:
            notes = [top[0], heart[0], base[0]]
            queries.append(
                {
                    "query_type": "layered_query",
                    "query": f"top {top[0]} heart {heart[0]} base {base[0]}",
                    "positive_notes": notes,
                    "layer_constraints": {"top_notes": top[0], "heart_notes": heart[0], "base_notes": base[0]},
                }
            )
        if len(all_notes) >= 3:
            negative_note = all_notes[-1]
            positives = all_notes[:2]
            queries.append(
                {
                    "query_type": "negative_note_query",
                    "query": f"{' '.join(positives)} without {negative_note}",
                    "positive_notes": positives,
                    "negative_note": negative_note,
                }
            )
        if len(queries) >= max_queries:
            break
    return queries[:max_queries]


def evaluate_query(
    query: dict[str, object],
    df: pd.DataFrame,
    perfume_embeddings: np.ndarray,
    note_embeddings: np.ndarray,
    note_to_idx: dict[str, int],
    top_k: int,
) -> dict[str, object]:
    positive_notes = [str(note) for note in query.get("positive_notes", [])]
    note_ids = [note_to_idx[note] for note in positive_notes if note in note_to_idx]
    if not note_ids:
        scores = np.zeros(len(df), dtype=np.float32)
    else:
        query_vector = note_embeddings[note_ids].mean(axis=0)
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        scores = perfume_embeddings @ query_vector
    targets = target_indices(query, df)
    order = np.argsort(scores)[::-1]
    recall10 = recall_at(order, targets, 10)
    recall50 = recall_at(order, targets, 50)
    ndcg10 = ndcg_at(order, targets, 10)
    violation_rate = constraint_violation_rate(order[:top_k], query, df)
    return {
        "query_type": str(query["query_type"]),
        "query": str(query["query"]),
        "target_count": int(len(targets)),
        "recall_at_10": recall10,
        "recall_at_50": recall50,
        "ndcg_at_10": ndcg10,
        "constraint_violation_rate": violation_rate,
    }


def target_indices(query: dict[str, object], df: pd.DataFrame) -> set[int]:
    targets: set[int] = set()
    positive_notes = set(str(note) for note in query.get("positive_notes", []))
    negative_note = query.get("negative_note")
    layer_constraints = query.get("layer_constraints", {})
    for idx, row in df.iterrows():
        all_notes = set(row.get("top_notes", []) or []) | set(row.get("heart_notes", []) or []) | set(row.get("base_notes", []) or [])
        if not positive_notes.issubset(all_notes):
            continue
        if negative_note and str(negative_note) in all_notes:
            continue
        if isinstance(layer_constraints, dict):
            failed = False
            for column, note in layer_constraints.items():
                if str(note) not in set(row.get(column, []) or []):
                    failed = True
                    break
            if failed:
                continue
        targets.add(int(idx))
    return targets


def recall_at(order: np.ndarray, targets: set[int], k: int) -> float:
    if not targets:
        return 0.0
    return float(len(set(order[:k]) & targets) / len(targets))


def ndcg_at(order: np.ndarray, targets: set[int], k: int) -> float:
    if not targets:
        return 0.0
    gains = np.array([1.0 if int(idx) in targets else 0.0 for idx in order[:k]], dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    dcg = float((gains * discounts).sum())
    ideal_hits = min(len(targets), k)
    ideal = float((np.ones(ideal_hits) * discounts[:ideal_hits]).sum()) if ideal_hits else 0.0
    return dcg / max(ideal, 1e-12)


def constraint_violation_rate(indices: np.ndarray, query: dict[str, object], df: pd.DataFrame) -> float:
    negative_note = query.get("negative_note")
    if not negative_note:
        return 0.0
    violations = 0
    for idx in indices:
        row = df.iloc[int(idx)]
        notes = set(row.get("top_notes", []) or []) | set(row.get("heart_notes", []) or []) | set(row.get("base_notes", []) or [])
        violations += int(str(negative_note) in notes)
    return float(violations / max(len(indices), 1))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--output", default="outputs/evaluation/synthetic_query_eval.json")
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
