"""Explain nearest-neighbor perfume results with deterministic evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.evaluation.data import (
    DEFAULT_FRA_CSV_CANDIDATES,
    DEFAULT_REMINDS_ME_CANDIDATES,
    load_edges_table,
    load_evaluation_frame,
    require_existing_path,
)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    embeddings_dir = Path(args.embeddings_dir)
    output_path = Path(args.output) if args.output else None

    fra_csv = require_existing_path(args.fra_csv, DEFAULT_FRA_CSV_CANDIDATES, "fra_cleaned.csv")
    reminds_me = (
        require_existing_path(args.reminds_me_jsonl, DEFAULT_REMINDS_ME_CANDIDATES, "reminds_me JSONL")
        if args.reminds_me_jsonl
        else None
    )
    df = load_evaluation_frame(
        fra_csv=fra_csv,
        reminds_me_path=reminds_me,
        embeddings_dir=embeddings_dir,
        prefer_embedding_metadata=True,
        augment_from_reminds_me=False,
    )
    embeddings = np.load(embeddings_dir / "perfume_embeddings.npy").astype(np.float32)
    if embeddings.shape[0] != len(df):
        raise ValueError(f"Embedding rows do not match metadata rows: {embeddings.shape[0]} != {len(df)}")
    embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)

    query_idx = resolve_perfume_id(df, args.perfume_id)
    edge_lookup = load_edge_lookup(df, reminds_me, args.min_total_votes) if reminds_me else {}
    rows = explain_neighbors(
        df=df,
        embeddings=embeddings,
        query_idx=query_idx,
        top_k=args.top_k,
        edge_lookup=edge_lookup,
    )
    result = pd.DataFrame(rows)
    if output_path is None:
        safe_id = str(args.perfume_id).replace("/", "_").replace(" ", "_")
        output_path = Path("outputs/evaluation") / f"neighbors_{safe_id}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(result.to_string(index=False))
    print(f"saved explanations: {output_path}")


def explain_neighbors(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    query_idx: int,
    top_k: int,
    edge_lookup: dict[tuple[str, str], dict[str, float]],
) -> list[dict[str, object]]:
    """Return deterministic explanation rows for nearest neighbors."""

    scores = embeddings @ embeddings[query_idx]
    scores[query_idx] = -np.inf
    limit = min(top_k, max(1, len(scores) - 1))
    candidates = np.argpartition(scores, -limit)[-limit:]
    ordered = candidates[np.argsort(scores[candidates])[::-1]]
    query = df.iloc[query_idx]
    query_id = str(query.get("perfume_id", ""))
    rows = []
    for rank, neighbor_idx in enumerate(ordered, start=1):
        neighbor = df.iloc[int(neighbor_idx)]
        neighbor_id = str(neighbor.get("perfume_id", ""))
        shared_top = sorted(set(query.get("top_notes", []) or []) & set(neighbor.get("top_notes", []) or []))
        shared_heart = sorted(
            set(query.get("heart_notes", []) or []) & set(neighbor.get("heart_notes", []) or [])
        )
        shared_base = sorted(
            set(query.get("base_notes", []) or []) & set(neighbor.get("base_notes", []) or [])
        )
        shared_accords = sorted(set(query.get("accords", []) or []) & set(neighbor.get("accords", []) or []))
        differing_notes = sorted(
            (
                set(neighbor.get("top_notes", []) or [])
                | set(neighbor.get("heart_notes", []) or [])
                | set(neighbor.get("base_notes", []) or [])
            )
            - (
                set(query.get("top_notes", []) or [])
                | set(query.get("heart_notes", []) or [])
                | set(query.get("base_notes", []) or [])
            )
        )
        edge = edge_lookup.get((query_id, neighbor_id), {})
        rows.append(
            {
                "rank": rank,
                "query_id": query_id,
                "neighbor_id": neighbor_id,
                "neighbor_name": neighbor.get("perfume_name", ""),
                "neighbor_brand": neighbor.get("brand", ""),
                "cosine_similarity": float(scores[neighbor_idx]),
                "shared_top_notes": ", ".join(shared_top),
                "shared_heart_notes": ", ".join(shared_heart),
                "shared_base_notes": ", ".join(shared_base),
                "shared_accords": ", ".join(shared_accords),
                "differing_dominant_notes": ", ".join(differing_notes[:8]),
                "same_brand": bool(str(query.get("brand", "")) == str(neighbor.get("brand", ""))),
                "rating_value": neighbor.get("rating_value", ""),
                "rating_count": neighbor.get("rating_count", ""),
                "year": neighbor.get("year", ""),
                "reminds_me_edge_exists": bool(edge),
                "wilson_score": edge.get("wilson_score", ""),
                "votes_for": edge.get("votes_for", ""),
                "votes_no": edge.get("votes_no", ""),
                "explanation": build_explanation(
                    shared_top=shared_top,
                    shared_heart=shared_heart,
                    shared_base=shared_base,
                    shared_accords=shared_accords,
                    differing_notes=differing_notes,
                    same_brand=bool(str(query.get("brand", "")) == str(neighbor.get("brand", ""))),
                ),
            }
        )
    return rows


def build_explanation(
    shared_top: list[str],
    shared_heart: list[str],
    shared_base: list[str],
    shared_accords: list[str],
    differing_notes: list[str],
    same_brand: bool,
) -> str:
    """Build a deterministic evidence string."""

    shared_parts = []
    if shared_top:
        shared_parts.append("top " + ", ".join(shared_top[:4]))
    if shared_heart:
        shared_parts.append("heart " + ", ".join(shared_heart[:4]))
    if shared_base:
        shared_parts.append("base " + ", ".join(shared_base[:4]))
    if shared_accords:
        shared_parts.append("accords " + ", ".join(shared_accords[:4]))
    if not shared_parts:
        shared_parts.append("embedding proximity without exact listed note overlap")
    explanation = "Similar through " + "; ".join(shared_parts) + "."
    if differing_notes:
        explanation += " Differs by " + ", ".join(differing_notes[:6]) + "."
    if same_brand:
        explanation += " Same brand."
    return explanation


def resolve_perfume_id(df: pd.DataFrame, perfume_id: str) -> int:
    ids = df.get("perfume_id", pd.Series("", index=df.index)).astype(str)
    matches = df.index[ids == str(perfume_id)].tolist()
    if not matches:
        raise ValueError(f"perfume_id not found in metadata: {perfume_id}")
    return int(matches[0])


def load_edge_lookup(
    df: pd.DataFrame,
    reminds_me_path: Path,
    min_total_votes: float,
) -> dict[tuple[str, str], dict[str, float]]:
    edges = load_edges_table(
        df,
        reminds_me_path,
        min_total_votes=min_total_votes,
        max_warnings=0,
    )
    lookup = {}
    for row in edges.itertuples(index=False):
        lookup[(str(row.source_id), str(row.target_id))] = {
            "wilson_score": float(row.wilson_score),
            "votes_for": float(row.votes_for),
            "votes_no": float(row.votes_no),
        }
    return lookup


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--perfume-id", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", default=None)
    parser.add_argument("--reminds-me-jsonl", default=None)
    parser.add_argument("--min-total-votes", type=float, default=3.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
