"""Mine hard negatives from current local Olfactory2Vec data only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from olfactory2vec.evaluation.data import (
    DEFAULT_FRA_CSV_CANDIDATES,
    load_evaluation_frame,
    require_existing_path,
)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    splits = load_split_edges(args.reminds_me_splits)
    if splits.empty:
        raise SystemExit(f"No split edges found in {args.reminds_me_splits}")

    fra_csv = require_existing_path(args.fra_csv, DEFAULT_FRA_CSV_CANDIDATES, "fra_cleaned.csv")
    df = load_evaluation_frame(
        fra_csv=fra_csv,
        embeddings_dir=args.embeddings_dir,
        prefer_embedding_metadata=True,
        augment_from_reminds_me=False,
    )
    embeddings = _load_embeddings(args.embeddings_dir, expected_rows=len(df))
    rows = mine_hard_negatives(
        df=df,
        split_edges=splits,
        embeddings=embeddings,
        max_negatives_per_positive=args.max_negatives_per_positive,
        wilson_threshold=args.wilson_threshold,
        negative_threshold=args.negative_threshold,
        candidate_pool_size=args.candidate_pool_size,
    )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["anchor_id", "negative_type", "current_model_similarity", "note_jaccard"],
            ascending=[True, True, False, False],
        )
    result.to_csv(output_path, index=False)
    print(f"saved hard negatives: {output_path}")
    if not result.empty:
        print(result.groupby("negative_type").size().rename("count").reset_index().to_string(index=False))


def load_split_edges(splits_dir: str | Path) -> pd.DataFrame:
    """Load train/val/test split CSVs if present."""

    directory = Path(splits_dir)
    frames = []
    for split_name in ("train", "val", "test"):
        path = directory / f"reminds_me_{split_name}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            if "split" not in frame.columns:
                frame["split"] = split_name
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mine_hard_negatives(
    df: pd.DataFrame,
    split_edges: pd.DataFrame,
    embeddings: np.ndarray | None,
    max_negatives_per_positive: int,
    wilson_threshold: float,
    negative_threshold: float,
    candidate_pool_size: int,
) -> list[dict[str, object]]:
    """Generate hard negatives from notes, metadata, popularity, and model neighbors."""

    note_sets = [_note_set(row) for _, row in df.iterrows()]
    accord_sets = [set(row.get("accords", []) or []) for _, row in df.iterrows()]
    note_index = _build_note_index(note_sets)
    tfidf = _tfidf_matrix(df)
    popularity = _popularity_scores(df)
    top_popular = np.argsort(popularity)[::-1][: max(candidate_pool_size, 100)]
    brand_to_indices = _brand_index(df)

    known_positive = defaultdict(set)
    train_positive_counts = Counter()
    explicit_negative_weight: dict[tuple[int, int], float] = {}
    for row in split_edges.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.target_idx)
        wilson = float(row.wilson_score)
        if wilson >= wilson_threshold:
            known_positive[source_idx].add(target_idx)
            if getattr(row, "split", "train") == "train":
                train_positive_counts[source_idx] += 1
        if wilson <= negative_threshold or (
            float(row.votes_no) > float(row.votes_for) and float(row.votes_no) > 0
        ):
            explicit_negative_weight[(source_idx, target_idx)] = float(row.edge_weight)

    rows: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()
    for anchor_idx, positive_count in train_positive_counts.items():
        budget = max(1, int(max_negatives_per_positive) * int(positive_count))
        excluded = set(known_positive.get(anchor_idx, set()))
        excluded.add(anchor_idx)

        candidate_groups = [
            (
                "explicit_negative",
                [target for (source, target), _ in explicit_negative_weight.items() if source == anchor_idx],
            ),
            (
                "high_note_overlap",
                _top_note_overlap_candidates(anchor_idx, note_sets, note_index, candidate_pool_size),
            ),
            ("same_brand", brand_to_indices.get(str(df.iloc[anchor_idx].get("brand", "")), [])),
            ("popularity", top_popular.tolist()),
        ]
        if embeddings is not None:
            candidate_groups.append(
                ("model_near_neighbor", _top_model_neighbors(anchor_idx, embeddings, candidate_pool_size))
            )

        added = 0
        per_type_quota = max(1, budget // max(len(candidate_groups), 1))
        for negative_type, candidates in candidate_groups:
            added += _append_candidates(
                rows=rows,
                seen=seen,
                df=df,
                anchor_idx=anchor_idx,
                candidates=candidates,
                negative_type=negative_type,
                quota=min(per_type_quota, budget - added),
                excluded=excluded,
                note_sets=note_sets,
                accord_sets=accord_sets,
                tfidf=tfidf,
                embeddings=embeddings,
                explicit_negative_weight=explicit_negative_weight,
            )
            if added >= budget:
                break

        if added < budget:
            for negative_type, candidates in candidate_groups:
                added += _append_candidates(
                    rows=rows,
                    seen=seen,
                    df=df,
                    anchor_idx=anchor_idx,
                    candidates=candidates,
                    negative_type=negative_type,
                    quota=budget - added,
                    excluded=excluded,
                    note_sets=note_sets,
                    accord_sets=accord_sets,
                    tfidf=tfidf,
                    embeddings=embeddings,
                    explicit_negative_weight=explicit_negative_weight,
                )
                if added >= budget:
                    break
    return rows


def _append_candidates(
    rows: list[dict[str, object]],
    seen: set[tuple[int, int, str]],
    df: pd.DataFrame,
    anchor_idx: int,
    candidates: Iterable[int],
    negative_type: str,
    quota: int,
    excluded: set[int],
    note_sets: list[set[str]],
    accord_sets: list[set[str]],
    tfidf,
    embeddings: np.ndarray | None,
    explicit_negative_weight: dict[tuple[int, int], float],
) -> int:
    added = 0
    if quota <= 0:
        return 0
    for candidate_idx in candidates:
        candidate_idx = int(candidate_idx)
        if candidate_idx in excluded:
            continue
        key = (anchor_idx, candidate_idx, negative_type)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            _negative_row(
                df=df,
                anchor_idx=anchor_idx,
                negative_idx=candidate_idx,
                negative_type=negative_type,
                source="local_current_data",
                note_sets=note_sets,
                accord_sets=accord_sets,
                tfidf=tfidf,
                embeddings=embeddings,
                explicit_negative_weight=explicit_negative_weight.get((anchor_idx, candidate_idx)),
            )
        )
        added += 1
        if added >= quota:
            break
    return added


def _negative_row(
    df: pd.DataFrame,
    anchor_idx: int,
    negative_idx: int,
    negative_type: str,
    source: str,
    note_sets: list[set[str]],
    accord_sets: list[set[str]],
    tfidf,
    embeddings: np.ndarray | None,
    explicit_negative_weight: float | None,
) -> dict[str, object]:
    model_similarity = (
        float(embeddings[anchor_idx] @ embeddings[negative_idx]) if embeddings is not None else ""
    )
    tfidf_similarity = float((tfidf[anchor_idx] @ tfidf[negative_idx].T).toarray()[0, 0])
    return {
        "anchor_id": str(df.iloc[anchor_idx].get("perfume_id", "")),
        "negative_id": str(df.iloc[negative_idx].get("perfume_id", "")),
        "anchor_idx": int(anchor_idx),
        "negative_idx": int(negative_idx),
        "negative_type": negative_type,
        "source": source,
        "note_jaccard": _jaccard(note_sets[anchor_idx], note_sets[negative_idx]),
        "accord_jaccard": _jaccard(accord_sets[anchor_idx], accord_sets[negative_idx]),
        "tfidf_similarity": tfidf_similarity,
        "current_model_similarity": model_similarity,
        "explicit_negative_weight": "" if explicit_negative_weight is None else explicit_negative_weight,
    }


def _note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(row.get(column, []) or [])
    return notes


def _build_note_index(note_sets: list[set[str]]) -> dict[str, set[int]]:
    index: dict[str, set[int]] = defaultdict(set)
    for idx, notes in enumerate(note_sets):
        for note in notes:
            index[note].add(idx)
    return index


def _top_note_overlap_candidates(
    anchor_idx: int,
    note_sets: list[set[str]],
    note_index: dict[str, set[int]],
    limit: int,
) -> list[int]:
    counts: Counter[int] = Counter()
    for note in note_sets[anchor_idx]:
        counts.update(note_index.get(note, set()))
    candidates = [idx for idx, _ in counts.most_common(max(limit * 4, limit))]
    candidates.sort(key=lambda idx: _jaccard(note_sets[anchor_idx], note_sets[idx]), reverse=True)
    return candidates[:limit]


def _top_model_neighbors(anchor_idx: int, embeddings: np.ndarray, limit: int) -> list[int]:
    scores = embeddings @ embeddings[anchor_idx]
    scores[anchor_idx] = -np.inf
    limit = min(limit, max(1, len(scores) - 1))
    candidate_idx = np.argpartition(scores, -limit)[-limit:]
    return candidate_idx[np.argsort(scores[candidate_idx])[::-1]].tolist()


def _brand_index(df: pd.DataFrame) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    popularity = _popularity_scores(df)
    for idx, brand in enumerate(df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str)):
        groups[brand].append(idx)
    for brand, indices in groups.items():
        indices.sort(key=lambda idx: popularity[idx], reverse=True)
    return groups


def _popularity_scores(df: pd.DataFrame) -> np.ndarray:
    rating_count = pd.to_numeric(df.get("rating_count", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    rating = pd.to_numeric(df.get("rating_value", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    return np.log1p(rating_count.to_numpy(dtype=np.float64)) + 0.1 * rating.to_numpy(dtype=np.float64)


def _tfidf_matrix(df: pd.DataFrame):
    docs = []
    for _, row in df.iterrows():
        tokens = []
        for layer, column in (("top", "top_notes"), ("heart", "heart_notes"), ("base", "base_notes")):
            tokens.extend(f"{layer}:{note}" for note in row.get(column, []) or [])
        docs.append(" ".join(tokens) if tokens else "__empty__")
    return TfidfVectorizer(analyzer=str.split, lowercase=False, norm="l2").fit_transform(docs)


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 0.0
    return float(len(left_set & right_set) / max(len(left_set | right_set), 1))


def _load_embeddings(embeddings_dir: str | Path, expected_rows: int) -> np.ndarray | None:
    path = Path(embeddings_dir) / "perfume_embeddings.npy"
    if not path.exists():
        return None
    embeddings = np.load(path).astype(np.float32)
    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Embedding rows do not match metadata rows: {embeddings.shape[0]} != {expected_rows}"
        )
    return embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--fra-csv", default="data/fra_cleaned.csv")
    parser.add_argument("--reminds-me-splits", default="outputs/splits")
    parser.add_argument("--output", default="outputs/splits/hard_negatives.csv")
    parser.add_argument("--max-negatives-per-positive", type=int, default=10)
    parser.add_argument("--wilson-threshold", type=float, default=0.5)
    parser.add_argument("--negative-threshold", type=float, default=0.25)
    parser.add_argument("--candidate-pool-size", type=int, default=250)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
