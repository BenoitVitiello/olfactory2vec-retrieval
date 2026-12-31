"""Audit likely false negatives in the `reminds_me` graph.

The audit samples high-embedding-similarity perfume pairs that are not connected
by local graph edges, then ranks pairs that also share note, accord, brand, or
name evidence.
"""

from __future__ import annotations

import argparse
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.models import l2_normalize
from olfactory2vec.perception.triplet_experiment import dataframe_to_markdown, load_perfume_frame, load_standard_splits


DEFAULT_RUN_DIR = Path("outputs/experiments/graph_false_negative_audit")
DEFAULT_REPORT = Path("reports/false_negative_audit.md")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    embeddings_dir = Path(args.embeddings_dir)
    metadata_path = Path(args.metadata) if args.metadata else embeddings_dir / "perfume_metadata.csv"
    embeddings = l2_normalize(np.load(embeddings_dir / "perfume_embeddings.npy").astype(np.float32))
    df = load_perfume_frame(metadata_path)
    if embeddings.shape[0] != len(df):
        raise ValueError(f"Embedding rows {embeddings.shape[0]} do not match metadata rows {len(df)}")

    splits = load_standard_splits(args.splits_dir)
    connected = graph_pair_set(splits)
    rows = mine_suspicious_pairs(
        df=df,
        embeddings=embeddings,
        connected=connected,
        sample_size=args.sample_size,
        top_k=args.top_k,
        seed=args.seed,
        min_cosine=args.min_cosine,
    )
    output = pd.DataFrame(rows).sort_values(
        ["suspicion_score", "embedding_cosine"],
        ascending=False,
    )
    if args.limit > 0:
        output = output.head(args.limit)
    csv_path = run_dir / "suspicious_pairs.csv"
    output.to_csv(csv_path, index=False)
    write_report(report_path, csv_path, output, args)
    print(f"suspicious_pairs: {csv_path}")
    print(f"report: {report_path}")
    if not output.empty:
        print(dataframe_to_markdown(output[display_columns(output)].head(12)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", default="outputs/experiments/graph_pos_only_main/embeddings")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--splits-dir", default="outputs/splits")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--sample-size", type=int, default=2500)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--min-cosine", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def graph_pair_set(splits: dict[str, pd.DataFrame]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for frame in splits.values():
        if frame is None or frame.empty:
            continue
        for row in frame.itertuples(index=False):
            source_idx = int(row.source_idx)
            target_idx = int(row.target_idx)
            pairs.add((source_idx, target_idx))
            pairs.add((target_idx, source_idx))
    return pairs


def mine_suspicious_pairs(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    connected: set[tuple[int, int]],
    sample_size: int,
    top_k: int,
    seed: int,
    min_cosine: float,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    num_items = embeddings.shape[0]
    if sample_size <= 0 or sample_size >= num_items:
        sources = np.arange(num_items, dtype=np.int64)
    else:
        sources = np.sort(rng.choice(num_items, size=int(sample_size), replace=False))

    note_sets = [note_set(row) for _, row in df.iterrows()]
    accord_sets = [set(row.get("accords", []) or []) for _, row in df.iterrows()]
    seen: set[tuple[int, int]] = set()
    rows: list[dict[str, Any]] = []
    for start in range(0, len(sources), 256):
        chunk = sources[start : start + 256]
        scores = embeddings[chunk] @ embeddings.T
        for offset, source_idx in enumerate(chunk):
            row_scores = scores[offset].copy()
            row_scores[int(source_idx)] = -np.inf
            candidate_count = min(num_items, max(int(top_k) * 8, int(top_k) + 1))
            pool = np.argpartition(row_scores, -candidate_count)[-candidate_count:]
            order = pool[np.argsort(row_scores[pool])[::-1]]
            kept = 0
            for target_idx in order:
                source_i = int(source_idx)
                target_i = int(target_idx)
                if (source_i, target_i) in connected:
                    continue
                pair_key = (min(source_i, target_i), max(source_i, target_i))
                if pair_key in seen:
                    continue
                cosine = float(row_scores[target_i])
                if cosine < float(min_cosine):
                    continue
                seen.add(pair_key)
                rows.append(pair_row(df, note_sets, accord_sets, source_i, target_i, cosine))
                kept += 1
                if kept >= int(top_k):
                    break
    return rows


def pair_row(
    df: pd.DataFrame,
    note_sets: list[set[str]],
    accord_sets: list[set[str]],
    source_idx: int,
    target_idx: int,
    cosine: float,
) -> dict[str, Any]:
    source = df.iloc[source_idx]
    target = df.iloc[target_idx]
    note_overlap = jaccard(note_sets[source_idx], note_sets[target_idx])
    accord_overlap = jaccard(accord_sets[source_idx], accord_sets[target_idx])
    source_brand = str(source.get("brand", "")).strip().lower()
    target_brand = str(target.get("brand", "")).strip().lower()
    brand_equal = bool(source_brand and source_brand == target_brand)
    name_sim = name_similarity(source.get("perfume_name", ""), target.get("perfume_name", ""))
    suspicion_score = (
        cosine
        + 0.35 * note_overlap
        + 0.25 * accord_overlap
        + (0.15 if brand_equal else 0.0)
        + 0.15 * name_sim
    )
    return {
        "source_idx": source_idx,
        "target_idx": target_idx,
        "source_id": source.get("perfume_id", ""),
        "target_id": target.get("perfume_id", ""),
        "source_name": source.get("perfume_name", ""),
        "target_name": target.get("perfume_name", ""),
        "source_brand": source.get("brand", ""),
        "target_brand": target.get("brand", ""),
        "embedding_cosine": cosine,
        "note_overlap": note_overlap,
        "accord_overlap": accord_overlap,
        "brand_equal": brand_equal,
        "name_similarity": name_sim,
        "suspicion_score": suspicion_score,
        "shared_notes": ", ".join(sorted(note_sets[source_idx].intersection(note_sets[target_idx]))[:12]),
        "shared_accords": ", ".join(sorted(accord_sets[source_idx].intersection(accord_sets[target_idx]))[:12]),
    }


def note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(str(note) for note in (row.get(column, []) or []) if str(note))
    return notes


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left.intersection(right)) / max(len(left.union(right)), 1)


def name_similarity(left: object, right: object) -> float:
    return float(SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio())


def normalize_text(value: object) -> str:
    return " ".join(str(value).lower().replace("-", " ").replace("_", " ").split())


def display_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "source_name",
        "target_name",
        "source_brand",
        "target_brand",
        "embedding_cosine",
        "note_overlap",
        "accord_overlap",
        "brand_equal",
        "name_similarity",
        "suspicion_score",
    ]
    return [column for column in columns if column in frame.columns]


def write_report(path: Path, csv_path: Path, output: pd.DataFrame, args: argparse.Namespace) -> None:
    lines = [
        "# False Negative Audit",
        "",
        "This audit samples high-similarity perfume pairs that are not connected in the local `reminds_me` graph. "
        "The result is a review queue, not proof that the graph is wrong.",
        "",
        "## Configuration",
        "",
        "```json",
        pd.Series(vars(args)).to_json(indent=2),
        "```",
        "",
        f"CSV: `{csv_path}`",
        "",
        f"Suspicious pairs written: {len(output)}",
        "",
        "## Top Suspicious Pairs",
        "",
        dataframe_to_markdown(output[display_columns(output)].head(25)) if not output.empty else "No suspicious pairs found.",
        "",
        "## Limitations",
        "",
        "- High embedding cosine can reflect graph leakage, brand effects, or metadata shortcuts.",
        "- Note and accord overlap are metadata proxies, not sensory-panel validation.",
        "- The audit samples candidate sources by default for runtime control.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
