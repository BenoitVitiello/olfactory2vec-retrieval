"""Audit possible noise in the local `reminds_me` graph."""

from __future__ import annotations

import argparse
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olfactory2vec.perception.triplet_experiment import (
    dataframe_to_markdown,
    load_perfume_frame,
    load_standard_splits,
    positive_edges,
)


DEFAULT_RUN_DIR = Path("outputs/experiments/graph_noise_audit")
DEFAULT_REPORT = Path("reports/graph_noise_audit.md")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_perfume_frame(args.metadata)
    splits = load_standard_splits(args.splits_dir)
    edges = load_positive_graph_edges(splits, positive_threshold=args.positive_threshold)
    note_sets = [note_set(row) for _, row in df.iterrows()]
    accord_sets = [set(row.get("accords", []) or []) for _, row in df.iterrows()]

    edge_rows = score_graph_edges(df, edges, note_sets, accord_sets)
    noisy_edges = edge_rows.loc[
        (edge_rows["note_overlap"] <= args.low_note_overlap)
        & (edge_rows["accord_overlap"] <= args.low_accord_overlap)
    ].sort_values(["noise_score", "edge_weight"], ascending=[False, False])
    if args.limit > 0:
        noisy_edges = noisy_edges.head(args.limit)

    hubs = find_hubs(df, edges, edge_rows, top_n=args.hub_limit)
    duplicate_clusters = find_duplicate_flanker_clusters(df, max_group_size=args.max_duplicate_group_size)

    noisy_path = run_dir / "noisy_edges.csv"
    hubs_path = run_dir / "hubs.csv"
    duplicate_path = run_dir / "duplicate_flanker_clusters.csv"
    noisy_edges.to_csv(noisy_path, index=False)
    hubs.to_csv(hubs_path, index=False)
    duplicate_clusters.to_csv(duplicate_path, index=False)
    write_report(report_path, noisy_path, hubs_path, duplicate_path, noisy_edges, hubs, duplicate_clusters, args)

    print(f"noisy_edges: {noisy_path}")
    print(f"hubs: {hubs_path}")
    print(f"duplicate_flanker_clusters: {duplicate_path}")
    print(f"report: {report_path}")
    if not noisy_edges.empty:
        print(dataframe_to_markdown(noisy_edges[display_edge_columns(noisy_edges)].head(12)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--splits-dir", default="outputs/splits")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--low-note-overlap", type=float, default=0.02)
    parser.add_argument("--low-accord-overlap", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--hub-limit", type=int, default=100)
    parser.add_argument("--max-duplicate-group-size", type=int, default=30)
    return parser.parse_args()


def load_positive_graph_edges(splits: dict[str, pd.DataFrame], positive_threshold: float) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split_name, frame in splits.items():
        positives = positive_edges(frame, positive_threshold=positive_threshold)
        if positives.empty:
            continue
        positives = positives.copy()
        positives["split"] = split_name
        frames.append(positives)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(["source_idx", "target_idx"])


def score_graph_edges(
    df: pd.DataFrame,
    edges: pd.DataFrame,
    note_sets: list[set[str]],
    accord_sets: list[set[str]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for edge in edges.itertuples(index=False):
        source_idx = int(edge.source_idx)
        target_idx = int(edge.target_idx)
        if not (0 <= source_idx < len(df) and 0 <= target_idx < len(df)):
            continue
        source = df.iloc[source_idx]
        target = df.iloc[target_idx]
        note_overlap = jaccard(note_sets[source_idx], note_sets[target_idx])
        accord_overlap = jaccard(accord_sets[source_idx], accord_sets[target_idx])
        name_sim = name_similarity(source.get("perfume_name", ""), target.get("perfume_name", ""))
        same_brand = same_nonempty(source.get("brand", ""), target.get("brand", ""))
        structural_support = max(note_overlap, accord_overlap, 0.25 * float(same_brand), 0.20 * name_sim)
        rows.append(
            {
                "split": getattr(edge, "split", ""),
                "source_idx": source_idx,
                "target_idx": target_idx,
                "source_id": source.get("perfume_id", ""),
                "target_id": target.get("perfume_id", ""),
                "source_name": source.get("perfume_name", ""),
                "target_name": target.get("perfume_name", ""),
                "source_brand": source.get("brand", ""),
                "target_brand": target.get("brand", ""),
                "wilson_score": float(getattr(edge, "wilson_score", np.nan)),
                "edge_weight": float(getattr(edge, "edge_weight", np.nan)),
                "note_overlap": note_overlap,
                "accord_overlap": accord_overlap,
                "same_brand": same_brand,
                "name_similarity": name_sim,
                "noise_score": max(0.0, 1.0 - structural_support),
                "shared_notes": ", ".join(sorted(note_sets[source_idx].intersection(note_sets[target_idx]))[:12]),
                "shared_accords": ", ".join(sorted(accord_sets[source_idx].intersection(accord_sets[target_idx]))[:12]),
            }
        )
    return pd.DataFrame(rows)


def find_hubs(df: pd.DataFrame, edges: pd.DataFrame, edge_rows: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame()
    source_degree = edges.groupby("source_idx").size().rename("out_degree")
    target_degree = edges.groupby("target_idx").size().rename("in_degree")
    degrees = pd.concat([source_degree, target_degree], axis=1).fillna(0)
    degrees["degree"] = degrees["out_degree"] + degrees["in_degree"]
    avg_noise = pd.concat(
        [
            edge_rows.groupby("source_idx")["noise_score"].mean(),
            edge_rows.groupby("target_idx")["noise_score"].mean(),
        ],
        axis=1,
    ).mean(axis=1).rename("avg_noise_score")
    degrees = degrees.join(avg_noise, how="left").fillna({"avg_noise_score": 0.0})
    rows: list[dict[str, Any]] = []
    for idx, row in degrees.sort_values(["degree", "avg_noise_score"], ascending=False).head(int(top_n)).iterrows():
        perfume = df.iloc[int(idx)]
        rows.append(
            {
                "perfume_idx": int(idx),
                "perfume_id": perfume.get("perfume_id", ""),
                "perfume_name": perfume.get("perfume_name", ""),
                "brand": perfume.get("brand", ""),
                "degree": int(row["degree"]),
                "out_degree": int(row["out_degree"]),
                "in_degree": int(row["in_degree"]),
                "avg_noise_score": float(row["avg_noise_score"]),
            }
        )
    return pd.DataFrame(rows)


def find_duplicate_flanker_clusters(df: pd.DataFrame, max_group_size: int) -> pd.DataFrame:
    grouped: dict[tuple[str, str], list[int]] = {}
    names = df.get("perfume_name", pd.Series("", index=df.index)).fillna("").astype(str)
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str)
    for idx, (brand, name) in enumerate(zip(brands, names)):
        normalized_brand = normalize_text(brand)
        normalized_name = normalize_text(name)
        prefix = " ".join(normalized_name.split()[:2])
        if normalized_brand and prefix:
            grouped.setdefault((normalized_brand, prefix), []).append(idx)
    rows: list[dict[str, Any]] = []
    for (brand, prefix), indices in grouped.items():
        if not (1 < len(indices) <= int(max_group_size)):
            continue
        labels = [f"{df.iloc[idx].get('perfume_name', '')} ({df.iloc[idx].get('perfume_id', '')})" for idx in indices]
        avg_name_similarity = average_name_similarity([df.iloc[idx].get("perfume_name", "") for idx in indices])
        rows.append(
            {
                "brand": brand,
                "name_prefix": prefix,
                "cluster_size": len(indices),
                "avg_name_similarity": avg_name_similarity,
                "perfume_indices": ", ".join(str(idx) for idx in indices),
                "perfumes": " | ".join(labels[:20]),
            }
        )
    return pd.DataFrame(rows).sort_values(["cluster_size", "avg_name_similarity"], ascending=False).reset_index(drop=True)


def note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(str(note) for note in (row.get(column, []) or []) if str(note))
    return notes


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left.intersection(right)) / max(len(left.union(right)), 1)


def same_nonempty(left: object, right: object) -> bool:
    left_text = normalize_text(left)
    right_text = normalize_text(right)
    return bool(left_text and left_text == right_text)


def name_similarity(left: object, right: object) -> float:
    return float(SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio())


def average_name_similarity(names: list[object]) -> float:
    if len(names) < 2:
        return 1.0
    values = []
    for left_idx, left in enumerate(names):
        for right in names[left_idx + 1 :]:
            values.append(name_similarity(left, right))
    return float(np.mean(values)) if values else 1.0


def normalize_text(value: object) -> str:
    return " ".join(str(value).lower().replace("-", " ").replace("_", " ").split())


def display_edge_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "source_name",
        "target_name",
        "source_brand",
        "target_brand",
        "wilson_score",
        "note_overlap",
        "accord_overlap",
        "same_brand",
        "name_similarity",
        "noise_score",
    ]
    return [column for column in columns if column in frame.columns]


def write_report(
    path: Path,
    noisy_path: Path,
    hubs_path: Path,
    duplicate_path: Path,
    noisy_edges: pd.DataFrame,
    hubs: pd.DataFrame,
    duplicate_clusters: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Graph Noise Audit",
        "",
        "This audit flags graph edges and graph structures that deserve review. "
        "It uses metadata overlap only and does not prove an edge is wrong.",
        "",
        "## Configuration",
        "",
        "```json",
        pd.Series(vars(args)).to_json(indent=2),
        "```",
        "",
        f"Noisy edges CSV: `{noisy_path}`",
        f"Hubs CSV: `{hubs_path}`",
        f"Duplicate/flanker clusters CSV: `{duplicate_path}`",
        "",
        "## Low-Overlap Graph Edges",
        "",
        dataframe_to_markdown(noisy_edges[display_edge_columns(noisy_edges)].head(25)) if not noisy_edges.empty else "No low-overlap edges found.",
        "",
        "## High-Degree Hubs",
        "",
        dataframe_to_markdown(hubs.head(25)) if not hubs.empty else "No hubs found.",
        "",
        "## Duplicate Or Flanker Clusters",
        "",
        dataframe_to_markdown(duplicate_clusters.head(25)) if not duplicate_clusters.empty else "No duplicate/flanker clusters found.",
        "",
        "## Limitations",
        "",
        "- Low note or accord overlap can still be a valid community-similarity relation.",
        "- High-degree perfumes can be legitimate reference fragrances, not only noisy hubs.",
        "- Duplicate/flanker detection uses local brand/name heuristics.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
