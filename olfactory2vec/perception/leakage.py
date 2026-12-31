"""Anti-leakage checks for retrieval benchmarks."""

from __future__ import annotations

import re

import pandas as pd


def run_anti_leakage_checks(
    df: pd.DataFrame,
    split_edges: pd.DataFrame,
    train_graph_edges: pd.DataFrame,
    text_columns: tuple[str, ...] = ("description", "Description", "reviews", "review"),
) -> pd.DataFrame:
    """Return check rows; severity is `error` when a check must fail CI."""

    rows: list[dict[str, object]] = []
    rows.append(_edge_split_overlap_check(split_edges))
    rows.append(_train_graph_scope_check(split_edges, train_graph_edges))
    rows.append(_text_label_leakage_check(df, text_columns))
    rows.append(_duplicate_split_leakage_check(df, split_edges))
    return pd.DataFrame(rows)


def assert_no_leakage(checks: pd.DataFrame) -> None:
    errors = checks.loc[checks["severity"].eq("error") & ~checks["passed"]]
    if not errors.empty:
        raise AssertionError(errors.to_string(index=False))


def _edge_split_overlap_check(split_edges: pd.DataFrame) -> dict[str, object]:
    if split_edges.empty:
        return _row("edge_split_overlap", True, "warning", "no edges")
    pairs_by_split = {
        split: set(zip(group["source_idx"].astype(int), group["target_idx"].astype(int)))
        for split, group in split_edges.groupby("split")
    }
    overlap = set()
    splits = list(pairs_by_split)
    for idx, left in enumerate(splits):
        for right in splits[idx + 1 :]:
            overlap |= pairs_by_split[left] & pairs_by_split[right]
    return _row("edge_split_overlap", len(overlap) == 0, "error", f"overlap_pairs={len(overlap)}")


def _train_graph_scope_check(split_edges: pd.DataFrame, train_graph_edges: pd.DataFrame) -> dict[str, object]:
    if split_edges.empty or train_graph_edges.empty:
        return _row("train_graph_scope", True, "warning", "no graph edges")
    allowed = set(
        zip(
            split_edges.loc[split_edges["split"].eq("train"), "source_idx"].astype(int),
            split_edges.loc[split_edges["split"].eq("train"), "target_idx"].astype(int),
        )
    )
    used = set(zip(train_graph_edges["source_idx"].astype(int), train_graph_edges["target_idx"].astype(int)))
    leaked = used - allowed
    return _row("train_graph_scope", len(leaked) == 0, "error", f"non_train_graph_edges={len(leaked)}")


def _text_label_leakage_check(df: pd.DataFrame, text_columns: tuple[str, ...]) -> dict[str, object]:
    pattern = re.compile(r"\b(reminds me|similar to|smells like|dupe for)\b", re.IGNORECASE)
    count = 0
    for column in text_columns:
        if column not in df.columns:
            continue
        count += int(df[column].fillna("").astype(str).map(lambda value: bool(pattern.search(value))).sum())
    return _row("text_label_leakage_markers", count == 0, "warning", f"rows_with_markers={count}")


def _duplicate_split_leakage_check(df: pd.DataFrame, split_edges: pd.DataFrame) -> dict[str, object]:
    if split_edges.empty or not {"brand", "perfume_name"}.issubset(df.columns):
        return _row("duplicate_split_leakage", True, "warning", "insufficient data")
    split_by_source = split_edges[["source_idx", "split"]].drop_duplicates("source_idx")
    work = df.loc[split_by_source["source_idx"].astype(int)].copy()
    work["split"] = split_by_source["split"].to_numpy()
    work["_key"] = (
        work["brand"].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
        + "::"
        + work["perfume_name"].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    )
    leaked = 0
    for _, group in work.groupby("_key"):
        if group["split"].nunique() > 1:
            leaked += 1
    return _row("duplicate_split_leakage", leaked == 0, "warning", f"duplicate_keys_crossing_splits={leaked}")


def _row(name: str, passed: bool, severity: str, details: str) -> dict[str, object]:
    return {"check": name, "passed": bool(passed), "severity": severity, "details": details}
