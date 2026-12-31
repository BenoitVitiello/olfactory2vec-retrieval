"""Embedding-space diagnostics and optional supervised family probes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "olfactory2vec-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "olfactory2vec-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, DEFAULT_OUTPUT_DIR
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.search import load_embeddings

FAMILY_COLUMN_CANDIDATES = (
    "family",
    "olfactive_family",
    "fragrance_family",
    "Family",
    "Olfactive Family",
    "Fragrance Family",
    "olfactive family",
    "fragrance family",
)


def diagnose_embedding_space(
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    sample_pairs: int = 100_000,
    nn_sample: int = 2_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, Path, Path]:
    """Measure cosine-distance contrast and save diagnostic plots."""

    index = load_embeddings(embeddings_dir)
    embeddings = index["perfume_embeddings"].astype(np.float32)
    output_path = Path(output_dir)
    figures_dir = output_path / "figures"
    reports_dir = output_path / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    left = rng.integers(0, n, size=sample_pairs)
    right = rng.integers(0, n, size=sample_pairs)
    same = left == right
    while same.any():
        right[same] = rng.integers(0, n, size=int(same.sum()))
        same = left == right

    random_cos = np.clip(np.sum(embeddings[left] * embeddings[right], axis=1), -1.0, 1.0)
    random_dist = 1.0 - random_cos

    sample_idx = rng.choice(n, size=min(nn_sample, n), replace=False)
    nn_cos = np.clip(_nearest_neighbor_cosines(embeddings, sample_idx), -1.0, 1.0)
    nn_dist = 1.0 - nn_cos

    metrics = _distribution_metrics(random_cos, random_dist, nn_cos, nn_dist)
    metrics_path = reports_dir / "distance_distribution_metrics.csv"
    samples_path = reports_dir / "distance_distribution_samples.csv"
    figure_path = figures_dir / "distance_distribution.png"
    metrics.to_csv(metrics_path, index=False)
    pd.DataFrame(
        {
            "random_cosine_similarity": random_cos,
            "random_cosine_distance": random_dist,
        }
    ).to_csv(samples_path, index=False)
    _plot_distance_distribution(random_dist, nn_dist, figure_path)
    return metrics, metrics_path, figure_path


def evaluate_family_probe(
    data_path: str | Path,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    min_family_count: int = 20,
    seed: int = 42,
) -> tuple[dict[str, Any], Path]:
    """Train a linear family probe if a reliable family column is available."""

    output_path = Path(output_dir)
    reports_dir = output_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "family_probe_report.txt"

    raw_df = load_perfume_csv(data_path)
    family_column = _find_family_column(raw_df)
    if family_column is None:
        result = {
            "status": "skipped",
            "reason": "No reliable olfactive family column found in the CSV.",
        }
        report_path.write_text(
            "Family probe skipped\n\n"
            "No reliable olfactive family column found in the CSV. "
            "Main accords were not treated as supervised family labels.\n",
            encoding="utf-8",
        )
        return result, report_path

    df = preprocess_perfumes(raw_df)
    index = load_embeddings(embeddings_dir)
    metadata = index["perfume_metadata"]
    embeddings = index["perfume_embeddings"]
    aligned = metadata[["perfume_id"]].merge(
        df[["perfume_id", family_column]],
        on="perfume_id",
        how="left",
    )
    labels = aligned[family_column].fillna("").astype(str).str.strip()
    valid = labels != ""
    counts = labels[valid].value_counts()
    keep_labels = set(counts[counts >= min_family_count].index)
    valid = valid & labels.isin(keep_labels)

    if valid.sum() < 100 or len(keep_labels) < 2:
        result = {
            "status": "skipped",
            "reason": "Not enough labeled examples after filtering.",
            "family_column": family_column,
            "usable_examples": int(valid.sum()),
            "families": len(keep_labels),
        }
        report_path.write_text(str(result) + "\n", encoding="utf-8")
        return result, report_path

    x = embeddings[valid.to_numpy()]
    y = labels[valid].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(x_train, y_train)
    accuracy = float(clf.score(x_test, y_test))
    report = classification_report(y_test, clf.predict(x_test), zero_division=0)
    result = {
        "status": "ok",
        "family_column": family_column,
        "accuracy": accuracy,
        "usable_examples": int(valid.sum()),
        "families": len(keep_labels),
    }
    report_path.write_text(
        "Family linear probe\n\n"
        f"family_column: {family_column}\n"
        f"accuracy: {accuracy:.4f}\n"
        f"usable_examples: {int(valid.sum())}\n"
        f"families: {len(keep_labels)}\n\n"
        f"{report}\n",
        encoding="utf-8",
    )
    return result, report_path


def _nearest_neighbor_cosines(
    embeddings: np.ndarray,
    sample_idx: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    results: list[np.ndarray] = []
    for start in range(0, len(sample_idx), batch_size):
        idx = sample_idx[start : start + batch_size]
        sims = embeddings[idx] @ embeddings.T
        for row, original_idx in enumerate(idx):
            sims[row, original_idx] = -np.inf
        results.append(np.max(sims, axis=1))
    return np.concatenate(results)


def _distribution_metrics(
    random_cos: np.ndarray,
    random_dist: np.ndarray,
    nn_cos: np.ndarray,
    nn_dist: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name, values in {
        "random_cosine_similarity": random_cos,
        "random_cosine_distance": random_dist,
        "nearest_neighbor_cosine_similarity": nn_cos,
        "nearest_neighbor_cosine_distance": nn_dist,
    }.items():
        rows.append(
            {
                "metric": name,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p01": float(np.quantile(values, 0.01)),
                "p05": float(np.quantile(values, 0.05)),
                "p50": float(np.quantile(values, 0.50)),
                "p95": float(np.quantile(values, 0.95)),
                "p99": float(np.quantile(values, 0.99)),
            }
        )
    return pd.DataFrame(rows)


def _plot_distance_distribution(
    random_dist: np.ndarray,
    nn_dist: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.hist(random_dist, bins=80, alpha=0.65, density=True, label="random pairs")
    ax.hist(nn_dist, bins=80, alpha=0.65, density=True, label="nearest neighbors")
    ax.set_title("Cosine-distance distribution")
    ax.set_xlabel("cosine distance")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _find_family_column(df: pd.DataFrame) -> str | None:
    lower_to_original = {column.lower(): column for column in df.columns}
    for candidate in FAMILY_COLUMN_CANDIDATES:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]
    return None
