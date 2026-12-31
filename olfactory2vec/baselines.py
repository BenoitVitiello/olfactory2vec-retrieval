"""Weighted bag-of-notes baseline embeddings."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from olfactory2vec.config import LAYER_COLUMNS, LAYER_WEIGHTS
from olfactory2vec.vocabulary import NoteVocabulary


def build_baseline_embeddings(
    df: pd.DataFrame,
    vocab: NoteVocabulary,
    use_accords: bool = True,
    accord_weight: float = 0.7,
) -> np.ndarray:
    """Build L2-normalized weighted bag-of-notes perfume vectors."""

    accord_to_id = _build_accord_vocab(df) if use_accords else {}
    dim = len(vocab) + len(accord_to_id)
    embeddings = np.zeros((len(df), dim), dtype=np.float32)

    for row_idx, (_, row) in enumerate(df.iterrows()):
        for layer_name, column in LAYER_COLUMNS.items():
            layer_weight = LAYER_WEIGHTS[layer_name]
            for note in row.get(column, []) or []:
                embeddings[row_idx, vocab.get_id(note)] += layer_weight

        if use_accords:
            offset = len(vocab)
            for accord in row.get("accords", []) or []:
                accord_id = accord_to_id.get(accord)
                if accord_id is not None:
                    embeddings[row_idx, offset + accord_id] += accord_weight

    return _l2_normalize(embeddings)


def save_baseline_embeddings(
    path: str | Path,
    embeddings: np.ndarray,
    metadata: pd.DataFrame | None = None,
) -> None:
    """Save baseline embeddings and optional perfume ids."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"embeddings": embeddings.astype(np.float32)}
    if metadata is not None and "perfume_id" in metadata.columns:
        payload["perfume_ids"] = metadata["perfume_id"].astype(str).to_numpy()
    np.savez_compressed(output_path, **payload)


def load_baseline_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    """Load a baseline embedding archive."""

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Baseline embeddings not found at {input_path}")
    with np.load(input_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _build_accord_vocab(df: pd.DataFrame) -> dict[str, int]:
    counter: Counter[str] = Counter()
    if "accords" in df.columns:
        for accords in df["accords"]:
            counter.update(accords or [])
    return {
        accord: idx
        for idx, (accord, _) in enumerate(sorted(counter.items(), key=lambda item: (-item[1], item[0])))
    }


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)
