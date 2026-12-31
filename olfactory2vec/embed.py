"""Embedding export utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from olfactory2vec.advanced_export import write_export_manifest
from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, LAYER_COLUMNS, LAYER_IDS, LAYER_WEIGHTS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.model import load_model_checkpoint
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.train import resolve_device
from olfactory2vec.vocabulary import NoteVocabulary


def export_embeddings(
    data_path: str | Path,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    model_path: str | Path | None = None,
    vocab_path: str | Path | None = None,
    batch_size: int = 512,
    device: str = "auto",
    df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute and save perfume and note embeddings after training."""

    output_dir = Path(embeddings_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path) if model_path is not None else output_dir / "model.pt"
    vocab_path = Path(vocab_path) if vocab_path is not None else output_dir / "vocab.json"

    vocab = NoteVocabulary.load(vocab_path)
    model, _ = load_model_checkpoint(model_path, map_location="cpu")
    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()

    df = preprocess_perfumes(load_perfume_csv(data_path)) if df is None else df.reset_index(drop=True)
    perfume_embeddings = compute_perfume_embeddings(
        df=df,
        vocab=vocab,
        model=model,
        batch_size=batch_size,
        device=torch_device,
    )

    with torch.no_grad():
        note_embeddings = model.projected_note_embeddings().detach().cpu().numpy().astype(np.float32)
    note_embeddings = _l2_normalize(note_embeddings)

    np.save(output_dir / "perfume_embeddings.npy", perfume_embeddings)
    np.save(output_dir / "note_embeddings.npy", note_embeddings)
    _build_perfume_metadata(df).to_csv(output_dir / "perfume_metadata.csv", index=False)
    _build_note_metadata(vocab).to_csv(output_dir / "note_metadata.csv", index=False)
    write_export_manifest(output_dir)

    return perfume_embeddings, note_embeddings


def compute_perfume_embeddings(
    df: pd.DataFrame,
    vocab: NoteVocabulary,
    model: nn.Module,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Compute model perfume embeddings for every row in a preprocessed DataFrame."""

    torch_device = torch.device(device)
    occurrences = [_perfume_occurrences(row, vocab) for _, row in df.iterrows()]
    embeddings: list[np.ndarray] = []

    for start in range(0, len(occurrences), batch_size):
        batch_occurrences = occurrences[start : start + batch_size]
        batch = _collate_occurrences(batch_occurrences)
        with torch.no_grad():
            model_kwargs = {}
            if getattr(model, "uses_perfume_indices", False):
                model_kwargs["perfume_indices"] = _batch_perfume_indices(
                    df.iloc[start : start + len(batch_occurrences)],
                    start=start,
                    model=model,
                    device=torch_device,
                )
            z = model(
                batch["note_ids"].to(torch_device),
                batch["layer_ids"].to(torch_device),
                batch["weights"].to(torch_device),
                batch["mask"].to(torch_device),
                **model_kwargs,
            )
        embeddings.append(z.detach().cpu().numpy().astype(np.float32))

    if not embeddings:
        embedding_dim = int(getattr(model, "embedding_dim", 0))
        return np.empty((0, embedding_dim), dtype=np.float32)
    return _l2_normalize(np.vstack(embeddings).astype(np.float32))


def _perfume_occurrences(row: pd.Series, vocab: NoteVocabulary) -> list[tuple[int, int, float]]:
    occurrences: list[tuple[int, int, float]] = []
    for layer_name, column in LAYER_COLUMNS.items():
        layer_id = LAYER_IDS[layer_name]
        layer_weight = float(LAYER_WEIGHTS[layer_name])
        for note in row.get(column, []) or []:
            occurrences.append((vocab.get_id(note), layer_id, layer_weight))
    if not occurrences:
        occurrences.append((vocab.get_id(""), LAYER_IDS["heart"], 1.0))
    return occurrences


def _collate_occurrences(
    batch_occurrences: list[list[tuple[int, int, float]]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(occurrences) for occurrences in batch_occurrences)
    batch_size = len(batch_occurrences)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for row_idx, occurrences in enumerate(batch_occurrences):
        for col_idx, (note_id, layer_id, weight) in enumerate(occurrences):
            note_ids[row_idx, col_idx] = note_id
            layer_ids[row_idx, col_idx] = layer_id
            weights[row_idx, col_idx] = weight
            mask[row_idx, col_idx] = True

    return {"note_ids": note_ids, "layer_ids": layer_ids, "weights": weights, "mask": mask}


def _batch_perfume_indices(
    df_batch: pd.DataFrame,
    start: int,
    model: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    id_to_index = getattr(model, "perfume_id_to_index", None)
    if isinstance(id_to_index, dict) and "perfume_id" in df_batch.columns:
        indices = [
            int(id_to_index.get(str(perfume_id), start + offset))
            for offset, perfume_id in enumerate(df_batch["perfume_id"].tolist())
        ]
    else:
        indices = list(range(start, start + len(df_batch)))
    return torch.tensor(indices, dtype=torch.long, device=device)


def _build_perfume_metadata(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "perfume_id",
        "perfume_name",
        "brand",
        "gender",
        "rating_value",
        "rating_count",
        "year",
        "top_notes",
        "heart_notes",
        "base_notes",
        "accords",
        "url",
    ]
    metadata = df[[column for column in columns if column in df.columns]].copy()
    for column in ("top_notes", "heart_notes", "base_notes", "accords"):
        if column in metadata.columns:
            metadata[column] = metadata[column].apply(lambda values: ", ".join(values or []))
    return metadata


def _build_note_metadata(vocab: NoteVocabulary) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "note_id": list(range(len(vocab))),
            "note": vocab.id_to_note,
            "frequency": [int(vocab.frequencies.get(note, 0)) for note in vocab.id_to_note],
        }
    )


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)
