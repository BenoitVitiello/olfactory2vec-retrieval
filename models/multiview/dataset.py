"""Dataset construction for multi-view fragrance contrastive learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import Dataset

from olfactory2vec.preprocessing import normalize_note


NOTE_COLUMNS = ("top_notes", "heart_notes", "base_notes")


@dataclass(frozen=True)
class MetadataField:
    """One categorical metadata field and its cardinality."""

    name: str
    cardinality: int


@dataclass(frozen=True)
class GraphViewArtifact:
    """Train-only graph features and per-row availability."""

    features: np.ndarray
    available: np.ndarray


@dataclass
class MultiviewTensorStore:
    """Aligned tensors for all perfume views."""

    top_note_ids: np.ndarray
    heart_note_ids: np.ndarray
    base_note_ids: np.ndarray
    accord_vectors: np.ndarray
    metadata_ids: np.ndarray
    graph_features: np.ndarray
    graph_available: np.ndarray
    note_vocab: dict[str, int]
    accord_vocab: dict[str, int]
    metadata_fields: list[MetadataField]
    active_view_dimensions: dict[str, int]

    @property
    def perfume_count(self) -> int:
        return int(self.top_note_ids.shape[0])

    @property
    def note_vocab_size(self) -> int:
        return int(max(self.note_vocab.values(), default=0) + 1)

    @property
    def accord_dim(self) -> int:
        return int(self.accord_vectors.shape[1])

    @property
    def graph_dim(self) -> int:
        return int(self.graph_features.shape[1])

    def batch(self, indices: torch.Tensor | np.ndarray | list[int], device: torch.device) -> dict[str, torch.Tensor]:
        """Return a device-local batch dictionary for selected perfume indices."""

        if isinstance(indices, torch.Tensor):
            idx = indices.detach().cpu().numpy().astype(np.int64)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        return {
            "top_note_ids": torch.tensor(self.top_note_ids[idx], dtype=torch.long, device=device),
            "heart_note_ids": torch.tensor(self.heart_note_ids[idx], dtype=torch.long, device=device),
            "base_note_ids": torch.tensor(self.base_note_ids[idx], dtype=torch.long, device=device),
            "accord_vectors": torch.tensor(self.accord_vectors[idx], dtype=torch.float32, device=device),
            "metadata_ids": torch.tensor(self.metadata_ids[idx], dtype=torch.long, device=device),
            "graph_features": torch.tensor(self.graph_features[idx], dtype=torch.float32, device=device),
            "graph_available": torch.tensor(self.graph_available[idx], dtype=torch.bool, device=device),
        }


class PerfumeIndexDataset(Dataset[torch.Tensor]):
    """Dataset yielding perfume indices for multi-view training."""

    def __init__(self, perfume_count: int) -> None:
        self.indices = torch.arange(int(perfume_count), dtype=torch.long)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.indices[idx]


class GraphTripletDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Dataset over graph-supervision triples."""

    def __init__(self, triples: pd.DataFrame) -> None:
        self.anchor = torch.tensor(triples["source_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.positive = torch.tensor(triples["positive_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.negative = torch.tensor(triples["negative_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.weight = torch.tensor(triples["positive_weight"].to_numpy(dtype=np.float32), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.anchor[idx], self.positive[idx], self.negative[idx], self.weight[idx]


class GraphContrastiveDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Dataset over graph-positive pairs with optional hard negatives."""

    def __init__(self, pairs: pd.DataFrame) -> None:
        self.anchor = torch.tensor(pairs["source_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.positive = torch.tensor(pairs["positive_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        negative_values = pairs.get("negative_idx", pd.Series(-1, index=pairs.index)).fillna(-1)
        self.negative = torch.tensor(negative_values.to_numpy(dtype=np.int64), dtype=torch.long)
        self.weight = torch.tensor(pairs["positive_weight"].to_numpy(dtype=np.float32), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.anchor[idx], self.positive[idx], self.negative[idx], self.weight[idx]


def build_multiview_tensor_store(
    df: pd.DataFrame,
    train_edges: pd.DataFrame | None = None,
    max_notes_per_layer: int = 12,
    min_note_freq: int = 1,
    min_accord_freq: int = 1,
    metadata_columns: Iterable[str] = ("brand", "gender", "year"),
    graph_dim: int = 64,
    seed: int = 42,
    graph_missing_strategy: str = "legacy_random",
    include_graph_view: bool = True,
) -> MultiviewTensorStore:
    """Build all available perfume views from local metadata and train graph edges."""

    note_vocab = build_note_vocab(df, min_note_freq=min_note_freq)
    accord_vocab = build_accord_vocab(df, min_accord_freq=min_accord_freq)
    top_note_ids = encode_note_layer(df, "top_notes", note_vocab, max_notes_per_layer)
    heart_note_ids = encode_note_layer(df, "heart_notes", note_vocab, max_notes_per_layer)
    base_note_ids = encode_note_layer(df, "base_notes", note_vocab, max_notes_per_layer)
    accord_vectors = encode_accords(df, accord_vocab)
    metadata_ids, metadata_fields = encode_metadata_fields(df, metadata_columns)
    if include_graph_view:
        graph_view = build_graph_view_artifact(
            train_edges,
            num_items=len(df),
            dimension=graph_dim,
            seed=seed,
            missing_strategy=graph_missing_strategy,
        )
    else:
        graph_view = GraphViewArtifact(
            features=np.zeros((len(df), 0), dtype=np.float32),
            available=np.zeros(len(df), dtype=bool),
        )
    graph_features = graph_view.features
    active_view_dimensions = {
        "note": int(max_notes_per_layer * 3),
        "accord": int(accord_vectors.shape[1]),
        "metadata": int(metadata_ids.shape[1]),
        "graph": int(graph_features.shape[1]),
    }
    return MultiviewTensorStore(
        top_note_ids=top_note_ids,
        heart_note_ids=heart_note_ids,
        base_note_ids=base_note_ids,
        accord_vectors=accord_vectors,
        metadata_ids=metadata_ids,
        graph_features=graph_features,
        graph_available=graph_view.available,
        note_vocab=note_vocab,
        accord_vocab=accord_vocab,
        metadata_fields=metadata_fields,
        active_view_dimensions=active_view_dimensions,
    )


def build_note_vocab(df: pd.DataFrame, min_note_freq: int = 1) -> dict[str, int]:
    """Build a note vocabulary with 0 reserved for padding/unknown."""

    counts: dict[str, int] = {}
    for column in NOTE_COLUMNS:
        for values in df.get(column, []):
            for note in values or []:
                normalized = normalize_note(note)
                if normalized:
                    counts[normalized] = counts.get(normalized, 0) + 1
    notes = sorted(note for note, count in counts.items() if count >= int(min_note_freq))
    return {"<pad>": 0, **{note: idx + 1 for idx, note in enumerate(notes)}}


def build_accord_vocab(df: pd.DataFrame, min_accord_freq: int = 1) -> dict[str, int]:
    """Build an accord vocabulary."""

    counts: dict[str, int] = {}
    for values in df.get("accords", []):
        for accord in values or []:
            normalized = normalize_note(accord)
            if normalized:
                counts[normalized] = counts.get(normalized, 0) + 1
    return {
        accord: idx
        for idx, accord in enumerate(sorted(accord for accord, count in counts.items() if count >= int(min_accord_freq)))
    }


def encode_note_layer(
    df: pd.DataFrame,
    column: str,
    note_vocab: dict[str, int],
    max_notes: int,
) -> np.ndarray:
    """Encode one note layer as fixed-width padded note IDs."""

    output = np.zeros((len(df), int(max_notes)), dtype=np.int64)
    for row_idx, values in enumerate(df.get(column, [[] for _ in range(len(df))])):
        ids: list[int] = []
        for note in values or []:
            note_id = note_vocab.get(normalize_note(note), 0)
            if note_id > 0 and note_id not in ids:
                ids.append(note_id)
        ids = ids[: int(max_notes)]
        if ids:
            output[row_idx, : len(ids)] = np.asarray(ids, dtype=np.int64)
    return output


def encode_accords(df: pd.DataFrame, accord_vocab: dict[str, int]) -> np.ndarray:
    """Encode accords as a multi-hot vector."""

    output = np.zeros((len(df), len(accord_vocab)), dtype=np.float32)
    if not accord_vocab:
        return output
    for row_idx, values in enumerate(df.get("accords", [[] for _ in range(len(df))])):
        for accord in values or []:
            accord_id = accord_vocab.get(normalize_note(accord))
            if accord_id is not None:
                output[row_idx, accord_id] = 1.0
    return output


def encode_metadata_fields(
    df: pd.DataFrame,
    metadata_columns: Iterable[str],
) -> tuple[np.ndarray, list[MetadataField]]:
    """Encode categorical metadata fields with 0 reserved for missing/unknown."""

    encoded_columns: list[np.ndarray] = []
    fields: list[MetadataField] = []
    for column in metadata_columns:
        if column not in df.columns:
            continue
        values = df[column]
        if column == "year":
            normalized = values.apply(_year_bucket)
        else:
            normalized = values.fillna("").astype(str).str.strip().str.lower()
        counts = normalized.value_counts(dropna=False)
        categories = [value for value in counts.index.tolist() if str(value)]
        if not categories:
            continue
        mapping = {str(value): idx + 1 for idx, value in enumerate(sorted(str(value) for value in categories))}
        encoded = normalized.astype(str).map(mapping).fillna(0).astype(np.int64).to_numpy()
        encoded_columns.append(encoded)
        fields.append(MetadataField(name=str(column), cardinality=max(mapping.values(), default=0) + 1))
    if not encoded_columns:
        return np.zeros((len(df), 0), dtype=np.int64), []
    return np.vstack(encoded_columns).T.astype(np.int64), fields


def build_graph_view(
    train_edges: pd.DataFrame | None,
    num_items: int,
    dimension: int,
    seed: int,
) -> np.ndarray:
    """Build the legacy random-filled train-only graph SVD view."""

    return build_graph_view_artifact(
        train_edges,
        num_items=num_items,
        dimension=dimension,
        seed=seed,
        missing_strategy="legacy_random",
    ).features


def build_graph_view_artifact(
    train_edges: pd.DataFrame | None,
    num_items: int,
    dimension: int,
    seed: int,
    missing_strategy: str = "zero",
) -> GraphViewArtifact:
    """Build graph SVD features and mark nodes incident to a train edge."""

    dimension = int(dimension)
    strategy = str(missing_strategy)
    if strategy not in {"zero", "legacy_random"}:
        raise ValueError("graph missing strategy must be 'zero' or 'legacy_random'")
    available = np.zeros(int(num_items), dtype=bool)
    if dimension <= 0:
        return GraphViewArtifact(
            features=np.zeros((int(num_items), 0), dtype=np.float32),
            available=available,
        )
    if train_edges is None or train_edges.empty:
        features = (
            deterministic_dense(int(num_items), dimension, seed=seed)
            if strategy == "legacy_random"
            else np.zeros((int(num_items), dimension), dtype=np.float32)
        )
        return GraphViewArtifact(features=features, available=available)
    rows = train_edges["source_idx"].astype(int).to_numpy()
    cols = train_edges["target_idx"].astype(int).to_numpy()
    valid = (rows >= 0) & (rows < int(num_items)) & (cols >= 0) & (cols < int(num_items))
    if not valid.any():
        features = (
            deterministic_dense(int(num_items), dimension, seed=seed)
            if strategy == "legacy_random"
            else np.zeros((int(num_items), dimension), dtype=np.float32)
        )
        return GraphViewArtifact(features=features, available=available)
    weights = train_edges.get("edge_weight", pd.Series(1.0, index=train_edges.index)).astype(float).to_numpy()
    matrix = sp.csr_matrix((weights[valid], (rows[valid], cols[valid])), shape=(int(num_items), int(num_items)), dtype=np.float32)
    matrix = matrix + matrix.T
    available = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    if matrix.nnz == 0:
        features = (
            deterministic_dense(int(num_items), dimension, seed=seed)
            if strategy == "legacy_random"
            else np.zeros((int(num_items), dimension), dtype=np.float32)
        )
        return GraphViewArtifact(features=features, available=available)
    target_dim = min(dimension, max(1, min(matrix.shape[0] - 1, matrix.shape[1] - 1)))
    reducer = TruncatedSVD(n_components=target_dim, random_state=seed)
    dense = reducer.fit_transform(matrix).astype(np.float32)
    if dense.shape[1] < dimension:
        dense = np.pad(dense, ((0, 0), (0, dimension - dense.shape[1])), mode="constant")
    if strategy == "legacy_random":
        dense = fill_zero_rows(dense, seed=seed)
    else:
        dense = dense.copy()
        dense[~available] = 0.0
    return GraphViewArtifact(
        features=l2_normalize_numpy(dense),
        available=available.astype(bool),
    )


def deterministic_dense(rows: int, dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize_numpy(rng.normal(size=(rows, dimension)).astype(np.float32))


def fill_zero_rows(values: np.ndarray, seed: int) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1)
    zero = norms <= 1e-12
    if zero.any():
        values = values.copy()
        values[zero] = deterministic_dense(int(zero.sum()), values.shape[1], seed=seed + 19)
    return values


def l2_normalize_numpy(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _year_bucket(value: object) -> str:
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return ""
    if year <= 0:
        return ""
    return str((year // 5) * 5)
