"""Hybrid metric-learning encoder and training variants."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.perception.features import FeatureBlock
from olfactory2vec.perception.losses import metric_loss
from olfactory2vec.perception.models import (
    ModelArtifact,
    entity_embeddings_from_perfumes,
    l2_normalize,
    reduce_feature_matrix,
    set_torch_seed,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalInputs:
    """Dense per-signal inputs for the hybrid encoder."""

    arrays: dict[str, np.ndarray]
    dimensions: dict[str, int]


class HybridMetricEncoder(nn.Module):
    """Modular encoder with per-signal towers and learned gated fusion."""

    def __init__(
        self,
        input_dims: dict[str, int],
        hidden_dim: int,
        embedding_dim: int,
        dropout: float = 0.05,
        view_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.view_dropout = float(view_dropout)
        self.signal_names = [name for name, dim in input_dims.items() if dim > 0]
        self.towers = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(input_dims[name], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for name in self.signal_names
            }
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * max(len(self.signal_names), 1), max(hidden_dim, 1)),
            nn.ReLU(),
            nn.Linear(max(hidden_dim, 1), max(len(self.signal_names), 1)),
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        tower_outputs = [self.towers[name](inputs[name]) for name in self.signal_names]
        if not tower_outputs:
            raise ValueError("HybridMetricEncoder received no input signals")
        stacked = torch.stack(tower_outputs, dim=1)
        if self.training and self.view_dropout > 0 and len(tower_outputs) > 1:
            keep = torch.rand(stacked.shape[:2], device=stacked.device) >= self.view_dropout
            all_dropped = ~keep.any(dim=1)
            if all_dropped.any():
                keep[all_dropped, 0] = True
            stacked = stacked * keep.unsqueeze(-1)
        gate_logits = self.gate(torch.cat(tower_outputs, dim=1))
        if self.training and self.view_dropout > 0 and len(tower_outputs) > 1:
            gate_logits = gate_logits.masked_fill(~keep, -1e9)
        gates = torch.softmax(gate_logits, dim=1).unsqueeze(-1)
        fused = torch.sum(stacked * gates, dim=1)
        return torch.nn.functional.normalize(self.output(fused), dim=1)


def build_signal_inputs(
    blocks: dict[str, FeatureBlock],
    graph_embeddings: np.ndarray | None,
    block_dim: int,
    seed: int,
) -> SignalInputs:
    """Reduce each signal block independently before learned fusion."""

    arrays: dict[str, np.ndarray] = {}
    mapping = {
        "notes": "note_bag",
        "pyramid_notes": "weighted_notes",
        "accords": "accords",
        "text": "text",
        "metadata": "metadata",
    }
    for signal_name, block_name in mapping.items():
        if block_name not in blocks:
            continue
        dense, _ = reduce_feature_matrix(blocks[block_name].matrix, dimension=block_dim, seed=seed + len(arrays))
        arrays[signal_name] = dense.astype(np.float32)
    if graph_embeddings is not None and graph_embeddings.size:
        arrays["graph"] = graph_embeddings.astype(np.float32)
    return SignalInputs(arrays=arrays, dimensions={name: values.shape[1] for name, values in arrays.items()})


def train_metric_hybrid_artifact(
    name: str,
    loss_name: str,
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    blocks: dict[str, FeatureBlock],
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    graph_embeddings: np.ndarray | None,
    dimension: int,
    seed: int,
    config: dict[str, Any],
    run_dir: Path,
) -> ModelArtifact:
    """Train one hybrid metric-learning variant."""

    if positives.empty or negatives.empty:
        fallback_matrix = blocks["weighted_notes"].matrix
        fallback, metrics = reduce_feature_matrix(fallback_matrix, dimension=dimension, seed=seed)
        note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, fallback)
        return ModelArtifact(
            name=name,
            perfume_embeddings=fallback,
            note_embeddings=note_embeddings,
            accord_embeddings=accord_embeddings,
            metrics={"skipped": True, "reason": "missing_positives_or_negatives", **metrics},
        )

    set_torch_seed(seed)
    rng = np.random.default_rng(seed)
    block_dim = int(config.get("block_dim", min(96, max(16, dimension // 2))))
    signal_inputs = build_signal_inputs(blocks, graph_embeddings, block_dim=block_dim, seed=seed)
    device_name = str(config.get("device", "cpu"))
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    tensors = {
        signal: torch.tensor(values, dtype=torch.float32, device=device)
        for signal, values in signal_inputs.arrays.items()
    }
    model = HybridMetricEncoder(
        input_dims=signal_inputs.dimensions,
        hidden_dim=int(config.get("hidden_dim", max(128, dimension * 2))),
        embedding_dim=dimension,
        dropout=float(config.get("dropout", 0.05)),
        view_dropout=float(config.get("view_dropout", 0.0)),
    ).to(device)
    _load_pretrained_encoder(model, config.get("pretrained_checkpoint"), device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 8e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    training_table = _join_positive_negatives(positives, negatives)
    batch_size = int(config.get("batch_size", 512))
    epochs = int(config.get("epochs", 8))
    margin = float(config.get("margin", 0.2))
    temperature = float(config.get("temperature", 0.12))
    history: list[dict[str, float | int]] = []

    LOGGER.info("training %s loss=%s positives=%d negatives=%d", name, loss_name, len(positives), len(negatives))
    for epoch in _progress(range(1, epochs + 1), label=f"{name}"):
        order = rng.permutation(len(training_table))
        losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch = training_table.iloc[order[start : start + batch_size]]
            source_idx = torch.tensor(batch["source_idx"].to_numpy(dtype=np.int64), dtype=torch.long, device=device)
            positive_idx = torch.tensor(batch["target_idx"].to_numpy(dtype=np.int64), dtype=torch.long, device=device)
            negative_idx = torch.tensor(batch["negative_idx"].to_numpy(dtype=np.int64), dtype=torch.long, device=device)
            weights = torch.tensor(batch["positive_weight"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
            source = model(_select_inputs(tensors, source_idx))
            positive = model(_select_inputs(tensors, positive_idx))
            negative = model(_select_inputs(tensors, negative_idx))
            loss = metric_loss(
                loss_name,
                source,
                positive,
                negative,
                weights,
                margin=margin,
                temperature=temperature,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": int(epoch), "loss": float(np.mean(losses)) if losses else 0.0})

    perfume_embeddings = _encode_all(model, tensors, batch_size=max(batch_size, 1024))
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, perfume_embeddings)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{name}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "signal_dimensions": signal_inputs.dimensions,
            "loss_name": loss_name,
            "config": config,
            "history": history,
        },
        checkpoint_path,
    )
    (checkpoint_dir / f"{name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return ModelArtifact(
        name=name,
        perfume_embeddings=perfume_embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={
            "source": "hybrid_metric_encoder",
            "loss": loss_name,
            "positive_pairs": int(len(positives)),
            "negative_pairs": int(len(negatives)),
            "signals": sorted(signal_inputs.arrays),
            "epochs": int(epochs),
            "final_loss": float(history[-1]["loss"]) if history else 0.0,
        },
        checkpoint_path=checkpoint_path,
    )


def _join_positive_negatives(positives: pd.DataFrame, negatives: pd.DataFrame) -> pd.DataFrame:
    pos = positives[
        ["source_idx", "target_idx", "positive_weight", "positive_type", "evidence_source"]
    ].copy()
    neg = negatives[["source_idx", "positive_idx", "negative_idx", "negative_strategy"]].copy()
    merged = pos.merge(
        neg,
        left_on=["source_idx", "target_idx"],
        right_on=["source_idx", "positive_idx"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("No joined positive/negative triples available for metric training")
    return merged.drop(columns=["positive_idx"])


def _select_inputs(tensors: dict[str, torch.Tensor], indices: torch.Tensor) -> dict[str, torch.Tensor]:
    return {name: values[indices] for name, values in tensors.items()}


def _encode_all(
    model: HybridMetricEncoder,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
) -> np.ndarray:
    model.eval()
    total = next(iter(tensors.values())).shape[0]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            idx = torch.arange(start, end, dtype=torch.long, device=next(iter(tensors.values())).device)
            chunks.append(model(_select_inputs(tensors, idx)).detach().cpu().numpy())
    return l2_normalize(np.vstack(chunks).astype(np.float32))


def _progress(values, label: str):
    try:
        from tqdm import tqdm  # type: ignore

        return tqdm(values, desc=label, leave=False)
    except ModuleNotFoundError:
        return values


def _load_pretrained_encoder(
    model: HybridMetricEncoder,
    checkpoint: str | Path | None,
    device: torch.device,
) -> None:
    if not checkpoint:
        return
    path = Path(checkpoint)
    if not path.exists():
        LOGGER.warning("pretrained checkpoint not found: %s", path)
        return
    payload = torch.load(path, map_location=device)
    state = payload.get("encoder_state_dict", payload.get("model_state_dict", payload))
    compatible = {
        key: value
        for key, value in state.items()
        if key in model.state_dict() and model.state_dict()[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    LOGGER.info(
        "loaded pretrained encoder %s compatible_tensors=%d missing=%d unexpected=%d",
        path,
        len(compatible),
        len(missing),
        len(unexpected),
    )
