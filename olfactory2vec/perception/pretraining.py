"""Self-supervised pretraining for multi-view perfume encoders."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from olfactory2vec.perception.features import FeatureBlock
from olfactory2vec.perception.metric_learning import HybridMetricEncoder, build_signal_inputs
from olfactory2vec.perception.models import set_torch_seed


LOGGER = logging.getLogger(__name__)


class SelfSupervisedPretrainer(nn.Module):
    """Pretraining heads over the hybrid encoder."""

    def __init__(self, encoder: HybridMetricEncoder, embedding_dim: int, note_dim: int, accord_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.note_head = nn.Linear(embedding_dim, note_dim)
        self.accord_head = nn.Linear(embedding_dim, accord_dim)
        self.position_head = nn.Linear(embedding_dim, 3)
        self.corruption_head = nn.Linear(embedding_dim, 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        embedding = self.encoder(inputs)
        return {
            "embedding": embedding,
            "note_logits": self.note_head(embedding),
            "accord_logits": self.accord_head(embedding),
            "position_logits": self.position_head(embedding),
            "corruption_logits": self.corruption_head(embedding).squeeze(1),
        }


def run_self_supervised_pretraining(
    df: pd.DataFrame,
    blocks: dict[str, FeatureBlock],
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Train a self-supervised encoder and save a checkpoint."""

    if not bool(config.get("enabled", True)):
        return {"enabled": False}
    seed = int(config.get("seed", 42))
    set_torch_seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dimension = int(config.get("embedding_dim", 128))
    block_dim = int(config.get("block_dim", 64))
    signal_inputs = build_signal_inputs(blocks, graph_embeddings=None, block_dim=block_dim, seed=seed)
    if not signal_inputs.arrays:
        return {"enabled": False, "reason": "no_signal_inputs"}
    device_name = str(config.get("device", "cpu"))
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    tensors = {
        name: torch.tensor(values, dtype=torch.float32, device=device)
        for name, values in signal_inputs.arrays.items()
    }
    note_targets = torch.tensor((blocks["note_bag"].matrix > 0).astype(np.float32).toarray(), device=device)
    accord_targets = torch.tensor((blocks["accords"].matrix > 0).astype(np.float32).toarray(), device=device)
    position_targets = torch.tensor(_dominant_position_targets(df), dtype=torch.long, device=device)

    encoder = HybridMetricEncoder(
        input_dims=signal_inputs.dimensions,
        hidden_dim=int(config.get("hidden_dim", max(128, dimension * 2))),
        embedding_dim=dimension,
        dropout=float(config.get("dropout", 0.05)),
        view_dropout=float(config.get("view_dropout", 0.15)),
    ).to(device)
    model = SelfSupervisedPretrainer(
        encoder=encoder,
        embedding_dim=dimension,
        note_dim=note_targets.shape[1],
        accord_dim=accord_targets.shape[1],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 8e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    rng = np.random.default_rng(seed)
    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 512))
    temperature = float(config.get("alignment_temperature", 0.12))
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(df))
        losses: list[float] = []
        for start in range(0, len(order), batch_size):
            idx_np = order[start : start + batch_size]
            idx = torch.tensor(idx_np, dtype=torch.long, device=device)
            batch_inputs = {name: values[idx] for name, values in tensors.items()}
            corrupted_inputs, corruption_labels = _corrupt_inputs(batch_inputs, rng)
            outputs = model(corrupted_inputs)
            note_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs["note_logits"],
                note_targets[idx],
            )
            accord_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs["accord_logits"],
                accord_targets[idx],
            )
            position_loss = torch.nn.functional.cross_entropy(outputs["position_logits"], position_targets[idx])
            corruption_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs["corruption_logits"],
                corruption_labels,
            )
            align_loss = _alignment_loss(batch_inputs, model.encoder, temperature)
            loss = (
                float(config.get("note_weight", 1.0)) * note_loss
                + float(config.get("accord_weight", 0.7)) * accord_loss
                + float(config.get("position_weight", 0.3)) * position_loss
                + float(config.get("corruption_weight", 0.5)) * corruption_loss
                + float(config.get("alignment_weight", 0.5)) * align_loss
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)) if losses else 0.0})
        LOGGER.info("pretraining epoch=%d loss=%.4f", epoch, history[-1]["loss"])

    checkpoint_path = output_path / "self_supervised_encoder.pt"
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "model_state_dict": model.state_dict(),
            "signal_dimensions": signal_inputs.dimensions,
            "config": config,
            "history": history,
        },
        checkpoint_path,
    )
    history_path = output_path / "self_supervised_pretraining_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "enabled": True,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "final_loss": float(history[-1]["loss"]) if history else 0.0,
    }


def _dominant_position_targets(df: pd.DataFrame) -> np.ndarray:
    targets: list[int] = []
    for _, row in df.iterrows():
        counts = [
            len(row.get("top_notes", []) or []),
            len(row.get("heart_notes", []) or []),
            len(row.get("base_notes", []) or []),
        ]
        targets.append(int(np.argmax(counts)))
    return np.asarray(targets, dtype=np.int64)


def _corrupt_inputs(
    inputs: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    batch_size = next(iter(inputs.values())).shape[0]
    labels_np = rng.random(batch_size) < 0.5
    labels = torch.tensor(labels_np.astype(np.float32), device=next(iter(inputs.values())).device)
    output = {name: values.clone() for name, values in inputs.items()}
    if labels_np.any():
        corrupt_idx = np.flatnonzero(labels_np)
        permutation = torch.randperm(batch_size, device=labels.device)
        for name in ("notes", "pyramid_notes", "accords"):
            if name in output:
                output[name][torch.tensor(corrupt_idx, dtype=torch.long, device=labels.device)] = output[name][permutation[torch.tensor(corrupt_idx, dtype=torch.long, device=labels.device)]]
    return output, labels


def _alignment_loss(
    inputs: dict[str, torch.Tensor],
    encoder: HybridMetricEncoder,
    temperature: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    if "text" in inputs and "pyramid_notes" in inputs:
        losses.append(_pair_alignment(inputs, encoder, "text", "pyramid_notes", temperature))
    if "pyramid_notes" in inputs and "accords" in inputs:
        losses.append(_pair_alignment(inputs, encoder, "pyramid_notes", "accords", temperature))
    if not losses:
        return next(iter(inputs.values())).sum() * 0.0
    return sum(losses) / len(losses)


def _pair_alignment(
    inputs: dict[str, torch.Tensor],
    encoder: HybridMetricEncoder,
    left: str,
    right: str,
    temperature: float,
) -> torch.Tensor:
    left_inputs = {name: torch.zeros_like(value) for name, value in inputs.items()}
    right_inputs = {name: torch.zeros_like(value) for name, value in inputs.items()}
    left_inputs[left] = inputs[left]
    right_inputs[right] = inputs[right]
    left_emb = encoder(left_inputs)
    right_emb = encoder(right_inputs)
    logits = left_emb @ right_emb.T / max(float(temperature), 1e-6)
    target = torch.arange(logits.shape[0], device=logits.device)
    return torch.nn.functional.cross_entropy(logits, target)
