"""Self-supervised masked note training."""

from __future__ import annotations

import copy
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from olfactory2vec.config import DEFAULT_OUTPUT_DIR, LAYER_COLUMNS, LAYER_IDS, LAYER_WEIGHTS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.model import HierarchicalOlfactoryTransformer, Olfactory2VecModel
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.vocabulary import NoteVocabulary


@dataclass(frozen=True)
class TrainConfig:
    data_path: str | Path
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    min_freq: int = 3
    embedding_dim: int = 64
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 1e-3
    validation_fraction: float = 0.15
    seed: int = 42
    device: str = "auto"
    model_type: str = "mean"
    attention_mode: str = "olfactory_causal"
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    contrastive_weight: float = 0.0
    contrastive_temperature: float = 0.1


class MaskedNoteDataset(Dataset):
    """One masked-note example per perfume, sampled dynamically."""

    def __init__(self, df: pd.DataFrame, vocab: NoteVocabulary, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.examples: list[list[tuple[int, int, float]]] = []

        for _, row in df.iterrows():
            occurrences: list[tuple[int, int, float]] = []
            for layer_name, column in LAYER_COLUMNS.items():
                layer_id = LAYER_IDS[layer_name]
                layer_weight = float(LAYER_WEIGHTS[layer_name])
                for note in row.get(column, []) or []:
                    occurrences.append((vocab.get_id(note), layer_id, layer_weight))
            if len(occurrences) >= 2:
                self.examples.append(occurrences)

        if not self.examples:
            raise ValueError("No training examples found. Need perfumes with at least two parsed notes.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        occurrences = self.examples[idx]
        masked_idx = self.rng.randrange(len(occurrences))
        target_note_id = occurrences[masked_idx][0]
        remaining = [occurrence for i, occurrence in enumerate(occurrences) if i != masked_idx]

        note_ids, layer_ids, weights = zip(*remaining, strict=True)
        return {
            "note_ids": torch.tensor(note_ids, dtype=torch.long),
            "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
            "target": int(target_note_id),
        }


def train_model(config: TrainConfig) -> tuple[nn.Module, NoteVocabulary, pd.DataFrame]:
    """Train Olfactory2Vec and save model, vocabulary, and metrics."""

    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    embeddings_dir = output_dir / "embeddings"
    reports_dir = output_dir / "reports"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = preprocess_perfumes(load_perfume_csv(config.data_path))
    vocab = NoteVocabulary.build(df, min_freq=config.min_freq)
    if len(vocab) <= 1:
        raise ValueError(
            "Vocabulary only contains <unk>. Lower --min-freq or inspect the note columns."
        )

    dataset = MaskedNoteDataset(df, vocab, seed=config.seed)
    train_dataset, val_dataset = _split_dataset(
        dataset, validation_fraction=config.validation_fraction, seed=config.seed
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_masked_notes,
        generator=generator,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_masked_notes,
        )
        if len(val_dataset) > 0
        else None
    )

    device = resolve_device(config.device)
    model = build_model_from_config(config, vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    metrics: list[dict[str, float | int]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc, train_ce_loss, train_contrastive_loss = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
            desc=f"epoch {epoch}/{config.epochs}",
            contrastive_weight=config.contrastive_weight,
            contrastive_temperature=config.contrastive_temperature,
        )

        if val_loader is not None:
            val_loss, val_acc, val_ce_loss, val_contrastive_loss = _run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                optimizer=None,
                device=device,
                train=False,
                desc="validation",
            )
            if val_loss < best_val_loss - config.early_stopping_min_delta:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            val_loss = float("nan")
            val_acc = float("nan")
            val_ce_loss = float("nan")
            val_contrastive_loss = float("nan")
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        metrics.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_ce_loss": train_ce_loss,
                "train_contrastive_loss": train_contrastive_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_ce_loss": val_ce_loss,
                "val_contrastive_loss": val_contrastive_loss,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"epoch {epoch}/{config.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
        if (
            val_loader is not None
            and config.early_stopping_patience > 0
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            stopped_early = True
            print(
                f"early stopping at epoch {epoch}; "
                f"best_epoch={best_epoch} best_val_loss={best_val_loss:.4f}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    model_path = embeddings_dir / "model.pt"
    vocab_path = embeddings_dir / "vocab.json"
    metrics_path = reports_dir / "training_metrics.csv"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": config.model_type,
            "attention_mode": config.attention_mode if config.model_type == "transformer" else "full",
            "num_notes": len(vocab),
            "vocab_size": len(vocab),
            "embedding_dim": config.embedding_dim,
            "num_layers": config.num_layers if config.model_type == "transformer" else 3,
            "num_note_layers": 3,
            "num_heads": config.num_heads,
            "num_accords": 0,
            "projection_hidden_dim": None,
            "dropout": config.dropout,
            "min_freq": config.min_freq,
            "epochs": config.epochs,
            "epochs_completed": int(metrics[-1]["epoch"]) if metrics else 0,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "stopped_early": stopped_early,
            "early_stopping_patience": config.early_stopping_patience,
            "early_stopping_min_delta": config.early_stopping_min_delta,
            "contrastive_weight": config.contrastive_weight,
            "contrastive_temperature": config.contrastive_temperature,
            "layer_weights": LAYER_WEIGHTS,
        },
        model_path,
    )
    vocab.save(vocab_path)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(metrics_path, index=False)

    return model, vocab, metrics_df


def build_model_from_config(config: TrainConfig, vocab_size: int) -> nn.Module:
    """Create the configured embedding model."""

    if config.model_type == "mean":
        return Olfactory2VecModel(
            num_notes=vocab_size,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )
    if config.model_type == "transformer":
        return HierarchicalOlfactoryTransformer(
            num_notes=vocab_size,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            attention_mode=config.attention_mode,
            layer_weights=LAYER_WEIGHTS,
        )
    raise ValueError("--model-type must be either 'mean' or 'transformer'")


def collate_masked_notes(batch: list[dict[str, torch.Tensor | int]]) -> dict[str, torch.Tensor]:
    """Pad variable-length note occurrence sequences."""

    max_len = max(int(item["note_ids"].numel()) for item in batch)
    batch_size = len(batch)

    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    targets = torch.zeros(batch_size, dtype=torch.long)

    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"]
        layer_ids[row_idx, :length] = item["layer_ids"]
        weights[row_idx, :length] = item["weights"]
        mask[row_idx, :length] = True
        targets[row_idx] = int(item["target"])

    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "target": targets,
    }


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    """Resolve 'auto' to the best available local PyTorch device."""

    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _split_dataset(
    dataset: Dataset,
    validation_fraction: float,
    seed: int,
) -> tuple[Subset, Subset]:
    indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    if len(indices) < 3:
        val_size = 0
    else:
        val_size = max(1, int(round(len(indices) * validation_fraction)))
        val_size = min(val_size, len(indices) - 1)

    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    desc: str,
    contrastive_weight: float = 0.0,
    contrastive_temperature: float = 0.1,
) -> tuple[float, float, float, float]:
    model.train(mode=train)
    total_loss = 0.0
    total_ce_loss = 0.0
    total_contrastive_loss = 0.0
    total_correct = 0
    total_count = 0

    disable_progress = not sys.stderr.isatty()
    iterator = tqdm(loader, desc=desc, leave=False, disable=disable_progress)
    for batch in iterator:
        note_ids = batch["note_ids"].to(device)
        layer_ids = batch["layer_ids"].to(device)
        weights = batch["weights"].to(device)
        mask = batch["mask"].to(device)
        targets = batch["target"].to(device)

        with torch.set_grad_enabled(train):
            if train and contrastive_weight > 0:
                z1 = model(note_ids, layer_ids, weights, mask)
                logits = model.note_classifier(z1)
                ce_loss = criterion(logits, targets)
                z2 = model(note_ids, layer_ids, weights, mask)
                contrastive_loss = _contrastive_loss(z1, z2, temperature=contrastive_temperature)
                loss = ce_loss + contrastive_weight * contrastive_loss
            else:
                logits = model.predict_masked_note(note_ids, layer_ids, weights, mask)
                ce_loss = criterion(logits, targets)
                contrastive_loss = torch.zeros((), dtype=ce_loss.dtype, device=ce_loss.device)
                loss = ce_loss
            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = int(targets.numel())
        total_loss += float(loss.detach().cpu()) * batch_size
        total_ce_loss += float(ce_loss.detach().cpu()) * batch_size
        total_contrastive_loss += float(contrastive_loss.detach().cpu()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == targets).sum().detach().cpu())
        total_count += batch_size
        if not disable_progress:
            iterator.set_postfix(loss=total_loss / max(total_count, 1))

    denominator = max(total_count, 1)
    return (
        total_loss / denominator,
        total_correct / denominator,
        total_ce_loss / denominator,
        total_contrastive_loss / denominator,
    )


def _contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Bidirectional in-batch contrastive loss between two stochastic views."""

    if z1.shape[0] < 2:
        return torch.zeros((), dtype=z1.dtype, device=z1.device)
    logits = z1 @ z2.T / max(float(temperature), 1e-6)
    targets = torch.arange(z1.shape[0], device=z1.device)
    return (
        nn.functional.cross_entropy(logits, targets)
        + nn.functional.cross_entropy(logits.T, targets)
    ) / 2.0
