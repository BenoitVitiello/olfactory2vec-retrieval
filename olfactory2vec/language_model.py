"""Olfactory language-model pretraining for contextual note substitution."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from olfactory2vec.config import DEFAULT_OUTPUT_DIR, LAYER_COLUMNS, LAYER_IDS, LAYER_WEIGHTS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.embed import export_embeddings
from olfactory2vec.model import ContextualOlfactoryTransformer
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.train import resolve_device, set_seed
from olfactory2vec.vocabulary import NoteVocabulary


@dataclass(frozen=True)
class OlfactoryLMConfig:
    """Configuration for BERT-style perfume-pyramid language modeling."""

    data_path: str | Path
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    min_freq: int = 3
    embedding_dim: int = 128
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 8e-4
    validation_fraction: float = 0.15
    seed: int = 42
    device: str = "auto"
    attention_mode: str = "olfactory_causal"
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    masks_per_perfume: int = 1
    context_negative_weight: float = 0.2
    context_negative_margin: float = 1.0
    replaced_note_weight: float = 0.2
    replacement_context_probability: float = 0.7
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    export_after_training: bool = True


class PerfumeIndexDataset(Dataset):
    """Dataset of row indices with at least two known note occurrences."""

    def __init__(self, indices: list[int]) -> None:
        if not indices:
            raise ValueError("No perfume rows available for language-model pretraining.")
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> int:
        return self.indices[idx]


def train_olfactory_language_model(
    config: OlfactoryLMConfig,
) -> tuple[ContextualOlfactoryTransformer, NoteVocabulary, pd.DataFrame]:
    """Pretrain a contextual perfume encoder with token-level masked note prediction."""

    set_seed(config.seed)
    rng = random.Random(config.seed)
    output_dir = Path(config.output_dir)
    embeddings_dir = output_dir / "embeddings"
    reports_dir = output_dir / "reports"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = preprocess_perfumes(load_perfume_csv(config.data_path)).reset_index(drop=True)
    vocab = NoteVocabulary.build(df, min_freq=config.min_freq)
    if len(vocab) <= 1:
        raise ValueError("Vocabulary only contains <unk>. Lower --min-freq.")

    occurrences = _build_occurrences(df, vocab)
    usable_indices = [idx for idx, row in enumerate(occurrences) if len(row) >= 2]
    dataset = PerfumeIndexDataset(usable_indices)
    train_dataset, val_dataset = _split_dataset(dataset, config.validation_fraction, config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda batch: _collate_lm_batch(
            batch,
            occurrences,
            rng,
            config.masks_per_perfume,
            len(vocab),
            config.replacement_context_probability,
        ),
        generator=generator,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=lambda batch: _collate_lm_batch(
                batch,
                occurrences,
                rng,
                config.masks_per_perfume,
                len(vocab),
                config.replacement_context_probability,
            ),
        )
        if len(val_dataset) > 0
        else None
    )

    device = resolve_device(config.device)
    model = ContextualOlfactoryTransformer(
        num_notes=len(vocab),
        embedding_dim=config.embedding_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout,
        attention_mode=config.attention_mode,
        layer_weights=LAYER_WEIGHTS,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    metrics: list[dict[str, float | int | str]] = []

    for epoch in range(1, config.epochs + 1):
        train_row = _run_lm_epoch(model, train_loader, optimizer, criterion, config, device, True)
        if val_loader is not None:
            val_row = _run_lm_epoch(model, val_loader, None, criterion, config, device, False)
            if val_row["loss"] < best_val - config.early_stopping_min_delta:
                best_val = float(val_row["loss"])
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            val_row = {
                "loss": float("nan"),
                "masked_note_loss": float("nan"),
                "context_negative_loss": float("nan"),
                "replaced_note_loss": float("nan"),
                "hit_at_5": float("nan"),
                "hit_at_10": float("nan"),
            }
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        metrics.append(
            {
                "epoch": epoch,
                "model_type": "olfactory_lm",
                "train_loss": train_row["loss"],
                "train_masked_note_loss": train_row["masked_note_loss"],
                "train_context_negative_loss": train_row["context_negative_loss"],
                "train_replaced_note_loss": train_row["replaced_note_loss"],
                "train_hit_at_5": train_row["hit_at_5"],
                "train_hit_at_10": train_row["hit_at_10"],
                "val_loss": val_row["loss"],
                "val_masked_note_loss": val_row["masked_note_loss"],
                "val_context_negative_loss": val_row["context_negative_loss"],
                "val_replaced_note_loss": val_row["replaced_note_loss"],
                "val_hit_at_5": val_row["hit_at_5"],
                "val_hit_at_10": val_row["hit_at_10"],
                "usable_perfumes": len(usable_indices),
            }
        )
        print(
            f"epoch {epoch}/{config.epochs} "
            f"loss={train_row['loss']:.4f} mlm={train_row['masked_note_loss']:.4f} "
            f"ctx_neg={train_row['context_negative_loss']:.4f} "
            f"rtd={train_row['replaced_note_loss']:.4f} "
            f"hit@5={train_row['hit_at_5']:.4f} "
            f"val={val_row['loss']:.4f} val_hit@5={val_row['hit_at_5']:.4f}",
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
                f"best_epoch={best_epoch} best_val_loss={best_val:.4f}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    model_path = embeddings_dir / "model.pt"
    vocab_path = embeddings_dir / "vocab.json"
    metrics_path = reports_dir / "olfactory_lm_training_metrics.csv"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "contextual_transformer",
            "num_notes": len(vocab),
            "vocab_size": len(vocab),
            "embedding_dim": config.embedding_dim,
            "attention_mode": config.attention_mode,
            "num_heads": config.num_heads,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "min_freq": config.min_freq,
            "epochs": config.epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "stopped_early": stopped_early,
            "layer_weights": LAYER_WEIGHTS,
            "masked_note_objective": "token_mlm",
            "pretraining_objective": "all_perfumes_token_mlm_with_context_negatives",
            "masks_per_perfume": config.masks_per_perfume,
            "context_negative_weight": config.context_negative_weight,
            "context_negative_margin": config.context_negative_margin,
            "replaced_note_weight": config.replaced_note_weight,
            "replacement_context_probability": config.replacement_context_probability,
            "usable_perfumes": len(usable_indices),
        },
        model_path,
    )
    vocab.save(vocab_path)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(metrics_path, index=False)

    if config.export_after_training:
        export_embeddings(
            data_path=config.data_path,
            embeddings_dir=embeddings_dir,
            model_path=model_path,
            vocab_path=vocab_path,
            batch_size=512,
            device=config.device,
        )

    return model, vocab, metrics_df


def _run_lm_epoch(
    model: ContextualOlfactoryTransformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    config: OlfactoryLMConfig,
    device: torch.device,
    train: bool,
) -> dict[str, float]:
    model.train(mode=train)
    loss_sum = 0.0
    mlm_sum = 0.0
    negative_sum = 0.0
    replaced_sum = 0.0
    hit5_sum = 0.0
    hit10_sum = 0.0
    count = 0

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.set_grad_enabled(train):
            logits = model.predict_masked_occurrences(
                batch["note_ids"],
                batch["layer_ids"],
                batch["weights"],
                batch["mask"],
                batch["masked_occurrence_mask"],
            )
            targets = batch["target"]
            masked_note_loss = criterion(logits, targets)
            context_negative_loss = context_negative_margin_loss(
                logits=logits,
                targets=targets,
                context_note_ids=batch["context_note_ids"],
                context_note_mask=batch["context_note_mask"],
                margin=config.context_negative_margin,
            )
            replaced_note_loss = torch.zeros((), dtype=masked_note_loss.dtype, device=device)
            if config.replaced_note_weight > 0:
                replaced_logits, replaced_targets = model.detect_replaced_occurrences(
                    batch["corrupted_note_ids"],
                    batch["layer_ids"],
                    batch["weights"],
                    batch["mask"],
                    batch["replaced_occurrence_mask"],
                )
                if replaced_logits.numel() > 0:
                    replaced_note_loss = nn.functional.binary_cross_entropy_with_logits(
                        replaced_logits,
                        replaced_targets,
                    )
            loss = (
                masked_note_loss
                + config.context_negative_weight * context_negative_loss
                + config.replaced_note_weight * replaced_note_loss
            )
            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_count = int(targets.numel())
        loss_sum += float(loss.detach().cpu()) * batch_count
        mlm_sum += float(masked_note_loss.detach().cpu()) * batch_count
        negative_sum += float(context_negative_loss.detach().cpu()) * batch_count
        replaced_sum += float(replaced_note_loss.detach().cpu()) * batch_count
        top10 = logits.detach().topk(k=min(10, logits.shape[1]), dim=1).indices
        hit5_sum += float(
            (top10[:, : min(5, top10.shape[1])] == targets.unsqueeze(1))
            .any(dim=1)
            .float()
            .sum()
            .cpu()
        )
        hit10_sum += float((top10 == targets.unsqueeze(1)).any(dim=1).float().sum().cpu())
        count += batch_count

    denominator = max(count, 1)
    return {
        "loss": loss_sum / denominator,
        "masked_note_loss": mlm_sum / denominator,
        "context_negative_loss": negative_sum / denominator,
        "replaced_note_loss": replaced_sum / denominator,
        "hit_at_5": hit5_sum / denominator,
        "hit_at_10": hit10_sum / denominator,
    }


def context_negative_margin_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    context_note_ids: torch.Tensor,
    context_note_mask: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Push co-present context notes below the true masked note logit.

    This separates syntagmatic relations ("notes that appear together") from
    paradigmatic relations ("notes that can replace each other in context").
    """

    if context_note_ids.numel() == 0 or not bool(context_note_mask.any().detach().cpu()):
        return torch.zeros((), dtype=logits.dtype, device=logits.device)

    target_logits = logits.gather(1, targets.unsqueeze(1))
    context_logits = logits.gather(1, context_note_ids.clamp(0, logits.shape[1] - 1))
    losses = torch.relu(context_logits - target_logits + float(margin))
    losses = losses.masked_fill(~context_note_mask, 0.0)
    return losses.sum() / context_note_mask.float().sum().clamp_min(1.0)


def _collate_lm_batch(
    indices: list[int],
    occurrences: list[list[tuple[int, int, float]]],
    rng: random.Random,
    masks_per_perfume: int,
    vocab_size: int,
    replacement_context_probability: float,
) -> dict[str, torch.Tensor]:
    examples: list[dict[str, torch.Tensor | int | list[int]]] = []
    repeats = max(1, int(masks_per_perfume))
    for idx in indices:
        perfume_occurrences = occurrences[int(idx)]
        if len(perfume_occurrences) < 2:
            continue
        for _ in range(repeats):
            masked_idx = rng.randrange(len(perfume_occurrences))
            note_ids, layer_ids, weights = zip(*perfume_occurrences, strict=True)
            masked = torch.zeros(len(perfume_occurrences), dtype=torch.bool)
            masked[masked_idx] = True
            replace_idx = rng.randrange(len(perfume_occurrences))
            context_ids = sorted(
                {
                    int(note_id)
                    for occurrence_idx, note_id in enumerate(note_ids)
                    if occurrence_idx != masked_idx and int(note_id) != 0
                }
            )
            corrupted_note_ids = list(int(note_id) for note_id in note_ids)
            replacement_context_ids = [
                int(note_id)
                for occurrence_idx, note_id in enumerate(note_ids)
                if occurrence_idx != replace_idx and int(note_id) not in {0, int(note_ids[replace_idx])}
            ]
            replacement = _sample_replacement_note(
                original_id=int(note_ids[replace_idx]),
                context_ids=replacement_context_ids,
                vocab_size=vocab_size,
                rng=rng,
                context_probability=replacement_context_probability,
            )
            corrupted_note_ids[replace_idx] = replacement
            replaced = torch.zeros(len(perfume_occurrences), dtype=torch.bool)
            replaced[replace_idx] = True
            examples.append(
                {
                    "note_ids": torch.tensor(note_ids, dtype=torch.long),
                    "corrupted_note_ids": torch.tensor(corrupted_note_ids, dtype=torch.long),
                    "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
                    "weights": torch.tensor(weights, dtype=torch.float32),
                    "masked_occurrence_mask": masked,
                    "replaced_occurrence_mask": replaced,
                    "context_note_ids": context_ids,
                    "target": int(note_ids[masked_idx]),
                }
            )
    if not examples:
        raise ValueError("No MLM examples in batch.")
    return _collate_masked_occurrences(examples)


def _collate_masked_occurrences(
    batch: list[dict[str, torch.Tensor | int | list[int]]],
) -> dict[str, torch.Tensor]:
    max_len = max(int(item["note_ids"].numel()) for item in batch)
    max_context = max(len(item["context_note_ids"]) for item in batch)
    batch_size = len(batch)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    corrupted_note_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    masked_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    replaced_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    context_note_ids = torch.zeros((batch_size, max_context), dtype=torch.long)
    context_note_mask = torch.zeros((batch_size, max_context), dtype=torch.bool)
    targets = torch.zeros(batch_size, dtype=torch.long)
    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"]
        corrupted_note_ids[row_idx, :length] = item["corrupted_note_ids"]
        layer_ids[row_idx, :length] = item["layer_ids"]
        weights[row_idx, :length] = item["weights"]
        mask[row_idx, :length] = True
        masked_occurrence_mask[row_idx, :length] = item["masked_occurrence_mask"]
        replaced_occurrence_mask[row_idx, :length] = item["replaced_occurrence_mask"]
        context_ids = item["context_note_ids"]
        if context_ids:
            context_note_ids[row_idx, : len(context_ids)] = torch.tensor(
                context_ids,
                dtype=torch.long,
            )
            context_note_mask[row_idx, : len(context_ids)] = True
        targets[row_idx] = int(item["target"])
    return {
        "note_ids": note_ids,
        "corrupted_note_ids": corrupted_note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "masked_occurrence_mask": masked_occurrence_mask,
        "replaced_occurrence_mask": replaced_occurrence_mask,
        "context_note_ids": context_note_ids,
        "context_note_mask": context_note_mask,
        "target": targets,
    }


def _sample_replacement_note(
    original_id: int,
    context_ids: list[int],
    vocab_size: int,
    rng: random.Random,
    context_probability: float,
) -> int:
    """Sample a corrupting note id, often from the visible context."""

    context_ids = [note_id for note_id in context_ids if note_id not in {0, original_id}]
    if context_ids and rng.random() < max(0.0, min(1.0, context_probability)):
        return int(rng.choice(context_ids))
    if vocab_size <= 2:
        return original_id
    replacement = original_id
    while replacement == original_id:
        replacement = rng.randrange(1, vocab_size)
    return int(replacement)


def _build_occurrences(
    df: pd.DataFrame,
    vocab: NoteVocabulary,
) -> list[list[tuple[int, int, float]]]:
    all_occurrences: list[list[tuple[int, int, float]]] = []
    for _, row in df.iterrows():
        row_occurrences: list[tuple[int, int, float]] = []
        for layer_name, column in LAYER_COLUMNS.items():
            layer_id = LAYER_IDS[layer_name]
            layer_weight = float(LAYER_WEIGHTS[layer_name])
            for note in row.get(column, []) or []:
                note_id = vocab.get_id(note)
                if note_id != 0:
                    row_occurrences.append((note_id, layer_id, layer_weight))
        if not row_occurrences:
            row_occurrences.append((0, LAYER_IDS["heart"], 1.0))
        all_occurrences.append(row_occurrences)
    return all_occurrences


def _split_dataset(
    dataset: Dataset,
    validation_fraction: float,
    seed: int,
) -> tuple[Subset, Subset]:
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = int(round(len(indices) * validation_fraction))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:] or indices
    return Subset(dataset, train_indices), Subset(dataset, val_indices)
