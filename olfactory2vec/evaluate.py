"""Basic evaluation for trained Olfactory2Vec checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, DEFAULT_OUTPUT_DIR
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.embed import export_embeddings
from olfactory2vec.model import load_model_checkpoint
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.search import search_by_notes
from olfactory2vec.train import (
    MaskedNoteDataset,
    _split_dataset,
    collate_masked_notes,
    resolve_device,
    set_seed,
)
from olfactory2vec.vocabulary import NoteVocabulary

QUALITATIVE_QUERIES = [
    "lemon + coconut",
    "vanilla + tonka bean",
    "rose + musk",
    "bergamot + neroli",
]


def evaluate_model(
    data_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    batch_size: int = 512,
    seed: int = 42,
    device: str = "auto",
) -> tuple[dict[str, Any], Path, Path]:
    """Evaluate masked-note prediction and write qualitative retrieval examples."""

    set_seed(seed)
    output_path = Path(output_dir)
    embeddings_path = Path(embeddings_dir)
    reports_dir = output_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = embeddings_path / "vocab.json"
    model_path = embeddings_path / "model.pt"
    vocab = NoteVocabulary.load(vocab_path)
    model, checkpoint = load_model_checkpoint(model_path, map_location="cpu")
    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()

    df = preprocess_perfumes(load_perfume_csv(data_path))
    dataset = MaskedNoteDataset(df, vocab, seed=seed)
    _, val_dataset = _split_dataset(dataset, validation_fraction=0.15, seed=seed)
    eval_dataset = val_dataset if len(val_dataset) > 0 else dataset
    loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_masked_notes,
    )

    metrics = _evaluate_masked_prediction(model, loader, torch_device)
    metrics["model_type"] = str(checkpoint.get("model_type", "mean"))
    metrics["attention_mode"] = str(checkpoint.get("attention_mode", "full"))

    _ensure_embedding_artifacts(data_path, embeddings_path, batch_size, device)
    qualitative = _qualitative_examples(embeddings_path)

    report_path = reports_dir / "evaluation_report.txt"
    metrics_path = reports_dir / "evaluation_metrics.csv"
    _write_report(report_path, metrics, qualitative)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    return metrics, report_path, metrics_path


def _evaluate_masked_prediction(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_examples = 0
    hit5 = 0
    hit10 = 0

    with torch.no_grad():
        for batch in loader:
            note_ids = batch["note_ids"].to(device)
            layer_ids = batch["layer_ids"].to(device)
            weights = batch["weights"].to(device)
            mask = batch["mask"].to(device)
            targets = batch["target"].to(device)

            logits = model.predict_masked_note(note_ids, layer_ids, weights, mask)
            total_loss += float(criterion(logits, targets).detach().cpu())
            total_examples += int(targets.numel())
            top10 = torch.topk(logits, k=min(10, logits.shape[1]), dim=1).indices
            hit5 += int((top10[:, : min(5, top10.shape[1])] == targets.unsqueeze(1)).any(dim=1).sum())
            hit10 += int((top10 == targets.unsqueeze(1)).any(dim=1).sum())

    denominator = max(total_examples, 1)
    return {
        "validation_loss": total_loss / denominator,
        "hit_at_5": hit5 / denominator,
        "hit_at_10": hit10 / denominator,
        "validation_examples": total_examples,
    }


def _ensure_embedding_artifacts(
    data_path: str | Path,
    embeddings_dir: Path,
    batch_size: int,
    device: str,
) -> None:
    required = [
        embeddings_dir / "perfume_embeddings.npy",
        embeddings_dir / "perfume_metadata.csv",
        embeddings_dir / "note_embeddings.npy",
        embeddings_dir / "note_metadata.csv",
    ]
    if all(path.exists() for path in required):
        return
    export_embeddings(
        data_path=data_path,
        embeddings_dir=embeddings_dir,
        batch_size=batch_size,
        device=device,
    )


def _qualitative_examples(embeddings_dir: Path) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = {}
    for query in QUALITATIVE_QUERIES:
        try:
            examples[query] = search_by_notes(query, top_k=5, embeddings_dir=embeddings_dir)
        except ValueError as exc:
            examples[query] = [{"error": str(exc)}]
    return examples


def _write_report(
    path: Path,
    metrics: dict[str, Any],
    qualitative: dict[str, list[dict[str, Any]]],
) -> None:
    lines = [
        "Olfactory2Vec evaluation report",
        "",
        "Masked note prediction",
    ]
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"- {key}: {value:.4f}")
        else:
            lines.append(f"- {key}: {value}")

    lines.extend(["", "Qualitative retrieval examples"])
    for query, results in qualitative.items():
        lines.append("")
        lines.append(f"Query: {query}")
        for rank, result in enumerate(results, start=1):
            if "error" in result:
                lines.append(f"  error: {result['error']}")
                continue
            lines.append(
                "  "
                f"{rank}. score={result['score']:.3f} "
                f"{result['brand']} - {result['perfume_name']} "
                f"({result.get('gender', '')}, {result.get('year', '')})"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
