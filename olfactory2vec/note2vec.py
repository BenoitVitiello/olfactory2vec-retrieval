"""Note2Vec training with optional perfume-pair supervision."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from olfactory2vec.config import DEFAULT_OUTPUT_DIR, LAYER_COLUMNS, LAYER_IDS, LAYER_WEIGHTS
from olfactory2vec.data import load_perfume_csv
from olfactory2vec.embed import export_embeddings
from olfactory2vec.model import Note2VecModel
from olfactory2vec.preprocessing import normalize_note, preprocess_perfumes
from olfactory2vec.train import resolve_device, set_seed
from olfactory2vec.vocabulary import NoteVocabulary


@dataclass(frozen=True)
class Note2VecConfig:
    """Configuration for Note2Vec training."""

    data_path: str | Path
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    pairs_path: str | Path | None = None
    min_freq: int = 3
    embedding_dim: int = 128
    epochs: int = 10
    batch_size: int = 2048
    learning_rate: float = 2e-3
    negative_samples: int = 10
    max_pairs_per_perfume: int = 120
    pair_weight: float = 1.0
    pair_batch_size: int = 32
    pair_negative_samples: int = 16
    pair_temperature: float = 0.12
    seed: int = 42
    device: str = "auto"


class SkipGramDataset(Dataset):
    """Directed note co-occurrence pairs."""

    def __init__(self, pairs: np.ndarray) -> None:
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("pairs must be a two-column array")
        self.pairs = pairs.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def __getitem__(self, idx: int) -> tuple[int, int]:
        center, context = self.pairs[idx]
        return int(center), int(context)


@dataclass(frozen=True)
class SimilarityPair:
    """Resolved perfume-pair supervision edge."""

    perfume_a_idx: int
    perfume_b_idx: int
    weight: float
    relation: str


def train_note2vec(config: Note2VecConfig) -> tuple[Note2VecModel, NoteVocabulary, pd.DataFrame]:
    """Train Note2Vec and export retrieval embeddings."""

    set_seed(config.seed)
    rng = random.Random(config.seed)
    output_dir = Path(config.output_dir)
    embeddings_dir = output_dir / "embeddings"
    reports_dir = output_dir / "reports"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = preprocess_perfumes(load_perfume_csv(config.data_path))
    vocab = NoteVocabulary.build(df, min_freq=config.min_freq)
    if len(vocab) <= 1:
        raise ValueError("Vocabulary only contains <unk>. Lower --min-freq.")

    occurrences = build_perfume_occurrences(df, vocab)
    skipgram_pairs = build_skipgram_pairs(
        occurrences,
        max_pairs_per_perfume=config.max_pairs_per_perfume,
        seed=config.seed,
    )
    if len(skipgram_pairs) == 0:
        raise ValueError("No skip-gram note pairs found.")

    similarity_pairs = load_similarity_pairs(df, config.pairs_path) if config.pairs_path else []
    if config.pairs_path and not similarity_pairs:
        print(f"warning: no valid similarity pairs resolved from {config.pairs_path}", file=sys.stderr)

    device = resolve_device(config.device)
    model = Note2VecModel(
        num_notes=len(vocab),
        embedding_dim=config.embedding_dim,
        layer_weights=LAYER_WEIGHTS,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    negative_distribution = build_negative_distribution(vocab).to(device)

    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        SkipGramDataset(skipgram_pairs),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
    )

    metrics: list[dict[str, float | int]] = []
    pair_indices = list(range(len(similarity_pairs)))

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_sgns = 0.0
        total_pair = 0.0
        total_examples = 0

        for centers, contexts in loader:
            centers = centers.to(device)
            contexts = contexts.to(device)
            negatives = torch.multinomial(
                negative_distribution,
                centers.numel() * config.negative_samples,
                replacement=True,
            ).view(centers.numel(), config.negative_samples)

            sgns_loss = model.skipgram_loss(centers, contexts, negatives)
            pair_loss = torch.zeros((), dtype=sgns_loss.dtype, device=device)

            if similarity_pairs and config.pair_weight > 0:
                sampled = [
                    similarity_pairs[rng.choice(pair_indices)]
                    for _ in range(min(config.pair_batch_size, max(1, centers.numel())))
                ]
                pair_loss = perfume_pair_loss(
                    model=model,
                    pairs=sampled,
                    occurrences=occurrences,
                    num_perfumes=len(df),
                    negative_samples=config.pair_negative_samples,
                    temperature=config.pair_temperature,
                    device=device,
                )

            loss = sgns_loss + float(config.pair_weight) * pair_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = int(centers.numel())
            total_examples += batch_size
            total_loss += float(loss.detach().cpu()) * batch_size
            total_sgns += float(sgns_loss.detach().cpu()) * batch_size
            total_pair += float(pair_loss.detach().cpu()) * batch_size

        denominator = max(total_examples, 1)
        row = {
            "epoch": epoch,
            "loss": total_loss / denominator,
            "skipgram_loss": total_sgns / denominator,
            "pair_loss": total_pair / denominator,
            "skipgram_pairs": int(len(skipgram_pairs)),
            "similarity_pairs": int(len(similarity_pairs)),
        }
        metrics.append(row)
        print(
            f"epoch {epoch}/{config.epochs} "
            f"loss={row['loss']:.4f} skipgram={row['skipgram_loss']:.4f} "
            f"pair={row['pair_loss']:.4f}",
            flush=True,
        )

    model_path = embeddings_dir / "model.pt"
    vocab_path = embeddings_dir / "vocab.json"
    metrics_path = reports_dir / "note2vec_training_metrics.csv"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "note2vec",
            "num_notes": len(vocab),
            "vocab_size": len(vocab),
            "embedding_dim": config.embedding_dim,
            "min_freq": config.min_freq,
            "epochs": config.epochs,
            "negative_samples": config.negative_samples,
            "pair_weight": config.pair_weight,
            "pair_temperature": config.pair_temperature,
            "pair_negative_samples": config.pair_negative_samples,
            "similarity_pairs": len(similarity_pairs),
            "layer_weights": LAYER_WEIGHTS,
        },
        model_path,
    )
    vocab.save(vocab_path)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(metrics_path, index=False)

    export_embeddings(
        data_path=config.data_path,
        embeddings_dir=embeddings_dir,
        model_path=model_path,
        vocab_path=vocab_path,
        batch_size=512,
        device=config.device,
    )

    return model, vocab, metrics_df


def build_perfume_occurrences(
    df: pd.DataFrame,
    vocab: NoteVocabulary,
) -> list[list[tuple[int, int, float]]]:
    """Build note/layer/weight occurrences per perfume."""

    all_occurrences: list[list[tuple[int, int, float]]] = []
    for _, row in df.iterrows():
        occurrences: list[tuple[int, int, float]] = []
        for layer_name, column in LAYER_COLUMNS.items():
            layer_id = LAYER_IDS[layer_name]
            base_weight = float(LAYER_WEIGHTS[layer_name])
            for note in row.get(column, []) or []:
                note_id = vocab.get_id(note)
                if note_id != 0:
                    occurrences.append((note_id, layer_id, base_weight))
        if not occurrences:
            occurrences.append((0, LAYER_IDS["heart"], 1.0))
        all_occurrences.append(occurrences)
    return all_occurrences


def build_skipgram_pairs(
    occurrences: list[list[tuple[int, int, float]]],
    max_pairs_per_perfume: int = 120,
    seed: int = 42,
) -> np.ndarray:
    """Create directed note co-occurrence pairs from each perfume."""

    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    for perfume_occurrences in occurrences:
        note_ids = [note_id for note_id, _, _ in perfume_occurrences if note_id != 0]
        if len(note_ids) < 2:
            continue
        perfume_pairs = [
            (center, context)
            for i, center in enumerate(note_ids)
            for j, context in enumerate(note_ids)
            if i != j and center != 0 and context != 0
        ]
        if max_pairs_per_perfume > 0 and len(perfume_pairs) > max_pairs_per_perfume:
            perfume_pairs = rng.sample(perfume_pairs, max_pairs_per_perfume)
        pairs.extend(perfume_pairs)

    return np.asarray(pairs, dtype=np.int64)


def build_negative_distribution(vocab: NoteVocabulary) -> torch.Tensor:
    """Build unigram^0.75 negative-sampling distribution."""

    frequencies = np.asarray(
        [max(int(vocab.frequencies.get(note, 0)), 0) for note in vocab.id_to_note],
        dtype=np.float64,
    )
    frequencies[0] = 0.0
    if frequencies.sum() <= 0:
        frequencies[1:] = 1.0
    probabilities = np.power(frequencies, 0.75)
    probabilities = probabilities / probabilities.sum()
    return torch.tensor(probabilities, dtype=torch.float32)


def load_similarity_pairs(
    df: pd.DataFrame,
    pairs_path: str | Path,
) -> list[SimilarityPair]:
    """Resolve local perfume-pair labels from CSV."""

    path = Path(pairs_path)
    if not path.exists():
        raise FileNotFoundError(f"Similarity-pairs file not found: {path}")
    pairs_df = pd.read_csv(path)
    resolved: list[SimilarityPair] = []

    for row_idx, row in pairs_df.iterrows():
        brand_a = row.get("brand_a", row.get("perfume_a_brand", ""))
        name_a = row.get("perfume_a", row.get("perfume_a_name", ""))
        brand_b = row.get("brand_b", row.get("perfume_b_brand", ""))
        name_b = row.get("perfume_b", row.get("perfume_b_name", ""))
        idx_a = resolve_perfume(df, name=name_a, brand=brand_a)
        idx_b = resolve_perfume(df, name=name_b, brand=brand_b)
        if idx_a is None or idx_b is None:
            print(
                f"warning: could not resolve pair row {row_idx}: "
                f"{brand_a}::{name_a} <-> {brand_b}::{name_b}",
                file=sys.stderr,
            )
            continue
        resolved.append(
            SimilarityPair(
                perfume_a_idx=idx_a,
                perfume_b_idx=idx_b,
                weight=float(row.get("weight", 1.0)),
                relation=str(row.get("relation", "similar")),
            )
        )
    return resolved


def resolve_perfume(df: pd.DataFrame, name: object, brand: object = "") -> int | None:
    """Resolve a perfume row by normalized name and optional brand."""

    normalized_name = normalize_search_text(name)
    normalized_brand = normalize_search_text(brand)
    if not normalized_name:
        return None

    names = df["perfume_name"].fillna("").astype(str).apply(normalize_search_text)
    brands = df["brand"].fillna("").astype(str).apply(normalize_search_text)
    name_tokens = [token for token in normalized_name.split(" ") if token]

    exact = names == normalized_name
    contains = names.str.contains(normalized_name, regex=False)
    token_match = names.apply(lambda value: all(token in value for token in name_tokens))
    mask = exact | contains | token_match
    if normalized_brand:
        strong_brand = brands.str.contains(normalized_brand, regex=False)
        if (mask & strong_brand).any():
            mask = mask & strong_brand

    indices = df.index[mask].tolist()
    if not indices:
        return None

    def score(idx: int) -> tuple[float, float]:
        row_name = names.iloc[idx]
        row_brand = brands.iloc[idx]
        value = 0.0
        if row_name == normalized_name:
            value += 100.0
        if normalized_name in row_name:
            value += 40.0
        value += 8.0 * sum(token in row_name for token in name_tokens)
        if normalized_brand and normalized_brand in row_brand:
            value += 25.0
        rating_count = pd.to_numeric(pd.Series([df.iloc[idx].get("rating_count", 0)]), errors="coerce").fillna(0).iloc[0]
        return value, float(rating_count)

    return int(max(indices, key=score))


def perfume_pair_loss(
    model: Note2VecModel,
    pairs: list[SimilarityPair],
    occurrences: list[list[tuple[int, int, float]]],
    num_perfumes: int,
    negative_samples: int,
    temperature: float,
    device: torch.device,
) -> torch.Tensor:
    """Contrastive perfume-pair loss with random perfume negatives."""

    idx_a = [pair.perfume_a_idx for pair in pairs]
    idx_b = [pair.perfume_b_idx for pair in pairs]
    weights = torch.tensor([pair.weight for pair in pairs], dtype=torch.float32, device=device)

    batch_a = collate_perfumes([occurrences[idx] for idx in idx_a], device)
    batch_b = collate_perfumes([occurrences[idx] for idx in idx_b], device)
    z_a = model.perfume_embedding(**batch_a)
    z_b = model.perfume_embedding(**batch_b)

    negative_indices = torch.randint(
        low=0,
        high=num_perfumes,
        size=(len(pairs), max(1, negative_samples)),
        device=device,
    )
    flat_negatives = negative_indices.flatten().detach().cpu().tolist()
    batch_neg = collate_perfumes([occurrences[idx] for idx in flat_negatives], device)
    z_neg = model.perfume_embedding(**batch_neg).view(len(pairs), max(1, negative_samples), -1)

    loss_ab = directional_pair_loss(z_a, z_b, z_neg, weights, temperature)
    loss_ba = directional_pair_loss(z_b, z_a, z_neg, weights, temperature)
    return 0.5 * (loss_ab + loss_ba)


def directional_pair_loss(
    anchors: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """One-way InfoNCE loss for supervised perfume pairs."""

    positive_logits = (anchors * positives).sum(dim=-1, keepdim=True)
    negative_logits = torch.bmm(negatives, anchors.unsqueeze(-1)).squeeze(-1)
    logits = torch.cat([positive_logits, negative_logits], dim=1) / max(float(temperature), 1e-6)
    labels = torch.zeros(anchors.shape[0], dtype=torch.long, device=anchors.device)
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    return (losses * weights).sum() / weights.sum().clamp_min(1e-8)


def collate_perfumes(
    batch_occurrences: list[list[tuple[int, int, float]]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collate perfume note occurrences for Note2Vec pooling."""

    max_len = max(len(occurrences) for occurrences in batch_occurrences)
    note_ids = torch.zeros((len(batch_occurrences), max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((len(batch_occurrences), max_len), dtype=torch.long, device=device)
    weights = torch.zeros((len(batch_occurrences), max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((len(batch_occurrences), max_len), dtype=torch.bool, device=device)
    for row_idx, perfume_occurrences in enumerate(batch_occurrences):
        for col_idx, (note_id, layer_id, weight) in enumerate(perfume_occurrences):
            note_ids[row_idx, col_idx] = int(note_id)
            layer_ids[row_idx, col_idx] = int(layer_id)
            weights[row_idx, col_idx] = float(weight)
            mask[row_idx, col_idx] = True
    return {"note_ids": note_ids, "layer_ids": layer_ids, "weights": weights, "mask": mask}


def evaluate_similarity_pairs(
    pairs_path: str | Path,
    embeddings_dir: str | Path,
    data_path: str | Path,
) -> pd.DataFrame:
    """Measure ranks and cosine similarities for labeled perfume pairs."""

    df = preprocess_perfumes(load_perfume_csv(data_path))
    pairs = load_similarity_pairs(df, pairs_path)
    embeddings_dir = Path(embeddings_dir)
    metadata = pd.read_csv(embeddings_dir / "perfume_metadata.csv")
    embeddings = np.load(embeddings_dir / "perfume_embeddings.npy").astype(np.float32)
    embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)

    rows: list[dict[str, Any]] = []
    for pair in pairs:
        query_idx = pair.perfume_a_idx
        target_idx = pair.perfume_b_idx
        scores = embeddings @ embeddings[query_idx]
        order = np.argsort(scores)[::-1]
        rank = int(np.where(order == target_idx)[0][0])
        rows.append(
            {
                "query_brand": metadata.iloc[query_idx]["brand"],
                "query_perfume": metadata.iloc[query_idx]["perfume_name"],
                "target_brand": metadata.iloc[target_idx]["brand"],
                "target_perfume": metadata.iloc[target_idx]["perfume_name"],
                "cosine_similarity": float(scores[target_idx]),
                "rank_excluding_self": rank,
                "relation": pair.relation,
                "weight": pair.weight,
            }
        )
    return pd.DataFrame(rows)


def normalize_search_text(value: object) -> str:
    """Normalize text for perfume matching."""

    text = normalize_note(value).replace("_", " ").replace("/", " ")
    return " ".join(text.replace("-", " ").split())
