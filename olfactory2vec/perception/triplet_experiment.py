"""Triplet metric-learning experiment for structured fragrance embeddings.

This module trains on local `reminds_me` community-similarity edges only. It
uses note-pyramid and accord metadata as structured inputs and treats the graph
labels as proxy perceptual supervision, not sensory-panel ground truth.
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from olfactory2vec.advanced_baselines import EmbeddingBundle
from olfactory2vec.advanced_export import copy_embedding_export, validate_embedding_export, write_advanced_export
from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR, DEFAULT_OUTPUT_DIR
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.evaluation.baselines import build_baseline_scorers
from olfactory2vec.perception.features import FeatureBlock, build_accord_block, build_note_block, combine_blocks
from olfactory2vec.perception.losses import metric_loss
from olfactory2vec.perception.models import entity_embeddings_from_perfumes, l2_normalize, reduce_feature_matrix
from olfactory2vec.preprocessing import normalize_note


DEFAULT_SPLITS_DIR = DEFAULT_OUTPUT_DIR / "splits"
DEFAULT_RUN_DIR = DEFAULT_OUTPUT_DIR / "experiments" / "triplet_embedding"


@dataclass(frozen=True)
class TripletTrainingResult:
    """Paths and metrics from one triplet training run."""

    run_dir: Path
    checkpoint_path: Path
    final_embeddings_path: Path
    triplets_path: Path
    history_path: Path
    validation_metrics: dict[str, float | int | str]


class TripletEmbeddingModel(nn.Module):
    """Small MLP projector from dense structured features to retrieval space."""

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(values), dim=1)


class TripletIndexDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Torch dataset over anchor-positive-negative index triples."""

    def __init__(self, triplets: pd.DataFrame) -> None:
        self.anchor = torch.tensor(triplets["source_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.positive = torch.tensor(triplets["positive_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.negative = torch.tensor(triplets["negative_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
        self.weight = torch.tensor(triplets["positive_weight"].to_numpy(dtype=np.float32), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.anchor.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.anchor[idx], self.positive[idx], self.negative[idx], self.weight[idx]


def set_deterministic_seeds(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def load_perfume_frame(metadata_path: str | Path = DEFAULT_EMBEDDINGS_DIR / "perfume_metadata.csv") -> pd.DataFrame:
    """Load export metadata and normalize list-like note and accord columns."""

    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Perfume metadata not found: {path}")
    df = pd.read_csv(path).reset_index(drop=True)
    for column in ("perfume_id", "perfume_name", "brand", "gender"):
        if column in df.columns:
            df[column] = df[column].fillna("").astype(str)
    for column in ("top_notes", "heart_notes", "base_notes", "accords"):
        if column in df.columns:
            df[column] = df[column].apply(parse_list_cell)
        else:
            df[column] = [[] for _ in range(len(df))]
    for column in ("rating_value", "rating_count", "year"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "perfume_id" not in df.columns:
        df.insert(0, "perfume_id", [f"perfume_{idx}" for idx in range(len(df))])
    if df["perfume_id"].astype(str).duplicated().any():
        raise ValueError(f"{path} contains duplicate perfume_id values")
    return df


def parse_list_cell(value: object) -> list[str]:
    """Parse comma-separated export cells into normalized string lists."""

    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, (list, tuple)):
        parts = value
    else:
        text = str(value).strip()
        if not text:
            return []
        parts = text.split(",")
    parsed: list[str] = []
    seen: set[str] = set()
    for part in parts:
        item = normalize_note(str(part).strip())
        if item and item not in seen:
            parsed.append(item)
            seen.add(item)
    return parsed


def load_split_edges(path: str | Path, split_name: str | None = None) -> pd.DataFrame:
    """Load a `reminds_me` split CSV with aligned integer indices."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file not found: {csv_path}")
    edges = pd.read_csv(csv_path)
    required = {"source_idx", "target_idx", "wilson_score"}
    missing = required.difference(edges.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")
    edges["source_idx"] = pd.to_numeric(edges["source_idx"], errors="raise").astype(int)
    edges["target_idx"] = pd.to_numeric(edges["target_idx"], errors="raise").astype(int)
    edges["wilson_score"] = pd.to_numeric(edges["wilson_score"], errors="coerce").fillna(0.0)
    if "edge_weight" not in edges.columns:
        edges["edge_weight"] = edges["wilson_score"].clip(lower=0.0)
    edges["edge_weight"] = pd.to_numeric(edges["edge_weight"], errors="coerce").fillna(1.0)
    if split_name is not None:
        edges["split"] = split_name
    elif "split" not in edges.columns:
        edges["split"] = csv_path.stem.replace("reminds_me_", "")
    return edges.reset_index(drop=True)


def load_standard_splits(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> dict[str, pd.DataFrame]:
    """Load train/validation/test split CSVs from the repository default layout."""

    root = Path(splits_dir)
    return {
        "train": load_split_edges(root / "reminds_me_train.csv", "train"),
        "val": load_split_edges(root / "reminds_me_val.csv", "val"),
        "test": load_split_edges(root / "reminds_me_test.csv", "test"),
    }


def positive_edges(edges: pd.DataFrame, positive_threshold: float = 0.5) -> pd.DataFrame:
    """Return confidence-filtered positive edges with training weight columns."""

    positives = edges.loc[edges["wilson_score"] >= float(positive_threshold)].copy()
    if positives.empty:
        return positives
    positives["positive_idx"] = positives["target_idx"].astype(int)
    positives["positive_weight"] = positives["edge_weight"].astype(float).clip(lower=1e-6)
    return positives.reset_index(drop=True)


def build_structured_feature_inputs(
    df: pd.DataFrame,
    input_dim: int,
    seed: int,
    accord_weight: float = 0.75,
) -> tuple[np.ndarray, dict[str, FeatureBlock], dict[str, Any]]:
    """Build dense model inputs from note-pyramid and accord features."""

    blocks = {
        "weighted_notes": build_note_block(df, layered=True),
        "accords": build_accord_block(df),
    }
    names = ["weighted_notes"]
    weights = {"weighted_notes": 1.0}
    if blocks["accords"].matrix.shape[1] > 0 and blocks["accords"].matrix.nnz > 0:
        names.append("accords")
        weights["accords"] = float(accord_weight)
    matrix = combine_blocks(blocks, names, weights=weights)
    dense, reducer_metrics = reduce_feature_matrix(matrix, dimension=int(input_dim), seed=int(seed))
    feature_metrics = {
        "feature_blocks": names,
        "accord_weight": float(accord_weight),
        **reducer_metrics,
    }
    return dense.astype(np.float32), blocks, feature_metrics


def load_hard_negative_candidates(path: str | Path | None) -> pd.DataFrame:
    """Load existing mined hard negatives and normalize their schema."""

    if path is None:
        return pd.DataFrame()
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    negatives = pd.read_csv(csv_path)
    if negatives.empty:
        return pd.DataFrame()
    if "source_idx" not in negatives.columns and "anchor_idx" in negatives.columns:
        negatives["source_idx"] = negatives["anchor_idx"]
    if "negative_strategy" not in negatives.columns:
        if "negative_type" in negatives.columns:
            negatives["negative_strategy"] = negatives["negative_type"].fillna("hard_negative").astype(str)
        else:
            negatives["negative_strategy"] = "hard_negative"
    required = {"source_idx", "negative_idx", "negative_strategy"}
    missing = required.difference(negatives.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required hard-negative columns: {sorted(missing)}")
    negatives = negatives[list(required)].copy()
    negatives["source_idx"] = pd.to_numeric(negatives["source_idx"], errors="coerce")
    negatives["negative_idx"] = pd.to_numeric(negatives["negative_idx"], errors="coerce")
    negatives = negatives.dropna(subset=["source_idx", "negative_idx"])
    negatives["source_idx"] = negatives["source_idx"].astype(int)
    negatives["negative_idx"] = negatives["negative_idx"].astype(int)
    negatives["negative_strategy"] = negatives["negative_strategy"].fillna("hard_negative").astype(str)
    return negatives.drop_duplicates(["source_idx", "negative_idx"]).reset_index(drop=True)


def mine_feature_hard_negatives(
    positives: pd.DataFrame,
    blocks: dict[str, FeatureBlock],
    num_items: int,
    known_targets: dict[int, set[int]],
    per_positive: int,
) -> pd.DataFrame:
    """Mine note/accord-overlap negatives when no cached hard-negative file exists."""

    if positives.empty or per_positive <= 0:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    matrices = [
        ("note_overlap", blocks["weighted_notes"].matrix.tocsr()),
        ("accord_overlap", blocks["accords"].matrix.tocsr()),
    ]
    for pos in positives.itertuples(index=False):
        source_idx = int(pos.source_idx)
        blocked = set(known_targets.get(source_idx, set())) | {source_idx}
        for strategy, matrix in matrices:
            if matrix.shape[1] == 0 or matrix.nnz == 0:
                continue
            scores = np.asarray((matrix @ matrix[source_idx].T).toarray()).ravel()
            scores[list(idx for idx in blocked if 0 <= idx < num_items)] = -np.inf
            order = np.argsort(scores)[::-1]
            taken = 0
            for candidate in order:
                candidate_idx = int(candidate)
                if candidate_idx in blocked or not np.isfinite(scores[candidate_idx]) or scores[candidate_idx] <= 0:
                    continue
                rows.append(
                    {
                        "source_idx": source_idx,
                        "negative_idx": candidate_idx,
                        "negative_strategy": strategy,
                    }
                )
                blocked.add(candidate_idx)
                taken += 1
                if taken >= int(per_positive):
                    break
    return pd.DataFrame(rows).drop_duplicates(["source_idx", "negative_idx"]).reset_index(drop=True)


def build_triplets(
    train_edges: pd.DataFrame,
    num_items: int,
    positive_threshold: float = 0.5,
    random_negatives_per_positive: int = 1,
    hard_negatives_per_positive: int = 1,
    hard_negatives: pd.DataFrame | None = None,
    seed: int = 42,
    max_triplets: int | None = None,
) -> pd.DataFrame:
    """Construct anchor-positive-negative triplets from train positives."""

    positives = positive_edges(train_edges, positive_threshold=positive_threshold)
    if positives.empty:
        raise ValueError("No positive train edges available for triplet construction")
    rng = np.random.default_rng(seed)
    known_targets = targets_by_source(positives)
    hard_lookup = _hard_negative_lookup(hard_negatives)
    rows: list[dict[str, object]] = []

    for pos in positives.itertuples(index=False):
        source_idx = int(pos.source_idx)
        positive_idx = int(pos.positive_idx)
        positive_weight = float(pos.positive_weight)
        blocked = set(known_targets.get(source_idx, set())) | {source_idx}

        for _ in range(max(0, int(random_negatives_per_positive))):
            negative_idx = sample_random_negative(num_items, blocked, rng)
            rows.append(
                _triplet_row(source_idx, positive_idx, negative_idx, "random", positive_weight)
            )
            blocked.add(negative_idx)

        hard_candidates = hard_lookup.get(source_idx, [])
        used_hard = 0
        for negative_idx, strategy in hard_candidates:
            if used_hard >= max(0, int(hard_negatives_per_positive)):
                break
            if negative_idx in blocked or negative_idx == positive_idx or not (0 <= negative_idx < num_items):
                continue
            rows.append(_triplet_row(source_idx, positive_idx, negative_idx, strategy, positive_weight))
            used_hard += 1

    triplets = pd.DataFrame(rows)
    if triplets.empty:
        raise ValueError("Triplet construction produced no rows")
    triplets = triplets.drop_duplicates(["source_idx", "positive_idx", "negative_idx"]).reset_index(drop=True)
    if max_triplets is not None and int(max_triplets) > 0 and len(triplets) > int(max_triplets):
        triplets = triplets.sample(n=int(max_triplets), random_state=seed).sort_index().reset_index(drop=True)
    return triplets


def sample_random_negative(num_items: int, blocked: set[int], rng: np.random.Generator) -> int:
    """Sample one random negative outside known positives and self."""

    if len(blocked) >= max(num_items - 1, 1):
        raise ValueError("Cannot sample random negative: blocked set covers all candidates")
    for _ in range(1000):
        candidate = int(rng.integers(0, num_items))
        if candidate not in blocked:
            return candidate
    for candidate in range(num_items):
        if candidate not in blocked:
            return int(candidate)
    raise ValueError("Cannot sample random negative")


def train_triplet_embedding(
    run_dir: str | Path = DEFAULT_RUN_DIR,
    metadata_path: str | Path = DEFAULT_EMBEDDINGS_DIR / "perfume_metadata.csv",
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    hard_negatives_path: str | Path | None = DEFAULT_SPLITS_DIR / "hard_negatives.csv",
    seed: int = 42,
    input_dim: int = 128,
    embedding_dim: int = 128,
    hidden_dim: int = 256,
    dropout: float = 0.05,
    epochs: int = 8,
    batch_size: int = 512,
    learning_rate: float = 8e-4,
    weight_decay: float = 1e-4,
    margin: float = 0.2,
    temperature: float = 0.12,
    loss_name: str = "triplet",
    positive_threshold: float = 0.5,
    random_negatives_per_positive: int = 1,
    hard_negatives_per_positive: int = 1,
    max_triplets: int | None = None,
    device_name: str = "cpu",
) -> TripletTrainingResult:
    """Train a structured triplet embedding model and save run artifacts."""

    set_deterministic_seeds(seed)
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_path / "checkpoints"
    model_outputs_dir = run_path / "model_outputs"
    triplets_dir = run_path / "triplets"
    features_dir = run_path / "features"
    metrics_dir = run_path / "metrics"
    for directory in (checkpoints_dir, model_outputs_dir, triplets_dir, features_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    df = load_perfume_frame(metadata_path)
    splits = load_standard_splits(splits_dir)
    assert_no_source_leakage(splits)
    train_edges = splits["train"]
    val_edges = splits["val"]
    input_features, blocks, feature_metrics = build_structured_feature_inputs(df, input_dim=input_dim, seed=seed)
    train_positives = positive_edges(train_edges, positive_threshold=positive_threshold)
    known_targets = targets_by_source(train_positives)
    hard_negatives = load_hard_negative_candidates(hard_negatives_path)
    if hard_negatives.empty and hard_negatives_per_positive > 0:
        hard_negatives = mine_feature_hard_negatives(
            train_positives,
            blocks,
            num_items=len(df),
            known_targets=known_targets,
            per_positive=hard_negatives_per_positive,
        )
    triplets = build_triplets(
        train_edges=train_edges,
        num_items=len(df),
        positive_threshold=positive_threshold,
        random_negatives_per_positive=random_negatives_per_positive,
        hard_negatives_per_positive=hard_negatives_per_positive,
        hard_negatives=hard_negatives,
        seed=seed,
        max_triplets=max_triplets,
    )

    np.save(features_dir / "input_features.npy", input_features.astype(np.float32))
    triplets_path = triplets_dir / "train_triplets.csv"
    triplets.to_csv(triplets_path, index=False)
    config = {
        "metadata_path": str(metadata_path),
        "splits_dir": str(splits_dir),
        "hard_negatives_path": str(hard_negatives_path) if hard_negatives_path is not None else None,
        "seed": int(seed),
        "input_dim": int(input_dim),
        "embedding_dim": int(embedding_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "margin": float(margin),
        "temperature": float(temperature),
        "loss_name": str(loss_name),
        "positive_threshold": float(positive_threshold),
        "random_negatives_per_positive": int(random_negatives_per_positive),
        "hard_negatives_per_positive": int(hard_negatives_per_positive),
        "max_triplets": int(max_triplets) if max_triplets is not None else None,
        "feature_metrics": feature_metrics,
        "train_positive_edges": int(len(train_positives)),
        "triplets": int(len(triplets)),
        "hard_negative_candidates": int(len(hard_negatives)),
    }
    (run_path / "triplet_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    feature_tensor = torch.tensor(input_features, dtype=torch.float32, device=device)
    model = TripletEmbeddingModel(
        input_dim=input_features.shape[1],
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    loader = DataLoader(
        TripletIndexDataset(triplets),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    best_metric = -float("inf")
    best_checkpoint_path = checkpoints_dir / "best_triplet_embedding.pt"
    latest_checkpoint_path = checkpoints_dir / "latest_triplet_embedding.pt"
    history: list[dict[str, float | int]] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses: list[float] = []
        for anchor_idx, positive_idx, negative_idx, weights in loader:
            anchor_idx = anchor_idx.to(device)
            positive_idx = positive_idx.to(device)
            negative_idx = negative_idx.to(device)
            weights = weights.to(device)
            anchor = model(feature_tensor[anchor_idx])
            positive = model(feature_tensor[positive_idx])
            negative = model(feature_tensor[negative_idx])
            loss = metric_loss(
                loss_name,
                anchor,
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
        embeddings = encode_all(model, input_features, device=device, batch_size=max(batch_size, 1024))
        validation = evaluate_embedding_matrix(
            scorer_name="triplet_embedding",
            embeddings=embeddings,
            eval_edges=val_edges,
            train_edges=train_edges,
            positive_threshold=positive_threshold,
            k_values=(1, 5, 10, 50),
        ).metrics
        epoch_row: dict[str, float | int] = {
            "epoch": int(epoch),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "val_ndcg_at_10": float(validation.get("ndcg_at_10", 0.0)),
            "val_mrr": float(validation.get("mrr", 0.0)),
            "val_hit_at_10": float(validation.get("hit_at_10", 0.0)),
        }
        history.append(epoch_row)
        _save_training_checkpoint(
            latest_checkpoint_path,
            model,
            config=config,
            validation_metrics=validation,
            epoch=epoch,
        )
        selection_metric = float(validation.get("ndcg_at_10", 0.0))
        if selection_metric >= best_metric:
            best_metric = selection_metric
            _save_training_checkpoint(
                best_checkpoint_path,
                model,
                config=config,
                validation_metrics=validation,
                epoch=epoch,
            )

    history_path = metrics_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    best_payload = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_payload["model_state_dict"])
    final_embeddings = encode_all(model, input_features, device=device, batch_size=max(batch_size, 1024))
    final_embeddings_path = model_outputs_dir / "perfume_embeddings.npy"
    np.save(final_embeddings_path, final_embeddings.astype(np.float32))
    validation_metrics = best_payload.get("validation_metrics", {})
    (metrics_dir / "best_validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2),
        encoding="utf-8",
    )
    return TripletTrainingResult(
        run_dir=run_path,
        checkpoint_path=best_checkpoint_path,
        final_embeddings_path=final_embeddings_path,
        triplets_path=triplets_path,
        history_path=history_path,
        validation_metrics=validation_metrics,
    )


def encode_all(
    model: TripletEmbeddingModel,
    input_features: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode all perfumes into L2-normalized embeddings."""

    model.eval()
    features = torch.tensor(input_features, dtype=torch.float32, device=device)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, features.shape[0], int(batch_size)):
            encoded = model(features[start : start + int(batch_size)]).detach().cpu().numpy()
            chunks.append(encoded.astype(np.float32))
    return l2_normalize(np.vstack(chunks))


def load_model_embeddings_from_run(
    run_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    batch_size: int = 1024,
    device_name: str = "cpu",
) -> np.ndarray:
    """Load saved final embeddings, or re-encode from a checkpoint if needed."""

    run_path = Path(run_dir)
    output_path = run_path / "model_outputs" / "perfume_embeddings.npy"
    if output_path.exists():
        return l2_normalize(np.load(output_path).astype(np.float32))
    checkpoint = Path(checkpoint_path) if checkpoint_path else run_path / "checkpoints" / "best_triplet_embedding.pt"
    input_path = run_path / "features" / "input_features.npy"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input feature matrix not found: {input_path}")
    payload = torch.load(checkpoint, map_location="cpu")
    config = payload["config"]
    input_features = np.load(input_path).astype(np.float32)
    model = TripletEmbeddingModel(
        input_dim=input_features.shape[1],
        hidden_dim=int(config["hidden_dim"]),
        embedding_dim=int(config["embedding_dim"]),
        dropout=float(config.get("dropout", 0.0)),
    )
    model.load_state_dict(payload["model_state_dict"])
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    model = model.to(device)
    embeddings = encode_all(model, input_features, device=device, batch_size=batch_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings.astype(np.float32))
    return embeddings


@dataclass(frozen=True)
class RankingResult:
    """Aggregate metrics and per-positive ranks for one scorer."""

    metrics: dict[str, float | int | str]
    ranks: pd.DataFrame


def evaluate_embedding_matrix(
    scorer_name: str,
    embeddings: np.ndarray,
    eval_edges: pd.DataFrame,
    train_edges: pd.DataFrame | None,
    positive_threshold: float = 0.5,
    k_values: Iterable[int] = (1, 5, 10, 50),
) -> RankingResult:
    """Evaluate dense embeddings with train-positive filtered retrieval."""

    normalized = l2_normalize(np.asarray(embeddings, dtype=np.float32))
    return evaluate_score_provider(
        scorer_name=scorer_name,
        score_provider=lambda source_idx: normalized @ normalized[int(source_idx)],
        num_items=normalized.shape[0],
        eval_edges=eval_edges,
        train_edges=train_edges,
        positive_threshold=positive_threshold,
        k_values=k_values,
    )


def evaluate_score_provider(
    scorer_name: str,
    score_provider,
    num_items: int,
    eval_edges: pd.DataFrame,
    train_edges: pd.DataFrame | None,
    positive_threshold: float = 0.5,
    k_values: Iterable[int] = (1, 5, 10, 50),
) -> RankingResult:
    """Evaluate one scorer with filtered ranking metrics."""

    k_values = tuple(sorted({int(k) for k in k_values if int(k) > 0}))
    if not k_values:
        k_values = (10,)
    positives = positive_edges(eval_edges, positive_threshold=positive_threshold)
    if positives.empty:
        return RankingResult(_empty_ranking_metrics(scorer_name, k_values), pd.DataFrame())
    train_positives = positive_edges(train_edges, positive_threshold=positive_threshold) if train_edges is not None else pd.DataFrame()
    train_targets = targets_by_source(train_positives)
    target_weights = _target_weights_by_source(positives)
    payloads = {(int(row.source_idx), int(row.target_idx)): row for row in positives.itertuples(index=False)}

    rank_rows: list[dict[str, float | int | str]] = []
    source_recalls: dict[int, dict[int, float]] = {}
    source_ndcg10: list[float] = []
    filtered_count = 0
    for source_idx, weights in target_weights.items():
        scores = np.asarray(score_provider(source_idx), dtype=np.float64).copy()
        if scores.shape[0] != num_items:
            raise ValueError(f"{scorer_name} produced {scores.shape[0]} scores, expected {num_items}")
        scores[source_idx] = -np.inf
        heldout_targets = set(weights)
        for target_idx in train_targets.get(source_idx, set()):
            if target_idx not in heldout_targets and 0 <= target_idx < num_items:
                scores[target_idx] = -np.inf
                filtered_count += 1
        order = np.argsort(scores)[::-1]
        rank_lookup = np.empty(num_items, dtype=np.int64)
        rank_lookup[order] = np.arange(1, num_items + 1, dtype=np.int64)
        source_recalls[source_idx] = {}
        for k in k_values:
            hits = len(heldout_targets.intersection(int(idx) for idx in order[:k]))
            source_recalls[source_idx][k] = hits / max(len(heldout_targets), 1)
        source_ndcg10.append(_ndcg_at_k(order, weights, 10))

        for target_idx, weight in weights.items():
            payload = payloads[(source_idx, target_idx)]
            rank = int(rank_lookup[target_idx])
            rank_rows.append(
                {
                    "scorer": scorer_name,
                    "source_idx": int(source_idx),
                    "target_idx": int(target_idx),
                    "source_id": getattr(payload, "source_id", ""),
                    "target_id": getattr(payload, "target_id", ""),
                    "rank": rank,
                    "score": float(scores[target_idx]),
                    "edge_weight": float(weight),
                    "wilson_score": float(getattr(payload, "wilson_score", np.nan)),
                    "reciprocal_rank": 1.0 / rank,
                }
            )

    ranks = pd.DataFrame(rank_rows)
    metrics = _empty_ranking_metrics(scorer_name, k_values)
    rank_values = ranks["rank"].to_numpy(dtype=np.float64)
    weights = ranks["edge_weight"].to_numpy(dtype=np.float64)
    if weights.size:
        weights = weights / max(float(weights.sum()), 1e-12)
    metrics.update(
        {
            "positive_edges_evaluated": int(len(ranks)),
            "coverage_perfumes_evaluated": int(len(target_weights)),
            "coverage_graph_edges_evaluated": int(len(eval_edges)),
            "filtered_train_positive_candidates": int(filtered_count),
            "mrr": float(np.mean(1.0 / rank_values)) if rank_values.size else 0.0,
            "weighted_mrr": float(np.sum((1.0 / rank_values) * weights)) if rank_values.size else 0.0,
            "ndcg_at_10": float(np.mean(source_ndcg10)) if source_ndcg10 else 0.0,
            "median_positive_rank": float(np.median(rank_values)) if rank_values.size else float("nan"),
        }
    )
    for k in k_values:
        metrics[f"hit_at_{k}"] = float(np.mean(rank_values <= k)) if rank_values.size else 0.0
        metrics[f"recall_at_{k}"] = float(
            np.mean([per_source.get(k, 0.0) for per_source in source_recalls.values()])
        ) if source_recalls else 0.0
    return RankingResult(metrics, ranks)


def evaluate_baseline_scorers(
    df: pd.DataFrame,
    eval_edges: pd.DataFrame,
    train_edges: pd.DataFrame | None,
    embeddings_dir: str | Path | None = None,
    seed: int = 42,
    positive_threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate deterministic baselines with the same filtered ranking protocol."""

    metrics: list[dict[str, float | int | str]] = []
    ranks: list[pd.DataFrame] = []
    for scorer in build_baseline_scorers(df, embeddings_dir=embeddings_dir, seed=seed):
        result = evaluate_score_provider(
            scorer_name=scorer.name,
            score_provider=scorer.score_for_source,
            num_items=len(df),
            eval_edges=eval_edges,
            train_edges=train_edges,
            positive_threshold=positive_threshold,
            k_values=(1, 5, 10, 50),
        )
        metrics.append(result.metrics)
        if not result.ranks.empty:
            ranks.append(result.ranks)
    return pd.DataFrame(metrics), pd.concat(ranks, ignore_index=True) if ranks else pd.DataFrame()


def export_triplet_embeddings(
    run_dir: str | Path = DEFAULT_RUN_DIR,
    metadata_path: str | Path = DEFAULT_EMBEDDINGS_DIR / "perfume_metadata.csv",
    output_dir: str | Path | None = None,
    publish_stable: bool = False,
    stable_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    device_name: str = "cpu",
) -> Path:
    """Write a legacy-compatible embedding export for a trained triplet run."""

    run_path = Path(run_dir)
    output_path = Path(output_dir) if output_dir is not None else run_path
    df = load_perfume_frame(metadata_path)
    embeddings = load_model_embeddings_from_run(run_path, device_name=device_name)
    if embeddings.shape[0] != len(df):
        raise ValueError(
            "Perfume embedding rows do not match metadata rows: "
            f"{embeddings.shape[0]} != {len(df)}"
        )
    config_path = run_path / "triplet_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    vocab = EntityVocabulary.build(df, min_note_freq=1, min_accord_freq=1)
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, embeddings)
    metrics_path = run_path / "metrics" / "best_validation_metrics.json"
    validation_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    bundle = EmbeddingBundle(
        name="triplet_embedding",
        perfume_embeddings=embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={"source": "triplet_structured_embedding", "validation": validation_metrics},
    )
    export_dir = write_advanced_export(
        run_dir=output_path,
        df=df,
        vocab=vocab,
        bundle=bundle,
        config=config,
        component_summaries=[{"name": "triplet_embedding", "validation": validation_metrics}],
        centrality=None,
    )
    validate_embedding_export(export_dir, expected_dim=embeddings.shape[1])
    if publish_stable:
        copy_embedding_export(export_dir, stable_dir)
    return export_dir


def write_retrieval_report(
    run_dir: str | Path,
    metrics_path: str | Path,
    ranks_path: str | Path | None = None,
    output_path: str | Path | None = None,
    top_rows: int = 12,
) -> Path:
    """Write a compact Markdown report from retrieval metrics and ranks."""

    run_path = Path(run_dir)
    metrics = pd.read_csv(metrics_path)
    ranks = pd.read_csv(ranks_path) if ranks_path and Path(ranks_path).exists() else pd.DataFrame()
    destination = Path(output_path) if output_path else run_path / "reports" / "triplet_retrieval_report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    sorted_metrics = metrics.sort_values(["ndcg_at_10", "mrr"], ascending=False)
    lines = [
        "# Triplet Embedding Retrieval Report",
        "",
        "This report evaluates structured fragrance embeddings against local `reminds_me` edges. "
        "The supervision is a community-similarity signal, not sensory-panel ground truth.",
        "",
        "## Metrics",
        "",
        dataframe_to_markdown(sorted_metrics),
        "",
        "## Limitations",
        "",
        "- No formula-level, molecular, concentration, drydown, or sensory-panel data is used.",
        "- Filtered ranking removes train positives for the same source when present.",
        "- Metadata and note-overlap baselines can expose shortcut behavior in the proxy labels.",
    ]
    if not ranks.empty:
        best = sorted_metrics.iloc[0]["scorer"]
        best_ranks = ranks.loc[ranks["scorer"].eq(best)].sort_values("rank").head(int(top_rows))
        lines.extend(["", f"## Top Held-Out Positives For `{best}`", "", dataframe_to_markdown(best_ranks)])
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def assert_no_source_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if source perfumes overlap across train/validation/test splits."""

    sources = {
        name: set(frame["source_idx"].astype(int).tolist())
        for name, frame in splits.items()
        if frame is not None and not frame.empty
    }
    names = sorted(sources)
    for left_offset, left_name in enumerate(names):
        left_sources = sources[left_name]
        for right_name in names[left_offset + 1 :]:
            right_sources = sources[right_name]
            overlap = left_sources.intersection(right_sources)
            if overlap:
                raise ValueError(
                    f"Source leakage between {left_name} and {right_name}: {len(overlap)} overlapping sources"
                )


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Render a simple GitHub-flavored Markdown table without optional deps."""

    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    rows = []
    for _, row in frame.iterrows():
        values = []
        for column in frame.columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        rows.append(values)
    lines = [
        "| " + " | ".join(_escape_markdown_cell(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_markdown_cell(value) for value in row) + " |")
    return "\n".join(lines)


def _escape_markdown_cell(value: object) -> str:
    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text


def targets_by_source(edges: pd.DataFrame) -> dict[int, set[int]]:
    """Return target index sets by source index."""

    lookup: dict[int, set[int]] = {}
    if edges is None or edges.empty:
        return lookup
    target_col = "positive_idx" if "positive_idx" in edges.columns else "target_idx"
    for row in edges.itertuples(index=False):
        source_idx = int(getattr(row, "source_idx"))
        target_idx = int(getattr(row, target_col))
        lookup.setdefault(source_idx, set()).add(target_idx)
    return lookup


def _target_weights_by_source(edges: pd.DataFrame) -> dict[int, dict[int, float]]:
    weights: dict[int, dict[int, float]] = {}
    for row in edges.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.target_idx)
        weight = float(getattr(row, "edge_weight", 1.0))
        weights.setdefault(source_idx, {})
        weights[source_idx][target_idx] = max(weight, weights[source_idx].get(target_idx, 0.0))
    return weights


def _hard_negative_lookup(hard_negatives: pd.DataFrame | None) -> dict[int, list[tuple[int, str]]]:
    lookup: dict[int, list[tuple[int, str]]] = {}
    if hard_negatives is None or hard_negatives.empty:
        return lookup
    for row in hard_negatives.itertuples(index=False):
        lookup.setdefault(int(row.source_idx), []).append((int(row.negative_idx), str(row.negative_strategy)))
    return lookup


def _triplet_row(
    source_idx: int,
    positive_idx: int,
    negative_idx: int,
    strategy: str,
    positive_weight: float,
) -> dict[str, object]:
    return {
        "source_idx": int(source_idx),
        "positive_idx": int(positive_idx),
        "negative_idx": int(negative_idx),
        "negative_strategy": str(strategy),
        "positive_weight": float(positive_weight),
    }


def _save_training_checkpoint(
    path: Path,
    model: TripletEmbeddingModel,
    config: dict[str, Any],
    validation_metrics: dict[str, Any],
    epoch: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "validation_metrics": validation_metrics,
            "epoch": int(epoch),
        },
        path,
    )


def _ndcg_at_k(order: np.ndarray, target_weights: dict[int, float], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(order[:k], start=1):
        gain = float(target_weights.get(int(item), 0.0))
        if gain > 0:
            dcg += gain / np.log2(rank + 1)
    ideal = sorted(target_weights.values(), reverse=True)[:k]
    idcg = sum(float(gain) / np.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _empty_ranking_metrics(scorer_name: str, k_values: tuple[int, ...]) -> dict[str, float | int | str]:
    metrics: dict[str, float | int | str] = {
        "scorer": scorer_name,
        "positive_edges_evaluated": 0,
        "coverage_perfumes_evaluated": 0,
        "coverage_graph_edges_evaluated": 0,
        "filtered_train_positive_candidates": 0,
        "mrr": 0.0,
        "weighted_mrr": 0.0,
        "ndcg_at_10": 0.0,
        "median_positive_rank": float("nan"),
    }
    for k in k_values:
        metrics[f"hit_at_{k}"] = 0.0
        metrics[f"recall_at_{k}"] = 0.0
    return metrics


def reset_directory(path: str | Path) -> Path:
    """Remove and recreate a run directory. Intended for explicit CLI use only."""

    directory = Path(path)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
