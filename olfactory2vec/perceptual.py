"""Perceptual perfume models trained from user similarity votes."""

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
from olfactory2vec.data import (
    augment_with_scraped_perfumes,
    filter_to_clean_scraped_perfumes,
    load_perfume_csv,
)
from olfactory2vec.embed import export_embeddings
from olfactory2vec.language_model import _sample_replacement_note, context_negative_margin_loss
from olfactory2vec.model import (
    ContextualOlfactoryTransformer,
    GraphAugmentedOlfactoryTransformer,
    PerceptualTopologyTransformer,
)
from olfactory2vec.preprocessing import preprocess_perfumes
from olfactory2vec.similarity import UserSimilarityEdge, load_user_similarity_edges
from olfactory2vec.train import resolve_device, set_seed
from olfactory2vec.vocabulary import NoteVocabulary


@dataclass(frozen=True)
class PerceptualTrainingConfig:
    """Configuration shared by graph and topology perceptual training."""

    data_path: str | Path
    pairs_path: str | Path
    output_dir: str | Path = DEFAULT_OUTPUT_DIR
    model_type: str = "topology_transformer"
    min_freq: int = 3
    embedding_dim: int = 128
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 8e-4
    validation_fraction: float = 0.15
    seed: int = 42
    device: str = "auto"
    attention_mode: str = "olfactory_causal"
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    min_total_votes: float = 1.0
    wilson_z: float = 1.64
    similarity_formula: str = "wilson"
    confidence_formula: str = "log"
    confidence_tau: float = 10.0
    distance_weight: float = 1.0
    ranking_weight: float = 0.5
    user_negative_weight: float = 0.5
    negative_threshold: float = 0.25
    negative_min_votes_no: float = 3.0
    negative_margin: float = 0.05
    negative_temperature: float = 0.12
    masked_note_weight: float = 0.2
    graph_regularization_weight: float = 0.2
    note_cooccurrence_weight: float = 0.0
    note_substitution_weight: float = 0.2
    contextual_alignment_weight: float = 0.0
    contextual_transport_weight: float = 0.0
    transport_epsilon: float = 0.08
    transport_iterations: int = 20
    transport_layer_mismatch_penalty: float = 0.15
    transport_companion_penalty: float = 0.25
    context_negative_weight: float = 0.0
    context_negative_margin: float = 1.0
    replaced_note_weight: float = 0.0
    replacement_context_probability: float = 0.7
    note_uniformity_weight: float = 0.05
    perfume_uniformity_weight: float = 0.02
    negative_samples: int = 8
    note_negative_samples: int = 16
    note_pairs_per_batch: int = 512
    ranking_temperature: float = 0.12
    note_temperature: float = 0.08
    positive_threshold: float = 0.5
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    export_after_training: bool = True
    init_checkpoint: str | Path | None = None
    augment_from_pairs: bool = False
    substitution_cooccurrence_max_rate: float = 1.0
    train_scraped_only: bool = False
    max_scraped_perfumes: int = 0
    hard_negatives_path: str | Path | None = None
    hard_negative_weight: float = 0.0
    hard_negative_margin: float = 0.15
    hard_negative_temperature: float = 0.12
    hard_negative_samples: int = 4
    explicit_negative_multiplier: float = 2.0
    popularity_debiasing: bool = False
    alignment_weight: float = 0.0
    checkpoint_metric: str = "val_loss"
    validation_ranking_max_edges: int = 2000


class PairDistanceDataset(Dataset):
    """Resolved user-similarity edges with empirical target distances."""

    def __init__(self, edges: list[UserSimilarityEdge]) -> None:
        if not edges:
            raise ValueError("No resolved user-similarity edges found.")
        self.edges = edges

    def __len__(self) -> int:
        return len(self.edges)

    def __getitem__(self, idx: int) -> dict[str, float | int]:
        edge = self.edges[idx]
        return {
            "source_idx": edge.source_idx,
            "target_idx": edge.target_idx,
            "distance": edge.empirical_distance,
            "similarity": edge.empirical_similarity,
            "weight": edge.confidence_weight,
            "votes_for": edge.votes_for,
            "votes_no": edge.votes_no,
        }


def train_graph_transformer(
    config: PerceptualTrainingConfig,
) -> tuple[GraphAugmentedOlfactoryTransformer, NoteVocabulary, pd.DataFrame]:
    """Train Version 1: graph-augmented Transformer."""

    config = _replace_model_type(config, "graph_transformer")
    model, vocab, metrics = _train_perceptual_model(config)
    if not isinstance(model, GraphAugmentedOlfactoryTransformer):
        raise TypeError("internal error: expected GraphAugmentedOlfactoryTransformer")
    return model, vocab, metrics


def train_topology_transformer(
    config: PerceptualTrainingConfig,
) -> tuple[PerceptualTopologyTransformer, NoteVocabulary, pd.DataFrame]:
    """Train Version 2: note-topology Transformer supervised by user distances."""

    config = _replace_model_type(config, "topology_transformer")
    model, vocab, metrics = _train_perceptual_model(config)
    if not isinstance(model, PerceptualTopologyTransformer):
        raise TypeError("internal error: expected PerceptualTopologyTransformer")
    return model, vocab, metrics


def train_contextual_transformer(
    config: PerceptualTrainingConfig,
) -> tuple[ContextualOlfactoryTransformer, NoteVocabulary, pd.DataFrame]:
    """Train the NLP-style contextual topology Transformer."""

    config = _replace_model_type(config, "contextual_transformer")
    model, vocab, metrics = _train_perceptual_model(config)
    if not isinstance(model, ContextualOlfactoryTransformer):
        raise TypeError("internal error: expected ContextualOlfactoryTransformer")
    return model, vocab, metrics


def evaluate_user_similarity_pairs(
    data_path: str | Path,
    pairs_path: str | Path,
    embeddings_dir: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    min_total_votes: float = 1.0,
    wilson_z: float = 1.64,
    similarity_formula: str = "wilson",
    confidence_formula: str = "log",
    confidence_tau: float = 10.0,
    augment_from_pairs: bool = False,
    scraped_only: bool = False,
    max_scraped_perfumes: int = 0,
) -> tuple[dict[str, float | int], Path, Path]:
    """Evaluate retrieval ranks for local user-vote similarity edges."""

    raw_df = load_perfume_csv(data_path)
    if augment_from_pairs:
        raw_df = augment_with_scraped_perfumes(raw_df, pairs_path)
    if scraped_only:
        raw_df = filter_to_clean_scraped_perfumes(
            raw_df,
            pairs_path,
            max_perfumes=max_scraped_perfumes or None,
        )
    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    edges = load_user_similarity_edges(
        df,
        pairs_path,
        min_total_votes=min_total_votes,
        wilson_z=wilson_z,
        similarity_formula=similarity_formula,
        confidence_formula=confidence_formula,
        confidence_tau=confidence_tau,
    )
    if not edges:
        raise ValueError("No resolved user-similarity edges found for evaluation.")

    embeddings_dir = Path(embeddings_dir)
    embeddings_path = embeddings_dir / "perfume_embeddings.npy"
    metadata_path = embeddings_dir / "perfume_metadata.csv"
    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing exported embeddings in {embeddings_dir}. Run `python3 -m olfactory2vec.cli embed --data data/fra_cleaned.csv` first."
        )

    embeddings = np.load(embeddings_path).astype(np.float32)
    embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    metadata = pd.read_csv(metadata_path)
    if embeddings.shape[0] != len(df) or len(metadata) != len(df):
        raise ValueError(
            "Embedding rows do not match evaluation data. "
            "Use the same --augment-from-pairs setting for training/export and evaluation."
        )

    rows: list[dict[str, float | int | str]] = []
    weights: list[float] = []
    ranks: list[int] = []
    for edge in edges:
        scores = embeddings @ embeddings[edge.source_idx]
        scores[edge.source_idx] = -np.inf
        order = np.argsort(scores)[::-1]
        rank_zero = int(np.where(order == edge.target_idx)[0][0])
        rank = rank_zero + 1
        ranks.append(rank)
        weights.append(edge.confidence_weight)
        rows.append(
            {
                "source_idx": edge.source_idx,
                "target_idx": edge.target_idx,
                "source_perfume": metadata.iloc[edge.source_idx].get("perfume_name", ""),
                "source_brand": metadata.iloc[edge.source_idx].get("brand", ""),
                "target_perfume": metadata.iloc[edge.target_idx].get("perfume_name", ""),
                "target_brand": metadata.iloc[edge.target_idx].get("brand", ""),
                "votes_for": edge.votes_for,
                "votes_no": edge.votes_no,
                "empirical_similarity": edge.empirical_similarity,
                "empirical_distance": edge.empirical_distance,
                "confidence_weight": edge.confidence_weight,
                "embedding_similarity": float(scores[edge.target_idx]),
                "rank": rank,
                "hit_at_5": int(rank <= 5),
                "hit_at_10": int(rank <= 10),
                "reciprocal_rank": 1.0 / rank,
                "ndcg_at_10": (1.0 / np.log2(rank + 1)) if rank <= 10 else 0.0,
            }
        )

    weights_array = np.asarray(weights, dtype=np.float64)
    weights_array = weights_array / max(weights_array.sum(), 1e-12)
    ranks_array = np.asarray(ranks, dtype=np.int64)
    result_rows = pd.DataFrame(rows)
    metrics: dict[str, float | int] = {
        "resolved_edges": int(len(edges)),
        "hit_at_5": float((ranks_array <= 5).mean()),
        "hit_at_10": float((ranks_array <= 10).mean()),
        "mrr": float((1.0 / ranks_array).mean()),
        "weighted_hit_at_5": float(((ranks_array <= 5).astype(float) * weights_array).sum()),
        "weighted_hit_at_10": float(((ranks_array <= 10).astype(float) * weights_array).sum()),
        "weighted_mrr": float(((1.0 / ranks_array) * weights_array).sum()),
        "weighted_ndcg_at_10": float((result_rows["ndcg_at_10"].to_numpy() * weights_array).sum()),
        "median_rank": float(np.median(ranks_array)),
        "mean_rank": float(ranks_array.mean()),
    }

    reports_dir = Path(output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "user_pair_rank_report.csv"
    metrics_path = reports_dir / "user_pair_metrics.csv"
    result_rows.to_csv(report_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    return metrics, report_path, metrics_path


def _train_perceptual_model(
    config: PerceptualTrainingConfig,
) -> tuple[nn.Module, NoteVocabulary, pd.DataFrame]:
    set_seed(config.seed)
    rng = random.Random(config.seed)
    output_dir = Path(config.output_dir)
    embeddings_dir = output_dir / "embeddings"
    reports_dir = output_dir / "reports"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_perfume_csv(config.data_path)
    if config.augment_from_pairs:
        before = len(raw_df)
        raw_df = augment_with_scraped_perfumes(raw_df, config.pairs_path)
        print(
            f"augmented training data: {before} -> {len(raw_df)} perfumes "
            f"(+{len(raw_df) - before} from local pairs file)",
            flush=True,
        )
    if config.train_scraped_only:
        before = len(raw_df)
        raw_df = filter_to_clean_scraped_perfumes(
            raw_df,
            config.pairs_path,
            max_perfumes=config.max_scraped_perfumes or None,
        )
        print(
            f"filtered to clean scraped perfumes: {before} -> {len(raw_df)} "
            f"(max={config.max_scraped_perfumes or 'all'})",
            flush=True,
        )
    df = preprocess_perfumes(raw_df).reset_index(drop=True)
    vocab = _build_or_load_training_vocab(df, config)
    if len(vocab) <= 1:
        raise ValueError("Vocabulary only contains <unk>. Lower --min-freq.")

    edges = load_user_similarity_edges(
        df,
        config.pairs_path,
        min_total_votes=config.min_total_votes,
        wilson_z=config.wilson_z,
        similarity_formula=config.similarity_formula,
        confidence_formula=config.confidence_formula,
        confidence_tau=config.confidence_tau,
    )
    if not edges:
        raise ValueError(
            "No usable user-similarity edges were resolved. Check ids, names, and vote columns."
        )

    occurrences = _build_occurrences(df, vocab)
    note_pairs = _build_note_cooccurrence_pairs(occurrences, max_pairs_per_perfume=80)
    note_cooccurrence_rates = _build_note_cooccurrence_rates(occurrences, vocab_size=len(vocab))
    hard_negatives = _load_hard_negatives(config.hard_negatives_path, df)
    edge_degrees = (
        _edge_degree_tensor(edges, num_perfumes=len(df)) if config.popularity_debiasing else None
    )
    dataset = PairDistanceDataset(edges)
    train_dataset, val_dataset = _split_dataset(dataset, config.validation_fraction, config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=_collate_edges,
        generator=generator,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=_collate_edges)
        if len(val_dataset) > 0
        else None
    )

    device = resolve_device(config.device)
    model = _build_model(config, vocab_size=len(vocab), num_perfumes=len(df)).to(device)
    init_metadata = _load_initial_checkpoint_if_requested(model, config, vocab_size=len(vocab))
    alignment_reference = (
        _compute_reference_embeddings(model, occurrences, device=device)
        if config.alignment_weight > 0
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    ce_criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_score = (
        -float("inf") if _checkpoint_metric_higher_is_better(config.checkpoint_metric) else float("inf")
    )
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    metrics: list[dict[str, float | int | str]] = []

    for epoch in range(1, config.epochs + 1):
        train_row = _run_pair_epoch(
            model=model,
            loader=train_loader,
            occurrences=occurrences,
            optimizer=optimizer,
            ce_criterion=ce_criterion,
            config=config,
            device=device,
            rng=rng,
            note_pairs=note_pairs,
            note_cooccurrence_rates=note_cooccurrence_rates,
            hard_negatives=hard_negatives,
            edge_degrees=edge_degrees,
            alignment_reference=alignment_reference,
            train=True,
        )
        if val_loader is not None:
            val_row = _run_pair_epoch(
                model=model,
                loader=val_loader,
                occurrences=occurrences,
                optimizer=None,
                ce_criterion=ce_criterion,
                config=config,
                device=device,
                rng=rng,
                note_pairs=note_pairs,
                note_cooccurrence_rates=note_cooccurrence_rates,
                hard_negatives=hard_negatives,
                edge_degrees=edge_degrees,
                alignment_reference=alignment_reference,
                train=False,
            )
            val_ranking_row = _validation_retrieval_metrics(
                model=model,
                occurrences=occurrences,
                edges=_subset_edges(val_dataset),
                device=device,
                positive_threshold=config.positive_threshold,
                max_edges=config.validation_ranking_max_edges,
                seed=config.seed + epoch,
            )
            val_row.update(val_ranking_row)
            metric_value = _checkpoint_metric_value(val_row, config.checkpoint_metric)
            if _checkpoint_metric_improved(
                value=metric_value,
                best_value=best_score,
                metric=config.checkpoint_metric,
                min_delta=config.early_stopping_min_delta,
            ):
                best_score = metric_value
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            val_row = _empty_val_row()
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        metrics.append(
            {
                "epoch": epoch,
                "model_type": config.model_type,
                "train_loss": train_row["loss"],
                "train_distance_loss": train_row["distance_loss"],
                "train_ranking_loss": train_row["ranking_loss"],
                "train_user_negative_loss": train_row["user_negative_loss"],
                "train_masked_note_loss": train_row["masked_note_loss"],
                "train_graph_regularization_loss": train_row["graph_regularization_loss"],
                "train_note_cooccurrence_loss": train_row["note_cooccurrence_loss"],
                "train_note_substitution_loss": train_row["note_substitution_loss"],
                "train_contextual_alignment_loss": train_row["contextual_alignment_loss"],
                "train_contextual_transport_loss": train_row["contextual_transport_loss"],
                "train_context_negative_loss": train_row["context_negative_loss"],
                "train_replaced_note_loss": train_row["replaced_note_loss"],
                "train_hard_negative_loss": train_row["hard_negative_loss"],
                "train_alignment_loss": train_row["alignment_loss"],
                "train_note_uniformity_loss": train_row["note_uniformity_loss"],
                "train_perfume_uniformity_loss": train_row["perfume_uniformity_loss"],
                "train_pred_distance_mean": train_row["pred_distance_mean"],
                "train_target_distance_mean": train_row["target_distance_mean"],
                "train_positive_edge_fraction": train_row["positive_edge_fraction"],
                "train_user_negative_edge_fraction": train_row["user_negative_edge_fraction"],
                "val_loss": val_row["loss"],
                "val_distance_loss": val_row["distance_loss"],
                "val_ranking_loss": val_row["ranking_loss"],
                "val_user_negative_loss": val_row["user_negative_loss"],
                "val_masked_note_loss": val_row["masked_note_loss"],
                "val_graph_regularization_loss": val_row["graph_regularization_loss"],
                "val_note_cooccurrence_loss": val_row["note_cooccurrence_loss"],
                "val_note_substitution_loss": val_row["note_substitution_loss"],
                "val_contextual_alignment_loss": val_row["contextual_alignment_loss"],
                "val_contextual_transport_loss": val_row["contextual_transport_loss"],
                "val_context_negative_loss": val_row["context_negative_loss"],
                "val_replaced_note_loss": val_row["replaced_note_loss"],
                "val_hard_negative_loss": val_row["hard_negative_loss"],
                "val_alignment_loss": val_row["alignment_loss"],
                "val_note_uniformity_loss": val_row["note_uniformity_loss"],
                "val_perfume_uniformity_loss": val_row["perfume_uniformity_loss"],
                "val_mrr": val_row.get("mrr", float("nan")),
                "val_weighted_mrr": val_row.get("weighted_mrr", float("nan")),
                "val_ndcg_at_10": val_row.get("ndcg_at_10", float("nan")),
                "val_weighted_ndcg_at_10": val_row.get("weighted_ndcg_at_10", float("nan")),
                "val_positive_edges_evaluated": val_row.get("positive_edges_evaluated", 0),
                "val_pred_distance_mean": val_row["pred_distance_mean"],
                "val_target_distance_mean": val_row["target_distance_mean"],
                "val_positive_edge_fraction": val_row["positive_edge_fraction"],
                "val_user_negative_edge_fraction": val_row["user_negative_edge_fraction"],
                "resolved_edges": len(edges),
            }
        )
        print(
            f"epoch {epoch}/{config.epochs} "
            f"loss={train_row['loss']:.4f} dist={train_row['distance_loss']:.4f} "
            f"rank={train_row['ranking_loss']:.4f} "
            f"uneg={train_row['user_negative_loss']:.4f} "
            f"note={train_row['note_cooccurrence_loss']:.4f} "
            f"subst={train_row['note_substitution_loss']:.4f} "
            f"ctxalign={train_row['contextual_alignment_loss']:.4f} "
            f"ot={train_row['contextual_transport_loss']:.4f} "
            f"hard={train_row['hard_negative_loss']:.4f} "
            f"align={train_row['alignment_loss']:.4f} "
            f"rtd={train_row['replaced_note_loss']:.4f} "
            f"val={val_row['loss']:.4f} "
            f"val_wndcg={val_row.get('weighted_ndcg_at_10', float('nan')):.4f}",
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
                f"best_epoch={best_epoch} best_{config.checkpoint_metric}={best_score:.4f}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    model_path = embeddings_dir / "model.pt"
    vocab_path = embeddings_dir / "vocab.json"
    metrics_path = reports_dir / f"{config.model_type}_training_metrics.csv"
    perfume_ids = [str(value) for value in df["perfume_id"].tolist()]
    metrics_df = pd.DataFrame(metrics)
    best_val_loss = (
        float(metrics_df["val_loss"].min())
        if "val_loss" in metrics_df.columns and not metrics_df.empty
        else float("nan")
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": config.model_type,
            "num_notes": len(vocab),
            "vocab_size": len(vocab),
            "num_perfumes": len(df),
            "perfume_ids": perfume_ids,
            "embedding_dim": config.embedding_dim,
            "attention_mode": config.attention_mode,
            "num_heads": config.num_heads,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "min_freq": config.min_freq,
            "epochs": config.epochs,
            "best_epoch": best_epoch,
            "checkpoint_metric": config.checkpoint_metric,
            "best_checkpoint_metric": config.checkpoint_metric,
            "best_checkpoint_score": best_score,
            "best_val_loss": best_val_loss,
            "stopped_early": stopped_early,
            "layer_weights": LAYER_WEIGHTS,
            "pairs_path": str(config.pairs_path),
            "resolved_edges": len(edges),
            "similarity_formula": config.similarity_formula,
            "confidence_formula": config.confidence_formula,
            "confidence_tau": config.confidence_tau,
            "distance_formula": f"1 - {config.similarity_formula}(votes_for, votes_for + votes_no)",
            "masked_note_objective": (
                "token_mlm" if config.model_type == "contextual_transformer" else "global_context"
            ),
            "distance_weight": config.distance_weight,
            "ranking_weight": config.ranking_weight,
            "user_negative_weight": config.user_negative_weight,
            "negative_threshold": config.negative_threshold,
            "negative_min_votes_no": config.negative_min_votes_no,
            "negative_margin": config.negative_margin,
            "negative_temperature": config.negative_temperature,
            "masked_note_weight": config.masked_note_weight,
            "graph_regularization_weight": config.graph_regularization_weight,
            "note_cooccurrence_weight": config.note_cooccurrence_weight,
            "note_substitution_weight": config.note_substitution_weight,
            "contextual_alignment_weight": config.contextual_alignment_weight,
            "contextual_transport_weight": config.contextual_transport_weight,
            "transport_epsilon": config.transport_epsilon,
            "transport_iterations": config.transport_iterations,
            "transport_layer_mismatch_penalty": config.transport_layer_mismatch_penalty,
            "transport_companion_penalty": config.transport_companion_penalty,
            "context_negative_weight": config.context_negative_weight,
            "context_negative_margin": config.context_negative_margin,
            "replaced_note_weight": config.replaced_note_weight,
            "replacement_context_probability": config.replacement_context_probability,
            "note_uniformity_weight": config.note_uniformity_weight,
            "perfume_uniformity_weight": config.perfume_uniformity_weight,
            "negative_samples": config.negative_samples,
            "ranking_temperature": config.ranking_temperature,
            "positive_threshold": config.positive_threshold,
            "note_negative_samples": config.note_negative_samples,
            "note_pairs_per_batch": config.note_pairs_per_batch,
            "note_temperature": config.note_temperature,
            "augment_from_pairs": config.augment_from_pairs,
            "substitution_cooccurrence_max_rate": config.substitution_cooccurrence_max_rate,
            "train_scraped_only": config.train_scraped_only,
            "max_scraped_perfumes": config.max_scraped_perfumes,
            "hard_negatives_path": str(config.hard_negatives_path) if config.hard_negatives_path else "",
            "hard_negative_weight": config.hard_negative_weight,
            "hard_negative_margin": config.hard_negative_margin,
            "hard_negative_temperature": config.hard_negative_temperature,
            "hard_negative_samples": config.hard_negative_samples,
            "explicit_negative_multiplier": config.explicit_negative_multiplier,
            "popularity_debiasing": config.popularity_debiasing,
            "alignment_weight": config.alignment_weight,
            "validation_ranking_max_edges": config.validation_ranking_max_edges,
            **init_metadata,
        },
        model_path,
    )
    vocab.save(vocab_path)
    metrics_df.to_csv(metrics_path, index=False)

    if config.export_after_training:
        export_embeddings(
            data_path=config.data_path,
            embeddings_dir=embeddings_dir,
            model_path=model_path,
            vocab_path=vocab_path,
            batch_size=512,
            device=config.device,
            df=df,
        )

    return model, vocab, metrics_df


def _load_hard_negatives(
    path: str | Path | None,
    df: pd.DataFrame,
) -> dict[int, list[tuple[int, str, float]]]:
    """Load mined hard negatives and resolve them against the current training frame."""

    if path is None:
        return {}
    hard_path = Path(path)
    if not hard_path.exists():
        raise FileNotFoundError(f"Hard negatives file not found: {hard_path}")

    frame = pd.read_csv(hard_path)
    id_to_idx = {str(value): idx for idx, value in enumerate(df["perfume_id"].astype(str).tolist())}
    result: dict[int, list[tuple[int, str, float]]] = {}
    for row in frame.itertuples(index=False):
        anchor_idx = id_to_idx.get(str(getattr(row, "anchor_id", "")))
        negative_idx = id_to_idx.get(str(getattr(row, "negative_id", "")))
        if anchor_idx is None and hasattr(row, "anchor_idx"):
            value = int(getattr(row, "anchor_idx"))
            anchor_idx = value if 0 <= value < len(df) else None
        if negative_idx is None and hasattr(row, "negative_idx"):
            value = int(getattr(row, "negative_idx"))
            negative_idx = value if 0 <= value < len(df) else None
        if anchor_idx is None or negative_idx is None or anchor_idx == negative_idx:
            continue
        negative_type = str(getattr(row, "negative_type", "hard_negative"))
        explicit_weight = getattr(row, "explicit_negative_weight", 1.0)
        try:
            negative_weight = float(explicit_weight)
            if not np.isfinite(negative_weight) or negative_weight <= 0:
                negative_weight = 1.0
        except (TypeError, ValueError):
            negative_weight = 1.0
        result.setdefault(anchor_idx, []).append((negative_idx, negative_type, negative_weight))
    print(
        f"loaded hard negatives: {sum(len(values) for values in result.values())} "
        f"rows for {len(result)} anchors from {hard_path}",
        flush=True,
    )
    return result


def _edge_degree_tensor(edges: list[UserSimilarityEdge], num_perfumes: int) -> torch.Tensor:
    degrees = torch.zeros(num_perfumes, dtype=torch.float32)
    for edge in edges:
        degrees[int(edge.source_idx)] += 1.0
        degrees[int(edge.target_idx)] += 1.0
    return degrees


@torch.no_grad()
def _compute_reference_embeddings(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """Compute frozen initial perfume embeddings for alignment regularization."""

    was_training = model.training
    model.eval()
    batches = []
    for start in range(0, len(occurrences), batch_size):
        indices = torch.arange(
            start,
            min(start + batch_size, len(occurrences)),
            dtype=torch.long,
            device=device,
        )
        batches.append(_encode_indices(model, occurrences, indices, device).detach().cpu())
    model.train(mode=was_training)
    return torch.cat(batches, dim=0)


def _subset_edges(dataset: Subset) -> list[UserSimilarityEdge]:
    parent = dataset.dataset
    if not isinstance(parent, PairDistanceDataset):
        return []
    return [parent.edges[int(idx)] for idx in dataset.indices]


@torch.no_grad()
def _validation_retrieval_metrics(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    edges: list[UserSimilarityEdge],
    device: torch.device,
    positive_threshold: float,
    max_edges: int,
    seed: int,
) -> dict[str, float | int]:
    """Evaluate validation positive ranks against all candidate perfumes."""

    positive_edges = [edge for edge in edges if edge.empirical_similarity >= positive_threshold]
    if max_edges > 0 and len(positive_edges) > max_edges:
        rng = random.Random(seed)
        positive_edges = rng.sample(positive_edges, max_edges)
    if not positive_edges:
        return {
            "mrr": float("nan"),
            "weighted_mrr": float("nan"),
            "ndcg_at_10": float("nan"),
            "weighted_ndcg_at_10": float("nan"),
            "positive_edges_evaluated": 0,
        }

    was_training = model.training
    model.eval()
    all_embeddings = _compute_reference_embeddings(model, occurrences, device=device).to(device)
    reciprocal_ranks: list[float] = []
    ndcg10: list[float] = []
    weights: list[float] = []
    for edge in positive_edges:
        scores = all_embeddings @ all_embeddings[int(edge.source_idx)]
        scores[int(edge.source_idx)] = -torch.inf
        target_score = scores[int(edge.target_idx)]
        rank = int((scores > target_score).sum().detach().cpu()) + 1
        reciprocal_ranks.append(1.0 / rank)
        ndcg10.append((1.0 / np.log2(rank + 1)) if rank <= 10 else 0.0)
        weights.append(float(edge.confidence_weight))
    model.train(mode=was_training)

    rr = np.asarray(reciprocal_ranks, dtype=np.float64)
    ndcg = np.asarray(ndcg10, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    weight_array = weight_array / max(float(weight_array.sum()), 1e-12)
    return {
        "mrr": float(rr.mean()),
        "weighted_mrr": float((rr * weight_array).sum()),
        "ndcg_at_10": float(ndcg.mean()),
        "weighted_ndcg_at_10": float((ndcg * weight_array).sum()),
        "positive_edges_evaluated": int(len(positive_edges)),
    }


def _checkpoint_metric_higher_is_better(metric: str) -> bool:
    normalized = metric.lower()
    return not (normalized.endswith("loss") or normalized in {"val_loss", "loss"})


def _checkpoint_metric_value(row: dict[str, float], metric: str) -> float:
    key = metric[4:] if metric.startswith("val_") and metric not in row else metric
    value = row.get(metric, row.get(key, float("nan")))
    if value != value:
        return -float("inf") if _checkpoint_metric_higher_is_better(metric) else float("inf")
    return float(value)


def _checkpoint_metric_improved(
    value: float,
    best_value: float,
    metric: str,
    min_delta: float,
) -> bool:
    if _checkpoint_metric_higher_is_better(metric):
        return value > best_value + float(min_delta)
    return value < best_value - float(min_delta)


def _build_or_load_training_vocab(
    df: pd.DataFrame,
    config: PerceptualTrainingConfig,
) -> NoteVocabulary:
    """Use the init checkpoint vocabulary when available, otherwise build one."""

    built = NoteVocabulary.build(df, min_freq=config.min_freq)
    if not config.init_checkpoint:
        return built

    checkpoint_path = Path(config.init_checkpoint)
    checkpoint_vocab_path = checkpoint_path.with_name("vocab.json")
    if not checkpoint_vocab_path.exists():
        return built

    checkpoint_vocab = NoteVocabulary.load(checkpoint_vocab_path)
    if len(checkpoint_vocab) != len(built):
        print(
            f"using init checkpoint vocabulary: {len(checkpoint_vocab)} notes "
            f"(current data would build {len(built)}; new notes map to <unk>)",
            flush=True,
        )
    return checkpoint_vocab


def _run_pair_epoch(
    model: nn.Module,
    loader: DataLoader,
    occurrences: list[list[tuple[int, int, float]]],
    optimizer: torch.optim.Optimizer | None,
    ce_criterion: nn.Module,
    config: PerceptualTrainingConfig,
    device: torch.device,
    rng: random.Random,
    note_pairs: np.ndarray,
    note_cooccurrence_rates: dict[tuple[int, int], float],
    hard_negatives: dict[int, list[tuple[int, str, float]]],
    edge_degrees: torch.Tensor | None,
    alignment_reference: torch.Tensor | None,
    train: bool,
) -> dict[str, float]:
    model.train(mode=train)
    totals = {
        "loss": 0.0,
        "distance_loss": 0.0,
        "ranking_loss": 0.0,
        "user_negative_loss": 0.0,
        "masked_note_loss": 0.0,
        "graph_regularization_loss": 0.0,
        "note_cooccurrence_loss": 0.0,
        "note_substitution_loss": 0.0,
        "contextual_alignment_loss": 0.0,
        "contextual_transport_loss": 0.0,
        "context_negative_loss": 0.0,
        "replaced_note_loss": 0.0,
        "hard_negative_loss": 0.0,
        "alignment_loss": 0.0,
        "note_uniformity_loss": 0.0,
        "perfume_uniformity_loss": 0.0,
        "pred_distance_mean": 0.0,
        "target_distance_mean": 0.0,
        "positive_edge_fraction": 0.0,
        "user_negative_edge_fraction": 0.0,
    }
    total_count = 0

    for batch in loader:
        source_idx = batch["source_idx"].to(device)
        target_idx = batch["target_idx"].to(device)
        target_distance = batch["distance"].to(device)
        target_similarity = batch["similarity"].to(device)
        edge_weight = batch["weight"].to(device)
        votes_for = batch["votes_for"].to(device)
        votes_no = batch["votes_no"].to(device)
        effective_edge_weight = _debiased_edge_weight(
            edge_weight=edge_weight,
            source_idx=source_idx,
            target_idx=target_idx,
            edge_degrees=edge_degrees,
            device=device,
        )

        with torch.set_grad_enabled(train):
            z_source = _encode_indices(model, occurrences, source_idx, device)
            z_target = _encode_indices(model, occurrences, target_idx, device)
            pred_distance = torch.linalg.vector_norm(z_source - z_target, dim=-1) / 2.0
            positive_mask = target_similarity >= config.positive_threshold

            distance_losses = nn.functional.smooth_l1_loss(
                pred_distance,
                target_distance,
                reduction="none",
            )
            distance_loss = _weighted_mean(distance_losses, effective_edge_weight)

            ranking_loss = _ranking_loss(
                model=model,
                occurrences=occurrences,
                anchors=source_idx,
                positives=target_idx,
                positive_mask=positive_mask,
                positive_weights=effective_edge_weight,
                negative_samples=config.negative_samples,
                temperature=config.ranking_temperature,
                device=device,
            )

            negative_mask = _user_negative_mask(
                target_similarity=target_similarity,
                votes_for=votes_for,
                votes_no=votes_no,
                negative_threshold=config.negative_threshold,
                negative_min_votes_no=config.negative_min_votes_no,
            )
            user_negative_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.user_negative_weight > 0:
                user_negative_loss = _user_vote_negative_loss(
                    model=model,
                    occurrences=occurrences,
                    anchors=source_idx,
                    negatives=target_idx,
                    negative_mask=negative_mask,
                    negative_weights=effective_edge_weight,
                    margin=config.negative_margin,
                    temperature=config.negative_temperature,
                    device=device,
                )

            masked_note_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.masked_note_weight > 0:
                masked_note_loss = _masked_note_loss(
                    model=model,
                    indices=torch.cat([source_idx, target_idx]),
                    occurrences=occurrences,
                    criterion=ce_criterion,
                    rng=rng,
                    device=device,
                )

            graph_reg_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if (
                config.model_type == "graph_transformer"
                and config.graph_regularization_weight > 0
                and hasattr(model, "perfume_graph_embeddings")
            ):
                graph_source = nn.functional.normalize(
                    model.perfume_graph_embeddings(source_idx), p=2, dim=-1
                )
                graph_target = nn.functional.normalize(
                    model.perfume_graph_embeddings(target_idx), p=2, dim=-1
                )
                graph_distance = torch.linalg.vector_norm(graph_source - graph_target, dim=-1) / 2.0
                graph_reg_loss = _weighted_mean(
                    nn.functional.smooth_l1_loss(graph_distance, target_distance, reduction="none"),
                    edge_weight,
                )

            note_cooccurrence_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.note_cooccurrence_weight > 0 and note_pairs.size > 0:
                note_cooccurrence_loss = _note_cooccurrence_loss(
                    model=model,
                    note_pairs=note_pairs,
                    num_pairs=config.note_pairs_per_batch,
                    negative_samples=config.note_negative_samples,
                    temperature=config.note_temperature,
                    device=device,
                )

            note_substitution_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.note_substitution_weight > 0:
                note_substitution_loss = _note_substitution_loss(
                    model=model,
                    source_idx=source_idx,
                    target_idx=target_idx,
                    positive_mask=positive_mask,
                    edge_weight=edge_weight,
                    occurrences=occurrences,
                    cooccurrence_rates=note_cooccurrence_rates,
                    max_cooccurrence_rate=config.substitution_cooccurrence_max_rate,
                    device=device,
                )

            contextual_alignment_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.contextual_alignment_weight > 0:
                contextual_alignment_loss = _contextual_note_alignment_loss(
                    model=model,
                    source_idx=source_idx,
                    target_idx=target_idx,
                    positive_mask=positive_mask,
                    edge_weight=edge_weight,
                    occurrences=occurrences,
                    cooccurrence_rates=note_cooccurrence_rates,
                    max_cooccurrence_rate=config.substitution_cooccurrence_max_rate,
                    device=device,
                )

            contextual_transport_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.contextual_transport_weight > 0:
                contextual_transport_loss = _contextual_note_transport_loss(
                    model=model,
                    source_idx=source_idx,
                    target_idx=target_idx,
                    positive_mask=positive_mask,
                    edge_weight=edge_weight,
                    occurrences=occurrences,
                    cooccurrence_rates=note_cooccurrence_rates,
                    epsilon=config.transport_epsilon,
                    iterations=config.transport_iterations,
                    layer_mismatch_penalty=config.transport_layer_mismatch_penalty,
                    companion_penalty=config.transport_companion_penalty,
                    device=device,
                )

            context_negative_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.context_negative_weight > 0 and hasattr(model, "predict_masked_occurrences"):
                context_negative_loss = _masked_context_negative_loss(
                    model=model,
                    indices=torch.cat([source_idx, target_idx]),
                    occurrences=occurrences,
                    rng=rng,
                    margin=config.context_negative_margin,
                    device=device,
                )

            replaced_note_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.replaced_note_weight > 0 and hasattr(model, "detect_replaced_occurrences"):
                replaced_note_loss = _replaced_note_detection_loss(
                    model=model,
                    indices=torch.cat([source_idx, target_idx]),
                    occurrences=occurrences,
                    rng=rng,
                    vocab_size=int(getattr(model, "num_notes", 0)),
                    context_probability=config.replacement_context_probability,
                    device=device,
                )

            hard_negative_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.hard_negative_weight > 0 and hard_negatives:
                hard_negative_loss = _hard_negative_ranking_loss(
                    model=model,
                    occurrences=occurrences,
                    anchors=source_idx,
                    positives=target_idx,
                    positive_mask=positive_mask,
                    positive_weights=effective_edge_weight,
                    hard_negatives=hard_negatives,
                    samples_per_anchor=config.hard_negative_samples,
                    margin=config.hard_negative_margin,
                    temperature=config.hard_negative_temperature,
                    explicit_negative_multiplier=config.explicit_negative_multiplier,
                    rng=rng,
                    device=device,
                )

            alignment_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.alignment_weight > 0 and alignment_reference is not None:
                alignment_loss = _alignment_loss(
                    z_source=z_source,
                    z_target=z_target,
                    source_idx=source_idx,
                    target_idx=target_idx,
                    reference_embeddings=alignment_reference,
                    device=device,
                )

            note_uniformity_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.note_uniformity_weight > 0 and hasattr(model, "projected_note_embeddings"):
                note_uniformity_loss = _uniformity_loss(
                    model.projected_note_embeddings()[1:],
                    max_samples=512,
                )

            perfume_uniformity_loss = torch.zeros((), dtype=distance_loss.dtype, device=device)
            if config.perfume_uniformity_weight > 0:
                perfume_uniformity_loss = _uniformity_loss(
                    torch.cat([z_source, z_target], dim=0),
                    max_samples=256,
                )

            loss = (
                config.distance_weight * distance_loss
                + config.ranking_weight * ranking_loss
                + config.user_negative_weight * user_negative_loss
                + config.masked_note_weight * masked_note_loss
                + config.graph_regularization_weight * graph_reg_loss
                + config.note_cooccurrence_weight * note_cooccurrence_loss
                + config.note_substitution_weight * note_substitution_loss
                + config.contextual_alignment_weight * contextual_alignment_loss
                + config.contextual_transport_weight * contextual_transport_loss
                + config.context_negative_weight * context_negative_loss
                + config.replaced_note_weight * replaced_note_loss
                + config.hard_negative_weight * hard_negative_loss
                + config.alignment_weight * alignment_loss
                + config.note_uniformity_weight * note_uniformity_loss
                + config.perfume_uniformity_weight * perfume_uniformity_loss
            )

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = int(source_idx.numel())
        total_count += batch_size
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["distance_loss"] += float(distance_loss.detach().cpu()) * batch_size
        totals["ranking_loss"] += float(ranking_loss.detach().cpu()) * batch_size
        totals["user_negative_loss"] += float(user_negative_loss.detach().cpu()) * batch_size
        totals["masked_note_loss"] += float(masked_note_loss.detach().cpu()) * batch_size
        totals["graph_regularization_loss"] += float(graph_reg_loss.detach().cpu()) * batch_size
        totals["note_cooccurrence_loss"] += float(note_cooccurrence_loss.detach().cpu()) * batch_size
        totals["note_substitution_loss"] += float(note_substitution_loss.detach().cpu()) * batch_size
        totals["contextual_alignment_loss"] += (
            float(contextual_alignment_loss.detach().cpu()) * batch_size
        )
        totals["contextual_transport_loss"] += (
            float(contextual_transport_loss.detach().cpu()) * batch_size
        )
        totals["context_negative_loss"] += float(context_negative_loss.detach().cpu()) * batch_size
        totals["replaced_note_loss"] += float(replaced_note_loss.detach().cpu()) * batch_size
        totals["hard_negative_loss"] += float(hard_negative_loss.detach().cpu()) * batch_size
        totals["alignment_loss"] += float(alignment_loss.detach().cpu()) * batch_size
        totals["note_uniformity_loss"] += float(note_uniformity_loss.detach().cpu()) * batch_size
        totals["perfume_uniformity_loss"] += float(perfume_uniformity_loss.detach().cpu()) * batch_size
        totals["pred_distance_mean"] += float(pred_distance.mean().detach().cpu()) * batch_size
        totals["target_distance_mean"] += float(target_distance.mean().detach().cpu()) * batch_size
        totals["positive_edge_fraction"] += float(positive_mask.float().mean().detach().cpu()) * batch_size
        totals["user_negative_edge_fraction"] += (
            float(negative_mask.float().mean().detach().cpu()) * batch_size
        )

    denominator = max(total_count, 1)
    return {key: value / denominator for key, value in totals.items()}


def _ranking_loss(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    anchors: torch.Tensor,
    positives: torch.Tensor,
    positive_mask: torch.Tensor,
    positive_weights: torch.Tensor,
    negative_samples: int,
    temperature: float,
    device: torch.device,
) -> torch.Tensor:
    if int(positive_mask.sum().detach().cpu()) == 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    anchors = anchors[positive_mask]
    positives = positives[positive_mask]
    weights = positive_weights[positive_mask]
    z_anchor = _encode_indices(model, occurrences, anchors, device)
    z_positive = _encode_indices(model, occurrences, positives, device)
    negative_indices = torch.randint(
        low=0,
        high=len(occurrences),
        size=(anchors.numel(), max(1, negative_samples)),
        device=device,
    )
    z_negative = _encode_indices(model, occurrences, negative_indices.reshape(-1), device)
    z_negative = z_negative.view(anchors.numel(), max(1, negative_samples), -1)

    positive_logits = (z_anchor * z_positive).sum(dim=-1, keepdim=True)
    negative_logits = torch.bmm(z_negative, z_anchor.unsqueeze(-1)).squeeze(-1)
    losses = nn.functional.softplus(
        (negative_logits - positive_logits) / max(float(temperature), 1e-6)
    ).mean(dim=1)
    return _weighted_mean(losses, weights)


def _user_negative_mask(
    target_similarity: torch.Tensor,
    votes_for: torch.Tensor,
    votes_no: torch.Tensor,
    negative_threshold: float,
    negative_min_votes_no: float,
) -> torch.Tensor:
    """Select user-voted pairs that should behave as explicit hard negatives."""

    enough_negative_votes = votes_no >= float(negative_min_votes_no)
    mostly_rejected = votes_no > votes_for
    low_similarity = target_similarity <= float(negative_threshold)
    return enough_negative_votes & mostly_rejected & low_similarity


def _user_vote_negative_loss(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    anchors: torch.Tensor,
    negatives: torch.Tensor,
    negative_mask: torch.Tensor,
    negative_weights: torch.Tensor,
    margin: float,
    temperature: float,
    device: torch.device,
) -> torch.Tensor:
    """Push user-rejected "reminds me" candidates away from the anchor."""

    if int(negative_mask.sum().detach().cpu()) == 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    anchors = anchors[negative_mask]
    negatives = negatives[negative_mask]
    weights = negative_weights[negative_mask]
    z_anchor = _encode_indices(model, occurrences, anchors, device)
    z_negative = _encode_indices(model, occurrences, negatives, device)
    cosine = (z_anchor * z_negative).sum(dim=-1)
    losses = nn.functional.softplus(
        (cosine - float(margin)) / max(float(temperature), 1e-6)
    )
    return _weighted_mean(losses, weights)


def _debiased_edge_weight(
    edge_weight: torch.Tensor,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    edge_degrees: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Optionally downweight high-degree community-similarity edges."""

    if edge_degrees is None:
        return edge_weight
    degrees = edge_degrees.to(device)
    degree = degrees[source_idx] + degrees[target_idx]
    corrected = edge_weight / torch.sqrt(1.0 + degree.float())
    return corrected * edge_weight.mean().clamp_min(1e-8) / corrected.mean().clamp_min(1e-8)


def _hard_negative_ranking_loss(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    anchors: torch.Tensor,
    positives: torch.Tensor,
    positive_mask: torch.Tensor,
    positive_weights: torch.Tensor,
    hard_negatives: dict[int, list[tuple[int, str, float]]],
    samples_per_anchor: int,
    margin: float,
    temperature: float,
    explicit_negative_multiplier: float,
    rng: random.Random,
    device: torch.device,
) -> torch.Tensor:
    """Pairwise margin loss against mined local hard negatives."""

    if int(positive_mask.sum().detach().cpu()) == 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    selected_anchors: list[int] = []
    selected_positives: list[int] = []
    selected_negatives: list[int] = []
    selected_weights: list[float] = []

    def add_samples(anchor_idx: int, positive_idx: int, base_weight: float) -> None:
        candidates = hard_negatives.get(int(anchor_idx), [])
        if not candidates:
            return
        sample_count = min(max(1, int(samples_per_anchor)), len(candidates))
        sampled = rng.sample(candidates, sample_count) if len(candidates) > sample_count else candidates
        for negative_idx, negative_type, negative_weight in sampled:
            selected_anchors.append(int(anchor_idx))
            selected_positives.append(int(positive_idx))
            selected_negatives.append(int(negative_idx))
            multiplier = explicit_negative_multiplier if negative_type == "explicit_negative" else 1.0
            selected_weights.append(float(base_weight) * float(negative_weight) * float(multiplier))

    for anchor, positive, weight in zip(
        anchors[positive_mask].detach().cpu().tolist(),
        positives[positive_mask].detach().cpu().tolist(),
        positive_weights[positive_mask].detach().cpu().tolist(),
        strict=False,
    ):
        add_samples(int(anchor), int(positive), float(weight))
        add_samples(int(positive), int(anchor), float(weight))

    if not selected_anchors:
        return torch.zeros((), dtype=torch.float32, device=device)

    anchor_tensor = torch.tensor(selected_anchors, dtype=torch.long, device=device)
    positive_tensor = torch.tensor(selected_positives, dtype=torch.long, device=device)
    negative_tensor = torch.tensor(selected_negatives, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(selected_weights, dtype=torch.float32, device=device)
    z_anchor = _encode_indices(model, occurrences, anchor_tensor, device)
    z_positive = _encode_indices(model, occurrences, positive_tensor, device)
    z_negative = _encode_indices(model, occurrences, negative_tensor, device)
    positive_sim = (z_anchor * z_positive).sum(dim=-1)
    negative_sim = (z_anchor * z_negative).sum(dim=-1)
    losses = nn.functional.softplus(
        (negative_sim - positive_sim + float(margin)) / max(float(temperature), 1e-6)
    )
    return _weighted_mean(losses, weight_tensor)


def _alignment_loss(
    z_source: torch.Tensor,
    z_target: torch.Tensor,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    reference_embeddings: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Keep fine-tuned perfume vectors near the initialized topology."""

    reference = reference_embeddings.to(device)
    source_ref = reference[source_idx]
    target_ref = reference[target_idx]
    source_loss = (z_source - source_ref).pow(2).sum(dim=-1)
    target_loss = (z_target - target_ref).pow(2).sum(dim=-1)
    return 0.5 * (source_loss.mean() + target_loss.mean())


def _note_cooccurrence_loss(
    model: nn.Module,
    note_pairs: np.ndarray,
    num_pairs: int,
    negative_samples: int,
    temperature: float,
    device: torch.device,
) -> torch.Tensor:
    """InfoNCE loss that gives standalone note embeddings a co-occurrence geometry."""

    if note_pairs.size == 0 or not hasattr(model, "projected_note_embeddings"):
        return torch.zeros((), dtype=torch.float32, device=device)

    pair_count = min(int(num_pairs), int(note_pairs.shape[0]))
    sampled_rows = torch.randint(0, note_pairs.shape[0], (pair_count,), device=device)
    sampled_pairs = torch.as_tensor(note_pairs, dtype=torch.long, device=device)[sampled_rows]
    center_ids = sampled_pairs[:, 0]
    context_ids = sampled_pairs[:, 1]

    note_z = model.projected_note_embeddings()
    centers = note_z[center_ids]
    contexts = note_z[context_ids]
    negative_ids = torch.randint(
        low=1,
        high=note_z.shape[0],
        size=(pair_count, max(1, negative_samples)),
        device=device,
    )
    negatives = note_z[negative_ids]

    positive_logits = (centers * contexts).sum(dim=-1, keepdim=True)
    negative_logits = torch.bmm(negatives, centers.unsqueeze(-1)).squeeze(-1)
    logits = torch.cat([positive_logits, negative_logits], dim=1) / max(float(temperature), 1e-6)
    labels = torch.zeros(pair_count, dtype=torch.long, device=device)
    return nn.functional.cross_entropy(logits, labels)


def _note_substitution_loss(
    model: nn.Module,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    positive_mask: torch.Tensor,
    edge_weight: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    cooccurrence_rates: dict[tuple[int, int], float],
    max_cooccurrence_rate: float,
    device: torch.device,
) -> torch.Tensor:
    """Pull plausible substitute notes together across user-similar perfumes."""

    if int(positive_mask.sum().detach().cpu()) == 0 or not hasattr(model, "projected_note_embeddings"):
        return torch.zeros((), dtype=torch.float32, device=device)

    note_z = model.projected_note_embeddings()
    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for src, tgt, weight in zip(
        source_idx[positive_mask].detach().cpu().tolist(),
        target_idx[positive_mask].detach().cpu().tolist(),
        edge_weight[positive_mask],
        strict=False,
    ):
        by_layer_a = _note_ids_by_layer(occurrences[int(src)])
        by_layer_b = _note_ids_by_layer(occurrences[int(tgt)])
        layer_losses: list[torch.Tensor] = []
        for layer_id in range(3):
            notes_a = by_layer_a[layer_id]
            notes_b = by_layer_b[layer_id]
            if len(notes_a) == 0 or len(notes_b) == 0:
                continue

            set_a = set(notes_a)
            set_b = set(notes_b)
            unique_a = [note_id for note_id in notes_a if note_id not in set_b]
            unique_b = [note_id for note_id in notes_b if note_id not in set_a]
            if unique_a and unique_b:
                notes_a = unique_a
                notes_b = unique_b

            za = note_z[torch.tensor(notes_a, dtype=torch.long, device=device)]
            zb = note_z[torch.tensor(notes_b, dtype=torch.long, device=device)]
            similarities = za @ zb.T
            if max_cooccurrence_rate < 1.0:
                keep_mask = torch.tensor(
                    [
                        [
                            _pair_cooccurrence_rate(cooccurrence_rates, note_a, note_b)
                            <= max_cooccurrence_rate
                            for note_b in notes_b
                        ]
                        for note_a in notes_a
                    ],
                    dtype=torch.bool,
                    device=device,
                )
                if bool(keep_mask.any().detach().cpu()):
                    similarities = similarities.masked_fill(~keep_mask, -1.0)
            best_ab = similarities.max(dim=1).values.mean()
            best_ba = similarities.max(dim=0).values.mean()
            layer_losses.append(1.0 - 0.5 * (best_ab + best_ba))
        if not layer_losses:
            continue
        losses.append(torch.stack(layer_losses).mean())
        weights.append(weight)

    if not losses:
        return torch.zeros((), dtype=torch.float32, device=device)
    return _weighted_mean(torch.stack(losses), torch.stack(weights).to(device))


def _contextual_note_alignment_loss(
    model: nn.Module,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    positive_mask: torch.Tensor,
    edge_weight: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    cooccurrence_rates: dict[tuple[int, int], float],
    max_cooccurrence_rate: float,
    device: torch.device,
) -> torch.Tensor:
    """Align contextualized note occurrences across user-similar perfumes."""

    if (
        int(positive_mask.sum().detach().cpu()) == 0
        or not hasattr(model, "contextual_occurrence_embeddings")
    ):
        return torch.zeros((), dtype=torch.float32, device=device)

    source_list = source_idx[positive_mask].detach().cpu().tolist()
    target_list = target_idx[positive_mask].detach().cpu().tolist()
    selected_weights = edge_weight[positive_mask]
    source_batch = _collate_perfumes([occurrences[int(idx)] for idx in source_list], device)
    target_batch = _collate_perfumes([occurrences[int(idx)] for idx in target_list], device)
    source_z, source_occ_mask = model.contextual_occurrence_embeddings(**source_batch)
    target_z, target_occ_mask = model.contextual_occurrence_embeddings(**target_batch)

    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for row_idx, weight in enumerate(selected_weights):
        layer_losses: list[torch.Tensor] = []
        for layer_id in range(3):
            mask_a = source_occ_mask[row_idx] & (source_batch["layer_ids"][row_idx] == layer_id)
            mask_b = target_occ_mask[row_idx] & (target_batch["layer_ids"][row_idx] == layer_id)
            ids_a = source_batch["note_ids"][row_idx][mask_a]
            ids_b = target_batch["note_ids"][row_idx][mask_b]
            if ids_a.numel() == 0 or ids_b.numel() == 0:
                continue

            set_a = {int(note_id) for note_id in ids_a.detach().cpu().tolist()}
            set_b = {int(note_id) for note_id in ids_b.detach().cpu().tolist()}
            unique_mask_a = torch.tensor(
                [int(note_id) not in set_b for note_id in ids_a.detach().cpu().tolist()],
                dtype=torch.bool,
                device=device,
            )
            unique_mask_b = torch.tensor(
                [int(note_id) not in set_a for note_id in ids_b.detach().cpu().tolist()],
                dtype=torch.bool,
                device=device,
            )
            if bool(unique_mask_a.any().detach().cpu()) and bool(unique_mask_b.any().detach().cpu()):
                ids_a = ids_a[unique_mask_a]
                ids_b = ids_b[unique_mask_b]
                za = source_z[row_idx][mask_a][unique_mask_a]
                zb = target_z[row_idx][mask_b][unique_mask_b]
            else:
                za = source_z[row_idx][mask_a]
                zb = target_z[row_idx][mask_b]

            similarities = za @ zb.T
            if max_cooccurrence_rate < 1.0:
                keep_mask = torch.tensor(
                    [
                        [
                            _pair_cooccurrence_rate(cooccurrence_rates, int(note_a), int(note_b))
                            <= max_cooccurrence_rate
                            for note_b in ids_b.detach().cpu().tolist()
                        ]
                        for note_a in ids_a.detach().cpu().tolist()
                    ],
                    dtype=torch.bool,
                    device=device,
                )
                if bool(keep_mask.any().detach().cpu()):
                    similarities = similarities.masked_fill(~keep_mask, -1.0)
            best_ab = similarities.max(dim=1).values.mean()
            best_ba = similarities.max(dim=0).values.mean()
            layer_losses.append(1.0 - 0.5 * (best_ab + best_ba))
        if not layer_losses:
            continue
        losses.append(torch.stack(layer_losses).mean())
        weights.append(weight)

    if not losses:
        return torch.zeros((), dtype=torch.float32, device=device)
    return _weighted_mean(torch.stack(losses), torch.stack(weights).to(device))


def _contextual_note_transport_loss(
    model: nn.Module,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    positive_mask: torch.Tensor,
    edge_weight: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    cooccurrence_rates: dict[tuple[int, int], float],
    epsilon: float,
    iterations: int,
    layer_mismatch_penalty: float,
    companion_penalty: float,
    device: torch.device,
) -> torch.Tensor:
    """Optimal-transport alignment between contextual note sequences."""

    if (
        int(positive_mask.sum().detach().cpu()) == 0
        or not hasattr(model, "contextual_occurrence_embeddings")
    ):
        return torch.zeros((), dtype=torch.float32, device=device)

    source_list = source_idx[positive_mask].detach().cpu().tolist()
    target_list = target_idx[positive_mask].detach().cpu().tolist()
    selected_weights = edge_weight[positive_mask]
    source_batch = _collate_perfumes([occurrences[int(idx)] for idx in source_list], device)
    target_batch = _collate_perfumes([occurrences[int(idx)] for idx in target_list], device)
    source_z, source_occ_mask = model.contextual_occurrence_embeddings(**source_batch)
    target_z, target_occ_mask = model.contextual_occurrence_embeddings(**target_batch)

    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for row_idx, weight in enumerate(selected_weights):
        mask_a = source_occ_mask[row_idx]
        mask_b = target_occ_mask[row_idx]
        if int(mask_a.sum().detach().cpu()) == 0 or int(mask_b.sum().detach().cpu()) == 0:
            continue

        ids_a = source_batch["note_ids"][row_idx][mask_a]
        ids_b = target_batch["note_ids"][row_idx][mask_b]
        za = source_z[row_idx][mask_a]
        zb = target_z[row_idx][mask_b]
        layers_a = source_batch["layer_ids"][row_idx][mask_a]
        layers_b = target_batch["layer_ids"][row_idx][mask_b]

        cost = 1.0 - (za @ zb.T)
        if layer_mismatch_penalty > 0:
            layer_delta = (layers_a[:, None] - layers_b[None, :]).abs().float()
            cost = cost + float(layer_mismatch_penalty) * layer_delta
        if companion_penalty > 0:
            companion = torch.tensor(
                [
                    [
                        _pair_cooccurrence_rate(cooccurrence_rates, int(note_a), int(note_b))
                        for note_b in ids_b.detach().cpu().tolist()
                    ]
                    for note_a in ids_a.detach().cpu().tolist()
                ],
                dtype=cost.dtype,
                device=device,
            )
            cost = cost + float(companion_penalty) * companion

        transport = _sinkhorn_plan(
            cost=cost,
            epsilon=max(float(epsilon), 1e-4),
            iterations=max(int(iterations), 1),
        )
        losses.append((transport * cost).sum())
        weights.append(weight)

    if not losses:
        return torch.zeros((), dtype=torch.float32, device=device)
    return _weighted_mean(torch.stack(losses), torch.stack(weights).to(device))


def _sinkhorn_plan(cost: torch.Tensor, epsilon: float, iterations: int) -> torch.Tensor:
    """Balanced entropic OT plan for a small note-to-note cost matrix."""

    rows, cols = cost.shape
    log_mu = torch.full((rows,), -np.log(max(rows, 1)), dtype=cost.dtype, device=cost.device)
    log_nu = torch.full((cols,), -np.log(max(cols, 1)), dtype=cost.dtype, device=cost.device)
    log_kernel = -cost / epsilon
    log_u = torch.zeros_like(log_mu)
    log_v = torch.zeros_like(log_nu)
    for _ in range(iterations):
        log_u = log_mu - torch.logsumexp(log_kernel + log_v.unsqueeze(0), dim=1)
        log_v = log_nu - torch.logsumexp(log_kernel + log_u.unsqueeze(1), dim=0)
    return torch.exp(log_kernel + log_u.unsqueeze(1) + log_v.unsqueeze(0))


def _pair_cooccurrence_rate(
    rates: dict[tuple[int, int], float],
    note_a: int,
    note_b: int,
) -> float:
    if note_a == note_b:
        return 1.0
    key = (min(int(note_a), int(note_b)), max(int(note_a), int(note_b)))
    return float(rates.get(key, 0.0))


def _uniformity_loss(
    embeddings: torch.Tensor,
    max_samples: int,
) -> torch.Tensor:
    """Encourage embeddings to occupy the hypersphere instead of collapsing."""

    if embeddings.shape[0] < 2:
        return torch.zeros((), dtype=embeddings.dtype, device=embeddings.device)
    if embeddings.shape[0] > max_samples:
        indices = torch.randperm(embeddings.shape[0], device=embeddings.device)[:max_samples]
        embeddings = embeddings[indices]
    # `torch.pdist` is not implemented on MPS in some PyTorch builds. The
    # Gram-matrix path stays differentiable and works on CPU, CUDA, and MPS.
    gram = embeddings @ embeddings.T
    squared_norms = embeddings.pow(2).sum(dim=1, keepdim=True)
    distances = (squared_norms + squared_norms.T - 2.0 * gram).clamp_min(0.0)
    pair_mask = torch.triu(
        torch.ones(
            distances.shape,
            dtype=torch.bool,
            device=distances.device,
        ),
        diagonal=1,
    )
    distances = distances[pair_mask]
    if distances.numel() == 0:
        return torch.zeros((), dtype=embeddings.dtype, device=embeddings.device)
    return torch.exp(-2.0 * distances).mean().clamp_min(1e-12).log()


def _masked_note_loss(
    model: nn.Module,
    indices: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    criterion: nn.Module,
    rng: random.Random,
    device: torch.device,
) -> torch.Tensor:
    if hasattr(model, "predict_masked_occurrences"):
        return _masked_occurrence_loss(
            model=model,
            indices=indices,
            occurrences=occurrences,
            criterion=criterion,
            rng=rng,
            device=device,
        )

    examples: list[dict[str, torch.Tensor | int]] = []
    for idx in indices.detach().cpu().tolist():
        perfume_occurrences = occurrences[int(idx)]
        if len(perfume_occurrences) < 2:
            continue
        masked_idx = rng.randrange(len(perfume_occurrences))
        target = perfume_occurrences[masked_idx][0]
        remaining = [
            occurrence for occurrence_idx, occurrence in enumerate(perfume_occurrences)
            if occurrence_idx != masked_idx
        ]
        note_ids, layer_ids, weights = zip(*remaining, strict=True)
        examples.append(
            {
                "note_ids": torch.tensor(note_ids, dtype=torch.long),
                "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
                "weights": torch.tensor(weights, dtype=torch.float32),
                "target": int(target),
            }
        )
    if not examples:
        return torch.zeros((), dtype=torch.float32, device=device)

    batch = _collate_masked(examples, device)
    logits = model.predict_masked_note(
        batch["note_ids"],
        batch["layer_ids"],
        batch["weights"],
        batch["mask"],
    )
    return criterion(logits, batch["target"])


def _masked_occurrence_loss(
    model: nn.Module,
    indices: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    criterion: nn.Module,
    rng: random.Random,
    device: torch.device,
) -> torch.Tensor:
    """BERT-style MLM loss from the hidden state of the masked note token."""

    examples: list[dict[str, torch.Tensor | int]] = []
    for idx in indices.detach().cpu().tolist():
        perfume_occurrences = occurrences[int(idx)]
        if len(perfume_occurrences) < 2:
            continue
        masked_idx = rng.randrange(len(perfume_occurrences))
        note_ids, layer_ids, weights = zip(*perfume_occurrences, strict=True)
        masked = torch.zeros(len(perfume_occurrences), dtype=torch.bool)
        masked[masked_idx] = True
        examples.append(
            {
                "note_ids": torch.tensor(note_ids, dtype=torch.long),
                "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
                "weights": torch.tensor(weights, dtype=torch.float32),
                "masked_occurrence_mask": masked,
                "target": int(note_ids[masked_idx]),
            }
        )
    if not examples:
        return torch.zeros((), dtype=torch.float32, device=device)

    batch = _collate_masked_occurrences(examples, device)
    logits = model.predict_masked_occurrences(
        batch["note_ids"],
        batch["layer_ids"],
        batch["weights"],
        batch["mask"],
        batch["masked_occurrence_mask"],
    )
    return criterion(logits, batch["target"])


def _masked_context_negative_loss(
    model: nn.Module,
    indices: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    rng: random.Random,
    margin: float,
    device: torch.device,
) -> torch.Tensor:
    """Penalize co-present notes as replacements for the masked note."""

    examples: list[dict[str, torch.Tensor | int | list[int]]] = []
    for idx in indices.detach().cpu().tolist():
        perfume_occurrences = occurrences[int(idx)]
        if len(perfume_occurrences) < 2:
            continue
        masked_idx = rng.randrange(len(perfume_occurrences))
        note_ids, layer_ids, weights = zip(*perfume_occurrences, strict=True)
        target = int(note_ids[masked_idx])
        context_ids = sorted(
            {
                int(note_id)
                for occurrence_idx, note_id in enumerate(note_ids)
                if occurrence_idx != masked_idx and int(note_id) not in {0, target}
            }
        )
        if not context_ids:
            continue
        masked = torch.zeros(len(perfume_occurrences), dtype=torch.bool)
        masked[masked_idx] = True
        examples.append(
            {
                "note_ids": torch.tensor(note_ids, dtype=torch.long),
                "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
                "weights": torch.tensor(weights, dtype=torch.float32),
                "masked_occurrence_mask": masked,
                "context_note_ids": context_ids,
                "target": target,
            }
        )
    if not examples:
        return torch.zeros((), dtype=torch.float32, device=device)

    batch = _collate_masked_context_negatives(examples, device)
    logits = model.predict_masked_occurrences(
        batch["note_ids"],
        batch["layer_ids"],
        batch["weights"],
        batch["mask"],
        batch["masked_occurrence_mask"],
    )
    return context_negative_margin_loss(
        logits=logits,
        targets=batch["target"],
        context_note_ids=batch["context_note_ids"],
        context_note_mask=batch["context_note_mask"],
        margin=margin,
    )


def _replaced_note_detection_loss(
    model: nn.Module,
    indices: torch.Tensor,
    occurrences: list[list[tuple[int, int, float]]],
    rng: random.Random,
    vocab_size: int,
    context_probability: float,
    device: torch.device,
) -> torch.Tensor:
    """ELECTRA-style loss that detects notes replaced by hard negatives."""

    examples: list[dict[str, torch.Tensor]] = []
    for idx in indices.detach().cpu().tolist():
        perfume_occurrences = occurrences[int(idx)]
        if len(perfume_occurrences) < 2:
            continue
        replace_idx = rng.randrange(len(perfume_occurrences))
        note_ids, layer_ids, weights = zip(*perfume_occurrences, strict=True)
        original_id = int(note_ids[replace_idx])
        context_ids = [
            int(note_id)
            for occurrence_idx, note_id in enumerate(note_ids)
            if occurrence_idx != replace_idx and int(note_id) not in {0, original_id}
        ]
        replacement = _sample_replacement_note(
            original_id=original_id,
            context_ids=context_ids,
            vocab_size=vocab_size,
            rng=rng,
            context_probability=context_probability,
        )
        if replacement == original_id:
            continue

        corrupted_note_ids = list(int(note_id) for note_id in note_ids)
        corrupted_note_ids[replace_idx] = replacement
        replaced = torch.zeros(len(perfume_occurrences), dtype=torch.bool)
        replaced[replace_idx] = True
        examples.append(
            {
                "note_ids": torch.tensor(corrupted_note_ids, dtype=torch.long),
                "layer_ids": torch.tensor(layer_ids, dtype=torch.long),
                "weights": torch.tensor(weights, dtype=torch.float32),
                "replaced_occurrence_mask": replaced,
            }
        )
    if not examples:
        return torch.zeros((), dtype=torch.float32, device=device)

    batch = _collate_replaced_occurrences(examples, device)
    logits, targets = model.detect_replaced_occurrences(
        batch["note_ids"],
        batch["layer_ids"],
        batch["weights"],
        batch["mask"],
        batch["replaced_occurrence_mask"],
    )
    if logits.numel() == 0:
        return torch.zeros((), dtype=torch.float32, device=device)
    return nn.functional.binary_cross_entropy_with_logits(logits, targets)


def _encode_indices(
    model: nn.Module,
    occurrences: list[list[tuple[int, int, float]]],
    indices: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    index_list = [int(idx) for idx in indices.detach().cpu().tolist()]
    batch = _collate_perfumes([occurrences[idx] for idx in index_list], device)
    if getattr(model, "uses_perfume_indices", False):
        return model(
            batch["note_ids"],
            batch["layer_ids"],
            batch["weights"],
            batch["mask"],
            perfume_indices=indices.to(device),
        )
    return model(batch["note_ids"], batch["layer_ids"], batch["weights"], batch["mask"])


def _build_model(
    config: PerceptualTrainingConfig,
    vocab_size: int,
    num_perfumes: int,
) -> nn.Module:
    if config.model_type == "topology_transformer":
        return PerceptualTopologyTransformer(
            num_notes=vocab_size,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            attention_mode=config.attention_mode,
            layer_weights=LAYER_WEIGHTS,
        )
    if config.model_type == "contextual_transformer":
        return ContextualOlfactoryTransformer(
            num_notes=vocab_size,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            attention_mode=config.attention_mode,
            layer_weights=LAYER_WEIGHTS,
        )
    if config.model_type == "graph_transformer":
        return GraphAugmentedOlfactoryTransformer(
            num_notes=vocab_size,
            num_perfumes=num_perfumes,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            attention_mode=config.attention_mode,
            layer_weights=LAYER_WEIGHTS,
        )
    raise ValueError(
        "model_type must be 'topology_transformer', 'contextual_transformer', or 'graph_transformer'"
    )


def _load_initial_checkpoint_if_requested(
    model: nn.Module,
    config: PerceptualTrainingConfig,
    vocab_size: int,
) -> dict[str, str | int | float]:
    """Strictly initialize perceptual fine-tuning from a compatible checkpoint."""

    if config.init_checkpoint is None:
        return {}

    checkpoint_path = Path(config.init_checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Initial checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_model_type = str(checkpoint.get("model_type", ""))
    if checkpoint_model_type != config.model_type:
        raise ValueError(
            "Initial checkpoint model_type mismatch: "
            f"checkpoint={checkpoint_model_type!r}, requested={config.model_type!r}. "
            "Use a checkpoint from the same model family."
        )

    expected_values = {
        "vocab_size": int(vocab_size),
        "embedding_dim": int(config.embedding_dim),
        "num_heads": int(config.num_heads),
        "num_layers": int(config.num_layers),
    }
    checkpoint_values = {
        "vocab_size": int(checkpoint.get("vocab_size", checkpoint.get("num_notes", -1))),
        "embedding_dim": int(checkpoint.get("embedding_dim", -1)),
        "num_heads": int(checkpoint.get("num_heads", -1)),
        "num_layers": int(checkpoint.get("num_layers", -1)),
    }
    mismatches = [
        f"{key}: checkpoint={checkpoint_values[key]} requested={expected_values[key]}"
        for key in expected_values
        if checkpoint_values[key] != expected_values[key]
    ]
    if mismatches:
        raise ValueError(
            "Initial checkpoint architecture mismatch. "
            + "; ".join(mismatches)
            + ". Re-run fine-tuning with matching --embedding-dim, --num-heads, "
            "--num-layers, and --min-freq."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Initial checkpoint has no model_state_dict: {checkpoint_path}")
    current = model.state_dict()
    incompatible = [
        key
        for key, value in state_dict.items()
        if key in current and tuple(value.shape) != tuple(current[key].shape)
    ]
    if incompatible:
        raise ValueError(
            "Initial checkpoint has incompatible tensor shapes: " + ", ".join(incompatible[:10])
        )
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    missing = sorted(set(current).difference(compatible))
    model.load_state_dict(compatible, strict=False)
    message = f"loaded initial checkpoint: {checkpoint_path}"
    if missing:
        message += f" ({len(missing)} newly initialized parameter tensors)"
    print(message, flush=True)

    metadata: dict[str, str | int | float] = {
        "init_checkpoint": str(checkpoint_path),
    }
    if "best_epoch" in checkpoint:
        metadata["init_checkpoint_best_epoch"] = int(checkpoint["best_epoch"])
    if "best_val_loss" in checkpoint:
        metadata["init_checkpoint_best_val_loss"] = float(checkpoint["best_val_loss"])
    if "pretraining_objective" in checkpoint:
        metadata["init_checkpoint_objective"] = str(checkpoint["pretraining_objective"])
    return metadata


def _build_occurrences(
    df: pd.DataFrame,
    vocab: NoteVocabulary,
) -> list[list[tuple[int, int, float]]]:
    all_occurrences: list[list[tuple[int, int, float]]] = []
    for _, row in df.iterrows():
        occurrences: list[tuple[int, int, float]] = []
        for layer_name, column in LAYER_COLUMNS.items():
            layer_id = LAYER_IDS[layer_name]
            layer_weight = float(LAYER_WEIGHTS[layer_name])
            for note in row.get(column, []) or []:
                note_id = vocab.get_id(note)
                if note_id != 0:
                    occurrences.append((note_id, layer_id, layer_weight))
        if not occurrences:
            occurrences.append((0, LAYER_IDS["heart"], 1.0))
        all_occurrences.append(occurrences)
    return all_occurrences


def _build_note_cooccurrence_pairs(
    occurrences: list[list[tuple[int, int, float]]],
    max_pairs_per_perfume: int = 80,
) -> np.ndarray:
    """Build directed note co-occurrence pairs for standalone note topology."""

    rng = random.Random(42)
    pairs: list[tuple[int, int]] = []
    for perfume_occurrences in occurrences:
        by_layer = _note_ids_by_layer(perfume_occurrences)
        perfume_pairs: list[tuple[int, int]] = []
        for layer_id in range(3):
            note_ids = by_layer[layer_id]
            if len(note_ids) < 2:
                continue
            perfume_pairs.extend(
                (center, context)
                for center in note_ids
                for context in note_ids
                if center != context and center != 0 and context != 0
            )
        if max_pairs_per_perfume > 0 and len(perfume_pairs) > max_pairs_per_perfume:
            perfume_pairs = rng.sample(perfume_pairs, max_pairs_per_perfume)
        pairs.extend(perfume_pairs)
    return np.asarray(pairs, dtype=np.int64)


def _build_note_cooccurrence_rates(
    occurrences: list[list[tuple[int, int, float]]],
    vocab_size: int,
) -> dict[tuple[int, int], float]:
    """Estimate how often note pairs appear in the same perfume.

    Rates are normalized by the smaller individual note frequency. This makes a
    high value mean "these notes are usually companions", which is a weak signal
    against treating them as substitutes in the note-substitution loss.
    """

    note_counts = np.zeros(vocab_size, dtype=np.int64)
    pair_counts: dict[tuple[int, int], int] = {}
    for perfume_occurrences in occurrences:
        note_ids = sorted(set(_unique_note_ids(perfume_occurrences)))
        for note_id in note_ids:
            if 0 < note_id < vocab_size:
                note_counts[note_id] += 1
        for left_idx, note_a in enumerate(note_ids):
            if note_a == 0:
                continue
            for note_b in note_ids[left_idx + 1 :]:
                if note_b == 0:
                    continue
                key = (min(note_a, note_b), max(note_a, note_b))
                pair_counts[key] = pair_counts.get(key, 0) + 1

    rates: dict[tuple[int, int], float] = {}
    for (note_a, note_b), count in pair_counts.items():
        denominator = max(1, min(int(note_counts[note_a]), int(note_counts[note_b])))
        rates[(note_a, note_b)] = float(count / denominator)
    return rates


def _unique_note_ids(occurrences: list[tuple[int, int, float]]) -> list[int]:
    seen: set[int] = set()
    note_ids: list[int] = []
    for note_id, _, _ in occurrences:
        if note_id == 0 or note_id in seen:
            continue
        seen.add(note_id)
        note_ids.append(int(note_id))
    return note_ids


def _note_ids_by_layer(occurrences: list[tuple[int, int, float]]) -> dict[int, list[int]]:
    by_layer = {0: [], 1: [], 2: []}
    seen_by_layer = {0: set(), 1: set(), 2: set()}
    for note_id, layer_id, _ in occurrences:
        layer_id = int(max(0, min(2, layer_id)))
        if note_id == 0 or note_id in seen_by_layer[layer_id]:
            continue
        seen_by_layer[layer_id].add(int(note_id))
        by_layer[layer_id].append(int(note_id))
    return by_layer


def _collate_edges(batch: list[dict[str, float | int]]) -> dict[str, torch.Tensor]:
    return {
        "source_idx": torch.tensor([int(item["source_idx"]) for item in batch], dtype=torch.long),
        "target_idx": torch.tensor([int(item["target_idx"]) for item in batch], dtype=torch.long),
        "distance": torch.tensor([float(item["distance"]) for item in batch], dtype=torch.float32),
        "similarity": torch.tensor([float(item["similarity"]) for item in batch], dtype=torch.float32),
        "weight": torch.tensor([float(item["weight"]) for item in batch], dtype=torch.float32),
        "votes_for": torch.tensor([float(item["votes_for"]) for item in batch], dtype=torch.float32),
        "votes_no": torch.tensor([float(item["votes_no"]) for item in batch], dtype=torch.float32),
    }


def _collate_perfumes(
    batch_occurrences: list[list[tuple[int, int, float]]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(len(occurrences) for occurrences in batch_occurrences)
    batch_size = len(batch_occurrences)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for row_idx, perfume_occurrences in enumerate(batch_occurrences):
        for col_idx, (note_id, layer_id, weight) in enumerate(perfume_occurrences):
            note_ids[row_idx, col_idx] = int(note_id)
            layer_ids[row_idx, col_idx] = int(layer_id)
            weights[row_idx, col_idx] = float(weight)
            mask[row_idx, col_idx] = True
    return {"note_ids": note_ids, "layer_ids": layer_ids, "weights": weights, "mask": mask}


def _collate_masked(
    batch: list[dict[str, torch.Tensor | int]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(int(item["note_ids"].numel()) for item in batch)
    batch_size = len(batch)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    targets = torch.zeros(batch_size, dtype=torch.long, device=device)
    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"].to(device)
        layer_ids[row_idx, :length] = item["layer_ids"].to(device)
        weights[row_idx, :length] = item["weights"].to(device)
        mask[row_idx, :length] = True
        targets[row_idx] = int(item["target"])
    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "target": targets,
    }


def _collate_masked_occurrences(
    batch: list[dict[str, torch.Tensor | int]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(int(item["note_ids"].numel()) for item in batch)
    batch_size = len(batch)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    masked_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    targets = torch.zeros(batch_size, dtype=torch.long, device=device)
    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"].to(device)
        layer_ids[row_idx, :length] = item["layer_ids"].to(device)
        weights[row_idx, :length] = item["weights"].to(device)
        mask[row_idx, :length] = True
        masked_occurrence_mask[row_idx, :length] = item["masked_occurrence_mask"].to(device)
        targets[row_idx] = int(item["target"])
    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "masked_occurrence_mask": masked_occurrence_mask,
        "target": targets,
    }


def _collate_replaced_occurrences(
    batch: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(int(item["note_ids"].numel()) for item in batch)
    batch_size = len(batch)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    replaced_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"].to(device)
        layer_ids[row_idx, :length] = item["layer_ids"].to(device)
        weights[row_idx, :length] = item["weights"].to(device)
        mask[row_idx, :length] = True
        replaced_occurrence_mask[row_idx, :length] = item["replaced_occurrence_mask"].to(device)
    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "replaced_occurrence_mask": replaced_occurrence_mask,
    }


def _collate_masked_context_negatives(
    batch: list[dict[str, torch.Tensor | int | list[int]]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(int(item["note_ids"].numel()) for item in batch)
    max_context = max(len(item["context_note_ids"]) for item in batch)
    batch_size = len(batch)
    note_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    layer_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    masked_occurrence_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    context_note_ids = torch.zeros((batch_size, max_context), dtype=torch.long, device=device)
    context_note_mask = torch.zeros((batch_size, max_context), dtype=torch.bool, device=device)
    targets = torch.zeros(batch_size, dtype=torch.long, device=device)
    for row_idx, item in enumerate(batch):
        length = int(item["note_ids"].numel())
        note_ids[row_idx, :length] = item["note_ids"].to(device)
        layer_ids[row_idx, :length] = item["layer_ids"].to(device)
        weights[row_idx, :length] = item["weights"].to(device)
        mask[row_idx, :length] = True
        masked_occurrence_mask[row_idx, :length] = item["masked_occurrence_mask"].to(device)
        context_ids = item["context_note_ids"]
        if context_ids:
            context_note_ids[row_idx, : len(context_ids)] = torch.tensor(
                context_ids,
                dtype=torch.long,
                device=device,
            )
            context_note_mask[row_idx, : len(context_ids)] = True
        targets[row_idx] = int(item["target"])
    return {
        "note_ids": note_ids,
        "layer_ids": layer_ids,
        "weights": weights,
        "mask": mask,
        "masked_occurrence_mask": masked_occurrence_mask,
        "context_note_ids": context_note_ids,
        "context_note_mask": context_note_mask,
        "target": targets,
    }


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
    return Subset(dataset, indices[val_size:].tolist()), Subset(dataset, indices[:val_size].tolist())


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(values.device).float()
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def _empty_val_row() -> dict[str, float]:
    return {
        "loss": float("nan"),
        "distance_loss": float("nan"),
        "ranking_loss": float("nan"),
        "user_negative_loss": float("nan"),
        "masked_note_loss": float("nan"),
        "graph_regularization_loss": float("nan"),
        "note_cooccurrence_loss": float("nan"),
        "note_substitution_loss": float("nan"),
        "contextual_alignment_loss": float("nan"),
        "contextual_transport_loss": float("nan"),
        "context_negative_loss": float("nan"),
        "replaced_note_loss": float("nan"),
        "hard_negative_loss": float("nan"),
        "alignment_loss": float("nan"),
        "note_uniformity_loss": float("nan"),
        "perfume_uniformity_loss": float("nan"),
        "pred_distance_mean": float("nan"),
        "target_distance_mean": float("nan"),
        "positive_edge_fraction": float("nan"),
        "user_negative_edge_fraction": float("nan"),
    }


def _replace_model_type(
    config: PerceptualTrainingConfig,
    model_type: str,
) -> PerceptualTrainingConfig:
    values = dict(config.__dict__)
    values["model_type"] = model_type
    return PerceptualTrainingConfig(**values)
