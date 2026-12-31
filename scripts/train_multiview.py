"""Train multi-view contrastive fragrance embeddings."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.multiview.contrastive_loss import graph_supervised_contrastive_loss, multiview_infonce_loss
from models.multiview.dataset import (
    GraphContrastiveDataset,
    MultiviewTensorStore,
    PerfumeIndexDataset,
    build_multiview_tensor_store,
)
from models.multiview.graph_confidence import apply_confidence_to_edges, retained_dropped_counts, score_graph_confidence
from models.multiview.multiview_encoder import MultiViewEncoder
from olfactory2vec.advanced_baselines import EmbeddingBundle
from olfactory2vec.advanced_export import copy_embedding_export, validate_embedding_export, write_advanced_export
from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR
from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.perception.models import entity_embeddings_from_perfumes, l2_normalize
from olfactory2vec.perception.features import build_accord_block, build_metadata_block, build_note_block
from olfactory2vec.perception.triplet_experiment import (
    assert_no_source_leakage,
    dataframe_to_markdown,
    evaluate_baseline_scorers,
    evaluate_embedding_matrix,
    load_perfume_frame,
    load_standard_splits,
    positive_edges,
    targets_by_source,
)


DEFAULT_RUN_DIR = Path("outputs/experiments/multiview_contrastive")
ABLATIONS = {
    "notes_only": ["note"],
    "notes_accords": ["note", "accord"],
    "notes_accords_metadata": ["note", "accord", "metadata"],
    "notes_accords_graph": ["note", "accord", "graph"],
    "all_views": ["note", "accord", "metadata", "graph"],
    "graph_pos_only": ["note", "accord", "metadata", "graph"],
    "graph_pos_note_hard": ["note", "accord", "metadata", "graph"],
    "graph_pos_metadata_hard": ["note", "accord", "metadata", "graph"],
    "graph_pos_embedding_hard": ["note", "accord", "metadata", "graph"],
    "graph_pos_mixed_hard": ["note", "accord", "metadata", "graph"],
    "graph_pos_only_main": ["note", "accord", "metadata", "graph"],
    "conservative_hard_negative_retry": ["note", "accord", "metadata", "graph"],
    "graph_confidence_weighted": ["note", "accord", "metadata", "graph"],
    "graph_confidence_pruned": ["note", "accord", "metadata", "graph"],
}

GRAPH_ABLATION_HARD_SOURCE = {
    "graph_pos_only": "none",
    "graph_pos_note_hard": "notes",
    "graph_pos_metadata_hard": "metadata",
    "graph_pos_embedding_hard": "embedding",
    "graph_pos_mixed_hard": "mixed",
    "graph_pos_only_main": "none",
    "conservative_hard_negative_retry": "mixed",
    "graph_confidence_weighted": "none",
    "graph_confidence_pruned": "none",
}

TRAINING_MODE_DEFAULTS = {
    "graph_pos_only": {
        "run_dir": "outputs/experiments/graph_pos_only_main",
        "ablations": "graph_pos_only_main",
        "num_hard_negatives": 0,
        "use_two_hop_positives": False,
        "two_hop_positive_weight": 0.15,
        "false_negative_hop_exclusion": 1,
        "use_graph_confidence": False,
        "graph_confidence_min": 0.0,
        "drop_low_confidence_edges": False,
    },
    "conservative_hard_negative_retry": {
        "run_dir": "outputs/experiments/conservative_hard_negative_retry",
        "ablations": "conservative_hard_negative_retry",
        "num_hard_negatives": 4,
        "hard_negative_source": "mixed",
        "false_negative_hop_exclusion": 2,
        "hard_negative_max_note_overlap": 0.60,
        "use_two_hop_positives": False,
        "use_graph_confidence": False,
        "drop_low_confidence_edges": False,
    },
    "graph_confidence_weighted": {
        "run_dir": "outputs/experiments/graph_confidence_weighted",
        "ablations": "graph_confidence_weighted",
        "use_graph_confidence": True,
        "drop_low_confidence_edges": False,
        "num_hard_negatives": 0,
        "use_two_hop_positives": False,
    },
    "graph_confidence_pruned": {
        "run_dir": "outputs/experiments/graph_confidence_pruned",
        "ablations": "graph_confidence_pruned",
        "use_graph_confidence": True,
        "drop_low_confidence_edges": True,
        "graph_confidence_min": 0.10,
        "num_hard_negatives": 0,
        "use_two_hop_positives": False,
    },
}


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if args.overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seeds(args.seed)
    df = load_perfume_frame(args.metadata)
    splits = load_standard_splits(args.splits_dir)
    assert_no_source_leakage(splits)
    train_edges = splits["train"]
    val_edges = splits["val"]
    test_edges = splits["test"]
    train_edges_for_training, confidence_summary = prepare_graph_training_edges(
        df=df,
        train_edges=train_edges,
        run_dir=run_dir,
        args=args,
    )
    train_positives = positive_edges(train_edges_for_training, positive_threshold=args.positive_threshold)
    store = build_multiview_tensor_store(
        df,
        train_edges=train_positives,
        max_notes_per_layer=args.max_notes_per_layer,
        min_note_freq=args.min_note_freq,
        min_accord_freq=args.min_accord_freq,
        metadata_columns=args.metadata_columns.split(",") if args.metadata_columns else (),
        graph_dim=args.graph_dim,
        seed=args.seed,
    )

    ablations = parse_ablations(args.ablations)
    config = vars(args).copy()
    config["ablations"] = ablations
    config["available_views"] = list(store.active_view_dimensions)
    config["metadata_fields"] = [field.__dict__ for field in store.metadata_fields]
    config["graph_confidence_summary"] = confidence_summary
    (run_dir / "multiview_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    graph_positive_pairs = build_graph_positive_pairs(
        train_edges=train_edges_for_training,
        num_items=len(df),
        positive_threshold=args.positive_threshold,
        graph_positive_weight=args.graph_positive_weight,
        two_hop_positive_weight=args.two_hop_positive_weight,
        use_two_hop=args.use_two_hop_positives,
        max_positive_pairs=args.max_positive_pairs or args.max_graph_triplets,
        seed=args.seed,
    )
    graph_positive_pairs.to_csv(run_dir / "graph_positive_pairs.csv", index=False)
    graph_positive_lookup = (
        weighted_targets_by_source(graph_positive_pairs)
        if args.use_graph_confidence
        else targets_by_source(graph_positive_pairs.rename(columns={"positive_idx": "target_idx"}))
    )
    exclusion_lookup = build_false_negative_exclusions(
        graph_positive_pairs,
        false_negative_hop_exclusion=args.false_negative_hop_exclusion,
    )

    metrics_rows: list[dict[str, Any]] = []
    rank_tables: list[pd.DataFrame] = []
    embeddings_by_variant: dict[str, np.ndarray] = {}
    for ablation_name in ablations:
        active_views = effective_views(ABLATIONS[ablation_name], store)
        hard_source = GRAPH_ABLATION_HARD_SOURCE.get(ablation_name, args.hard_negative_source)
        hard_count = 0 if hard_source == "none" else int(args.num_hard_negatives)
        pair_source = select_positive_pairs_for_hard_negatives(
            graph_positive_pairs,
            max_pairs=args.max_hard_negative_pairs if hard_count > 0 else None,
            seed=args.seed,
        )
        graph_pairs = add_hard_negatives_to_graph_pairs(
            df=df,
            graph_positive_pairs=pair_source,
            exclusion_lookup=exclusion_lookup,
            source=hard_source,
            num_hard_negatives=hard_count,
            triplet_embeddings_path=args.triplet_embeddings,
            baseline_embeddings_dir=args.baseline_embeddings_dir,
            embedding_matrix=None,
            max_note_overlap=args.hard_negative_max_note_overlap,
            seed=args.seed,
        )
        graph_pairs.to_csv(run_dir / f"graph_pairs_{ablation_name}.csv", index=False)
        result = train_one_ablation(
            name=ablation_name,
            active_views=active_views,
            store=store,
            train_edges=train_edges,
            val_edges=val_edges,
            graph_pairs=graph_pairs,
            graph_positive_pairs=pair_source,
            graph_positive_lookup=graph_positive_lookup,
            exclusion_lookup=exclusion_lookup,
            df=df,
            hard_source=hard_source,
            hard_count=hard_count,
            run_dir=run_dir,
            args=args,
        )
        embeddings_by_variant[ablation_name] = result["embeddings"]
        test_result = evaluate_embedding_matrix(
            scorer_name=variant_scorer_name(ablation_name),
            embeddings=result["embeddings"],
            eval_edges=test_edges,
            train_edges=train_edges,
            positive_threshold=args.positive_threshold,
            k_values=(1, 5, 10, 50),
        )
        metrics = dict(test_result.metrics)
        metrics["median_rank"] = metrics.get("median_positive_rank", float("nan"))
        metrics["active_views"] = ",".join(active_views)
        metrics["ablation"] = ablation_name
        metrics_rows.append(metrics)
        if not test_result.ranks.empty:
            rank_tables.append(test_result.ranks)

    comparison_metrics, comparison_ranks = build_comparison_metrics(
        df=df,
        train_edges=train_edges,
        test_edges=test_edges,
        store=store,
        run_dir=run_dir,
        args=args,
    )
    metrics_rows.extend(comparison_metrics.to_dict(orient="records"))
    if not comparison_ranks.empty:
        rank_tables.append(comparison_ranks)

    metrics_df = pd.DataFrame(metrics_rows)
    sort_cols = [column for column in ("ndcg_at_10", "mrr") if column in metrics_df.columns]
    if sort_cols:
        metrics_df = metrics_df.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    ranks_df = pd.concat(rank_tables, ignore_index=True) if rank_tables else pd.DataFrame()
    metrics_dir = run_dir / "evaluation"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "multiview_comparison.csv"
    ranks_path = metrics_dir / "multiview_ranks.csv"
    metrics_df.to_csv(metrics_path, index=False)
    ranks_df.to_csv(ranks_path, index=False)

    variant_scorers = {variant_scorer_name(name): name for name in embeddings_by_variant}
    best_row = metrics_df.loc[metrics_df["scorer"].astype(str).isin(variant_scorers)].iloc[0]
    best_name = variant_scorers[str(best_row["scorer"])]
    export_dir = export_multiview_embeddings(
        run_dir=run_dir,
        df=df,
        embeddings=embeddings_by_variant[best_name],
        config=config,
        metrics=best_row.to_dict(),
        best_name=best_name,
        publish_stable_multiview=args.publish_stable_multiview,
        publish_stable_export=args.publish_stable_export,
    )
    report_path = write_multiview_report(
        run_dir=run_dir,
        metrics=metrics_df,
        ranks=ranks_df,
        embeddings=embeddings_by_variant[best_name],
        df=df,
        config=config,
        best_name=best_name,
    )
    print(f"run_dir: {run_dir}")
    print(f"best_multiview_ablation: {best_name}")
    print(f"metrics: {metrics_path}")
    print(f"ranks: {ranks_path}")
    print(f"export_dir: {export_dir}")
    print(f"report: {report_path}")
    print(dataframe_to_markdown(metrics_df[metric_display_columns(metrics_df)].head(12)))


def prepare_graph_training_edges(
    df: pd.DataFrame,
    train_edges: pd.DataFrame,
    run_dir: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Optionally score, weight, and prune train graph edges for graph supervision."""

    if not bool(args.use_graph_confidence):
        return train_edges.copy(), {"enabled": False}

    scored_edges = score_graph_confidence(
        df=df,
        edges=train_edges,
        hub_penalty_strength=float(args.hub_penalty_strength),
        temperature=float(args.graph_confidence_temperature),
    )
    scored_edges.to_csv(run_dir / "graph_confidence_edges.csv", index=False)
    threshold_values = sorted({0.0, 0.05, 0.10, 0.20, 0.30, float(args.graph_confidence_min)})
    threshold_counts = retained_dropped_counts(scored_edges, threshold_values)
    if not threshold_counts.empty:
        threshold_counts.to_csv(run_dir / "graph_confidence_thresholds.csv", index=False)
    training_edges = apply_confidence_to_edges(
        scored_edges=scored_edges,
        min_confidence=float(args.graph_confidence_min),
        drop_low_confidence=bool(args.drop_low_confidence_edges),
    )
    training_edges.to_csv(run_dir / "train_edges_after_graph_confidence.csv", index=False)
    confidences = scored_edges["graph_confidence"].astype(float) if "graph_confidence" in scored_edges.columns else pd.Series(dtype=float)
    summary: dict[str, Any] = {
        "enabled": True,
        "drop_low_confidence_edges": bool(args.drop_low_confidence_edges),
        "graph_confidence_min": float(args.graph_confidence_min),
        "graph_confidence_temperature": float(args.graph_confidence_temperature),
        "hub_penalty_strength": float(args.hub_penalty_strength),
        "input_edges": int(len(train_edges)),
        "training_edges": int(len(training_edges)),
    }
    if not confidences.empty:
        summary.update(
            {
                "confidence_min": float(confidences.min()),
                "confidence_p25": float(confidences.quantile(0.25)),
                "confidence_median": float(confidences.median()),
                "confidence_p75": float(confidences.quantile(0.75)),
                "confidence_max": float(confidences.max()),
                "confidence_mean": float(confidences.mean()),
            }
        )
    return training_edges, summary


def train_one_ablation(
    name: str,
    active_views: list[str],
    store: MultiviewTensorStore,
    train_edges: pd.DataFrame,
    val_edges: pd.DataFrame,
    graph_pairs: pd.DataFrame,
    graph_positive_pairs: pd.DataFrame,
    graph_positive_lookup: dict[int, set[int] | dict[int, float]],
    exclusion_lookup: dict[int, set[int]],
    df: pd.DataFrame,
    hard_source: str,
    hard_count: int,
    run_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train one multi-view ablation and return final embeddings."""

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = MultiViewEncoder(
        active_views=active_views,
        note_vocab_size=store.note_vocab_size,
        accord_dim=store.accord_dim,
        metadata_fields=store.metadata_fields,
        graph_dim=store.graph_dim,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        note_embedding_dim=args.note_embedding_dim,
        metadata_embedding_dim=args.metadata_embedding_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.mixed_precision and device.type == "cuda"))
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        PerfumeIndexDataset(store.perfume_count),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    graph_iter = make_graph_iterator(graph_pairs, args=args, generator=generator)

    checkpoint_dir = run_dir / "checkpoints" / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_metric = -float("inf")
    best_state: dict[str, Any] | None = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        contrastive_losses: list[float] = []
        graph_losses: list[float] = []
        for indices in loader:
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(args.mixed_precision and device.type == "cuda")):
                batch = store.batch(indices, device=device)
                view_embeddings = model(batch)
                view_value = multiview_infonce_loss(view_embeddings, temperature=args.temperature)
                graph_value = view_value.new_tensor(0.0)
                loss = float(args.lambda_view) * view_value
                if graph_iter is not None:
                    anchor_idx, positive_idx, negative_idx, weights = next(graph_iter)
                    anchor_idx = anchor_idx.to(device)
                    positive_idx = positive_idx.to(device)
                    negative_idx = negative_idx.to(device)
                    weights = weights.to(device)
                    valid_negative = negative_idx >= 0
                    candidate_idx = positive_idx
                    if valid_negative.any():
                        candidate_idx = torch.cat([positive_idx, negative_idx[valid_negative]], dim=0)
                    anchor = model.encode_fused(store.batch(anchor_idx, device=device))
                    candidate = model.encode_fused(store.batch(candidate_idx, device=device))
                    graph_value = graph_supervised_contrastive_loss(
                        anchor,
                        candidate,
                        anchor_idx,
                        candidate_idx,
                        positive_targets=graph_positive_lookup,
                        weights=None if args.use_graph_confidence else weights,
                        temperature=args.temperature,
                        hard_negative_temperature=args.hard_negative_temperature,
                    )
                    loss = loss + float(args.lambda_graph) * graph_value
                if args.lambda_reg > 0:
                    reg = torch.stack([parameter.pow(2).mean() for parameter in model.parameters()]).mean()
                    loss = loss + float(args.lambda_reg) * reg
                if args.lambda_recon > 0:
                    loss = loss + loss.new_tensor(0.0) * float(args.lambda_recon)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            contrastive_losses.append(float(view_value.detach().cpu()))
            graph_losses.append(float(graph_value.detach().cpu()))

        embeddings = encode_store(model, store, device=device, batch_size=max(args.batch_size, 1024))
        if should_refresh_embedding_hard_negatives(
            hard_source,
            hard_count,
            epoch,
            args.epochs,
            refresh_epochs=args.embedding_negative_refresh_epochs,
        ):
            graph_pairs = add_hard_negatives_to_graph_pairs(
                df=df,
                graph_positive_pairs=graph_positive_pairs,
                exclusion_lookup=exclusion_lookup,
                source=hard_source,
                num_hard_negatives=hard_count,
                triplet_embeddings_path=args.triplet_embeddings,
                baseline_embeddings_dir=args.baseline_embeddings_dir,
                embedding_matrix=embeddings,
                max_note_overlap=args.hard_negative_max_note_overlap,
                seed=args.seed + epoch,
            )
            graph_pairs.to_csv(run_dir / f"graph_pairs_{name}_epoch_{epoch + 1}.csv", index=False)
            graph_iter = make_graph_iterator(graph_pairs, args=args, generator=generator)
        validation = evaluate_embedding_matrix(
            scorer_name=variant_scorer_name(name),
            embeddings=embeddings,
            eval_edges=val_edges,
            train_edges=train_edges,
            positive_threshold=args.positive_threshold,
            k_values=(1, 5, 10, 50),
        ).metrics
        metric = float(validation.get("ndcg_at_10", 0.0))
        history_row = {
            "epoch": int(epoch),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "contrastive_loss": float(np.mean(contrastive_losses)) if contrastive_losses else 0.0,
            "graph_loss": float(np.mean(graph_losses)) if graph_losses else 0.0,
            "val_ndcg_at_10": metric,
            "val_mrr": float(validation.get("mrr", 0.0)),
            "val_hit_at_10": float(validation.get("hit_at_10", 0.0)),
        }
        history.append(history_row)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "active_views": active_views,
                "validation_metrics": validation,
                "epoch": int(epoch),
                "config": vars(args),
            },
            checkpoint_dir / "latest.pt",
        )
        if metric >= best_metric:
            best_metric = metric
            stale_epochs = 0
            best_state = {
                "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "active_views": active_views,
                "validation_metrics": validation,
                "epoch": int(epoch),
                "config": vars(args),
            }
            torch.save(best_state, checkpoint_dir / "best.pt")
        else:
            stale_epochs += 1
            if args.early_stopping_patience > 0 and stale_epochs >= args.early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state["model_state_dict"])
    embeddings = encode_store(model, store, device=device, batch_size=max(args.batch_size, 1024))
    output_dir = run_dir / "model_outputs" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "multiview_embeddings.npy", embeddings.astype(np.float32))
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"embeddings": embeddings, "history": history, "active_views": active_views}


def weighted_targets_by_source(pairs: pd.DataFrame) -> dict[int, dict[int, float]]:
    """Return positive target weights by source for confidence-weighted graph loss."""

    lookup: dict[int, dict[int, float]] = {}
    if pairs is None or pairs.empty:
        return lookup
    for row in pairs.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.positive_idx)
        weight = float(getattr(row, "positive_weight", 1.0))
        existing = lookup.setdefault(source_idx, {}).get(target_idx, 0.0)
        lookup[source_idx][target_idx] = max(existing, max(weight, 1e-6))
    return lookup


def make_graph_iterator(
    graph_pairs: pd.DataFrame,
    args: argparse.Namespace,
    generator: torch.Generator,
):
    if args.lambda_graph <= 0 or graph_pairs.empty:
        return None
    graph_loader = DataLoader(
        GraphContrastiveDataset(graph_pairs),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    return cycle(graph_loader)


def should_refresh_embedding_hard_negatives(
    hard_source: str,
    hard_count: int,
    epoch: int,
    epochs: int,
    refresh_epochs: int = 1,
) -> bool:
    if int(hard_count) <= 0 or int(epoch) >= int(epochs):
        return False
    if int(refresh_epochs) <= 0 or int(epoch) > int(refresh_epochs):
        return False
    return str(hard_source).lower() in {"embedding", "mixed"}


def encode_store(
    model: MultiViewEncoder,
    store: MultiviewTensorStore,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, store.perfume_count, int(batch_size)):
            indices = torch.arange(start, min(start + int(batch_size), store.perfume_count), dtype=torch.long)
            batch = store.batch(indices, device=device)
            chunks.append(model.encode_fused(batch).detach().cpu().numpy().astype(np.float32))
    return l2_normalize(np.vstack(chunks))


def build_graph_positive_pairs(
    train_edges: pd.DataFrame,
    num_items: int,
    positive_threshold: float,
    graph_positive_weight: float,
    two_hop_positive_weight: float,
    use_two_hop: bool,
    max_positive_pairs: int | None,
    seed: int,
) -> pd.DataFrame:
    """Build weighted graph-supervised positive pairs from train `reminds_me` edges."""

    positives = positive_edges(train_edges, positive_threshold=positive_threshold)
    rows: list[dict[str, Any]] = []
    adjacency: dict[int, list[tuple[int, float]]] = {}
    for row in positives.itertuples(index=False):
        source_idx = int(row.source_idx)
        target_idx = int(row.positive_idx)
        if source_idx == target_idx or not (0 <= source_idx < num_items) or not (0 <= target_idx < num_items):
            continue
        weight = float(getattr(row, "positive_weight", 1.0)) * float(graph_positive_weight)
        payload = {
            "source_idx": source_idx,
            "positive_idx": target_idx,
            "positive_weight": max(weight, 1e-6),
            "positive_relation": "one_hop",
        }
        if hasattr(row, "graph_confidence"):
            payload["graph_confidence"] = float(getattr(row, "graph_confidence"))
        rows.append(payload)
        adjacency.setdefault(source_idx, []).append((target_idx, max(weight, 1e-6)))

    direct_pairs = {(int(row["source_idx"]), int(row["positive_idx"])) for row in rows}
    if use_two_hop and two_hop_positive_weight > 0:
        for source_idx, neighbors in adjacency.items():
            for middle_idx, first_weight in neighbors:
                for target_idx, second_weight in adjacency.get(middle_idx, []):
                    if target_idx == source_idx or (source_idx, target_idx) in direct_pairs:
                        continue
                    weight = min(first_weight, second_weight) * float(two_hop_positive_weight)
                    rows.append(
                        {
                            "source_idx": source_idx,
                            "positive_idx": target_idx,
                            "positive_weight": max(weight, 1e-6),
                            "positive_relation": "two_hop",
                            "graph_confidence": max(weight, 1e-6),
                        }
                    )

    pairs = pd.DataFrame(rows)
    if pairs.empty:
        raise ValueError("No graph-positive pairs available for graph-supervised training")
    pairs = (
        pairs.sort_values("positive_weight", ascending=False)
        .drop_duplicates(["source_idx", "positive_idx"], keep="first")
        .reset_index(drop=True)
    )
    if max_positive_pairs is not None and int(max_positive_pairs) > 0 and len(pairs) > int(max_positive_pairs):
        pairs = pairs.sample(n=int(max_positive_pairs), random_state=seed).sort_index().reset_index(drop=True)
    return pairs


def build_false_negative_exclusions(
    graph_positive_pairs: pd.DataFrame,
    false_negative_hop_exclusion: int,
) -> dict[int, set[int]]:
    """Return graph-neighbor exclusions for negative sampling."""

    exclusions: dict[int, set[int]] = {}
    adjacency: dict[int, set[int]] = {}
    for row in graph_positive_pairs.itertuples(index=False):
        relation = str(getattr(row, "positive_relation", "one_hop"))
        source_idx = int(row.source_idx)
        target_idx = int(row.positive_idx)
        if relation == "one_hop":
            adjacency.setdefault(source_idx, set()).add(target_idx)
            adjacency.setdefault(target_idx, set()).add(source_idx)
        if relation == "one_hop" and int(false_negative_hop_exclusion) >= 1:
            exclusions.setdefault(source_idx, set()).add(target_idx)
            exclusions.setdefault(target_idx, set()).add(source_idx)
        elif relation == "two_hop" and int(false_negative_hop_exclusion) >= 2:
            exclusions.setdefault(source_idx, set()).add(target_idx)
            exclusions.setdefault(target_idx, set()).add(source_idx)
    if int(false_negative_hop_exclusion) >= 2:
        for source_idx, neighbors in adjacency.items():
            two_hop: set[int] = set()
            for neighbor in neighbors:
                two_hop.update(adjacency.get(neighbor, set()))
            two_hop.discard(source_idx)
            if two_hop:
                exclusions.setdefault(source_idx, set()).update(two_hop)
    for source_idx in list(exclusions):
        exclusions[source_idx].add(source_idx)
    return exclusions


def add_hard_negatives_to_graph_pairs(
    df: pd.DataFrame,
    graph_positive_pairs: pd.DataFrame,
    exclusion_lookup: dict[int, set[int]],
    source: str,
    num_hard_negatives: int,
    triplet_embeddings_path: str | Path | None,
    baseline_embeddings_dir: str | Path | None,
    embedding_matrix: np.ndarray | None,
    max_note_overlap: float | None,
    seed: int,
) -> pd.DataFrame:
    """Attach note/metadata/embedding hard negatives to graph-positive pairs."""

    if graph_positive_pairs.empty:
        return graph_positive_pairs
    source = str(source).lower()
    if source == "none" or int(num_hard_negatives) <= 0:
        output = graph_positive_pairs.copy()
        output["negative_idx"] = -1
        output["negative_strategy"] = "in_batch"
        return output

    rng = np.random.default_rng(seed)
    duplicate_lookup = build_duplicate_flanker_exclusions(df)
    scorers = build_hard_negative_scorers(df, triplet_embeddings_path, baseline_embeddings_dir, embedding_matrix)
    rows: list[dict[str, Any]] = []
    source_order = ["notes", "metadata", "embedding"] if source == "mixed" else [source]
    anchors = sorted(set(graph_positive_pairs["source_idx"].astype(int).tolist()))
    high_note_overlap_lookup = build_high_note_overlap_exclusions(df, anchors, max_note_overlap)
    base_blocked_lookup = {
        anchor_idx: (
            set(exclusion_lookup.get(anchor_idx, set()))
            | duplicate_lookup.get(anchor_idx, set())
            | high_note_overlap_lookup.get(anchor_idx, set())
            | {anchor_idx}
        )
        for anchor_idx in anchors
    }
    cache = precompute_hard_negative_candidates(
        scorers=scorers,
        anchors=anchors,
        strategies=source_order,
        base_blocked_lookup=base_blocked_lookup,
        num_items=len(df),
        max_candidates_per_anchor=max(128, int(num_hard_negatives) * 16),
    )
    for pair in graph_positive_pairs.itertuples(index=False):
        anchor_idx = int(pair.source_idx)
        blocked = set(base_blocked_lookup.get(anchor_idx, {anchor_idx}))
        selected: list[tuple[int, str]] = []
        for offset in range(int(num_hard_negatives)):
            strategy = source_order[offset % len(source_order)]
            candidates = cache.get((anchor_idx, strategy))
            if candidates is None:
                candidates = ranked_hard_negative_candidates(anchor_idx, strategy, scorers, blocked, len(df))
                cache[(anchor_idx, strategy)] = candidates
            candidate = next((idx for idx in candidates if idx not in blocked and idx != int(pair.positive_idx)), None)
            if candidate is None:
                candidate = random_negative(len(df), blocked | {int(pair.positive_idx)}, rng)
                strategy = "random_fallback"
            if candidate is None:
                continue
            selected.append((candidate, strategy))
            blocked.add(candidate)
        if not selected:
            rows.append({**pair._asdict(), "negative_idx": -1, "negative_strategy": "in_batch"})
            continue
        for candidate, strategy in selected:
            rows.append({**pair._asdict(), "negative_idx": int(candidate), "negative_strategy": strategy})
    return pd.DataFrame(rows).reset_index(drop=True)


def build_high_note_overlap_exclusions(
    df: pd.DataFrame,
    anchors: list[int],
    max_note_overlap: float | None,
) -> dict[int, set[int]]:
    if max_note_overlap is None:
        return {}
    threshold = float(max_note_overlap)
    if threshold <= 0:
        return {}
    note_sets = [perfume_note_set(row) for _, row in df.iterrows()]
    lookup: dict[int, set[int]] = {}
    for anchor_idx in anchors:
        anchor_notes = note_sets[int(anchor_idx)]
        if not anchor_notes:
            continue
        blocked: set[int] = set()
        for candidate_idx, candidate_notes in enumerate(note_sets):
            if candidate_idx == int(anchor_idx) or not candidate_notes:
                continue
            if set_jaccard(anchor_notes, candidate_notes) >= threshold:
                blocked.add(int(candidate_idx))
        if blocked:
            lookup[int(anchor_idx)] = blocked
    return lookup


def perfume_note_set(row: pd.Series) -> set[str]:
    notes: set[str] = set()
    for column in ("top_notes", "heart_notes", "base_notes"):
        notes.update(str(note) for note in (row.get(column, []) or []) if str(note))
    return notes


def set_jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left.intersection(right)) / max(len(left.union(right)), 1)


def select_positive_pairs_for_hard_negatives(
    graph_positive_pairs: pd.DataFrame,
    max_pairs: int | None,
    seed: int,
) -> pd.DataFrame:
    if max_pairs is None or int(max_pairs) <= 0 or len(graph_positive_pairs) <= int(max_pairs):
        return graph_positive_pairs
    return (
        graph_positive_pairs.sample(n=int(max_pairs), random_state=seed)
        .sort_values(["source_idx", "positive_idx"])
        .reset_index(drop=True)
    )


def precompute_hard_negative_candidates(
    scorers: dict[str, Any],
    anchors: list[int],
    strategies: list[str],
    base_blocked_lookup: dict[int, set[int]],
    num_items: int,
    batch_size: int = 256,
    max_candidates_per_anchor: int = 1024,
) -> dict[tuple[int, str], list[int]]:
    """Precompute ranked hard-negative candidates for repeated anchors."""

    cache: dict[tuple[int, str], list[int]] = {}
    if not anchors:
        return cache
    for strategy in sorted(set(strategies)):
        if strategy in {"notes", "metadata"}:
            matrix = scorers.get(strategy)
            if matrix is None or matrix.shape[1] == 0 or matrix.nnz == 0:
                for anchor_idx in anchors:
                    cache[(anchor_idx, strategy)] = []
                continue
            for start in range(0, len(anchors), int(batch_size)):
                chunk = anchors[start : start + int(batch_size)]
                sparse_scores = (matrix[chunk] @ matrix.T).tocsr()
                for row_offset, anchor_idx in enumerate(chunk):
                    row = sparse_scores.getrow(row_offset).tocoo()
                    blocked = base_blocked_lookup.get(anchor_idx, set())
                    if row.nnz == 0:
                        cache[(anchor_idx, strategy)] = []
                        continue
                    pool_size = min(int(row.nnz), max(int(max_candidates_per_anchor) * 4, 128))
                    if pool_size < int(row.nnz):
                        pool = np.argpartition(row.data, -pool_size)[-pool_size:]
                        order = pool[np.argsort(row.data[pool])[::-1]]
                    else:
                        order = np.argsort(row.data)[::-1]
                    candidates: list[int] = []
                    for offset in order:
                        candidate_idx = int(row.col[offset])
                        if row.data[offset] > 0 and candidate_idx not in blocked:
                            candidates.append(candidate_idx)
                            if len(candidates) >= int(max_candidates_per_anchor):
                                break
                    cache[(anchor_idx, strategy)] = candidates
        elif strategy == "embedding":
            embeddings = scorers.get("embedding")
            if embeddings is None:
                for anchor_idx in anchors:
                    cache[(anchor_idx, strategy)] = []
                continue
            for start in range(0, len(anchors), int(batch_size)):
                chunk = anchors[start : start + int(batch_size)]
                scores = embeddings[chunk] @ embeddings.T
                for row_offset, anchor_idx in enumerate(chunk):
                    row_scores = np.asarray(scores[row_offset], dtype=np.float32).copy()
                    blocked = [idx for idx in base_blocked_lookup.get(anchor_idx, set()) if 0 <= idx < num_items]
                    if blocked:
                        row_scores[blocked] = -np.inf
                    pool_size = min(int(num_items), max(2048, len(blocked) + 512))
                    if pool_size < int(num_items):
                        pool = np.argpartition(row_scores, -pool_size)[-pool_size:]
                        order = pool[np.argsort(row_scores[pool])[::-1]]
                    else:
                        order = np.argsort(row_scores)[::-1]
                    candidates = []
                    for idx in order:
                        idx = int(idx)
                        if np.isfinite(row_scores[idx]) and row_scores[idx] > 0:
                            candidates.append(idx)
                            if len(candidates) >= int(max_candidates_per_anchor):
                                break
                    cache[(anchor_idx, strategy)] = candidates
        else:
            for anchor_idx in anchors:
                cache[(anchor_idx, strategy)] = []
    return cache


def build_hard_negative_scorers(
    df: pd.DataFrame,
    triplet_embeddings_path: str | Path | None,
    baseline_embeddings_dir: str | Path | None,
    embedding_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    note_matrix = build_note_block(df, layered=True).matrix.tocsr()
    metadata_matrix = build_metadata_block(df).matrix.tocsr()
    embeddings = None
    if embedding_matrix is not None and np.asarray(embedding_matrix).shape[0] == len(df):
        embeddings = l2_normalize(np.asarray(embedding_matrix, dtype=np.float32))
    embedding_path = find_embedding_path(triplet_embeddings_path, baseline_embeddings_dir)
    if embeddings is None and embedding_path is not None and embedding_path.exists():
        loaded = np.load(embedding_path).astype(np.float32)
        if loaded.shape[0] == len(df):
            embeddings = l2_normalize(loaded)
    return {"notes": note_matrix, "metadata": metadata_matrix, "embedding": embeddings}


def ranked_hard_negative_candidates(
    anchor_idx: int,
    source: str,
    scorers: dict[str, Any],
    blocked: set[int],
    num_items: int,
) -> list[int]:
    if source in {"notes", "metadata"}:
        matrix = scorers.get(source)
        if matrix is None or matrix.shape[1] == 0 or matrix.nnz == 0:
            return []
        sparse_scores = (matrix[int(anchor_idx)] @ matrix.T).tocoo()
        if sparse_scores.nnz == 0:
            return []
        candidate_indices = sparse_scores.col.astype(np.int64)
        candidate_scores = sparse_scores.data.astype(np.float32)
        order = np.argsort(candidate_scores)[::-1]
        return [
            int(candidate_indices[offset])
            for offset in order
            if candidate_scores[offset] > 0 and int(candidate_indices[offset]) not in blocked
        ]
    elif source == "embedding":
        embeddings = scorers.get("embedding")
        if embeddings is None:
            return []
        scores = embeddings @ embeddings[int(anchor_idx)]
    else:
        return []
    blocked_indices = [idx for idx in blocked if 0 <= idx < num_items]
    if blocked_indices:
        scores[blocked_indices] = -np.inf
    pool_size = min(int(num_items), max(2048, len(blocked_indices) + 512))
    if pool_size < int(num_items):
        pool = np.argpartition(scores, -pool_size)[-pool_size:]
        order = pool[np.argsort(scores[pool])[::-1]]
    else:
        order = np.argsort(scores)[::-1]
    return [int(idx) for idx in order if np.isfinite(scores[int(idx)]) and scores[int(idx)] > 0]


def build_duplicate_flanker_exclusions(df: pd.DataFrame) -> dict[int, set[int]]:
    """Identify likely duplicate/flanker rows from local metadata only."""

    names = df.get("perfume_name", pd.Series("", index=df.index)).fillna("").astype(str).map(normalized_name).to_numpy()
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).str.lower().to_numpy()
    lookup: dict[int, set[int]] = {idx: set() for idx in range(len(df))}
    name_to_indices: dict[str, list[int]] = {}
    brand_prefix_to_indices: dict[tuple[str, str], list[int]] = {}
    for idx, name in enumerate(names):
        if name:
            name_to_indices.setdefault(name, []).append(idx)
            prefix = " ".join(name.split()[:2])
            if brands[idx] and prefix:
                brand_prefix_to_indices.setdefault((brands[idx], prefix), []).append(idx)
    for indices in name_to_indices.values():
        if len(indices) > 1:
            for idx in indices:
                lookup[idx].update(set(indices) - {idx})
    for indices in brand_prefix_to_indices.values():
        if 1 < len(indices) <= 25:
            for idx in indices:
                lookup[idx].update(set(indices) - {idx})
    return lookup


def normalized_name(value: object) -> str:
    text = str(value).lower().replace("-", " ").replace("_", " ")
    return " ".join(part for part in text.split() if part)


def random_negative(num_items: int, blocked: set[int], rng: np.random.Generator) -> int | None:
    if len(blocked) >= num_items:
        return None
    for _ in range(200):
        candidate = int(rng.integers(0, num_items))
        if candidate not in blocked:
            return candidate
    for candidate in range(num_items):
        if candidate not in blocked:
            return int(candidate)
    return None


def find_embedding_path(
    triplet_embeddings_path: str | Path | None,
    baseline_embeddings_dir: str | Path | None,
) -> Path | None:
    candidates: list[Path] = []
    if triplet_embeddings_path:
        candidates.append(Path(triplet_embeddings_path))
    candidates.extend(
        [
            Path("outputs/experiments/triplet_embedding/embeddings/perfume_embeddings.npy"),
            Path("outputs/experiments/triplet_embedding_smoke/embeddings/perfume_embeddings.npy"),
        ]
    )
    if baseline_embeddings_dir:
        candidates.append(Path(baseline_embeddings_dir) / "perfume_embeddings.npy")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build_comparison_metrics(
    df: pd.DataFrame,
    train_edges: pd.DataFrame,
    test_edges: pd.DataFrame,
    store: MultiviewTensorStore,
    run_dir: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    ranks: list[pd.DataFrame] = []
    baseline_metrics, baseline_ranks = evaluate_baseline_scorers(
        df,
        eval_edges=test_edges,
        train_edges=train_edges,
        embeddings_dir=args.baseline_embeddings_dir,
        seed=args.seed,
        positive_threshold=args.positive_threshold,
    )
    keep_baselines = baseline_metrics.loc[
        baseline_metrics["scorer"].isin(["note_jaccard", "layer_weighted_note_jaccard", "metadata_composite"])
    ].copy()
    if "median_positive_rank" in keep_baselines.columns:
        keep_baselines["median_rank"] = keep_baselines["median_positive_rank"]
    keep_baselines["active_views"] = "baseline"
    rows.extend(keep_baselines.to_dict(orient="records"))
    if not baseline_ranks.empty:
        ranks.append(
            baseline_ranks.loc[
                baseline_ranks["scorer"].isin(["note_jaccard", "layer_weighted_note_jaccard", "metadata_composite"])
            ].copy()
        )

    if store.graph_features.shape[1] > 0:
        graph_result = evaluate_embedding_matrix(
            scorer_name="node2vec_graph_svd",
            embeddings=store.graph_features,
            eval_edges=test_edges,
            train_edges=train_edges,
            positive_threshold=args.positive_threshold,
            k_values=(1, 5, 10, 50),
        )
        rows.append(
            graph_result.metrics
            | {"median_rank": graph_result.metrics.get("median_positive_rank", float("nan")), "active_views": "train_graph"}
        )
        if not graph_result.ranks.empty:
            ranks.append(graph_result.ranks)

    triplet_path = find_embedding_path(args.triplet_embeddings, args.baseline_embeddings_dir)
    if triplet_path and triplet_path.exists():
        triplet_embeddings = np.load(triplet_path).astype(np.float32)
        if triplet_embeddings.shape[0] == len(df):
            triplet_result = evaluate_embedding_matrix(
                scorer_name="triplet_embedding",
                embeddings=triplet_embeddings,
                eval_edges=test_edges,
                train_edges=train_edges,
                positive_threshold=args.positive_threshold,
                k_values=(1, 5, 10, 50),
            )
            rows.append(
                triplet_result.metrics
                | {"median_rank": triplet_result.metrics.get("median_positive_rank", float("nan")), "active_views": "triplet_baseline"}
            )
            if not triplet_result.ranks.empty:
                ranks.append(triplet_result.ranks)

    previous_multiview_path = find_previous_multiview_path(args.previous_multiview_embeddings)
    if previous_multiview_path is not None:
        previous_embeddings = np.load(previous_multiview_path).astype(np.float32)
        if previous_embeddings.shape[0] == len(df):
            previous_result = evaluate_embedding_matrix(
                scorer_name="multiview_all_views",
                embeddings=previous_embeddings,
                eval_edges=test_edges,
                train_edges=train_edges,
                positive_threshold=args.positive_threshold,
                k_values=(1, 5, 10, 50),
            )
            rows.append(
                previous_result.metrics
                | {"median_rank": previous_result.metrics.get("median_positive_rank", float("nan")), "active_views": "previous_all_views"}
            )
            if not previous_result.ranks.empty:
                ranks.append(previous_result.ranks)

    metrics = pd.DataFrame(rows)
    if not metrics.empty and "median_rank" not in metrics.columns and "median_positive_rank" in metrics.columns:
        metrics["median_rank"] = metrics["median_positive_rank"]
    rank_table = pd.concat(ranks, ignore_index=True) if ranks else pd.DataFrame()
    return metrics, rank_table


def find_previous_multiview_path(configured: str | Path | None) -> Path | None:
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            Path("outputs/experiments/multiview_contrastive/embeddings/perfume_embeddings.npy"),
            Path("outputs/experiments/multiview_contrastive_smoke/embeddings/perfume_embeddings.npy"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def export_multiview_embeddings(
    run_dir: Path,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    config: dict[str, Any],
    metrics: dict[str, Any],
    best_name: str,
    publish_stable_multiview: bool = False,
    publish_stable_export: bool = False,
) -> Path:
    vocab = EntityVocabulary.build(df, min_note_freq=1, min_accord_freq=1)
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, embeddings)
    model_name = "graph_pos_only_main" if str(config.get("training_mode")) == "graph_pos_only" else best_name
    bundle = EmbeddingBundle(
        name=model_name,
        perfume_embeddings=embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={"source": model_name, "evaluation": metrics},
    )
    export_dir = write_advanced_export(
        run_dir=run_dir,
        df=df,
        vocab=vocab,
        bundle=bundle,
        config=config,
        component_summaries=[{"name": model_name, "evaluation": metrics}],
        centrality=None,
    )
    np.save(export_dir / "multiview_embeddings.npy", embeddings.astype(np.float32))
    validate_embedding_export(export_dir, expected_dim=embeddings.shape[1])
    if publish_stable_multiview:
        stable_path = Path(DEFAULT_EMBEDDINGS_DIR) / "multiview_embeddings.npy"
        stable_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(stable_path, embeddings.astype(np.float32))
    if publish_stable_export:
        copy_embedding_export(export_dir, DEFAULT_EMBEDDINGS_DIR)
    return export_dir


def write_multiview_report(
    run_dir: Path,
    metrics: pd.DataFrame,
    ranks: pd.DataFrame,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    config: dict[str, Any],
    best_name: str,
) -> Path:
    report_dir = run_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    neighbors = nearest_neighbor_examples(df, embeddings, top_k=8, max_sources=8)
    neighbors_path = report_dir / "nearest_neighbor_examples.csv"
    neighbors.to_csv(neighbors_path, index=False)
    failures = failure_cases(ranks)
    failures_path = report_dir / "failure_cases.csv"
    failures.to_csv(failures_path, index=False)
    report_path = report_dir / "multiview_experiment.md"
    lines = [
        "# Multi-View Contrastive Learning Experiment",
        "",
        "This experiment learns structured fragrance embeddings from multiple views of the same perfume. "
        "It uses local note-pyramid, accord, metadata, and optional train-graph views. "
        "The `reminds_me` graph is used only as proxy perceptual supervision.",
        "",
        "## Architecture",
        "",
        "- Note pyramid encoder: learned note embeddings for top, heart, and base notes with weighted pooling.",
        "- Accord encoder: MLP over multi-hot accord vectors.",
        "- Metadata encoder: categorical embedding layers for available fields.",
        "- Graph encoder: MLP over train-only graph SVD features when enabled.",
        "- Objective: graph-supervised contrastive loss over `reminds_me` positives, plus lower-weight same-perfume multi-view alignment.",
        "",
        "## Training Configuration",
        "",
        "```json",
        json.dumps(config, indent=2, default=str),
        "```",
        "",
        "## Metric Comparison",
        "",
        dataframe_to_markdown(metrics[metric_display_columns(metrics)]),
        "",
        f"Best multi-view ablation: `{best_name}`.",
        "",
        "## Failure Cases",
        "",
        dataframe_to_markdown(failures.head(12)),
        "",
        "## Nearest-Neighbor Examples",
        "",
        dataframe_to_markdown(neighbors.head(12)),
        "",
        "## Limitations",
        "",
        "- No formula-level, molecular, concentration, drydown, or sensory-panel data is used.",
        "- Community-similarity labels can encode popularity, brand, flanker, and catalog biases.",
        "- Graph features are train-only graph SVD features, not a GNN or Graph Transformer.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def nearest_neighbor_examples(df: pd.DataFrame, embeddings: np.ndarray, top_k: int = 8, max_sources: int = 8) -> pd.DataFrame:
    normalized = l2_normalize(embeddings.astype(np.float32))
    sources = np.linspace(0, len(df) - 1, num=min(max_sources, len(df)), dtype=int)
    rows: list[dict[str, Any]] = []
    for source_idx in sources:
        scores = normalized @ normalized[source_idx]
        scores[source_idx] = -np.inf
        order = np.argsort(scores)[::-1][:top_k]
        rows.append(
            {
                "source": perfume_label(df.iloc[source_idx]),
                "neighbors": " | ".join(perfume_label(df.iloc[idx]) for idx in order),
                "scores": " | ".join(f"{float(scores[idx]):.4f}" for idx in order),
            }
        )
    return pd.DataFrame(rows)


def failure_cases(ranks: pd.DataFrame) -> pd.DataFrame:
    if ranks.empty or "scorer" not in ranks.columns:
        return pd.DataFrame()
    pivot = ranks.pivot_table(index=["source_idx", "target_idx", "source_id", "target_id"], columns="scorer", values="rank", aggfunc="min").reset_index()
    multiview_cols = [
        column
        for column in pivot.columns
        if str(column).startswith("multiview_") or str(column).startswith("graph_supervised_")
    ]
    if not multiview_cols:
        return pd.DataFrame()
    best_col = multiview_cols[0]
    rows: list[pd.DataFrame] = []
    for baseline in ("metadata_composite", "note_jaccard", "triplet_embedding"):
        if baseline in pivot.columns:
            failures = pivot.loc[(pivot[best_col] > 1000) & (pivot[baseline] <= 10)].copy()
            failures["case"] = f"{baseline}_succeeds_multiview_fails"
            rows.append(failures.head(5))
            wins = pivot.loc[(pivot[best_col] <= 10) & (pivot[baseline] > 1000)].copy()
            wins["case"] = f"multiview_succeeds_{baseline}_fails"
            rows.append(wins.head(5))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, remaining = config_parser.parse_known_args()
    config = load_config(config_args.config)

    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    parser.set_defaults(**config)
    parser.add_argument(
        "--training-mode",
        default="graph_supervised_multiview",
        choices=[
            "graph_supervised_multiview",
            "graph_pos_only",
            "conservative_hard_negative_retry",
            "graph_confidence_weighted",
            "graph_confidence_pruned",
        ],
    )
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--metadata", default="outputs/embeddings/perfume_metadata.csv")
    parser.add_argument("--splits-dir", default="outputs/splits")
    parser.add_argument("--baseline-embeddings-dir", default="outputs/embeddings")
    parser.add_argument("--triplet-embeddings", default="outputs/experiments/triplet_embedding/embeddings/perfume_embeddings.npy")
    parser.add_argument("--previous-multiview-embeddings", default="outputs/experiments/multiview_contrastive/embeddings/perfume_embeddings.npy")
    parser.add_argument(
        "--ablations",
        default="graph_pos_only,graph_pos_note_hard,graph_pos_metadata_hard,graph_pos_embedding_hard,graph_pos_mixed_hard",
    )
    parser.add_argument("--metadata-columns", default="brand,gender,year")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--hard-negative-temperature", type=float, default=0.07)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--note-embedding-dim", type=int, default=96)
    parser.add_argument("--metadata-embedding-dim", type=int, default=24)
    parser.add_argument("--max-notes-per-layer", type=int, default=12)
    parser.add_argument("--min-note-freq", type=int, default=1)
    parser.add_argument("--min-accord-freq", type=int, default=1)
    parser.add_argument("--graph-dim", type=int, default=64)
    parser.add_argument("--graph-loss-weight", type=float, default=None)
    parser.add_argument("--lambda-graph", type=float, default=1.0)
    parser.add_argument("--lambda-view", type=float, default=0.2)
    parser.add_argument("--lambda-recon", type=float, default=0.0)
    parser.add_argument("--lambda-reg", type=float, default=0.0)
    parser.add_argument("--graph-margin", type=float, default=0.2)
    parser.add_argument("--max-graph-triplets", type=int, default=None)
    parser.add_argument("--graph-positive-weight", type=float, default=1.0)
    parser.add_argument("--use-graph-confidence", action="store_true")
    parser.add_argument("--graph-confidence-min", type=float, default=0.0)
    parser.add_argument("--graph-confidence-temperature", type=float, default=1.0)
    parser.add_argument("--hub-penalty-strength", type=float, default=0.25)
    parser.add_argument("--drop-low-confidence-edges", action="store_true")
    parser.add_argument("--two-hop-positive-weight", type=float, default=0.35)
    parser.add_argument("--max-positive-pairs", type=int, default=None)
    parser.add_argument("--use-two-hop-positives", action="store_true")
    parser.add_argument("--num-hard-negatives", type=int, default=8)
    parser.add_argument("--hard-negative-source", default="mixed", choices=["notes", "metadata", "embedding", "mixed"])
    parser.add_argument("--false-negative-hop-exclusion", type=int, default=1)
    parser.add_argument("--embedding-negative-refresh-epochs", type=int, default=1)
    parser.add_argument("--max-hard-negative-pairs", type=int, default=1024)
    parser.add_argument("--hard-negative-max-note-overlap", type=float, default=None)
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--publish-stable-multiview", action="store_true")
    parser.add_argument("--publish-stable-export", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(remaining)
    apply_training_mode_defaults(args, remaining)
    if args.graph_loss_weight is not None:
        args.lambda_graph = args.graph_loss_weight
    return args


def apply_training_mode_defaults(args: argparse.Namespace, raw_args: list[str]) -> None:
    """Apply production-mode defaults without overriding explicit CLI choices."""

    defaults = TRAINING_MODE_DEFAULTS.get(str(args.training_mode))
    if not defaults:
        return
    provided = {
        item.split("=", 1)[0]
        for item in raw_args
        if item.startswith("--")
    }
    for key, value in defaults.items():
        flag = "--" + key.replace("_", "-")
        if flag in provided:
            continue
        setattr(args, key, value)


def load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(text) or {}
    else:
        payload = json.loads(text)
    return {str(key).replace("-", "_"): value for key, value in payload.items()}


def parse_ablations(value: str) -> list[str]:
    names = [item.strip() for item in str(value).split(",") if item.strip()]
    unknown = sorted(set(names).difference(ABLATIONS))
    if unknown:
        raise ValueError(f"Unknown ablation(s): {unknown}. Valid: {sorted(ABLATIONS)}")
    return names or ["all_views"]


def effective_views(requested: list[str], store: MultiviewTensorStore) -> list[str]:
    views: list[str] = []
    for view in requested:
        if view == "accord" and store.accord_dim <= 0:
            continue
        if view == "metadata" and not store.metadata_fields:
            continue
        if view == "graph" and store.graph_dim <= 0:
            continue
        views.append(view)
    if len(views) < 1:
        views = ["note"]
    return views


def variant_scorer_name(ablation_name: str) -> str:
    if ablation_name in {
        "graph_pos_only_main",
        "conservative_hard_negative_retry",
        "graph_confidence_weighted",
        "graph_confidence_pruned",
    }:
        return ablation_name
    if ablation_name == "graph_pos_mixed_hard":
        return "graph_supervised_multiview"
    if ablation_name.startswith("graph_pos_"):
        return f"graph_supervised_{ablation_name}"
    return f"multiview_{ablation_name}"


def metric_display_columns(frame: pd.DataFrame) -> list[str]:
    preferred = [
        "scorer",
        "active_views",
        "hit_at_1",
        "hit_at_5",
        "hit_at_10",
        "recall_at_5",
        "recall_at_10",
        "recall_at_50",
        "mrr",
        "ndcg_at_10",
        "median_rank",
    ]
    return [column for column in preferred if column in frame.columns]


def perfume_label(row: pd.Series) -> str:
    brand = str(row.get("brand", "")).strip()
    name = str(row.get("perfume_name", row.get("name", ""))).strip()
    return f"{brand} - {name}".strip(" -")


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
