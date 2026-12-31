"""Leakage-controlled training for the two fixed Scientific Reset v2 candidates."""

from __future__ import annotations

import os
import platform
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass
from itertools import cycle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from models.multiview.contrastive_loss import (
    graph_supervised_contrastive_loss,
    multiview_infonce_loss,
)
from models.multiview.dataset import (
    GraphContrastiveDataset,
    MultiviewTensorStore,
    PerfumeIndexDataset,
    build_multiview_tensor_store,
)
from models.multiview.multiview_encoder import MultiViewEncoder
from olfactory2vec.evaluation.scientific_reset_metrics import (
    EvaluationResult,
    RankingPolicy,
    evaluate_protocol,
    queries_from_relations,
)
from olfactory2vec.evaluation.scientific_reset_provenance import (
    attach_manifest_hash,
    sha256_file,
    sha256_json,
    write_json_atomic,
)
from olfactory2vec.evaluation.scientific_reset_runner import (
    ProtocolInputs,
    assert_protocol_configuration,
    load_validation_inputs,
)
from olfactory2vec.preprocessing import preprocess_perfumes


CANDIDATE_SYSTEMS = (
    "graph_free_note_accord",
    "graph_aware_note_accord_masked",
)


@dataclass(frozen=True)
class ScientificResetTrainingConfig:
    """Resolved, fixed training configuration for one candidate."""

    system: str
    active_views: tuple[str, ...]
    seed: int
    latent_dim: int
    hidden_dim: int
    note_embedding_dim: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    dropout: float
    temperature: float
    lambda_view: float
    lambda_graph: float
    max_notes_per_layer: int
    min_note_freq: int
    min_accord_freq: int
    graph_dim: int
    early_stopping_patience: int
    device: str


@dataclass
class CandidateTrainingResult:
    """Best checkpoint state, embeddings, and validation evidence."""

    config: ScientificResetTrainingConfig
    model_state_dict: dict[str, torch.Tensor]
    note_vocab: dict[str, int]
    accord_vocab: dict[str, int]
    embeddings: np.ndarray
    history: pd.DataFrame
    best_epoch: int
    evaluation: EvaluationResult
    graph_available: np.ndarray
    train_pairs: pd.DataFrame


def resolve_training_config(
    config: Mapping[str, Any],
    system: str,
) -> ScientificResetTrainingConfig:
    """Resolve shared parameters and reject undeclared candidate behavior."""

    if system not in CANDIDATE_SYSTEMS:
        raise ValueError(f"Unknown Scientific Reset candidate: {system}")
    models = config.get("models", {})
    shared = models.get("shared", {})
    candidate = models.get(system, {})
    active_views = tuple(str(view) for view in candidate.get("active_views", ()))
    expected_views = (
        ("note", "accord")
        if system == "graph_free_note_accord"
        else ("note", "accord", "graph")
    )
    if active_views != expected_views:
        raise ValueError(
            f"{system} must use exactly {list(expected_views)}, got {list(active_views)}"
        )
    device = str(shared.get("device", "cpu"))
    if device not in {"cpu", "cuda"}:
        raise ValueError("Training device must be 'cpu' or 'cuda'")
    return ScientificResetTrainingConfig(
        system=system,
        active_views=active_views,
        seed=int(config.get("seed", 42)),
        latent_dim=int(shared.get("latent_dim", 256)),
        hidden_dim=int(shared.get("hidden_dim", 256)),
        note_embedding_dim=int(shared.get("note_embedding_dim", 64)),
        batch_size=int(shared.get("batch_size", 512)),
        epochs=int(shared.get("epochs", 12)),
        learning_rate=float(shared.get("learning_rate", 1e-3)),
        weight_decay=float(shared.get("weight_decay", 1e-4)),
        dropout=float(shared.get("dropout", 0.05)),
        temperature=float(shared.get("temperature", 0.12)),
        lambda_view=float(shared.get("lambda_view", 0.20)),
        lambda_graph=float(shared.get("lambda_graph", 1.00)),
        max_notes_per_layer=int(shared.get("max_notes_per_layer", 12)),
        min_note_freq=int(shared.get("min_note_freq", 1)),
        min_accord_freq=int(shared.get("min_accord_freq", 1)),
        graph_dim=int(candidate.get("graph_dim", 0)),
        early_stopping_patience=int(shared.get("early_stopping_patience", 3)),
        device=device,
    )


def build_train_positive_pairs(train: pd.DataFrame, catalog_size: int) -> pd.DataFrame:
    """Build direct, train-only positive pairs without two-hop augmentation."""

    required = {"source_idx", "target_idx", "label_class"}
    missing = sorted(required.difference(train.columns))
    if missing:
        raise ValueError(f"Training relations are missing columns: {missing}")
    positives = train.loc[train["label_class"].eq("positive")].copy()
    if positives.empty:
        raise ValueError("Training split has no positive relation")
    positives["source_idx"] = pd.to_numeric(positives["source_idx"], errors="raise").astype(int)
    positives["positive_idx"] = pd.to_numeric(
        positives["target_idx"], errors="raise"
    ).astype(int)
    invalid = (
        (positives["source_idx"] < 0)
        | (positives["source_idx"] >= int(catalog_size))
        | (positives["positive_idx"] < 0)
        | (positives["positive_idx"] >= int(catalog_size))
    )
    if invalid.any():
        raise ValueError("Training positive pair index is outside the canonical catalog")
    positives = positives.loc[positives["source_idx"].ne(positives["positive_idx"])]
    if "edge_weight" in positives.columns:
        weights = pd.to_numeric(positives["edge_weight"], errors="coerce").fillna(1.0)
    else:
        weights = pd.Series(1.0, index=positives.index)
    positives["positive_weight"] = weights.astype(float).clip(lower=1e-6)
    pairs = (
        positives.groupby(["source_idx", "positive_idx"], as_index=False, sort=True)[
            "positive_weight"
        ]
        .max()
        .sort_values(["source_idx", "positive_idx"], kind="mergesort")
        .reset_index(drop=True)
    )
    pairs["negative_idx"] = -1
    if pairs.empty:
        raise ValueError("Training split has no valid non-self positive pair")
    return pairs


def train_candidate(
    inputs: ProtocolInputs,
    training_config: ScientificResetTrainingConfig,
    *,
    hit_k: Sequence[int] = (1, 5, 10),
    recall_k: Sequence[int] = (5, 10, 50),
    ndcg_k: Sequence[int] = (10,),
) -> CandidateTrainingResult:
    """Train one candidate using only catalog metadata and ``train.csv`` labels."""

    _set_deterministic_seed(training_config.seed)
    catalog = preprocess_perfumes(inputs.catalog.reset_index(drop=True))
    pairs = build_train_positive_pairs(inputs.train, len(catalog))
    graph_enabled = "graph" in training_config.active_views
    graph_edges = pairs.rename(columns={"positive_idx": "target_idx"})[
        ["source_idx", "target_idx", "positive_weight"]
    ].rename(columns={"positive_weight": "edge_weight"})
    store = build_multiview_tensor_store(
        catalog,
        train_edges=graph_edges if graph_enabled else None,
        max_notes_per_layer=training_config.max_notes_per_layer,
        min_note_freq=training_config.min_note_freq,
        min_accord_freq=training_config.min_accord_freq,
        metadata_columns=(),
        graph_dim=training_config.graph_dim,
        seed=training_config.seed,
        graph_missing_strategy="zero",
        include_graph_view=graph_enabled,
    )
    device = _resolve_device(training_config.device)
    model = MultiViewEncoder(
        active_views=list(training_config.active_views),
        note_vocab_size=store.note_vocab_size,
        accord_dim=store.accord_dim,
        metadata_fields=[],
        graph_dim=store.graph_dim,
        latent_dim=training_config.latent_dim,
        hidden_dim=training_config.hidden_dim,
        note_embedding_dim=training_config.note_embedding_dim,
        dropout=training_config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    view_generator = torch.Generator().manual_seed(training_config.seed)
    pair_generator = torch.Generator().manual_seed(training_config.seed + 1)
    view_loader = DataLoader(
        PerfumeIndexDataset(store.perfume_count),
        batch_size=training_config.batch_size,
        shuffle=True,
        generator=view_generator,
    )
    pair_loader = DataLoader(
        GraphContrastiveDataset(pairs),
        batch_size=training_config.batch_size,
        shuffle=True,
        generator=pair_generator,
    )
    pair_iterator = cycle(pair_loader)
    positive_lookup = _weighted_targets_by_source(pairs)
    graph_available_by_id = (
        {
            str(perfume_id): bool(store.graph_available[index])
            for index, perfume_id in enumerate(catalog["perfume_id"].astype(str))
        }
        if graph_enabled
        else None
    )
    queries = queries_from_relations(
        inputs.validation,
        inputs.train,
        graph_available_by_id=graph_available_by_id,
    )
    policy = RankingPolicy(
        protocol=inputs.protocol,
        exclude_self=True,
        filter_train_positives=inputs.protocol == "transductive_catalog",
    )

    history: list[dict[str, float | int]] = []
    best_metric = -float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_evaluation: EvaluationResult | None = None
    stale_epochs = 0
    for epoch in range(1, training_config.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        view_losses: list[float] = []
        supervised_losses: list[float] = []
        for indices in view_loader:
            indices = indices.to(device)
            anchor_idx, positive_idx, _, _ = next(pair_iterator)
            anchor_idx = anchor_idx.to(device)
            positive_idx = positive_idx.to(device)
            optimizer.zero_grad(set_to_none=True)

            view_batch = store.batch(indices, device)
            view_outputs = model(view_batch)
            availability = (
                {"graph": view_batch["graph_available"]} if graph_enabled else None
            )
            view_loss = multiview_infonce_loss(
                view_outputs,
                temperature=training_config.temperature,
                availability_masks=availability,
            )
            anchor_embeddings = model.encode_fused(store.batch(anchor_idx, device))
            positive_embeddings = model.encode_fused(store.batch(positive_idx, device))
            supervised_loss = graph_supervised_contrastive_loss(
                anchor_embeddings,
                positive_embeddings,
                anchor_idx,
                positive_idx,
                positive_targets=positive_lookup,
                weights=None,
                temperature=training_config.temperature,
            )
            loss = (
                training_config.lambda_view * view_loss
                + training_config.lambda_graph * supervised_loss
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss for {training_config.system} at epoch {epoch}"
                )
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
            view_losses.append(float(view_loss.detach().cpu()))
            supervised_losses.append(float(supervised_loss.detach().cpu()))

        embeddings = encode_store(
            model,
            store,
            device=device,
            batch_size=max(training_config.batch_size, 1024),
        )
        evaluation = evaluate_embedding_candidate(
            embeddings,
            catalog,
            queries,
            policy,
            training_config.system,
            hit_k=hit_k,
            recall_k=recall_k,
            ndcg_k=ndcg_k,
        )
        metric = float(evaluation.metrics.get("weighted_ndcg_at_10", 0.0))
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(epoch_losses)),
                "view_loss": float(np.mean(view_losses)),
                "supervised_loss": float(np.mean(supervised_losses)),
                "val_weighted_ndcg_at_10": metric,
                "val_ndcg_at_10": float(evaluation.metrics.get("ndcg_at_10", 0.0)),
                "val_hit_at_10": float(evaluation.metrics.get("hit_at_10", 0.0)),
                "val_mrr": float(evaluation.metrics.get("mrr", 0.0)),
            }
        )
        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_evaluation = evaluation
        else:
            stale_epochs += 1
            if (
                training_config.early_stopping_patience > 0
                and stale_epochs >= training_config.early_stopping_patience
            ):
                break

    if best_state is None or best_evaluation is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    best_embeddings = encode_store(
        model,
        store,
        device=device,
        batch_size=max(training_config.batch_size, 1024),
    )
    best_evaluation = evaluate_embedding_candidate(
        best_embeddings,
        catalog,
        queries,
        policy,
        training_config.system,
        hit_k=hit_k,
        recall_k=recall_k,
        ndcg_k=ndcg_k,
    )
    return CandidateTrainingResult(
        config=training_config,
        model_state_dict=best_state,
        note_vocab=store.note_vocab,
        accord_vocab=store.accord_vocab,
        embeddings=best_embeddings,
        history=pd.DataFrame(history),
        best_epoch=best_epoch,
        evaluation=best_evaluation,
        graph_available=store.graph_available.copy(),
        train_pairs=pairs,
    )


def evaluate_embedding_candidate(
    embeddings: np.ndarray,
    catalog: pd.DataFrame,
    queries,
    policy: RankingPolicy,
    scorer_name: str,
    *,
    hit_k: Sequence[int],
    recall_k: Sequence[int],
    ndcg_k: Sequence[int],
) -> EvaluationResult:
    """Evaluate a frozen embedding matrix through the canonical evaluator."""

    values = np.asarray(embeddings, dtype=np.float32)
    if values.shape[0] != len(catalog):
        raise ValueError("Candidate embedding rows do not align with catalog")
    index_by_id = {
        str(perfume_id): index
        for index, perfume_id in enumerate(catalog["perfume_id"].astype(str))
    }

    def score_provider(query_id: str) -> np.ndarray:
        return values @ values[index_by_id[str(query_id)]]

    return evaluate_protocol(
        queries,
        score_provider,
        catalog,
        policy,
        hit_k=hit_k,
        recall_k=recall_k,
        ndcg_k=ndcg_k,
        scorer_name=scorer_name,
    )


def encode_store(
    model: MultiViewEncoder,
    store: MultiviewTensorStore,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Encode the complete catalog in stable row order."""

    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, store.perfume_count, int(batch_size)):
            indices = torch.arange(
                start,
                min(start + int(batch_size), store.perfume_count),
                dtype=torch.long,
            )
            batch = store.batch(indices, device)
            chunks.append(model.encode_fused(batch).detach().cpu().numpy().astype(np.float32))
    values = np.vstack(chunks)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def run_candidate_validation(
    config_path: str | Path,
    protocol: str,
    system: str,
    *,
    protocol_root: str | Path | None = None,
    output_root: str | Path | None = None,
    stage: str = "validation",
) -> dict[str, Any]:
    """Train and atomically export one validation-only candidate run."""

    if stage != "validation":
        raise ValueError(
            "Candidate training is validation-only; the final test split remains locked."
        )
    configuration_file = Path(config_path)
    config = yaml.safe_load(configuration_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("protocol_version") != "scientific_reset_v2":
        raise ValueError("Training requires a Scientific Reset v2 configuration")
    training_config = resolve_training_config(config, system)
    paths = config.get("outputs", {})
    source_protocol_root = Path(protocol_root or paths["protocol_root"])
    destination_root = Path(output_root or paths["experiment_root"])
    destination = destination_root / protocol / system / "validation"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing candidate output: {destination}")
    inputs = load_validation_inputs(source_protocol_root / protocol)
    if inputs.protocol != protocol:
        raise ValueError("Requested protocol does not match the verified protocol package")
    assert_protocol_configuration(inputs.manifest, config)
    evaluation_config = config.get("evaluation", {})
    result = train_candidate(
        inputs,
        training_config,
        hit_k=evaluation_config.get("hit_k", (1, 5, 10)),
        recall_k=evaluation_config.get("recall_k", (5, 10, 50)),
        ndcg_k=evaluation_config.get("ndcg_k", (10,)),
    )
    manifest = _write_candidate_directory(
        destination=destination,
        result=result,
        inputs=inputs,
        config=config,
        config_path=configuration_file,
    )
    return {
        "protocol": protocol,
        "stage": "validation",
        "system": system,
        "output": str(destination),
        "development_only": bool(manifest["development_only"]),
        "eligible_for_selection": True,
        "best_epoch": result.best_epoch,
        "evaluated_queries": int(result.evaluation.metrics["evaluated_queries"]),
        "manifest_sha256": str(manifest["manifest_sha256"]),
    }


def _write_candidate_directory(
    *,
    destination: Path,
    result: CandidateTrainingResult,
    inputs: ProtocolInputs,
    config: Mapping[str, Any],
    config_path: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        np.save(temporary / "embeddings.npy", result.embeddings.astype(np.float32))
        result.history.to_csv(
            temporary / "history.csv", index=False, lineterminator="\n", float_format="%.17g"
        )
        result.evaluation.rows.to_csv(
            temporary / "queries.csv", index=False, lineterminator="\n", float_format="%.17g"
        )
        model_config = asdict(result.config)
        model_config["active_views"] = list(result.config.active_views)
        write_json_atomic(temporary / "model_config.json", model_config)
        checkpoint_payload = {
            "schema_version": "olfactory2vec_scientific_reset_checkpoint_v1",
            "system": result.config.system,
            "best_epoch": result.best_epoch,
            "model_state_dict": result.model_state_dict,
            "note_vocab": result.note_vocab,
            "accord_vocab": result.accord_vocab,
            "model_config": model_config,
            "validation_metrics": dict(result.evaluation.metrics),
            "protocol_manifest_sha256": str(inputs.manifest["manifest_sha256"]),
        }
        torch.save(checkpoint_payload, temporary / "checkpoint.pt")
        graph_available_count = int(result.graph_available.sum())
        coverage = {
            "catalog_rows": int(len(result.graph_available)),
            "graph_available_rows": graph_available_count,
            "graph_unavailable_rows": int(len(result.graph_available) - graph_available_count),
            "graph_available_fraction": float(
                graph_available_count / max(len(result.graph_available), 1)
            ),
        }
        metrics_payload = {
            "schema_version": "olfactory2vec_scientific_reset_metrics_v1",
            "protocol_version": str(config["protocol_version"]),
            "protocol": inputs.protocol,
            "stage": "validation",
            "system": {
                "name": result.config.system,
                "eligible_for_selection": True,
                "diagnostic_only": inputs.protocol == "transductive_catalog",
                "leakage_status": "train_only_proxy_supervision",
            },
            "best_epoch": result.best_epoch,
            "development_only": bool(inputs.manifest.get("development_only", True)),
            "metrics": dict(result.evaluation.metrics),
            "view_coverage": coverage,
            "limitations": list(config.get("limitations", [])),
        }
        write_json_atomic(temporary / "metrics.json", metrics_payload)
        output_files = [
            _file_record(temporary / name)
            for name in (
                "checkpoint.pt",
                "embeddings.npy",
                "history.csv",
                "metrics.json",
                "model_config.json",
                "queries.csv",
            )
        ]
        source_files = [
            Path(__file__),
            Path(__file__).resolve().parents[2] / "models/multiview/dataset.py",
            Path(__file__).resolve().parents[2] / "models/multiview/multiview_encoder.py",
            Path(__file__).resolve().parents[1]
            / "evaluation/scientific_reset_metrics.py",
        ]
        manifest = attach_manifest_hash(
            {
                "schema_version": "olfactory2vec_scientific_reset_training_manifest_v1",
                "protocol_version": str(config["protocol_version"]),
                "protocol": inputs.protocol,
                "stage": "validation",
                "test_split_read": False,
                "system": metrics_payload["system"],
                "best_epoch": result.best_epoch,
                "canonical": bool(inputs.manifest.get("canonical", False)),
                "development_only": bool(inputs.manifest.get("development_only", True)),
                "protocol_manifest_sha256": str(inputs.manifest["manifest_sha256"]),
                "configuration": {
                    "name": config_path.name,
                    "sha256": sha256_file(config_path),
                    "resolved_sha256": sha256_json(config),
                    "model": model_config,
                },
                "runtime": {
                    "python": platform.python_version(),
                    "implementation": platform.python_implementation(),
                    "torch": str(torch.__version__),
                    "device": result.config.device,
                },
                "source_files": [
                    {"name": path.name, "sha256": sha256_file(path)} for path in source_files
                ],
                "inputs": [dict(record) for record in inputs.verified_files],
                "training": {
                    "positive_pairs": int(len(result.train_pairs)),
                    "direct_train_relations_only": True,
                    "two_hop_positives": False,
                    "hard_negative_mining": False,
                    "metadata_model_inputs": False,
                    "view_coverage": coverage,
                },
                "metrics": dict(result.evaluation.metrics),
                "files": output_files,
                "stable_export_modified": False,
                "limitations": list(config.get("limitations", [])),
            }
        )
        write_json_atomic(temporary / "manifest.json", manifest)
        os.replace(temporary, destination)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _weighted_targets_by_source(pairs: pd.DataFrame) -> dict[int, dict[int, float]]:
    lookup: dict[int, dict[int, float]] = {}
    for row in pairs.itertuples(index=False):
        source = int(row.source_idx)
        target = int(row.positive_idx)
        weight = float(row.positive_weight)
        lookup.setdefault(source, {})[target] = max(
            weight, lookup.setdefault(source, {}).get(target, 0.0)
        )
    return lookup


def _resolve_device(configured: str) -> torch.device:
    if configured == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _set_deterministic_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _file_record(path: Path) -> dict[str, Any]:
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
