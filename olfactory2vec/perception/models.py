"""Embedding model candidates for the perception research pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from torch import nn

from olfactory2vec.entities import EntityVocabulary
from olfactory2vec.config import DEFAULT_EMBEDDINGS_DIR
from olfactory2vec.perception.features import FeatureBlock, combine_blocks


@dataclass
class ModelArtifact:
    """Dense embeddings plus optional training details."""

    name: str
    perfume_embeddings: np.ndarray
    note_embeddings: np.ndarray
    accord_embeddings: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_path: Path | None = None


def build_candidate_embeddings(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    blocks: dict[str, FeatureBlock],
    train_edges: pd.DataFrame,
    train_positives: pd.DataFrame | None,
    train_negatives: pd.DataFrame | None,
    config: dict[str, Any],
    run_dir: str | Path,
) -> dict[str, ModelArtifact]:
    """Train/build all configured candidate embeddings."""

    model_config = config.get("models", {})
    dimension = int(model_config.get("dimension", config.get("dimension", 128)))
    seed = int(config.get("seed", 42))
    candidates = model_config.get(
        "candidates",
        [
            "note_bag",
            "weighted_notes",
            "accords",
            "text_tfidf",
            "current_olfactory2vec",
            "graph_svd",
            "hybrid_feature_svd",
            "contrastive_hybrid",
            "metric_contrastive",
            "metric_triplet",
            "metric_ntxent",
            "metric_ranking",
            "metric_bpr",
            "metric_multi_similarity",
            "metric_circle",
            "metric_proxy_anchor",
            "metric_sampled_softmax",
        ],
    )
    artifacts: dict[str, ModelArtifact] = {}

    for name in candidates:
        normalized = str(name).lower()
        if normalized == "note_bag":
            artifacts["note_bag"] = build_matrix_artifact(
                "note_bag", df, vocab, blocks["note_bag"].matrix, dimension, seed
            )
        elif normalized in {"weighted_notes", "notes_weighted"}:
            artifacts["weighted_notes"] = build_matrix_artifact(
                "weighted_notes", df, vocab, blocks["weighted_notes"].matrix, dimension, seed
            )
        elif normalized in {"accord", "accords"}:
            artifacts["accords"] = build_matrix_artifact(
                "accords", df, vocab, blocks["accords"].matrix, dimension, seed
            )
        elif normalized in {"text", "text_tfidf", "tfidf"}:
            artifacts["text_tfidf"] = build_matrix_artifact(
                "text_tfidf", df, vocab, blocks["text"].matrix, dimension, seed
            )
        elif normalized in {"current", "current_olfactory2vec", "current_model"}:
            artifacts["current_olfactory2vec"] = build_current_export_artifact(
                df=df,
                vocab=vocab,
                fallback_matrix=blocks["weighted_notes"].matrix,
                dimension=dimension,
                seed=seed,
                embeddings_dir=Path(model_config.get("current_embeddings_dir", DEFAULT_EMBEDDINGS_DIR)),
            )
        elif normalized in {"graph", "graph_svd", "node2vec", "deepwalk"}:
            artifacts["graph_svd"] = build_graph_svd_artifact(
                df=df,
                vocab=vocab,
                train_edges=train_edges,
                fallback_matrix=blocks["weighted_notes"].matrix,
                dimension=dimension,
                seed=seed,
                walk_window=int(model_config.get("walk_window", 3)),
            )
        elif normalized in {"hybrid", "hybrid_feature_svd", "full_hybrid"}:
            matrix = combine_blocks(
                blocks,
                ["weighted_notes", "accords", "text", "metadata"] if "metadata" in blocks else ["weighted_notes", "accords", "text"],
                weights=model_config.get("feature_weights", {}),
            )
            if "graph_svd" in artifacts:
                matrix = _append_dense_block(matrix, artifacts["graph_svd"].perfume_embeddings, weight=1.0)
            artifacts["hybrid_feature_svd"] = build_matrix_artifact(
                "hybrid_feature_svd", df, vocab, matrix, dimension, seed
            )
        elif normalized in {"contrastive", "contrastive_hybrid"}:
            matrix = combine_blocks(
                blocks,
                ["weighted_notes", "accords", "text", "metadata"] if "metadata" in blocks else ["weighted_notes", "accords", "text"],
                weights=model_config.get("feature_weights", {}),
            )
            if "graph_svd" in artifacts:
                matrix = _append_dense_block(matrix, artifacts["graph_svd"].perfume_embeddings, weight=1.0)
            artifacts["contrastive_hybrid"] = train_contrastive_hybrid_artifact(
                df=df,
                vocab=vocab,
                feature_matrix=matrix,
                train_edges=train_edges,
                dimension=dimension,
                seed=seed,
                config=config.get("training", {}),
                run_dir=Path(run_dir),
            )
        elif normalized in {
            "metric_contrastive",
            "metric_triplet",
            "metric_supcon",
            "metric_ntxent",
            "metric_ntxent_direct",
            "metric_ntxent_random_walk",
            "metric_ranking",
            "metric_bpr",
            "metric_multi_similarity",
            "metric_circle",
            "metric_proxy_anchor",
            "metric_sampled_softmax",
            "learned_hybrid_contrastive",
        }:
            from olfactory2vec.perception.metric_learning import train_metric_hybrid_artifact

            loss_map = {
                "metric_contrastive": "contrastive",
                "learned_hybrid_contrastive": "contrastive",
                "metric_triplet": "triplet",
                "metric_supcon": "supcon",
                "metric_ntxent": "ntxent",
                "metric_ntxent_direct": "ntxent",
                "metric_ntxent_random_walk": "ntxent",
                "metric_ranking": "ranking",
                "metric_bpr": "bpr",
                "metric_multi_similarity": "multi_similarity",
                "metric_circle": "circle",
                "metric_proxy_anchor": "proxy_anchor",
                "metric_sampled_softmax": "sampled_softmax",
            }
            artifact_name = "metric_contrastive" if normalized == "learned_hybrid_contrastive" else normalized
            graph_embeddings = artifacts.get("graph_svd").perfume_embeddings if "graph_svd" in artifacts else None
            positives_for_variant = train_positives if train_positives is not None else pd.DataFrame()
            if normalized.endswith("_direct") and not positives_for_variant.empty:
                evidence = positives_for_variant.get(
                    "evidence_source",
                    pd.Series("", index=positives_for_variant.index),
                ).astype(str)
                positives_for_variant = positives_for_variant.loc[
                    ~evidence.str.contains("random_walk", regex=False)
                ].copy()
            artifacts[artifact_name] = train_metric_hybrid_artifact(
                name=artifact_name,
                loss_name=loss_map[normalized],
                df=df,
                vocab=vocab,
                blocks=blocks,
                positives=positives_for_variant,
                negatives=train_negatives if train_negatives is not None else pd.DataFrame(),
                graph_embeddings=graph_embeddings,
                dimension=dimension,
                seed=seed,
                config=config.get("metric_training", config.get("training", {})),
                run_dir=Path(run_dir),
            )
        else:
            raise ValueError(f"Unknown perception model candidate: {name}")
    return artifacts


def build_current_export_artifact(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    fallback_matrix: sp.spmatrix,
    dimension: int,
    seed: int,
    embeddings_dir: Path,
) -> ModelArtifact:
    """Load the stable existing export as a baseline, aligned by perfume_id."""

    fallback, fallback_metrics = reduce_feature_matrix(fallback_matrix, dimension=dimension, seed=seed)
    embeddings_path = embeddings_dir / "perfume_embeddings.npy"
    metadata_path = embeddings_dir / "perfume_metadata.csv"
    if not embeddings_path.exists() or not metadata_path.exists():
        note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, fallback)
        return ModelArtifact(
            name="current_olfactory2vec",
            perfume_embeddings=fallback,
            note_embeddings=note_embeddings,
            accord_embeddings=accord_embeddings,
            metrics={"skipped": True, "reason": f"missing stable export in {embeddings_dir}", **fallback_metrics},
        )

    current_embeddings = np.load(embeddings_path).astype(np.float32)
    current_metadata = pd.read_csv(metadata_path)
    current_ids = current_metadata.get("perfume_id", pd.Series([], dtype=object)).astype(str)
    id_to_row = {perfume_id: idx for idx, perfume_id in enumerate(current_ids)}
    aligned = np.zeros((len(df), current_embeddings.shape[1]), dtype=np.float32)
    matched = 0
    for idx, perfume_id in enumerate(df.get("perfume_id", pd.Series("", index=df.index)).astype(str)):
        source_idx = id_to_row.get(perfume_id)
        if source_idx is None:
            continue
        aligned[idx] = current_embeddings[source_idx]
        matched += 1

    aligned = _fit_dense_dimension(aligned, dimension)
    missing = np.linalg.norm(aligned, axis=1) <= 1e-12
    if missing.any():
        aligned[missing] = fallback[missing]
    aligned = l2_normalize(aligned)
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, aligned)
    return ModelArtifact(
        name="current_olfactory2vec",
        perfume_embeddings=aligned,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={
            "source": "stable_export_alignment",
            "embeddings_dir": str(embeddings_dir),
            "matched_perfumes": int(matched),
            "fallback_perfumes": int(missing.sum()),
            "original_dim": int(current_embeddings.shape[1]),
            "embedding_dim": int(dimension),
        },
    )


def build_matrix_artifact(
    name: str,
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    matrix: sp.spmatrix,
    dimension: int,
    seed: int,
) -> ModelArtifact:
    """Reduce a sparse feature matrix into dense perfume and entity embeddings."""

    embeddings, reducer_metrics = reduce_feature_matrix(matrix, dimension=dimension, seed=seed)
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, embeddings)
    return ModelArtifact(
        name=name,
        perfume_embeddings=embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={"source": "feature_svd", **reducer_metrics},
    )


def build_graph_svd_artifact(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    train_edges: pd.DataFrame,
    fallback_matrix: sp.spmatrix,
    dimension: int,
    seed: int,
    walk_window: int = 3,
) -> ModelArtifact:
    """Build directed DeepWalk-style spectral embeddings from train edges."""

    num_nodes = len(df)
    if train_edges.empty:
        fallback, fallback_metrics = reduce_feature_matrix(fallback_matrix, dimension=dimension, seed=seed)
        note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, fallback)
        return ModelArtifact(
            name="graph_svd",
            perfume_embeddings=fallback,
            note_embeddings=note_embeddings,
            accord_embeddings=accord_embeddings,
            metrics={"source": "graph_svd", "skipped": True, "reason": "no_train_edges", **fallback_metrics},
        )

    rows = train_edges["source_idx"].astype(int).to_numpy()
    cols = train_edges["target_idx"].astype(int).to_numpy()
    weights = train_edges.get("edge_weight", pd.Series(1.0, index=train_edges.index)).astype(float).to_numpy()
    adjacency = sp.csr_matrix((weights, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32)
    transition = _row_normalize(adjacency)
    context = transition.copy()
    power = transition.copy()
    for _ in range(2, max(1, int(walk_window)) + 1):
        power = power @ transition
        context = context + power
    embeddings, reducer_metrics = reduce_feature_matrix(context, dimension=dimension, seed=seed)

    zero_rows = np.linalg.norm(embeddings, axis=1) <= 1e-12
    zero_count = int(zero_rows.sum())
    if zero_count:
        fallback, _ = reduce_feature_matrix(fallback_matrix, dimension=dimension, seed=seed + 17)
        embeddings[zero_rows] = fallback[zero_rows]
        embeddings = l2_normalize(embeddings)

    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, embeddings)
    return ModelArtifact(
        name="graph_svd",
        perfume_embeddings=embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={
            "source": "directed_graph_svd",
            "train_edges": int(len(train_edges)),
            "walk_window": int(walk_window),
            "zero_rows_filled_from_notes": zero_count,
            **reducer_metrics,
        },
    )


def train_contrastive_hybrid_artifact(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    feature_matrix: sp.spmatrix,
    train_edges: pd.DataFrame,
    dimension: int,
    seed: int,
    config: dict[str, Any],
    run_dir: Path,
) -> ModelArtifact:
    """Train a compact neural projector with positive and sampled negative pairs."""

    init_embeddings, reducer_metrics = reduce_feature_matrix(
        feature_matrix,
        dimension=max(dimension, int(config.get("input_dim", min(256, max(dimension, 64))))),
        seed=seed,
    )
    input_dim = init_embeddings.shape[1]
    positive_threshold = float(config.get("positive_threshold", 0.5))
    positives = train_edges.loc[train_edges["wilson_score"] >= positive_threshold].copy()
    if positives.empty:
        positives = train_edges.copy()
    if positives.empty:
        note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, init_embeddings[:, :dimension])
        return ModelArtifact(
            name="contrastive_hybrid",
            perfume_embeddings=init_embeddings[:, :dimension],
            note_embeddings=note_embeddings,
            accord_embeddings=accord_embeddings,
            metrics={"skipped": True, "reason": "no_positive_train_edges", **reducer_metrics},
        )

    set_torch_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device") == "cuda" else "cpu")
    model = ContrastiveProjector(
        input_dim=input_dim,
        embedding_dim=dimension,
        hidden_dim=int(config.get("hidden_dim", max(128, dimension * 2))),
        dropout=float(config.get("dropout", 0.05)),
    ).to(device)
    features = torch.tensor(init_embeddings, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )

    rng = np.random.default_rng(seed)
    positive_pairs = positives[["source_idx", "target_idx", "edge_weight"]].to_numpy(dtype=np.float64)
    source_to_targets = _edge_target_lookup(train_edges)
    brand_candidates = _brand_candidate_lookup(df)
    batch_size = int(config.get("batch_size", 512))
    epochs = int(config.get("epochs", 12))
    temperature = float(config.get("temperature", 0.12))
    alignment_weight = float(config.get("alignment_weight", 0.02))
    init_target = torch.tensor(init_embeddings[:, :dimension], dtype=torch.float32, device=device)
    init_target = torch.nn.functional.normalize(init_target, dim=1)
    history: list[dict[str, float | int]] = []

    for epoch in range(epochs):
        order = rng.permutation(len(positive_pairs))
        losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch = positive_pairs[batch_indices]
            source_idx = batch[:, 0].astype(np.int64)
            target_idx = batch[:, 1].astype(np.int64)
            negative_idx = sample_negatives(
                source_idx=source_idx,
                num_items=len(df),
                known_targets=source_to_targets,
                brand_candidates=brand_candidates,
                rng=rng,
            )
            weights = torch.tensor(batch[:, 2], dtype=torch.float32, device=device)
            weights = weights / torch.clamp(weights.mean(), min=1e-6)

            source = model(features[torch.tensor(source_idx, dtype=torch.long, device=device)])
            positive = model(features[torch.tensor(target_idx, dtype=torch.long, device=device)])
            negative = model(features[torch.tensor(negative_idx, dtype=torch.long, device=device)])
            pos_sim = (source * positive).sum(dim=1) / temperature
            neg_sim = (source * negative).sum(dim=1) / temperature
            logits = torch.stack([pos_sim, neg_sim], dim=1)
            target = torch.zeros(len(batch), dtype=torch.long, device=device)
            loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            loss = (loss * weights).mean()
            if alignment_weight > 0:
                aligned = model(features[torch.tensor(source_idx, dtype=torch.long, device=device)])
                loss = loss + alignment_weight * torch.mean((aligned - init_target[torch.tensor(source_idx, dtype=torch.long, device=device)]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else 0.0})

    with torch.no_grad():
        embeddings = []
        for start in range(0, len(df), max(batch_size, 1024)):
            chunk = features[start : start + max(batch_size, 1024)]
            embeddings.append(model(chunk).detach().cpu().numpy())
    perfume_embeddings = l2_normalize(np.vstack(embeddings).astype(np.float32))
    note_embeddings, accord_embeddings = entity_embeddings_from_perfumes(df, vocab, perfume_embeddings)

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "contrastive_hybrid.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "embedding_dim": dimension,
            "config": config,
            "history": history,
        },
        checkpoint_path,
    )
    (checkpoint_dir / "contrastive_hybrid_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    return ModelArtifact(
        name="contrastive_hybrid",
        perfume_embeddings=perfume_embeddings,
        note_embeddings=note_embeddings,
        accord_embeddings=accord_embeddings,
        metrics={
            "source": "contrastive_projector",
            "positive_train_edges": int(len(positive_pairs)),
            "epochs": int(epochs),
            "final_loss": float(history[-1]["loss"]) if history else 0.0,
            **reducer_metrics,
        },
        checkpoint_path=checkpoint_path,
    )


class ContrastiveProjector(nn.Module):
    """Small projector from feature-derived input embeddings to retrieval space."""

    def __init__(self, input_dim: int, embedding_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(values), dim=1)


def reduce_feature_matrix(matrix: sp.spmatrix, dimension: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Return L2-normalized dense embeddings from a sparse matrix."""

    matrix = matrix.tocsr().astype(np.float32)
    if matrix.shape[0] == 0:
        return np.empty((0, dimension), dtype=np.float32), {"input_features": int(matrix.shape[1])}
    if matrix.shape[1] == 0 or matrix.nnz == 0:
        embeddings = deterministic_fallback_embeddings(matrix.shape[0], dimension, seed)
        return embeddings, {"input_features": int(matrix.shape[1]), "fallback": "deterministic"}

    target_dim = min(int(dimension), max(1, min(matrix.shape[0] - 1, matrix.shape[1] - 1)))
    if target_dim >= 1 and matrix.shape[1] > target_dim and matrix.shape[0] > 2:
        reducer = TruncatedSVD(n_components=target_dim, random_state=seed)
        dense = reducer.fit_transform(matrix).astype(np.float32)
        explained = float(np.sum(getattr(reducer, "explained_variance_ratio_", [0.0])))
    else:
        dense = matrix.toarray().astype(np.float32)
        explained = float("nan")
    if dense.shape[1] < dimension:
        dense = np.pad(dense, ((0, 0), (0, dimension - dense.shape[1])), mode="constant")
    elif dense.shape[1] > dimension:
        dense = dense[:, :dimension]
    dense = fill_zero_rows(dense, seed=seed)
    return l2_normalize(dense), {
        "input_features": int(matrix.shape[1]),
        "embedding_dim": int(dimension),
        "svd_dim": int(target_dim),
        "explained_variance_ratio": explained,
    }


def entity_embeddings_from_perfumes(
    df: pd.DataFrame,
    vocab: EntityVocabulary,
    perfume_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute note and accord embeddings by averaging containing perfumes."""

    dimension = perfume_embeddings.shape[1]
    global_mean = l2_normalize(perfume_embeddings.mean(axis=0, keepdims=True))[0]
    note_sum = np.zeros((len(vocab.id_to_note), dimension), dtype=np.float32)
    note_count = np.zeros(len(vocab.id_to_note), dtype=np.float32)
    accord_sum = np.zeros((len(vocab.id_to_accord), dimension), dtype=np.float32)
    accord_count = np.zeros(len(vocab.id_to_accord), dtype=np.float32)

    for row_idx, (_, row) in enumerate(df.iterrows()):
        row_embedding = perfume_embeddings[row_idx]
        seen_notes: set[int] = set()
        for column in ("top_notes", "heart_notes", "base_notes"):
            for note in row.get(column, []) or []:
                note_id = vocab.note_id(note)
                seen_notes.add(note_id)
        for note_id in seen_notes:
            note_sum[note_id] += row_embedding
            note_count[note_id] += 1.0
        for accord in row.get("accords", []) or []:
            accord_id = vocab.accord_id(accord)
            if accord_id is not None:
                accord_sum[accord_id] += row_embedding
                accord_count[accord_id] += 1.0

    note_embeddings = _average_or_global(note_sum, note_count, global_mean)
    accord_embeddings = _average_or_global(accord_sum, accord_count, global_mean)
    return note_embeddings, accord_embeddings


def sample_negatives(
    source_idx: np.ndarray,
    num_items: int,
    known_targets: dict[int, set[int]],
    brand_candidates: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample random and same-brand hard negatives while avoiding known positives."""

    negatives = np.empty_like(source_idx)
    for offset, source in enumerate(source_idx):
        source_int = int(source)
        blocked = known_targets.get(source_int, set()) | {source_int}
        candidate_pool = brand_candidates.get(source_int)
        candidate = -1
        if candidate_pool is not None and len(candidate_pool) > 1 and rng.random() < 0.65:
            for _ in range(20):
                sampled = int(candidate_pool[int(rng.integers(0, len(candidate_pool)))])
                if sampled not in blocked:
                    candidate = sampled
                    break
        if candidate < 0:
            for _ in range(100):
                sampled = int(rng.integers(0, num_items))
                if sampled not in blocked:
                    candidate = sampled
                    break
        negatives[offset] = candidate if candidate >= 0 else (source_int + 1) % num_items
    return negatives


def l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def fill_zero_rows(values: np.ndarray, seed: int) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1)
    zero = norms <= 1e-12
    if not zero.any():
        return values
    fallback = deterministic_fallback_embeddings(int(zero.sum()), values.shape[1], seed)
    values = values.copy()
    values[zero] = fallback
    return values


def deterministic_fallback_embeddings(rows: int, dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.0, size=(rows, dimension)).astype(np.float32)
    return l2_normalize(values)


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _average_or_global(sums: np.ndarray, counts: np.ndarray, global_mean: np.ndarray) -> np.ndarray:
    if sums.shape[0] == 0:
        return np.empty((0, global_mean.shape[0]), dtype=np.float32)
    output = sums / np.maximum(counts[:, None], 1.0)
    missing = counts <= 0
    if missing.any():
        output[missing] = global_mean
    return l2_normalize(output.astype(np.float32))


def _edge_target_lookup(edges: pd.DataFrame) -> dict[int, set[int]]:
    lookup: dict[int, set[int]] = {}
    for _, row in edges.iterrows():
        lookup.setdefault(int(row["source_idx"]), set()).add(int(row["target_idx"]))
    return lookup


def _brand_candidate_lookup(df: pd.DataFrame) -> dict[int, np.ndarray]:
    lookup: dict[int, np.ndarray] = {}
    brands = df.get("brand", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    for brand in pd.Series(brands).drop_duplicates():
        indices = np.flatnonzero(brands == brand)
        for idx in indices:
            lookup[int(idx)] = indices.astype(np.int64)
    return lookup


def _row_normalize(matrix: sp.csr_matrix) -> sp.csr_matrix:
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.divide(1.0, row_sums, out=np.zeros_like(row_sums, dtype=np.float32), where=row_sums > 0)
    return sp.diags(inv).tocsr() @ matrix


def _append_dense_block(matrix: sp.spmatrix, dense: np.ndarray, weight: float) -> sp.csr_matrix:
    dense_sparse = sp.csr_matrix(dense.astype(np.float32) * float(weight))
    return normalize(sp.hstack([matrix.tocsr(), dense_sparse], format="csr"), norm="l2", copy=False)


def _fit_dense_dimension(values: np.ndarray, dimension: int) -> np.ndarray:
    if values.shape[1] < dimension:
        return np.pad(values, ((0, 0), (0, dimension - values.shape[1])), mode="constant")
    if values.shape[1] > dimension:
        return values[:, :dimension]
    return values
