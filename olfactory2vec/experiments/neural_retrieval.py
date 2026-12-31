"""Metric learning from notes and optional accords, with a lexical reference.

The supervised input is the supplied training relation table. Catalog metadata
is known, as in the existing relationally inductive protocol; no graph view,
legacy embedding or held-out relation is an input to this module.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from olfactory2vec.preprocessing import parse_note_list


@dataclass(frozen=True)
class NeuralConfig:
    architecture: str = "linear"
    include_accords: bool = True
    accord_weight: float = 0.5
    dimension: int = 192
    hidden_dim: int = 256
    mixture: float = 0.5
    epochs: int = 8
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    dropout: float = 0.10
    temperature: float = 0.10
    preserve_weight: float = 0.05
    explicit_negative_weight: float = 2.0
    seed: int = 42
    threads: int = 2

    def __post_init__(self) -> None:
        if self.architecture not in {"linear", "mlp"}:
            raise ValueError("architecture must be linear or mlp")
        if not 0 <= self.mixture <= 1:
            raise ValueError("mixture must be in [0, 1]")
        if min(self.epochs, self.dimension, self.batch_size, self.threads) < 1:
            raise ValueError(
                "epochs, dimension, batch_size and threads must be positive"
            )
        if self.temperature <= 0 or self.explicit_negative_weight < 1:
            raise ValueError(
                "temperature must be positive and negative weight at least one"
            )


def note_records(
    catalog: pd.DataFrame, include_accords: bool = False, accord_weight: float = 0.5
) -> list[dict[str, float]]:
    """Treat a compound note such as 'green apple' as one feature."""

    records: list[dict[str, float]] = []
    for row in catalog.to_dict("records"):
        features: dict[str, float] = {}
        for layer in ("top", "heart", "base"):
            for note in sorted(set(parse_note_list(row.get(f"{layer}_notes")))):
                features[f"note::{note}"] = 1.0
                features[f"{layer}::{note}"] = 0.75
        if include_accords:
            for accord in sorted(set(parse_note_list(row.get("accords")))):
                features[f"accord::{accord}"] = float(accord_weight)
        records.append(features)
    return records


@dataclass
class LexicalFeatures:
    matrix: sparse.csr_matrix
    reduced: np.ndarray
    feature_names: list[str]
    idf: np.ndarray
    components: np.ndarray


def build_lexical_features(
    catalog: pd.DataFrame,
    dimension: int = 192,
    *,
    include_accords: bool = False,
    accord_weight: float = 0.5,
) -> LexicalFeatures:
    """Fit an unsupervised basis on the known catalog, with a fixed basis seed."""

    vectorizer = DictVectorizer(dtype=np.float32)
    counts = vectorizer.fit_transform(
        note_records(
            catalog, include_accords=include_accords, accord_weight=accord_weight
        )
    ).tocsr()
    if counts.shape[1] == 0:
        raise ValueError("The catalog has no usable note tokens")
    tfidf = TfidfTransformer(norm="l2", smooth_idf=True)
    matrix = tfidf.fit_transform(counts).astype(np.float32).tocsr()
    rank = min(int(dimension), max(1, min(matrix.shape) - 1))
    if min(matrix.shape) < 2:
        components = np.eye(matrix.shape[1], dtype=np.float32)[:rank]
        reduced = matrix @ components.T
    else:
        svd = TruncatedSVD(n_components=rank, n_iter=7, random_state=42)
        reduced = svd.fit_transform(matrix)
        components = svd.components_.astype(np.float32)
    return LexicalFeatures(
        matrix=matrix,
        reduced=normalize(np.asarray(reduced, dtype=np.float32)).astype(np.float32),
        feature_names=vectorizer.get_feature_names_out().tolist(),
        idf=np.asarray(tfidf.idf_, dtype=np.float32),
        components=components,
    )


class ResidualEncoder(nn.Module):
    """Start from the normalized note basis and learn a small correction."""

    def __init__(self, input_dim: int, config: NeuralConfig):
        super().__init__()
        if config.architecture == "linear":
            self.residual = nn.Sequential(
                nn.Dropout(config.dropout), nn.Linear(input_dim, input_dim, bias=False)
            )
        else:
            self.residual = nn.Sequential(
                nn.Linear(input_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, input_dim, bias=False),
            )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.normalize(values + self.residual(values), dim=1, eps=1e-8)


@dataclass
class TrainingRelations:
    group_codes: np.ndarray
    positive_weights: sparse.csr_matrix
    negative_mask: sparse.csr_matrix
    conflict_mask: sparse.csr_matrix
    anchors: np.ndarray
    positive_targets: dict[int, np.ndarray]
    positive_probabilities: dict[int, np.ndarray]
    negative_targets: dict[int, np.ndarray]
    positive_relation_count: int
    negative_relation_count: int


def build_training_relations(
    catalog: pd.DataFrame, train: pd.DataFrame
) -> TrainingRelations:
    """Group aliases; retain direct labels, including the reverse of positives.

    A symmetric cosine cannot represent directional judgments independently.
    Known positive groups are never treated as negatives, even through aliases.
    Conflicting groups are discarded instead of resolving them using evaluation.
    """

    required = {"source_idx", "target_idx", "label_class"}
    if required.difference(train.columns):
        raise ValueError(
            f"Missing training columns: {sorted(required.difference(train.columns))}"
        )
    identity = (
        catalog.get("identity_group_id", catalog["perfume_id"]).astype(str).to_numpy()
    )
    _, groups = np.unique(identity, return_inverse=True)
    members: dict[int, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(int(group), []).append(index)
    positive: dict[tuple[int, int], float] = {}
    negative: set[tuple[int, int]] = set()
    for row in train.itertuples(index=False):
        source, target = int(row.source_idx), int(row.target_idx)
        if not (0 <= source < len(catalog) and 0 <= target < len(catalog)):
            raise ValueError("Training relation index is outside the catalog")
        left, right = sorted((int(groups[source]), int(groups[target])))
        if left == right:
            continue
        key = (left, right)
        if row.label_class == "positive":
            raw_weight = float(getattr(row, "edge_weight", 1.0))
            if not np.isfinite(raw_weight) or raw_weight <= 0:
                raise ValueError("Positive relation weight must be finite and positive")
            positive[key] = max(positive.get(key, 0), raw_weight)
        elif row.label_class == "negative":
            negative.add(key)
    conflicts = set(positive).intersection(negative)
    positive = {key: weight for key, weight in positive.items() if key not in conflicts}
    negative.difference_update(conflicts)
    if not positive:
        raise ValueError("No usable positive training relations")
    n_groups = len(members)
    rows, cols, values = [], [], []
    for (left, right), weight in sorted(positive.items()):
        rows.extend((left, right))
        cols.extend((right, left))
        values.extend((weight, weight))
    positive_matrix = sparse.csr_matrix(
        (values, (rows, cols)), shape=(n_groups, n_groups)
    )
    rows, cols = [], []
    for left, right in sorted(negative):
        rows.extend((left, right))
        cols.extend((right, left))
    negative_matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_groups, n_groups)
    )
    rows, cols = [], []
    for left, right in sorted(conflicts):
        rows.extend((left, right))
        cols.extend((right, left))
    conflict_matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_groups, n_groups)
    )
    targets: dict[int, np.ndarray] = {}
    probabilities: dict[int, np.ndarray] = {}
    negatives: dict[int, np.ndarray] = {}
    # One catalog representative per identity prevents duplicated aliases from
    # receiving more training probability. All aliases are covered by masks.
    for group in np.flatnonzero(np.diff(positive_matrix.indptr)):
        anchor = int(members[int(group)][0])
        row = positive_matrix.getrow(int(group))
        targets[anchor] = np.asarray(
            [members[int(g)][0] for g in row.indices], dtype=np.int64
        )
        probabilities[anchor] = row.data / row.data.sum()
        negatives[anchor] = np.asarray(
            [members[int(g)][0] for g in negative_matrix.getrow(int(group)).indices],
            dtype=np.int64,
        )
    return TrainingRelations(
        groups,
        positive_matrix,
        negative_matrix,
        conflict_matrix,
        np.asarray(sorted(targets), dtype=np.int64),
        targets,
        probabilities,
        negatives,
        len(positive),
        len(negative),
    )


def batch_relation_masks(
    relations: TrainingRelations, anchors: np.ndarray, candidates: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = relations.group_codes[anchors]
    target = relations.group_codes[candidates]
    positive = (
        relations.positive_weights[source][:, target].toarray().astype(np.float32)
    )
    negative = relations.negative_mask[source][:, target].toarray().astype(bool)
    valid = source[:, None] != target[None, :]
    valid &= ~relations.conflict_mask[source][:, target].toarray().astype(bool)
    return positive, negative, valid


def supervised_contrastive_loss(
    scores: torch.Tensor,
    positive_weights: torch.Tensor,
    negative_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    config: NeuralConfig,
) -> torch.Tensor:
    """Average over all known positives; upweight retained explicit negatives."""

    logits = scores / config.temperature
    logits = logits + negative_mask.to(logits.dtype) * np.log(
        config.explicit_negative_weight
    )
    logits = logits.masked_fill(~valid_mask, -1e9)
    weights = positive_weights / positive_weights.sum(dim=1, keepdim=True).clamp_min(
        1e-8
    )
    return -(weights * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


@dataclass
class NeuralRetrievalModel:
    config: NeuralConfig
    features: LexicalFeatures
    encoder: ResidualEncoder
    embeddings: np.ndarray
    perfume_ids: list[str]
    history: pd.DataFrame
    training_counts: dict[str, int]

    def score(self, source_index: int) -> np.ndarray:
        lexical = (
            (self.features.matrix @ self.features.matrix[int(source_index)].T)
            .toarray()
            .ravel()
        )
        learned = self.embeddings @ self.embeddings[int(source_index)]
        return (1 - self.config.mixture) * lexical + self.config.mixture * learned

    def save(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2) + "\n"
        )
        (target / "vocabulary.json").write_text(
            json.dumps(self.features.feature_names, ensure_ascii=False)
        )
        (target / "perfume_ids.json").write_text(json.dumps(self.perfume_ids))
        (target / "training_counts.json").write_text(
            json.dumps(self.training_counts, indent=2) + "\n"
        )
        sparse.save_npz(target / "lexical_features.npz", self.features.matrix)
        np.save(target / "idf.npy", self.features.idf)
        np.save(target / "components.npy", self.features.components)
        np.save(target / "reduced_features.npy", self.features.reduced)
        np.save(target / "embeddings.npy", self.embeddings)
        torch.save(self.encoder.state_dict(), target / "weights.pt")
        self.history.to_csv(target / "history.csv", index=False)

    @classmethod
    def load(cls, directory: str | Path) -> NeuralRetrievalModel:
        target = Path(directory)
        config = NeuralConfig(**json.loads((target / "config.json").read_text()))
        features = LexicalFeatures(
            sparse.load_npz(target / "lexical_features.npz").tocsr(),
            np.load(target / "reduced_features.npy"),
            json.loads((target / "vocabulary.json").read_text()),
            np.load(target / "idf.npy"),
            np.load(target / "components.npy"),
        )
        encoder = ResidualEncoder(features.reduced.shape[1], config)
        encoder.load_state_dict(
            torch.load(target / "weights.pt", map_location="cpu", weights_only=True)
        )
        encoder.eval()
        with torch.no_grad():
            rebuilt = encoder(torch.from_numpy(features.reduced)).numpy()
        stored = np.load(target / "embeddings.npy")
        if not np.allclose(rebuilt, stored, rtol=1e-5, atol=1e-6):
            raise ValueError("Saved embeddings do not match the reconstructed encoder")
        return cls(
            config,
            features,
            encoder,
            stored,
            json.loads((target / "perfume_ids.json").read_text()),
            pd.read_csv(target / "history.csv"),
            json.loads((target / "training_counts.json").read_text()),
        )


@dataclass
class NeuralSeedEnsemble:
    """The arithmetic mean of fixed-seed scores, with no seed selection."""

    models: list[NeuralRetrievalModel]
    embeddings: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("An ensemble needs at least one model")
        reference = asdict(self.models[0].config)
        reference.pop("seed")
        for model in self.models:
            config = asdict(model.config)
            config.pop("seed")
            if config != reference or model.perfume_ids != self.models[0].perfume_ids:
                raise ValueError(
                    "Seed ensemble members must share the configuration and catalog"
                )
        # Each block is already normalized. Concatenation / sqrt(n) reproduces
        # the average cosine exactly, rather than changing it through a renorm.
        self.embeddings = np.concatenate(
            [model.embeddings for model in self.models], axis=1
        )
        self.embeddings /= np.sqrt(len(self.models))

    def score(self, source_index: int) -> np.ndarray:
        reference = self.models[0]
        lexical = (
            (reference.features.matrix @ reference.features.matrix[int(source_index)].T)
            .toarray()
            .ravel()
        )
        learned = self.embeddings @ self.embeddings[int(source_index)]
        return (
            1 - reference.config.mixture
        ) * lexical + reference.config.mixture * learned

    def save(self, directory: str | Path, member_paths: list[Path]) -> None:
        target = Path(directory)
        if len(member_paths) != len(self.models):
            raise ValueError("Each model needs a saved member path")
        target.mkdir(parents=True, exist_ok=True)
        payload = {
            "aggregation": "arithmetic_mean_of_seed_scores",
            "seeds": [model.config.seed for model in self.models],
            "member_paths": [os.path.relpath(path, target) for path in member_paths],
        }
        (target / "ensemble.json").write_text(json.dumps(payload, indent=2) + "\n")
        np.save(target / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, directory: str | Path) -> NeuralSeedEnsemble:
        target = Path(directory)
        payload = json.loads((target / "ensemble.json").read_text())
        return cls(
            [
                NeuralRetrievalModel.load(target / path)
                for path in payload["member_paths"]
            ]
        )


def fit_neural_model(
    catalog: pd.DataFrame,
    train: pd.DataFrame,
    config: NeuralConfig | Mapping,
    *,
    features: LexicalFeatures | None = None,
) -> NeuralRetrievalModel:
    """Fit one fixed configuration; there is deliberately no validation input."""

    config = config if isinstance(config, NeuralConfig) else NeuralConfig(**config)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    with threadpool_limits(limits=config.threads):
        features = features or build_lexical_features(
            catalog,
            config.dimension,
            include_accords=config.include_accords,
            accord_weight=config.accord_weight,
        )
        relations = build_training_relations(catalog, train)
        encoder = ResidualEncoder(features.reduced.shape[1], config)
        dense = torch.from_numpy(features.reduced)
        optimizer = torch.optim.AdamW(
            encoder.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        steps = max(
            1, int(np.ceil(2 * relations.positive_relation_count / config.batch_size))
        )
        history = []
        for epoch in range(1, config.epochs + 1):
            encoder.train()
            losses, corrections, observed_negatives = [], [], 0
            for _ in range(steps):
                anchors = rng.choice(
                    relations.anchors, size=config.batch_size, replace=True
                )
                targets = [
                    rng.choice(
                        relations.positive_targets[int(a)],
                        p=relations.positive_probabilities[int(a)],
                    )
                    for a in anchors
                ]
                explicit = [
                    rng.choice(relations.negative_targets[int(a)])
                    for a in anchors
                    if len(relations.negative_targets[int(a)])
                ]
                candidates = np.unique(np.asarray(targets + explicit, dtype=np.int64))
                positive, negative, valid = batch_relation_masks(
                    relations, anchors, candidates
                )
                observed_negatives += int(negative.sum())
                source_embeddings = encoder(dense[anchors])
                target_embeddings = encoder(dense[candidates])
                learned_scores = source_embeddings @ target_embeddings.T
                lexical_scores = torch.from_numpy(
                    (features.matrix[anchors] @ features.matrix[candidates].T).toarray()
                )
                scores = (
                    1 - config.mixture
                ) * lexical_scores + config.mixture * learned_scores
                retrieval_loss = supervised_contrastive_loss(
                    scores,
                    torch.from_numpy(positive),
                    torch.from_numpy(negative),
                    torch.from_numpy(valid),
                    config,
                )
                preservation = (
                    1 - (source_embeddings * dense[anchors]).sum(dim=1)
                ).mean()
                loss = retrieval_loss + config.preserve_weight * preservation
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
                optimizer.step()
                losses.append(float(retrieval_loss.detach()))
                corrections.append(float(preservation.detach()))
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "lexical_correction": float(np.mean(corrections)),
                    "explicit_negative_comparisons": observed_negatives,
                }
            )
        encoder.eval()
        with torch.no_grad():
            embeddings = np.concatenate(
                [
                    encoder(dense[start : start + 2048]).numpy()
                    for start in range(0, len(catalog), 2048)
                ]
            )
    return NeuralRetrievalModel(
        config,
        features,
        encoder,
        embeddings,
        catalog["perfume_id"].astype(str).tolist(),
        pd.DataFrame(history),
        {
            "positive_groups": relations.positive_relation_count,
            "negative_groups": relations.negative_relation_count,
            "anchor_identities": len(relations.anchors),
        },
    )
