"""Learn fragrance embeddings from atomic note tokens and layer context.

DeepSets pools the four fields separately. A small Transformer instead shares
attention across the token sequence. Both retain a fixed lexical component in
the retrieval score and use only the supplied training relations as labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from olfactory2vec.preprocessing import parse_note_list
from olfactory2vec.experiments.neural_retrieval import (
    NeuralConfig,
    note_records,
    build_training_relations,
    batch_relation_masks,
    supervised_contrastive_loss,
)


@dataclass(frozen=True)
class TokenConfig:
    architecture: str = "deepsets"
    dimension: int = 64
    output_dim: int = 128
    heads: int = 4
    layers: int = 2
    max_length: int = 48
    dropout: float = 0.10
    mixture: float = 0.25
    epochs: int = 8
    batch_size: int = 64
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    temperature: float = 0.10
    explicit_negative_weight: float = 2.0
    seed: int = 42
    threads: int = 2

    def __post_init__(self):
        if self.architecture not in {"deepsets", "transformer"}:
            raise ValueError("architecture must be deepsets or transformer")
        if self.dimension % self.heads or self.max_length < 5:
            raise ValueError(
                "dimension must divide into heads; max_length must be at least 5"
            )
        if not 0 <= self.mixture <= 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Invalid mixture, epochs or batch_size")


@dataclass
class TokenInputs:
    ids: np.ndarray
    layer_ids: np.ndarray
    vocabulary: list[str]
    idf: np.ndarray
    lexical: sparse.csr_matrix
    lexical_vocabulary: list[str]
    lexical_idf: np.ndarray
    truncated_perfumes: int


def build_token_inputs(catalog: pd.DataFrame, max_length: int = 48) -> TokenInputs:
    """Keep compound names intact and allocate capacity to all four fields."""

    all_fields = []
    frequency: dict[str, int] = {}
    for row in catalog.to_dict("records"):
        fields = []
        for field in ("top_notes", "heart_notes", "base_notes", "accords"):
            namespace = "accord" if field == "accords" else "note"
            fields.append(
                sorted(
                    {f"{namespace}::{name}" for name in parse_note_list(row.get(field))}
                )
            )
        all_fields.append(fields)
        for token in set(token for field in fields for token in field):
            frequency[token] = frequency.get(token, 0) + 1
    vocabulary = ["[PAD]", "[CLS]"] + sorted(frequency)
    lookup = {token: index for index, token in enumerate(vocabulary)}
    idf = np.zeros(len(vocabulary), dtype=np.float32)
    for token, count in frequency.items():
        idf[lookup[token]] = np.log((len(catalog) + 1) / (count + 1)) + 1
    ids = np.zeros((len(catalog), max_length), dtype=np.int32)
    layer_ids = np.zeros_like(ids, dtype=np.int8)
    ids[:, 0] = 1
    layer_ids[:, 0] = 1
    capacities = [(max_length - 1) // 4] * 4
    for offset in range((max_length - 1) % 4):
        capacities[offset] += 1
    truncated = 0
    for row_index, fields in enumerate(all_fields):
        cursor = 1
        truncated += int(
            any(len(field) > capacity for field, capacity in zip(fields, capacities))
        )
        for layer_index, (field, capacity) in enumerate(
            zip(fields, capacities), start=2
        ):
            # IDF chooses the retained tokens if a published field is too long;
            # there is no position embedding or fabricated note concentration.
            retained = sorted(field, key=lambda token: (-idf[lookup[token]], token))[
                :capacity
            ]
            token_ids = [lookup[token] for token in retained]
            ids[row_index, cursor : cursor + len(token_ids)] = token_ids
            layer_ids[row_index, cursor : cursor + len(token_ids)] = layer_index
            cursor += len(token_ids)
    vectorizer = DictVectorizer(dtype=np.float32)
    counts = vectorizer.fit_transform(
        note_records(catalog, include_accords=True)
    ).tocsr()
    tfidf = TfidfTransformer(norm="l2")
    lexical = tfidf.fit_transform(counts).astype(np.float32).tocsr()
    return TokenInputs(
        ids,
        layer_ids,
        vocabulary,
        idf,
        lexical,
        vectorizer.get_feature_names_out().tolist(),
        np.asarray(tfidf.idf_, dtype=np.float32),
        truncated,
    )


class TokenEncoder(nn.Module):
    def __init__(self, vocabulary_size: int, idf: np.ndarray, config: TokenConfig):
        super().__init__()
        self.architecture = config.architecture
        self.tokens = nn.Embedding(vocabulary_size, config.dimension, padding_idx=0)
        self.register_buffer("idf", torch.from_numpy(idf.copy()))
        if config.architecture == "deepsets":
            self.token_map = nn.Sequential(
                nn.Linear(config.dimension, config.dimension, bias=False), nn.GELU()
            )
            self.projector = nn.Sequential(
                nn.Linear(4 * config.dimension, config.output_dim, bias=False),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.output_dim, config.output_dim, bias=False),
            )
        else:
            self.layer_embedding = nn.Embedding(6, config.dimension, padding_idx=0)
            block = nn.TransformerEncoderLayer(
                d_model=config.dimension,
                nhead=config.heads,
                dim_feedforward=2 * config.dimension,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                block, num_layers=config.layers, enable_nested_tensor=False
            )
            self.projector = nn.Sequential(
                nn.LayerNorm(2 * config.dimension),
                nn.Linear(2 * config.dimension, config.output_dim, bias=False),
            )

    def forward(self, ids: torch.Tensor, layers: torch.Tensor) -> torch.Tensor:
        values = self.tokens(ids)
        weights = self.idf[ids]
        if self.architecture == "deepsets":
            values = self.token_map(values)
            pooled = []
            for layer in (2, 3, 4, 5):
                selected = weights * layers.eq(layer)
                pooled.append(
                    (values * selected.unsqueeze(-1)).sum(dim=1)
                    / selected.sum(dim=1, keepdim=True).clamp_min(1e-8)
                )
            representation = torch.cat(pooled, dim=1)
        else:
            values = values + self.layer_embedding(layers)
            values = self.transformer(values, src_key_padding_mask=ids.eq(0))
            selected = weights * layers.ge(2)
            pooled = (values * selected.unsqueeze(-1)).sum(dim=1)
            pooled /= selected.sum(dim=1, keepdim=True).clamp_min(1e-8)
            representation = torch.cat((values[:, 0], pooled), dim=1)
        return F.normalize(self.projector(representation), dim=1, eps=1e-8)


def encode_catalog(encoder: TokenEncoder, inputs: TokenInputs) -> np.ndarray:
    encoder.eval()
    with torch.no_grad():
        return np.concatenate(
            [
                encoder(
                    torch.from_numpy(inputs.ids[start : start + 256]).long(),
                    torch.from_numpy(inputs.layer_ids[start : start + 256]).long(),
                ).numpy()
                for start in range(0, len(inputs.ids), 256)
            ]
        )


@dataclass
class TokenRetrievalModel:
    config: TokenConfig
    inputs: TokenInputs
    encoder: TokenEncoder
    embeddings: np.ndarray
    perfume_ids: list[str]
    history: pd.DataFrame
    training_counts: dict[str, int]

    def score(self, source_index: int) -> np.ndarray:
        lexical = (
            (self.inputs.lexical @ self.inputs.lexical[int(source_index)].T)
            .toarray()
            .ravel()
        )
        learned = self.embeddings @ self.embeddings[int(source_index)]
        return (1 - self.config.mixture) * lexical + self.config.mixture * learned

    def save(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        for name, value in {
            "config": asdict(self.config),
            "vocabulary": self.inputs.vocabulary,
            "perfume_ids": self.perfume_ids,
            "training_counts": self.training_counts,
            "lexical_vocabulary": self.inputs.lexical_vocabulary,
            "input_counts": {"truncated_perfumes": self.inputs.truncated_perfumes},
        }.items():
            (target / f"{name}.json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n"
            )
        for name, value in {
            "token_ids": self.inputs.ids,
            "layer_ids": self.inputs.layer_ids,
            "idf": self.inputs.idf,
            "lexical_idf": self.inputs.lexical_idf,
            "embeddings": self.embeddings,
        }.items():
            np.save(target / f"{name}.npy", value)
        sparse.save_npz(target / "lexical_features.npz", self.inputs.lexical)
        torch.save(self.encoder.state_dict(), target / "weights.pt")
        self.history.to_csv(target / "history.csv", index=False)

    @classmethod
    def load(
        cls, directory: str | Path, *, verify_embeddings: bool = True
    ) -> TokenRetrievalModel:
        target = Path(directory)
        config = TokenConfig(**json.loads((target / "config.json").read_text()))
        inputs = TokenInputs(
            np.load(target / "token_ids.npy"),
            np.load(target / "layer_ids.npy"),
            json.loads((target / "vocabulary.json").read_text()),
            np.load(target / "idf.npy"),
            sparse.load_npz(target / "lexical_features.npz").tocsr(),
            json.loads((target / "lexical_vocabulary.json").read_text()),
            np.load(target / "lexical_idf.npy"),
            json.loads((target / "input_counts.json").read_text())[
                "truncated_perfumes"
            ],
        )
        encoder = TokenEncoder(len(inputs.vocabulary), inputs.idf, config)
        encoder.load_state_dict(
            torch.load(target / "weights.pt", map_location="cpu", weights_only=True)
        )
        encoder.eval()
        embeddings = np.load(target / "embeddings.npy")
        if verify_embeddings and not np.allclose(
            encode_catalog(encoder, inputs), embeddings, rtol=1e-5, atol=1e-6
        ):
            raise ValueError(
                "Token embeddings do not match reconstructed model weights"
            )
        return cls(
            config,
            inputs,
            encoder,
            embeddings,
            json.loads((target / "perfume_ids.json").read_text()),
            pd.read_csv(target / "history.csv"),
            json.loads((target / "training_counts.json").read_text()),
        )


def fit_token_model(
    catalog: pd.DataFrame,
    train: pd.DataFrame,
    config: TokenConfig | dict,
    *,
    inputs: TokenInputs | None = None,
    progress=None,
) -> TokenRetrievalModel:
    """Fit a fixed epoch count with no validation data passed to training."""
    config = config if isinstance(config, TokenConfig) else TokenConfig(**config)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    with threadpool_limits(limits=config.threads):
        inputs = inputs or build_token_inputs(catalog, config.max_length)
        relations = build_training_relations(catalog, train)
        encoder = TokenEncoder(len(inputs.vocabulary), inputs.idf, config)
        all_ids = torch.from_numpy(inputs.ids).long()
        all_layers = torch.from_numpy(inputs.layer_ids).long()
        optimizer = torch.optim.AdamW(
            encoder.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        loss_config = NeuralConfig(
            temperature=config.temperature,
            explicit_negative_weight=config.explicit_negative_weight,
        )
        steps = max(
            1, int(np.ceil(2 * relations.positive_relation_count / config.batch_size))
        )
        history = []
        for epoch in range(1, config.epochs + 1):
            encoder.train()
            losses, observed_negatives = [], 0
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
                combined, inverse = np.unique(
                    np.concatenate((anchors, candidates)), return_inverse=True
                )
                encoded = encoder(all_ids[combined], all_layers[combined])
                source_embeddings = encoded[inverse[: len(anchors)]]
                target_embeddings = encoded[inverse[len(anchors) :]]
                learned = source_embeddings @ target_embeddings.T
                lexical = torch.from_numpy(
                    (inputs.lexical[anchors] @ inputs.lexical[candidates].T).toarray()
                )
                scores = (1 - config.mixture) * lexical + config.mixture * learned
                loss = supervised_contrastive_loss(
                    scores,
                    torch.from_numpy(positive),
                    torch.from_numpy(negative),
                    torch.from_numpy(valid),
                    loss_config,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "explicit_negative_comparisons": observed_negatives,
                }
            )
            if progress is not None:
                progress(epoch, history[-1]["loss"])
        embeddings = encode_catalog(encoder, inputs)
    return TokenRetrievalModel(
        config,
        inputs,
        encoder,
        embeddings,
        catalog.perfume_id.astype(str).tolist(),
        pd.DataFrame(history),
        {
            "positive_groups": relations.positive_relation_count,
            "negative_groups": relations.negative_relation_count,
            "anchor_identities": len(relations.anchors),
        },
    )
