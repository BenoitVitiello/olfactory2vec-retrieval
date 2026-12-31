"""View-specific encoders for multi-view fragrance contrastive learning."""

from __future__ import annotations

import torch
from torch import nn

from models.multiview.dataset import MetadataField
from models.multiview.projection_heads import MLPProjectionHead


class NotePyramidEncoder(nn.Module):
    """Encode top/heart/base note IDs with learned note embeddings."""

    def __init__(
        self,
        note_vocab_size: int,
        note_embedding_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.05,
        layer_weights: tuple[float, float, float] = (1.0, 1.2, 1.4),
    ) -> None:
        super().__init__()
        self.note_embedding = nn.Embedding(int(note_vocab_size), int(note_embedding_dim), padding_idx=0)
        self.register_buffer("layer_weights", torch.tensor(layer_weights, dtype=torch.float32))
        self.projector = MLPProjectionHead(
            input_dim=int(note_embedding_dim) * 3,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

    def forward(self, top_ids: torch.Tensor, heart_ids: torch.Tensor, base_ids: torch.Tensor) -> torch.Tensor:
        pooled = [
            self._pool_layer(top_ids) * self.layer_weights[0],
            self._pool_layer(heart_ids) * self.layer_weights[1],
            self._pool_layer(base_ids) * self.layer_weights[2],
        ]
        return self.projector(torch.cat(pooled, dim=1))

    def _pool_layer(self, ids: torch.Tensor) -> torch.Tensor:
        embedded = self.note_embedding(ids)
        mask = (ids != 0).float().unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1.0)
        return summed / counts


class AccordEncoder(nn.Module):
    """Encode multi-hot accord vectors."""

    def __init__(self, accord_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.projector = MLPProjectionHead(
            input_dim=max(int(accord_dim), 1),
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

    def forward(self, accord_vectors: torch.Tensor) -> torch.Tensor:
        if accord_vectors.shape[1] == 0:
            accord_vectors = accord_vectors.new_zeros((accord_vectors.shape[0], 1))
        return self.projector(accord_vectors)


class MetadataEncoder(nn.Module):
    """Encode categorical metadata fields with embedding layers."""

    def __init__(
        self,
        fields: list[MetadataField],
        field_embedding_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.fields = list(fields)
        self.embeddings = nn.ModuleList(
            nn.Embedding(max(int(field.cardinality), 1), int(field_embedding_dim), padding_idx=0)
            for field in self.fields
        )
        input_dim = max(len(self.embeddings) * int(field_embedding_dim), 1)
        self.projector = MLPProjectionHead(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout)

    def forward(self, metadata_ids: torch.Tensor) -> torch.Tensor:
        if not self.embeddings:
            return self.projector(metadata_ids.new_zeros((metadata_ids.shape[0], 1), dtype=torch.float32))
        chunks = []
        for offset, embedding in enumerate(self.embeddings):
            chunks.append(embedding(metadata_ids[:, offset]))
        return self.projector(torch.cat(chunks, dim=1))


class DenseFeatureEncoder(nn.Module):
    """Encode a dense view such as graph features."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.projector = MLPProjectionHead(input_dim=max(int(input_dim), 1), hidden_dim=hidden_dim, output_dim=output_dim, dropout=dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] == 0:
            values = values.new_zeros((values.shape[0], 1))
        return self.projector(values)


class MultiViewEncoder(nn.Module):
    """Container for note, accord, metadata, and graph view encoders."""

    def __init__(
        self,
        active_views: list[str],
        note_vocab_size: int,
        accord_dim: int,
        metadata_fields: list[MetadataField],
        graph_dim: int,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        note_embedding_dim: int = 96,
        metadata_embedding_dim: int = 24,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.active_views = [str(view) for view in active_views]
        modules: dict[str, nn.Module] = {}
        if "note" in self.active_views:
            modules["note"] = NotePyramidEncoder(
                note_vocab_size=note_vocab_size,
                note_embedding_dim=note_embedding_dim,
                hidden_dim=hidden_dim,
                output_dim=latent_dim,
                dropout=dropout,
            )
        if "accord" in self.active_views:
            modules["accord"] = AccordEncoder(accord_dim=accord_dim, hidden_dim=hidden_dim, output_dim=latent_dim, dropout=dropout)
        if "metadata" in self.active_views:
            modules["metadata"] = MetadataEncoder(
                fields=metadata_fields,
                field_embedding_dim=metadata_embedding_dim,
                hidden_dim=hidden_dim,
                output_dim=latent_dim,
                dropout=dropout,
            )
        if "graph" in self.active_views:
            modules["graph"] = DenseFeatureEncoder(input_dim=graph_dim, hidden_dim=hidden_dim, output_dim=latent_dim, dropout=dropout)
        if len(modules) < 1:
            raise ValueError("MultiViewEncoder requires at least one active view")
        self.encoders = nn.ModuleDict(modules)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        if "note" in self.encoders:
            outputs["note"] = self.encoders["note"](
                batch["top_note_ids"],
                batch["heart_note_ids"],
                batch["base_note_ids"],
            )
        if "accord" in self.encoders:
            outputs["accord"] = self.encoders["accord"](batch["accord_vectors"])
        if "metadata" in self.encoders:
            outputs["metadata"] = self.encoders["metadata"](batch["metadata_ids"])
        if "graph" in self.encoders:
            graph_output = self.encoders["graph"](batch["graph_features"])
            if "graph_available" in batch:
                graph_mask = batch["graph_available"].to(dtype=graph_output.dtype).reshape(-1, 1)
                graph_output = graph_output * graph_mask
            outputs["graph"] = graph_output
        return outputs

    def encode_fused(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.forward(batch)
        weighted: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for name, values in outputs.items():
            if name == "graph" and "graph_available" in batch:
                mask = batch["graph_available"].to(dtype=values.dtype).reshape(-1, 1)
            else:
                mask = values.new_ones((values.shape[0], 1))
            weighted.append(values * mask)
            masks.append(mask)
        total = torch.stack(weighted, dim=0).sum(dim=0)
        denominator = torch.stack(masks, dim=0).sum(dim=0).clamp_min(1.0)
        return torch.nn.functional.normalize(total / denominator, dim=1)
