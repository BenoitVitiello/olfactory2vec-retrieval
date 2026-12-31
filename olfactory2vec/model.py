"""PyTorch model for perfume embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_LAYER_WEIGHTS = (1.0, 1.2, 1.4)
ATTENTION_BLOCK_VALUE = -1e4


def _layer_weight_tensor(
    layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None,
) -> torch.Tensor:
    if layer_weights is None:
        values = DEFAULT_LAYER_WEIGHTS
    elif isinstance(layer_weights, dict):
        values = (
            float(layer_weights.get("top", DEFAULT_LAYER_WEIGHTS[0])),
            float(layer_weights.get("heart", DEFAULT_LAYER_WEIGHTS[1])),
            float(layer_weights.get("base", DEFAULT_LAYER_WEIGHTS[2])),
        )
    else:
        values = tuple(float(value) for value in layer_weights)
        if len(values) != 3:
            raise ValueError("layer_weights must contain exactly three values")
    return torch.tensor(values, dtype=torch.float32)


class Olfactory2VecModel(nn.Module):
    """A small extensible note/layer embedding model.

    The aggregation is intentionally simple so a future attention block can replace
    `aggregate_occurrences` without changing the training or export interfaces.
    """

    def __init__(
        self,
        num_notes: int,
        embedding_dim: int = 64,
        num_layers: int = 3,
        num_accords: int = 0,
        projection_hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_notes <= 0:
            raise ValueError("num_notes must be positive")

        hidden_dim = projection_hidden_dim or embedding_dim * 2
        self.num_notes = num_notes
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_accords = num_accords
        self.dropout = dropout

        self.note_embeddings = nn.Embedding(num_notes, embedding_dim)
        self.layer_embeddings = nn.Embedding(num_layers, embedding_dim)
        self.accord_embeddings = (
            nn.Embedding(num_accords, embedding_dim) if num_accords > 0 else None
        )
        self.projection_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.note_classifier = nn.Linear(embedding_dim, num_notes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.note_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.layer_embeddings.weight, mean=0.0, std=0.02)
        if self.accord_embeddings is not None:
            nn.init.normal_(self.accord_embeddings.weight, mean=0.0, std=0.02)

    def aggregate_occurrences(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
        accord_ids: torch.Tensor | None = None,
        accord_mask: torch.Tensor | None = None,
        accord_weight: float = 0.7,
    ) -> torch.Tensor:
        """Aggregate note occurrences into one pre-projection perfume vector."""

        note_h = self.note_embeddings(note_ids) + self.layer_embeddings(layer_ids)
        effective_weights = weights * mask.float()
        numerator = (note_h * effective_weights.unsqueeze(-1)).sum(dim=1)
        denominator = effective_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        pooled = numerator / denominator

        if (
            accord_ids is not None
            and accord_mask is not None
            and self.accord_embeddings is not None
            and accord_ids.numel() > 0
        ):
            accord_h = self.accord_embeddings(accord_ids)
            accord_weights = accord_mask.float() * float(accord_weight)
            accord_num = (accord_h * accord_weights.unsqueeze(-1)).sum(dim=1)
            accord_den = accord_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            has_accords = accord_weights.sum(dim=1, keepdim=True) > 0
            pooled = torch.where(has_accords, (pooled + accord_num / accord_den) / 2.0, pooled)

        return pooled

    def forward(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return an L2-normalized perfume embedding."""

        pooled = self.aggregate_occurrences(note_ids, layer_ids, weights, mask)
        projected = self.projection_mlp(pooled)
        return F.normalize(projected, p=2, dim=-1)

    def predict_masked_note(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a masked note from the remaining perfume context."""

        z = self.forward(note_ids, layer_ids, weights, mask)
        return self.note_classifier(z)

    @torch.no_grad()
    def projected_note_embeddings(self) -> torch.Tensor:
        """Return note embeddings projected into the same space as perfumes."""

        note_h = self.note_embeddings.weight + self.layer_embeddings.weight.mean(dim=0, keepdim=True)
        projected = self.projection_mlp(note_h)
        return F.normalize(projected, p=2, dim=-1)


class HierarchicalOlfactoryTransformer(nn.Module):
    """Layer-aware Transformer encoder over top, heart, and base notes."""

    def __init__(
        self,
        num_notes: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        attention_mode: str = "olfactory_causal",
        projection_hidden_dim: int | None = None,
        layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        if num_notes <= 0:
            raise ValueError("num_notes must be positive")
        if attention_mode not in {"full", "olfactory_causal"}:
            raise ValueError("attention_mode must be 'full' or 'olfactory_causal'")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        hidden_dim = projection_hidden_dim or embedding_dim * 2
        self.num_notes = num_notes
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.transformer_layers = num_layers
        self.dropout = dropout
        self.attention_mode = attention_mode

        self.note_embeddings = nn.Embedding(num_notes, embedding_dim)
        self.layer_embeddings = nn.Embedding(3, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.projection_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.note_classifier = nn.Linear(embedding_dim, num_notes)
        self.register_buffer("pooling_layer_weights", _layer_weight_tensor(layer_weights))
        self.register_buffer(
            "allowed_layer_attention",
            torch.tensor(
                [
                    [True, True, False],
                    [True, True, True],
                    [False, True, True],
                ],
                dtype=torch.bool,
            ),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.note_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.layer_embeddings.weight, mean=0.0, std=0.02)

    def build_attention_mask(
        self,
        layer_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor | None:
        """Build an additive structured attention mask for TransformerEncoder."""

        if self.attention_mode == "full":
            return None

        query_layers = layer_ids.unsqueeze(2).clamp(0, 2)
        key_layers = layer_ids.unsqueeze(1).clamp(0, 2)
        allowed = self.allowed_layer_attention[query_layers, key_layers]
        blocked = ~allowed
        blocked = torch.where(mask.unsqueeze(2), blocked, torch.zeros_like(blocked))

        attention_mask = torch.zeros(
            blocked.shape,
            dtype=torch.float32,
            device=layer_ids.device,
        )
        attention_mask = attention_mask.masked_fill(blocked, float("-inf"))
        return attention_mask.repeat_interleave(self.num_heads, dim=0)

    def encode(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return contextual note states."""

        x = self.note_embeddings(note_ids) + self.layer_embeddings(layer_ids)
        attention_mask = self.build_attention_mask(layer_ids, mask)
        padding_mask = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
        padding_mask = padding_mask.masked_fill(~mask, float("-inf"))
        return self.encoder(
            x,
            mask=attention_mask,
            src_key_padding_mask=padding_mask,
            is_causal=False,
        )

    def layer_aware_pool(
        self,
        hidden: torch.Tensor,
        layer_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool contextual states by olfactory layer and renormalize present layers."""

        pooled_layers: list[torch.Tensor] = []
        present_weights: list[torch.Tensor] = []

        for layer_id in range(3):
            layer_mask = (layer_ids == layer_id) & mask
            denom = layer_mask.sum(dim=1, keepdim=True)
            layer_sum = (hidden * layer_mask.unsqueeze(-1).float()).sum(dim=1)
            safe_mean = layer_sum / denom.clamp_min(1).float()
            exists = denom.squeeze(1) > 0
            pooled_layers.append(safe_mean)
            present_weights.append(self.pooling_layer_weights[layer_id] * exists.float())

        stacked = torch.stack(pooled_layers, dim=1)
        weights = torch.stack(present_weights, dim=1).to(hidden.device)
        weighted_sum = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        weight_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return weighted_sum / weight_sum

    def forward(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return an L2-normalized perfume embedding."""

        del weights
        hidden = self.encode(note_ids, layer_ids, mask)
        pooled = self.layer_aware_pool(hidden, layer_ids, mask)
        projected = self.projection_mlp(pooled)
        return F.normalize(projected, p=2, dim=-1)

    def predict_masked_note(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a masked note from the remaining perfume context."""

        z = self.forward(note_ids, layer_ids, weights, mask)
        return self.note_classifier(z)

    @torch.no_grad()
    def projected_note_embeddings(self) -> torch.Tensor:
        """Return projected note embeddings for note-query retrieval."""

        note_h = self.note_embeddings.weight + self.layer_embeddings.weight.mean(dim=0, keepdim=True)
        projected = self.projection_mlp(note_h)
        return F.normalize(projected, p=2, dim=-1)


class PerceptualTopologyTransformer(HierarchicalOlfactoryTransformer):
    """Transformer that learns perfume geometry from empirical user distances.

    This model does not consume user-similarity graph edges at inference time.
    The edges are only an offline training target, so new or rare perfumes fall
    back to their note pyramid and the learned note topology.
    """

    uses_perfume_indices = False

    def __init__(
        self,
        num_notes: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        attention_mode: str = "olfactory_causal",
        projection_hidden_dim: int | None = None,
        layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            num_notes=num_notes,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            attention_mode=attention_mode,
            projection_hidden_dim=projection_hidden_dim,
            layer_weights=layer_weights,
        )
        hidden_dim = projection_hidden_dim or embedding_dim * 2
        self.note_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def projected_note_embeddings(self) -> torch.Tensor:
        """Return note embeddings in a dedicated note topology space."""

        projected = self.note_projection(self.note_embeddings.weight)
        return F.normalize(projected, p=2, dim=-1)


class ContextualOlfactoryTransformer(nn.Module):
    """NLP-style perfume encoder with contextual note interactions.

    The input pyramid is converted internally to a sequence:
    [CLS], [TOP], top notes, [HEART], heart notes, [BASE], base notes.
    The final perfume embedding comes from a fused [CLS] and contextual note
    representation, not from a simple sum of note embeddings.
    """

    uses_perfume_indices = False

    CLS_TOKEN = 0
    TOP_TOKEN = 1
    HEART_TOKEN = 2
    BASE_TOKEN = 3
    MASK_TOKEN = 4
    SPECIAL_ROLE = 3

    def __init__(
        self,
        num_notes: int,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        attention_mode: str = "olfactory_causal",
        projection_hidden_dim: int | None = None,
        layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        if num_notes <= 0:
            raise ValueError("num_notes must be positive")
        if attention_mode not in {"full", "olfactory_causal"}:
            raise ValueError("attention_mode must be 'full' or 'olfactory_causal'")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        hidden_dim = projection_hidden_dim or embedding_dim * 2
        self.num_notes = num_notes
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.transformer_layers = num_layers
        self.dropout = dropout
        self.attention_mode = attention_mode

        self.note_embeddings = nn.Embedding(num_notes, embedding_dim)
        self.layer_embeddings = nn.Embedding(3, embedding_dim)
        self.special_token_embeddings = nn.Embedding(5, embedding_dim)
        self.token_type_embeddings = nn.Embedding(2, embedding_dim)
        self.layer_attention_bias = nn.Parameter(torch.zeros(num_heads, 4, 4))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.note_interaction_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Sigmoid(),
        )
        self.layer_pooling = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.perfume_fusion_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Sigmoid(),
        )
        self.projection_mlp = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.note_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.note_classifier = nn.Linear(embedding_dim, num_notes)
        self.replaced_note_classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("pooling_prior_logits", _layer_weight_tensor(layer_weights).log())
        self.register_buffer(
            "allowed_layer_attention",
            torch.tensor(
                [
                    [True, True, False, True],
                    [True, True, True, True],
                    [False, True, True, True],
                    [True, True, True, True],
                ],
                dtype=torch.bool,
            ),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.note_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.layer_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.special_token_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.token_type_embeddings.weight, mean=0.0, std=0.02)

    def _build_sequence(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        mask: torch.Tensor,
        masked_occurrence_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build a padded token sequence with CLS and section tokens."""

        device = note_ids.device
        rows: list[dict[str, list[int] | list[bool]]] = []
        max_len = 0
        sections = (
            (0, self.TOP_TOKEN),
            (1, self.HEART_TOKEN),
            (2, self.BASE_TOKEN),
        )

        for row_idx in range(note_ids.shape[0]):
            row_note_ids = [0]
            row_layer_ids = [1]
            row_role_ids = [self.SPECIAL_ROLE]
            row_special_ids = [self.CLS_TOKEN]
            row_is_note = [False]
            row_is_prediction_mask = [False]
            row_source_positions = [-1]
            row_mask = [True]

            for layer_id, special_id in sections:
                row_note_ids.append(0)
                row_layer_ids.append(layer_id)
                row_role_ids.append(self.SPECIAL_ROLE)
                row_special_ids.append(special_id)
                row_is_note.append(False)
                row_is_prediction_mask.append(False)
                row_source_positions.append(-1)
                row_mask.append(True)

                layer_positions = torch.nonzero(
                    (layer_ids[row_idx] == layer_id) & mask[row_idx],
                    as_tuple=False,
                ).flatten()
                for position in layer_positions.detach().cpu().tolist():
                    is_prediction_mask = bool(
                        masked_occurrence_mask is not None
                        and masked_occurrence_mask[row_idx, position].detach().cpu().item()
                    )
                    row_note_ids.append(
                        0
                        if is_prediction_mask
                        else int(note_ids[row_idx, position].detach().cpu())
                    )
                    row_layer_ids.append(layer_id)
                    row_role_ids.append(layer_id)
                    row_special_ids.append(self.MASK_TOKEN if is_prediction_mask else self.CLS_TOKEN)
                    row_is_note.append(not is_prediction_mask)
                    row_is_prediction_mask.append(is_prediction_mask)
                    row_source_positions.append(int(position))
                    row_mask.append(True)

            row = {
                "note_ids": row_note_ids,
                "layer_ids": row_layer_ids,
                "role_ids": row_role_ids,
                "special_ids": row_special_ids,
                "is_note": row_is_note,
                "is_prediction_mask": row_is_prediction_mask,
                "source_positions": row_source_positions,
                "mask": row_mask,
            }
            rows.append(row)
            max_len = max(max_len, len(row_note_ids))

        batch_size = len(rows)
        sequence = {
            "note_ids": torch.zeros((batch_size, max_len), dtype=torch.long, device=device),
            "layer_ids": torch.zeros((batch_size, max_len), dtype=torch.long, device=device),
            "role_ids": torch.full(
                (batch_size, max_len),
                fill_value=self.SPECIAL_ROLE,
                dtype=torch.long,
                device=device,
            ),
            "special_ids": torch.zeros((batch_size, max_len), dtype=torch.long, device=device),
            "is_note": torch.zeros((batch_size, max_len), dtype=torch.bool, device=device),
            "is_prediction_mask": torch.zeros(
                (batch_size, max_len), dtype=torch.bool, device=device
            ),
            "source_positions": torch.full((batch_size, max_len), -1, dtype=torch.long, device=device),
            "mask": torch.zeros((batch_size, max_len), dtype=torch.bool, device=device),
        }
        for row_idx, row in enumerate(rows):
            length = len(row["note_ids"])
            for key in ("note_ids", "layer_ids", "role_ids", "special_ids"):
                sequence[key][row_idx, :length] = torch.tensor(
                    row[key], dtype=torch.long, device=device
                )
            for key in ("is_note", "is_prediction_mask", "mask"):
                sequence[key][row_idx, :length] = torch.tensor(
                    row[key], dtype=torch.bool, device=device
                )
            sequence["source_positions"][row_idx, :length] = torch.tensor(
                row["source_positions"], dtype=torch.long, device=device
            )
        return sequence

    def _embed_sequence(self, sequence: dict[str, torch.Tensor]) -> torch.Tensor:
        note_x = (
            self.note_embeddings(sequence["note_ids"])
            + self.layer_embeddings(sequence["layer_ids"].clamp(0, 2))
            + self.token_type_embeddings(torch.zeros_like(sequence["note_ids"]))
        )
        special_x = (
            self.special_token_embeddings(sequence["special_ids"])
            + self.token_type_embeddings(torch.ones_like(sequence["special_ids"]))
        )
        is_section = (~sequence["is_note"]) & sequence["mask"] & (
            sequence["special_ids"] != self.CLS_TOKEN
        )
        special_x = special_x + self.layer_embeddings(sequence["layer_ids"].clamp(0, 2)) * (
            is_section.unsqueeze(-1).float()
        )
        return torch.where(sequence["is_note"].unsqueeze(-1), note_x, special_x)

    def build_attention_mask(
        self,
        role_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-head additive attention bias with optional olfactory blocking."""

        batch_size, seq_len = role_ids.shape
        query_roles = role_ids.unsqueeze(2).clamp(0, self.SPECIAL_ROLE)
        key_roles = role_ids.unsqueeze(1).clamp(0, self.SPECIAL_ROLE)

        learned_bias = self.layer_attention_bias[:, query_roles, key_roles]
        learned_bias = learned_bias.permute(1, 0, 2, 3).reshape(
            batch_size * self.num_heads,
            seq_len,
            seq_len,
        )

        key_padding = ~mask.unsqueeze(1).expand(batch_size, seq_len, seq_len)
        key_padding = key_padding.unsqueeze(1).expand(batch_size, self.num_heads, seq_len, seq_len)
        key_padding = key_padding.reshape(batch_size * self.num_heads, seq_len, seq_len)

        if self.attention_mode == "full":
            return learned_bias.masked_fill(key_padding, ATTENTION_BLOCK_VALUE)

        allowed = self.allowed_layer_attention[query_roles, key_roles]
        blocked = ~allowed
        blocked = torch.where(mask.unsqueeze(2), blocked, torch.zeros_like(blocked))
        blocked = blocked.unsqueeze(1).expand(batch_size, self.num_heads, seq_len, seq_len)
        blocked = blocked.reshape(batch_size * self.num_heads, seq_len, seq_len)
        blocked = blocked | key_padding
        return learned_bias.masked_fill(blocked, ATTENTION_BLOCK_VALUE)

    def encode_tokens(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        mask: torch.Tensor,
        masked_occurrence_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return raw token embeddings, contextual states, and sequence metadata."""

        sequence = self._build_sequence(note_ids, layer_ids, mask, masked_occurrence_mask)
        x = self._embed_sequence(sequence)
        attention_mask = self.build_attention_mask(sequence["role_ids"], sequence["mask"])
        mha_backend = getattr(torch.backends, "mha", None)
        if mha_backend is not None and hasattr(mha_backend, "get_fastpath_enabled"):
            fastpath_enabled = bool(mha_backend.get_fastpath_enabled())
            mha_backend.set_fastpath_enabled(False)
            try:
                hidden = self.encoder(
                    x,
                    mask=attention_mask,
                    is_causal=False,
                )
            finally:
                mha_backend.set_fastpath_enabled(fastpath_enabled)
        else:
            hidden = self.encoder(
                x,
                mask=attention_mask,
                is_causal=False,
            )
        hidden = hidden.masked_fill(~sequence["mask"].unsqueeze(-1), 0.0)
        x = x.masked_fill(~sequence["mask"].unsqueeze(-1), 0.0)
        return x, hidden, sequence

    def contextualize_notes(
        self,
        base_x: torch.Tensor,
        hidden: torch.Tensor,
        sequence: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Gate contextual states against each note's independent embedding."""

        gate = self.note_interaction_gate(torch.cat([base_x, hidden], dim=-1))
        contextual = gate * hidden + (1.0 - gate) * base_x
        contextual = torch.where(sequence["is_note"].unsqueeze(-1), contextual, hidden)
        return contextual.masked_fill(~sequence["mask"].unsqueeze(-1), 0.0)

    def learned_layer_pool(
        self,
        contextual: torch.Tensor,
        cls_state: torch.Tensor,
        sequence: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Pool contextual note states with perfume-specific layer weights."""

        pooled_layers: list[torch.Tensor] = []
        present_layers: list[torch.Tensor] = []
        for layer_id in range(3):
            layer_mask = (
                sequence["is_note"]
                & sequence["mask"]
                & (sequence["layer_ids"] == layer_id)
            )
            denom = layer_mask.sum(dim=1, keepdim=True)
            layer_sum = (contextual * layer_mask.unsqueeze(-1).float()).sum(dim=1)
            pooled_layers.append(layer_sum / denom.clamp_min(1).float())
            present_layers.append((denom.squeeze(1) > 0))

        stacked = torch.stack(pooled_layers, dim=1)
        present = torch.stack(present_layers, dim=1)
        logits = self.layer_pooling(cls_state) + self.pooling_prior_logits.to(cls_state.device)
        logits = logits.masked_fill(~present, -1e9)
        weights = torch.softmax(logits, dim=-1) * present.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return (stacked * weights.unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return an L2-normalized contextual perfume embedding."""

        del weights
        base_x, hidden, sequence = self.encode_tokens(note_ids, layer_ids, mask)
        contextual = self.contextualize_notes(base_x, hidden, sequence)
        cls_state = contextual[:, 0]
        pooled_notes = self.learned_layer_pool(contextual, cls_state, sequence)
        fusion_gate = self.perfume_fusion_gate(torch.cat([cls_state, pooled_notes], dim=-1))
        perfume_state = fusion_gate * cls_state + (1.0 - fusion_gate) * pooled_notes
        projected = self.projection_mlp(perfume_state)
        return F.normalize(projected, p=2, dim=-1)

    def contextual_occurrence_embeddings(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contextual note embeddings aligned to input occurrences.

        The returned tensor has shape ``batch, occurrences, embedding_dim``.
        Each vector starts from the static note embedding, is contextualized by
        self-attention over the full perfume sequence, then passes through the
        same note-topology projection used for standalone note embeddings.
        """

        del weights
        base_x, hidden, sequence = self.encode_tokens(note_ids, layer_ids, mask)
        contextual = self.contextualize_notes(base_x, hidden, sequence)
        projected_tokens = F.normalize(self.note_projection(contextual), p=2, dim=-1)

        batch_size, max_occurrences = note_ids.shape
        aligned = torch.zeros(
            (batch_size, max_occurrences, self.embedding_dim),
            dtype=projected_tokens.dtype,
            device=projected_tokens.device,
        )
        aligned_mask = torch.zeros(
            (batch_size, max_occurrences),
            dtype=torch.bool,
            device=projected_tokens.device,
        )
        for row_idx in range(batch_size):
            token_mask = sequence["is_note"][row_idx] & sequence["mask"][row_idx]
            token_indices = torch.nonzero(token_mask, as_tuple=False).flatten()
            if token_indices.numel() == 0:
                continue
            occurrence_positions = sequence["source_positions"][row_idx, token_indices]
            valid = (occurrence_positions >= 0) & (occurrence_positions < max_occurrences)
            if not bool(valid.any().detach().cpu()):
                continue
            token_indices = token_indices[valid]
            occurrence_positions = occurrence_positions[valid]
            aligned[row_idx, occurrence_positions] = projected_tokens[row_idx, token_indices]
            aligned_mask[row_idx, occurrence_positions] = True
        return aligned, aligned_mask & mask

    def predict_masked_note(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a masked note from the contextual perfume representation."""

        z = self.forward(note_ids, layer_ids, weights, mask)
        return self.note_classifier(z)

    def predict_masked_occurrences(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
        masked_occurrence_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict notes from the hidden state of true [MASK] positions."""

        del weights
        base_x, hidden, sequence = self.encode_tokens(
            note_ids,
            layer_ids,
            mask,
            masked_occurrence_mask=masked_occurrence_mask,
        )
        contextual = self.contextualize_notes(base_x, hidden, sequence)
        mask_states = contextual[sequence["is_prediction_mask"]]
        if mask_states.numel() == 0:
            return torch.empty((0, self.num_notes), dtype=contextual.dtype, device=contextual.device)
        return self.note_classifier(mask_states)

    def detect_replaced_occurrences(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
        replaced_occurrence_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify contextual note tokens as original or replaced."""

        del weights
        base_x, hidden, sequence = self.encode_tokens(note_ids, layer_ids, mask)
        contextual = self.contextualize_notes(base_x, hidden, sequence)
        note_token_mask = sequence["is_note"] & sequence["mask"]
        if not bool(note_token_mask.any().detach().cpu()):
            empty_logits = torch.empty((0,), dtype=contextual.dtype, device=contextual.device)
            empty_targets = torch.empty((0,), dtype=contextual.dtype, device=contextual.device)
            return empty_logits, empty_targets

        source_positions = sequence["source_positions"].clamp_min(0)
        max_source = replaced_occurrence_mask.shape[1] - 1
        source_positions = source_positions.clamp_max(max_source)
        token_targets = replaced_occurrence_mask.gather(1, source_positions).float()
        logits = self.replaced_note_classifier(contextual).squeeze(-1)
        return logits[note_token_mask], token_targets[note_token_mask]

    def projected_note_embeddings(self) -> torch.Tensor:
        """Return standalone note embeddings in the retrieval topology space."""

        projected = self.note_projection(self.note_embeddings.weight)
        return F.normalize(projected, p=2, dim=-1)


class GraphAugmentedOlfactoryTransformer(HierarchicalOlfactoryTransformer):
    """Hierarchical Transformer fused with learned perfume graph embeddings.

    The graph embedding table is trained from user "reminds me" edges. At
    inference time the model can use the learned table for known perfumes and
    falls back to the note-pyramid Transformer when a perfume index is missing.
    """

    uses_perfume_indices = True

    def __init__(
        self,
        num_notes: int,
        num_perfumes: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        attention_mode: str = "olfactory_causal",
        projection_hidden_dim: int | None = None,
        layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            num_notes=num_notes,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            attention_mode=attention_mode,
            projection_hidden_dim=projection_hidden_dim,
            layer_weights=layer_weights,
        )
        if num_perfumes <= 0:
            raise ValueError("num_perfumes must be positive")
        self.num_perfumes = num_perfumes
        self.perfume_graph_embeddings = nn.Embedding(num_perfumes, embedding_dim)
        self.graph_projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid(),
        )
        nn.init.normal_(self.perfume_graph_embeddings.weight, mean=0.0, std=0.02)

    def forward(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
        perfume_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return an L2-normalized perfume embedding."""

        pyramid_z = super().forward(note_ids, layer_ids, weights, mask)
        if perfume_indices is None:
            return pyramid_z

        perfume_indices = perfume_indices.clamp(0, self.num_perfumes - 1)
        graph_z = self.graph_projection(self.perfume_graph_embeddings(perfume_indices))
        graph_z = F.normalize(graph_z, p=2, dim=-1)
        gate = self.fusion_gate(torch.cat([pyramid_z, graph_z], dim=-1))
        return F.normalize(gate * graph_z + (1.0 - gate) * pyramid_z, p=2, dim=-1)

    def predict_masked_note(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a masked note from the note-pyramid view only."""

        z = super().forward(note_ids, layer_ids, weights, mask)
        return self.note_classifier(z)


class Note2VecModel(nn.Module):
    """Skip-gram note model with weighted perfume pooling.

    This model learns note embeddings from note co-occurrence contexts and can be
    trained with optional perfume-pair contrastive supervision. It keeps the same
    export interface as the mean and Transformer models.
    """

    def __init__(
        self,
        num_notes: int,
        embedding_dim: int = 128,
        layer_weights: tuple[float, float, float] | list[float] | dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        if num_notes <= 0:
            raise ValueError("num_notes must be positive")
        self.num_notes = num_notes
        self.embedding_dim = embedding_dim
        self.note_embeddings = nn.Embedding(num_notes, embedding_dim)
        self.context_embeddings = nn.Embedding(num_notes, embedding_dim)
        self.register_buffer("layer_weight_values", _layer_weight_tensor(layer_weights))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.note_embeddings.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.context_embeddings.weight, mean=0.0, std=0.05)

    def skipgram_loss(
        self,
        center_ids: torch.Tensor,
        context_ids: torch.Tensor,
        negative_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Negative-sampling skip-gram loss."""

        center = self.note_embeddings(center_ids)
        context = self.context_embeddings(context_ids)
        negatives = self.context_embeddings(negative_ids)

        positive_logits = (center * context).sum(dim=-1)
        negative_logits = torch.bmm(negatives, center.unsqueeze(-1)).squeeze(-1)
        positive_loss = -F.logsigmoid(positive_logits)
        negative_loss = -F.logsigmoid(-negative_logits).sum(dim=-1)
        return (positive_loss + negative_loss).mean()

    def perfume_embedding(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool note embeddings into L2-normalized perfume vectors."""

        note_h = self.note_embeddings(note_ids)
        layer_weights = self.layer_weight_values.to(note_ids.device)[layer_ids.clamp(0, 2)]
        effective_weights = weights * layer_weights * mask.float()
        numerator = (note_h * effective_weights.unsqueeze(-1)).sum(dim=1)
        denominator = effective_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return F.normalize(numerator / denominator, p=2, dim=-1)

    def forward(
        self,
        note_ids: torch.Tensor,
        layer_ids: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return an L2-normalized perfume embedding."""

        return self.perfume_embedding(note_ids, layer_ids, weights, mask)

    @torch.no_grad()
    def projected_note_embeddings(self) -> torch.Tensor:
        """Return L2-normalized note embeddings."""

        return F.normalize(self.note_embeddings.weight, p=2, dim=-1)


def load_model_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved Olfactory2Vec model checkpoint."""

    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Run train first.")

    checkpoint = torch.load(model_path, map_location=map_location)
    model_type = str(checkpoint.get("model_type", "mean"))
    num_notes = int(checkpoint.get("vocab_size", checkpoint.get("num_notes")))

    if model_type == "transformer":
        model = HierarchicalOlfactoryTransformer(
            num_notes=num_notes,
            embedding_dim=int(checkpoint["embedding_dim"]),
            num_heads=int(checkpoint.get("num_heads", 4)),
            num_layers=int(checkpoint.get("num_layers", 2)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            attention_mode=str(checkpoint.get("attention_mode", "olfactory_causal")),
            projection_hidden_dim=checkpoint.get("projection_hidden_dim"),
            layer_weights=checkpoint.get("layer_weights"),
        )
    elif model_type == "topology_transformer":
        model = PerceptualTopologyTransformer(
            num_notes=num_notes,
            embedding_dim=int(checkpoint["embedding_dim"]),
            num_heads=int(checkpoint.get("num_heads", 4)),
            num_layers=int(checkpoint.get("num_layers", 2)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            attention_mode=str(checkpoint.get("attention_mode", "olfactory_causal")),
            projection_hidden_dim=checkpoint.get("projection_hidden_dim"),
            layer_weights=checkpoint.get("layer_weights"),
        )
    elif model_type == "contextual_transformer":
        model = ContextualOlfactoryTransformer(
            num_notes=num_notes,
            embedding_dim=int(checkpoint["embedding_dim"]),
            num_heads=int(checkpoint.get("num_heads", 4)),
            num_layers=int(checkpoint.get("num_layers", 2)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            attention_mode=str(checkpoint.get("attention_mode", "olfactory_causal")),
            projection_hidden_dim=checkpoint.get("projection_hidden_dim"),
            layer_weights=checkpoint.get("layer_weights"),
        )
    elif model_type == "graph_transformer":
        model = GraphAugmentedOlfactoryTransformer(
            num_notes=num_notes,
            num_perfumes=int(checkpoint.get("num_perfumes", 1)),
            embedding_dim=int(checkpoint["embedding_dim"]),
            num_heads=int(checkpoint.get("num_heads", 4)),
            num_layers=int(checkpoint.get("num_layers", 2)),
            dropout=float(checkpoint.get("dropout", 0.1)),
            attention_mode=str(checkpoint.get("attention_mode", "olfactory_causal")),
            projection_hidden_dim=checkpoint.get("projection_hidden_dim"),
            layer_weights=checkpoint.get("layer_weights"),
        )
        perfume_ids = checkpoint.get("perfume_ids")
        if perfume_ids:
            model.perfume_id_to_index = {
                str(perfume_id): idx for idx, perfume_id in enumerate(perfume_ids)
            }
    elif model_type == "mean":
        model = Olfactory2VecModel(
            num_notes=num_notes,
            embedding_dim=int(checkpoint["embedding_dim"]),
            num_layers=int(checkpoint.get("num_note_layers", checkpoint.get("num_layers", 3))),
            num_accords=int(checkpoint.get("num_accords", 0)),
            projection_hidden_dim=checkpoint.get("projection_hidden_dim"),
            dropout=float(checkpoint.get("dropout", 0.1)),
        )
    elif model_type == "note2vec":
        model = Note2VecModel(
            num_notes=num_notes,
            embedding_dim=int(checkpoint["embedding_dim"]),
            layer_weights=checkpoint.get("layer_weights"),
        )
    else:
        raise ValueError(f"Unsupported checkpoint model_type: {model_type}")

    if model_type in {"topology_transformer", "contextual_transformer"}:
        _load_compatible_state_dict(model, checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint


def _load_compatible_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load checkpoints while skipping newly resized optional parameters."""

    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    model.load_state_dict(compatible, strict=False)
