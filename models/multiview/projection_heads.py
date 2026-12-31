"""Projection heads shared by multi-view encoders."""

from __future__ import annotations

import torch
from torch import nn


class MLPProjectionHead(nn.Module):
    """Small normalized MLP projection head."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(values), dim=1)
