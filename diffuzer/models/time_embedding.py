"""Sinusoidal timestep embedding + MLP for Rectified Flow time t in [0, 1]."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    """Standard sinusoidal features for continuous time.

    ``t`` is in [0, 1]; it is multiplied by ``scale`` before computing
    frequencies so the network can resolve small t values. Always computed in
    float32 and returned in float32.
    """
    if dim % 2 != 0:
        raise ValueError("sinusoidal embedding dim must be even")
    half = dim // 2
    device = t.device
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = (t.float() * scale)[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.normal_(self.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) -> (B, hidden)
        feats = sinusoidal_embedding(t, self.freq_dim)
        return self.mlp(feats)
