"""Patch embedding, RMSNorm, 2D RoPE and unpatchify utilities."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square layer norm without mean subtraction.

    Accumulates the mean square in float32 for numerical stability when the
    input is fp16/bf16.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute statistics in float32 regardless of autocast dtype.
        dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        out = x_f * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(dtype)


class PatchEmbed(nn.Module):
    """2x2 non-overlapping patch embedding: (B,C,H,W) -> (B,N,D)."""

    def __init__(self, latent_channels: int = 4, patch_size: int = 2, hidden_size: int = 512):
        super().__init__()
        self.latent_channels = latent_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.proj = nn.Conv2d(
            latent_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, D, H/p, W/p) -> (B, (H/p)*(W/p), D)
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


def unpatchify(
    tokens: torch.Tensor,
    latent_channels: int,
    latent_size: int,
    patch_size: int,
) -> torch.Tensor:
    """Inverse of patchify. tokens: (B, N, p*p*C) -> (B, C, H, W).

    The per-patch vector is ordered ``(C, p, p)`` to match Conv2d's kernel
    flattening order, so a linear map from conv output patches back to pixels
    is exact.
    """
    b, n, d = tokens.shape
    grid = latent_size // patch_size
    if grid * grid != n:
        raise ValueError(f"Token count {n} does not match grid {grid}x{grid}")
    if d != patch_size * patch_size * latent_channels:
        raise ValueError(
            f"Token dim {d} != patch_size^2 * channels "
            f"({patch_size}^2 * {latent_channels})"
        )
    x = tokens.reshape(b, grid, grid, latent_channels, patch_size, patch_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(b, latent_channels, latent_size, latent_size)


def rotate_half_per_axis(x: torch.Tensor) -> torch.Tensor:
    """RoPE rotate-half applied independently to the two half-head axes.

    For head_dim D, the first D/2 dims encode height and the last D/2 encode
    width. Within each half of size A = D/4 pairs, (x1, x2) -> (-x2, x1).
    """
    d = x.shape[-1]
    a = d // 4
    h1, h2 = x[..., :a], x[..., a : 2 * a]
    w1, w2 = x[..., 2 * a : 3 * a], x[..., 3 * a :]
    return torch.cat([-h2, h1, -w2, w1], dim=-1)


class RotaryEmbedding2D(nn.Module):
    """2D Rotary Position Embedding for a fixed square token grid.

    Frequencies for the height axis come from the grid row index; frequencies
    for the width axis from the grid column index. The resulting q/k rotation
    preserves vector norms and makes attention scores depend on relative
    position offsets.
    """

    def __init__(self, head_dim: int, grid_size: int, theta: float = 10000.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D RoPE")
        self.head_dim = head_dim
        self.grid_size = grid_size
        axis_dim = head_dim // 2  # 32 -> 16 frequency pairs per axis
        n_freq = axis_dim // 2
        freqs = 1.0 / (theta ** (torch.arange(0, n_freq, dtype=torch.float32) / n_freq))
        positions = torch.arange(grid_size, dtype=torch.float32)
        rows = positions.repeat_interleave(grid_size)
        cols = positions.repeat(grid_size)
        ang_h = rows[:, None] * freqs[None, :]
        ang_w = cols[:, None] * freqs[None, :]
        cos_h = torch.cos(ang_h).repeat(1, 2)  # (N, axis_dim)
        sin_h = torch.sin(ang_h).repeat(1, 2)
        cos_w = torch.cos(ang_w).repeat(1, 2)
        sin_w = torch.sin(ang_w).repeat(1, 2)
        cos = torch.cat([cos_h, cos_w], dim=-1)  # (N, head_dim)
        sin = torch.cat([sin_h, sin_w], dim=-1)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def get_rotary(
        self, n: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n > self.cos.shape[0]:
            raise ValueError(f"Sequence length {n} exceeds RoPE grid {self.cos.shape[0]}")
        cos = self.cos[:n].to(device=device, dtype=dtype)[None, None, :, :]
        sin = self.sin[:n].to(device=device, dtype=dtype)[None, None, :, :]
        return cos, sin

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q,k: (B, heads, N, head_dim)
        cos, sin = self.get_rotary(q.shape[-2], q.device, q.dtype)
        q_out = q * cos + rotate_half_per_axis(q) * sin
        k_out = k * cos + rotate_half_per_axis(k) * sin
        return q_out, k_out


def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x)
