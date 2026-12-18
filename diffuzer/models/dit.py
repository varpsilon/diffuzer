"""Diffuzer DiT backbone: latent patch tokens + 12 blocks + velocity head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from ..config import ModelConfig
from .embeddings import PatchEmbed, RMSNorm, RotaryEmbedding2D, unpatchify
from .time_embedding import TimestepEmbedder
from .transformer_block import TransformerBlock


class DiT(nn.Module):
    """Latent Diffusion Transformer with 2D RoPE, adaLN time conditioning and
    cross-attention conditioning on text/scene tokens.

    Input:  noisy latent x_t (B, 4, 32, 32), time t (B,), cond (B, T, D),
            cond_mask (B, T) bool.
    Output: predicted velocity v (B, 4, 32, 32) with identical shape to x_t.
    """

    def __init__(self, config: ModelConfig, cond_dim: int | None = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.latent_channels = config.latent_channels
        self.latent_size = config.latent_size
        self.patch_size = config.patch_size
        self.token_grid = config.token_grid
        self.num_tokens = config.num_image_tokens
        cond_dim = cond_dim if cond_dim is not None else config.hidden_size

        self.patch_embed = PatchEmbed(
            config.latent_channels, config.patch_size, config.hidden_size
        )
        self.time_embed = TimestepEmbedder(config.hidden_size, config.time_embed_dim)
        self.rope = RotaryEmbedding2D(
            config.head_dim, self.token_grid, theta=config.rope_theta
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    cond_dim=cond_dim,
                    norm_eps=config.norm_eps,
                )
                for _ in range(config.depth)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        out_dim = config.patch_size * config.patch_size * config.latent_channels
        self.final_linear = nn.Linear(config.hidden_size, out_dim)
        nn.init.normal_(self.final_linear.weight, std=0.02)
        nn.init.zeros_(self.final_linear.bias)
        self.gradient_checkpointing = False

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x_t.ndim != 4:
            raise ValueError(f"x_t must be 4D (B,C,H,W), got {tuple(x_t.shape)}")
        expected = (self.latent_channels, self.latent_size, self.latent_size)
        if tuple(x_t.shape[1:]) != expected:
            raise ValueError(f"x_t spatial/channel dims {tuple(x_t.shape[1:])} != {expected}")
        b = x_t.shape[0]
        if t.shape != (b,):
            raise ValueError(f"t shape {tuple(t.shape)} != {(b,)}")
        if cond.shape[0] != b or cond_mask.shape != (b, cond.shape[1]):
            raise ValueError("Condition tensors do not match batch size")

        x = self.patch_embed(x_t)  # (B, N, D)
        if x.shape[1] != self.num_tokens:
            raise RuntimeError(
                f"Patch embedding produced {x.shape[1]} tokens, expected {self.num_tokens}"
            )
        t_emb = self.time_embed(t)  # (B, D)
        rope = self.rope.get_rotary(x.shape[1], x.device, x.dtype)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = cp.checkpoint(
                    block,
                    x,
                    t_emb,
                    cond=cond,
                    cond_mask=cond_mask,
                    rope=rope,
                    use_reentrant=False,
                )
            else:
                x = block(x, t_emb, cond=cond, cond_mask=cond_mask, rope=rope)

        x = self.final_norm(x)
        x = self.final_linear(x)  # (B, N, p*p*C)
        v = unpatchify(
            x, self.latent_channels, self.latent_size, self.patch_size
        )
        return v
