"""DiT transformer block with adaLN modulation, self-attention and cross-attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import Attention
from .embeddings import RMSNorm


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm DiT block with adaLN-Zero time modulation.

    x = x + gate_msa * SelfAttn(adaLN(norm(x)))
    x = x + CrossAttn(norm(x), cond, cond_mask)     [if cond_dim is not None]
    x = x + gate_mlp * MLP(adaLN(norm(x)))

    The modulation projection is zero-initialized (adaLN-Zero), so each block
    starts as an identity residual and gates open during training.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        cond_dim: int | None = None,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=norm_eps)
        self.self_attn = Attention(dim, num_heads)
        self.norm2 = RMSNorm(dim, eps=norm_eps)
        self.cross_attn = (
            Attention(dim, num_heads, cross_attention_dim=cond_dim)
            if cond_dim is not None
            else None
        )
        self.norm3 = RMSNorm(dim, eps=norm_eps)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = MLP(dim, mlp_hidden)
        # 6 vectors: shift/scale/gate for self-attention and MLP.
        self.modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        mod = self.modulation(t_emb)  # (B, 6D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x = x + gate_msa[:, None, :] * self.self_attn(h, rope=rope)

        if self.cross_attn is not None:
            if cond is None:
                raise ValueError("cond is required for a block with cross-attention")
            h = self.norm2(x)
            x = x + self.cross_attn(h, context=cond, key_padding_mask=cond_mask)

        h = self.norm3(x)
        h = h * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.mlp(h)
        return x
