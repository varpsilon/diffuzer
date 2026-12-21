"""DiT transformer block with adaLN modulation, self-attention and cross-attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import Attention
from .embeddings import RMSNorm
from .moe import MLP, MoE


class TransformerBlock(nn.Module):
    """Pre-RMSNorm DiT block with adaLN-Zero time modulation.

    x = x + gate_msa * SelfAttn(adaLN(norm(x)))
    x = x + CrossAttn(norm(x), cond, cond_mask)     [if cond_dim is not None]
    x = x + gate_mlp * MLP(adaLN(norm(x)))

    The modulation projection is zero-initialized (adaLN-Zero), so each block
    starts as an identity residual and gates open during training. When
    ``use_moe`` is set, the dense MLP is replaced by a sparse MoE layer with
    the same input/output dimension.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        cond_dim: int | None = None,
        norm_eps: float = 1e-6,
        *,
        use_moe: bool = False,
        moe_num_experts: int = 4,
        moe_top_k: int = 1,
        moe_shared_expert: bool = True,
        moe_aux_loss_coef: float = 0.01,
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
        self.is_moe = bool(use_moe)
        if self.is_moe:
            self.mlp: nn.Module = MoE(
                dim,
                mlp_hidden,
                num_experts=moe_num_experts,
                top_k=moe_top_k,
                shared_expert=moe_shared_expert,
                aux_loss_coef=moe_aux_loss_coef,
            )
        else:
            self.mlp = MLP(dim, mlp_hidden)
        # 6 vectors: shift/scale/gate for self-attention and MLP.
        self.modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def init_identity_residual(self) -> None:
        """Zero the residual branches so this block is exactly an identity.

        Used for capacity added by warm-start expansion: adaLN-Zero already
        zeroes both gates, and zeroing the ungated cross-attention output
        projection makes the whole block forward equal ``x`` at initialization.
        """
        with torch.no_grad():
            self.modulation.weight.zero_()
            self.modulation.bias.zero_()
            if self.cross_attn is not None:
                self.cross_attn.out_proj.weight.zero_()
                self.cross_attn.out_proj.bias.zero_()

    def forward_with_aux(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mod = self.modulation(t_emb)  # (B, 6D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x = x + gate_msa[:, None, :] * self.self_attn(h, rope=rope)

        if self.cross_attn is not None:
            if cond is None:
                raise ValueError("cond is required for a block with cross-attention")
            h = self.norm2(x)
            x = x + self.cross_attn(
                h,
                context=cond,
                key_padding_mask=cond_mask,
                kv_cache=cross_kv,
            )

        h = self.norm3(x)
        h = h * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        mlp_out = self.mlp(h)
        aux = getattr(self.mlp, "last_aux_loss", None) if self.is_moe else None
        x = x + gate_mlp[:, None, :] * mlp_out
        return x, aux

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        *,
        cond: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x, _ = self.forward_with_aux(
            x,
            t_emb,
            cond=cond,
            cond_mask=cond_mask,
            rope=rope,
            cross_kv=cross_kv,
        )
        return x
