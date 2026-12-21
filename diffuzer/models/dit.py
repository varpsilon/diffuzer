"""DiT backbone: latent patch tokens + transformer blocks + velocity head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from ..config import ModelConfig
from .embeddings import PatchEmbed, RMSNorm, RotaryEmbedding2D, unpatchify
from .time_embedding import TimestepEmbedder
from .transformer_block import TransformerBlock


def _checkpointed_block(block, x, t_emb, cond, cond_mask, rope, cross_kv):
    return block(
        x,
        t_emb,
        cond=cond,
        cond_mask=cond_mask,
        rope=rope,
        cross_kv=cross_kv,
    )


def _checkpointed_block_with_aux(block, x, t_emb, cond, cond_mask, rope, cross_kv):
    return block.forward_with_aux(
        x,
        t_emb,
        cond=cond,
        cond_mask=cond_mask,
        rope=rope,
        cross_kv=cross_kv,
    )


class DiT(nn.Module):
    """Latent Diffusion Transformer with 2D RoPE, adaLN time conditioning and
    cross-attention conditioning on text/scene tokens.

    Input:  noisy latent x_t (B, 4, H/8, W/8) matching config, time t (B,),
            cond (B, T, D), cond_mask (B, T) bool.
    Output: predicted velocity v with identical shape to x_t.

    The last ``config.moe_blocks`` blocks replace their dense MLP with a sparse
    MoE feed-forward layer. For warm-started expansion those blocks are exactly
    identity at initialization (zero adaLN gates + zero cross-attention output
    projection); their auxiliary routing loss is exposed as ``last_aux_loss``.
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
        self.moe_start = config.depth - config.moe_blocks if config.moe_blocks else config.depth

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
                    use_moe=(i >= self.moe_start),
                    moe_num_experts=config.moe_num_experts,
                    moe_top_k=config.moe_top_k,
                    moe_shared_expert=config.moe_shared_expert,
                    moe_aux_loss_coef=config.moe_aux_loss_coef,
                )
                for i in range(config.depth)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        out_dim = config.patch_size * config.patch_size * config.latent_channels
        self.final_linear = nn.Linear(config.hidden_size, out_dim)
        nn.init.normal_(self.final_linear.weight, std=0.02)
        nn.init.zeros_(self.final_linear.bias)
        self.gradient_checkpointing = False
        self.last_aux_loss: torch.Tensor | None = None

    def prepare_cross_kv_cache(
        self, cond: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        """Pre-project cross-attention K/V for every block for repeated use."""
        cache: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for block in self.blocks:
            if block.cross_attn is None:
                cache.append(None)
            else:
                cache.append(block.cross_attn.prepare_cross_kv(cond))
        return cache

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cond_mask: torch.Tensor,
        *,
        cross_kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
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
        if cross_kv_cache is not None and len(cross_kv_cache) != len(self.blocks):
            raise ValueError(
                f"cross_kv_cache has {len(cross_kv_cache)} entries, expected {len(self.blocks)}"
            )

        x = self.patch_embed(x_t)  # (B, N, D)
        if x.shape[1] != self.num_tokens:
            raise RuntimeError(
                f"Patch embedding produced {x.shape[1]} tokens, expected {self.num_tokens}"
            )
        t_emb = self.time_embed(t)  # (B, D)
        rope = self.rope.get_rotary(x.shape[1], x.device, x.dtype)

        self.last_aux_loss = None
        aux_total: torch.Tensor | None = None
        for i, block in enumerate(self.blocks):
            cross_kv = None if cross_kv_cache is None else cross_kv_cache[i]
            if self.gradient_checkpointing and self.training:
                if block.is_moe:
                    x, aux = cp.checkpoint(
                        _checkpointed_block_with_aux,
                        block,
                        x,
                        t_emb,
                        cond,
                        cond_mask,
                        rope,
                        cross_kv,
                        use_reentrant=False,
                    )
                else:
                    x = cp.checkpoint(
                        _checkpointed_block,
                        block,
                        x,
                        t_emb,
                        cond,
                        cond_mask,
                        rope,
                        cross_kv,
                        use_reentrant=False,
                    )
                    aux = None
            else:
                if block.is_moe:
                    x, aux = block.forward_with_aux(
                        x,
                        t_emb,
                        cond=cond,
                        cond_mask=cond_mask,
                        rope=rope,
                        cross_kv=cross_kv,
                    )
                else:
                    x = block(
                        x,
                        t_emb,
                        cond=cond,
                        cond_mask=cond_mask,
                        rope=rope,
                        cross_kv=cross_kv,
                    )
                    aux = None
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
        self.last_aux_loss = aux_total

        x = self.final_norm(x)
        x = self.final_linear(x)  # (B, N, p*p*C)
        v = unpatchify(
            x, self.latent_channels, self.latent_size, self.patch_size
        )
        return v
