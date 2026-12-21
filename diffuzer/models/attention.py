"""Self- and cross-attention using PyTorch scaled dot-product attention (SDPA).

SDPA automatically selects FlashAttention / memory-efficient / math kernels
according to the active hardware and backend flags; no custom CUDA kernels are
required. Boolean key-padding masks follow PyTorch's convention: True = attend.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        cross_attention_dim: int | None = None,
        bias: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.is_cross = cross_attention_dim is not None

        if self.is_cross:
            self.q_proj = nn.Linear(dim, dim, bias=bias)
            self.k_proj = nn.Linear(cross_attention_dim, dim, bias=bias)
            self.v_proj = nn.Linear(cross_attention_dim, dim, bias=bias)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def prepare_cross_kv(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project cross-attention keys/values once for reuse across steps."""
        if not self.is_cross:
            raise ValueError("prepare_cross_kv is only valid for cross-attention")
        if context.ndim != 3:
            raise ValueError(
                f"context must be 3D (B, Nk, D), got {tuple(context.shape)}"
            )
        return self._split(self.k_proj(context)), self._split(self.v_proj(context))

    def forward(
        self,
        x: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        x: (B, Nq, D) queries.
        context: (B, Nk, cross_dim) for cross-attention; None for self-attention.
        key_padding_mask: optional bool (B, Nk), True = valid token.
        rope: optional precomputed (cos, sin) — not used here; q/k are rotated in
              ``forward_with_qk`` for self-attention. This argument is accepted
              to keep the interface explicit.
        kv_cache: optional pre-projected cross-attention (k, v) from
              ``prepare_cross_kv`` so repeated sampling steps skip the K/V
              projections.
        """
        b, nq, _ = x.shape
        if self.is_cross:
            if context is None and kv_cache is None:
                raise ValueError("context is required for cross-attention")
            q = self._split(self.q_proj(x))
            if kv_cache is not None:
                if not isinstance(kv_cache, tuple) or len(kv_cache) != 2:
                    raise ValueError("kv_cache must be a (k, v) tuple")
                k, v = kv_cache
                if k.ndim != 4 or v.shape != k.shape:
                    raise ValueError("kv_cache k/v must be matching 4D tensors")
                expected = (b, self.num_heads, k.shape[2], self.head_dim)
                if tuple(k.shape) != expected or tuple(v.shape) != expected:
                    raise ValueError(
                        f"kv_cache shape {tuple(k.shape)} != expected {expected}"
                    )
                if k.device != x.device or v.device != x.device:
                    raise ValueError("kv_cache must be on the same device as x")
                nk = k.shape[2]
                k = k.to(dtype=q.dtype)
                v = v.to(dtype=q.dtype)
            else:
                assert context is not None
                nk = context.shape[1]
                k, v = self.prepare_cross_kv(context)
        else:
            if context is not None:
                raise ValueError("context is not accepted for self-attention")
            if kv_cache is not None:
                raise ValueError("kv_cache is not accepted for self-attention")
            nk = nq
            qkv = self.qkv(x)
            q, k, v = qkv.chunk(3, dim=-1)
            q, k, v = self._split(q), self._split(k), self._split(v)

        if rope is not None:
            cos, sin = rope
            if self.is_cross:
                raise ValueError("RoPE is only valid for self-attention")
            # cos/sin already expanded to (1,1,N,D) and matching dtype.
            from .embeddings import rotate_half_per_axis

            q = q * cos + rotate_half_per_axis(q) * sin
            k = k * cos + rotate_half_per_axis(k) * sin

        attn_mask = None
        bad_rows = None
        had_bad_rows = False
        if key_padding_mask is not None:
            if key_padding_mask.shape != (b, nk):
                raise ValueError(
                    f"key_padding_mask shape {tuple(key_padding_mask.shape)} != {(b, nk)}"
                )
            valid = key_padding_mask.to(dtype=torch.bool, device=x.device)
            bad_rows = ~valid.any(dim=-1)
            if bool(bad_rows.any()):
                # Prevent all-masked softmax (NaN); zero output for those rows below.
                had_bad_rows = True
                valid = valid.clone()
                valid[bad_rows, 0] = True
            # Explicitly contiguous (B,1,1,Nk) bool mask for all SDPA backends.
            attn_mask = valid[:, None, None, :].contiguous()

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(b, nq, self.dim)
        out = self.out_proj(out)
        if had_bad_rows and bad_rows is not None:
            # Zero the final projected output (including bias) for all-masked rows.
            out = out * (~bad_rows)[:, None, None].to(out.dtype)
        return out
