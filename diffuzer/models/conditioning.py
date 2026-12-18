"""Text + scene conditioning assembly, masking and classifier-free dropout."""

from __future__ import annotations

import torch
import torch.nn as nn

from .embeddings import RMSNorm


class ConditioningModule(nn.Module):
    """Projects text embeddings, fuses scene tokens, and handles null conditions.

    Cross-attention keys/values live in the DiT hidden dimension. Text tokens
    (T5 hidden 768) are linearly projected to the DiT dimension; scene tokens
    are already produced in that dimension by the scene encoder. Learned token
    type embeddings distinguish text tokens from scene tokens. A single learned
    null token represents fully dropped / unconditional conditioning for CFG.
    """

    def __init__(self, text_dim: int, model_dim: int, use_scene: bool = True):
        super().__init__()
        self.text_dim = text_dim
        self.model_dim = model_dim
        self.use_scene = use_scene
        self.text_proj = nn.Linear(text_dim, model_dim)
        self.text_norm = RMSNorm(model_dim)
        self.type_embedding = nn.Embedding(2, model_dim)  # 0 = text, 1 = scene
        self.null_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        nn.init.normal_(self.text_proj.weight, std=0.02)
        nn.init.zeros_(self.text_proj.bias)
        nn.init.normal_(self.type_embedding.weight, std=0.02)
        nn.init.normal_(self.null_token, std=0.02)

    def forward(
        self,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        scene_emb: torch.Tensor | None = None,
        scene_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        text_emb: (B, L, text_dim)
        text_mask: (B, L) bool, True = valid
        scene_emb: optional (B, S, model_dim)
        scene_mask: optional (B, S) bool, True = valid
        Returns cond (B, T, model_dim), mask (B, T) bool.
        """
        if text_emb.shape[0] != text_mask.shape[0]:
            raise ValueError("text_emb and text_mask batch sizes differ")
        mask = text_mask.to(dtype=torch.bool)
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("Every text sequence needs at least one valid token")
        x = self.text_norm(self.text_proj(text_emb.to(self.text_proj.weight.dtype)))
        x = x + self.type_embedding.weight[0][None, None, :]
        parts = [x]
        masks = [mask]
        if self.use_scene and scene_emb is not None:
            if scene_mask is None:
                scene_mask = torch.ones(
                    scene_emb.shape[:2], dtype=torch.bool, device=scene_emb.device
                )
            scene_mask = scene_mask.to(dtype=torch.bool)
            if not bool(scene_mask.any(dim=-1).all()):
                raise ValueError("Every scene sequence needs at least one valid token")
            s = scene_emb.to(x.dtype) + self.type_embedding.weight[1][None, None, :]
            parts.append(s)
            masks.append(scene_mask)
        return torch.cat(parts, dim=1), torch.cat(masks, dim=1)

    def null_condition(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self.null_token.to(device=device, dtype=dtype).expand(batch_size, 1, self.model_dim)
        mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        return cond, mask

    def apply_condition_dropout(
        self,
        cond: torch.Tensor,
        mask: torch.Tensor,
        p: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace a random subset of rows with the learned null token.

        Branchless (masked select instead of host-synced indexing) so the
        null token stays in the autograd graph every step (DDP-safe with
        find_unused_parameters=False) and no GPU->CPU sync is needed.
        Dropped rows collapse to a single valid token (position 0), so masked
        probabilities are exactly equivalent to unconditional conditioning.
        """
        b, t, dim = cond.shape
        if p <= 0.0:
            drop = torch.zeros(b, dtype=torch.bool, device=cond.device)
        else:
            if generator is not None:
                rnd = torch.rand(b, device=cond.device, generator=generator)
            else:
                rnd = torch.rand(b, device=cond.device)
            drop = rnd < p
        # Build the null row from the learned token without indexing/assignment
        # so gradients reach null_token even when no row is dropped (p <= 0 or
        # a lucky batch with zero drops).
        null_tok = self.null_token.to(device=cond.device, dtype=cond.dtype)
        null_first = null_tok.expand(b, 1, -1)
        if t > 1:
            null_rest = cond.new_zeros((b, t - 1, dim))
            null_row = torch.cat([null_first, null_rest], dim=1)
        else:
            null_row = null_first
        null_mask = torch.zeros_like(mask, dtype=torch.bool)
        null_mask[:, 0] = True
        cond_out = torch.where(drop[:, None, None], null_row, cond)
        mask_out = torch.where(drop[:, None], null_mask, mask.to(dtype=torch.bool))
        return cond_out, mask_out
