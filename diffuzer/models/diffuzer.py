"""Top-level Diffuzer model: DiT + conditioning + optional scene encoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..config import ModelConfig
from .conditioning import ConditioningModule
from .dit import DiT
from .scene_encoder import SceneEncoder, collate_scene_tokens


class Diffuzer(nn.Module):
    """Diffuzer velocity-prediction model.

    The model owns only the trainable components (DiT + conditioning + scene
    encoder). The frozen VAE and T5 encoder are external interfaces used by
    caching and inference, never part of the trainable checkpoint.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.dit = DiT(config)
        self.conditioning = ConditioningModule(
            text_dim=config.text_dim,
            model_dim=config.hidden_size,
            use_scene=config.use_scene,
        )
        if config.use_scene:
            self.scene_encoder: SceneEncoder | None = SceneEncoder(
                hidden_size=config.scene_hidden_size,
                depth=config.scene_depth,
                num_heads=config.scene_heads,
                mlp_ratio=config.scene_mlp_ratio,
                max_tokens=config.scene_max_tokens,
                vocab_size=config.scene_vocab_size,
                kind_size=config.scene_kind_size,
                num_freqs=config.scene_num_freqs,
                output_dim=config.hidden_size,
                norm_eps=config.norm_eps,
            )
        else:
            self.scene_encoder = None

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.dit.gradient_checkpointing = enabled

    def _empty_scene_tokens(
        self, batch_size: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        return collate_scene_tokens(
            [None] * batch_size,
            max_tokens=self.config.scene_max_tokens,
            vocab_size=self.config.scene_vocab_size,
            device=device,
        )

    def encode_scene(
        self, scene_tokens: dict[str, torch.Tensor] | None, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.scene_encoder is None:
            return None, None
        if scene_tokens is None:
            scene_tokens = self._empty_scene_tokens(batch_size, device)
        mask = scene_tokens["mask"].to(dtype=torch.bool, device=device)
        emb = self.scene_encoder(
            kind_ids=scene_tokens["kind_ids"].to(device),
            value_ids=scene_tokens["value_ids"].to(device),
            numeric=scene_tokens["numeric"].to(device),
            has_numeric=scene_tokens["has_numeric"].to(device),
            mask=mask,
        )
        return emb, mask

    def encode_condition(
        self,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        scene_tokens: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build conditioning tokens (no dropout). Used for inference/CFG."""
        b = text_emb.shape[0]
        scene_emb, scene_mask = self.encode_scene(scene_tokens, b, text_emb.device)
        return self.conditioning(text_emb, text_mask, scene_emb, scene_mask)

    def null_condition(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.conditioning.null_condition(batch_size, device, dtype)

    def prepare_cross_kv_cache(
        self, cond: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        return self.dit.prepare_cross_kv_cache(cond)

    def forward_with_cond(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cond_mask: torch.Tensor,
        *,
        cross_kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> torch.Tensor:
        return self.dit(
            x_t, t, cond, cond_mask, cross_kv_cache=cross_kv_cache
        )

    @property
    def last_aux_loss(self) -> torch.Tensor | None:
        return self.dit.last_aux_loss

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        scene_tokens: dict[str, torch.Tensor] | None = None,
        cond_dropout: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        x_t: (B, 4, H/8, W/8) interpolated latent (32x32 for 256², 64x64 for 512²)
        t: (B,) time in [0, 1]
        text_emb: (B, L, text_dim)
        text_mask: (B, L) bool
        scene_tokens: optional dict of scene token tensors (see scene_encoder.py)
        cond_dropout: if None, uses config cond_dropout during training only;
                      an explicit float overrides for forced dropout tests.
        Returns velocity with the same shape as x_t.
        """
        b = x_t.shape[0]
        if text_emb.shape[0] != b:
            raise ValueError("text_emb batch size does not match x_t")
        cond, cond_mask = self.encode_condition(text_emb, text_mask, scene_tokens)
        if cond_dropout is None:
            p = self.config.cond_dropout if self.training else 0.0
        else:
            p = cond_dropout
        cond, cond_mask = self.conditioning.apply_condition_dropout(
            cond, cond_mask, p, generator=generator
        )
        return self.forward_with_cond(x_t, t, cond, cond_mask)
