"""Exponential moving average of model parameters."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMA:
    """Maintains a full EMA copy of the model for validation and sampling."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 <= decay <= 1.0:
            raise ValueError("EMA decay must be in [0, 1]")
        self.decay = float(decay)
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.ema_model.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        # Update in-place without gradients. Params are paired by order and
        # verified by shape; names are not stored to keep memory overhead low.
        model_params = list(model.parameters())
        ema_params = list(self.ema_model.parameters())
        if len(model_params) != len(ema_params):
            raise RuntimeError("EMA model structure does not match model")
        decay = self.decay
        for p_ema, p in zip(ema_params, model_params):
            if p_ema.shape != p.shape:
                raise RuntimeError("EMA parameter shape mismatch")
            p_ema.mul_(decay).add_(p.detach().to(dtype=p_ema.dtype), alpha=1.0 - decay)
        self.num_updates += 1

    def state_dict(self) -> dict:
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.ema_model.load_state_dict(state_dict, strict=True)

    def to(self, device) -> "EMA":
        self.ema_model.to(device)
        return self
