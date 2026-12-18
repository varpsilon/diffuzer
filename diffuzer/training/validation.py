"""Latent-space validation loss for Rectified Flow."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..flow.loss import rectified_flow_loss
from ..flow.rectified_flow import rectified_flow_batch
from .distributed import autocast_context


@torch.no_grad()
def compute_validation_loss(
    model: nn.Module,
    val_loader: DataLoader,
    *,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
    time_distribution: str = "uniform",
    max_batches: int | None = None,
    seed: int = 1234,
) -> dict[str, float]:
    """Evaluate mean Rectified Flow loss on validation latents.

    Noise x0 and time t are drawn from a local generator with a fixed seed so
    repeated validations use identical noise/time samples and remain comparable.
    The validation split is never used for parameter updates.
    """
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        x1 = batch["x1"].to(device, non_blocking=True)
        text_emb = batch["text_emb"].to(device, non_blocking=True)
        text_mask = batch["text_mask"].to(device, non_blocking=True)
        scene_tokens = {
            k: v.to(device, non_blocking=True) for k, v in batch["scene"].items()
        }
        gen = torch.Generator(device=x1.device)
        gen.manual_seed(seed + bi)
        flow = rectified_flow_batch(
            x1, time_distribution=time_distribution, generator=gen
        )
        with autocast_context(device, autocast_dtype):
            v_pred = model(
                flow["x_t"],
                flow["t"],
                text_emb,
                text_mask,
                scene_tokens,
                cond_dropout=0.0,
            )
            loss = rectified_flow_loss(v_pred, flow["v_target"])
        total += float(loss.item()) * x1.shape[0]
        count += x1.shape[0]
    if was_training:
        model.train()
    if count == 0:
        raise ValueError("Validation loader produced no batches")
    return {"val_loss": total / count, "val_samples": count}
