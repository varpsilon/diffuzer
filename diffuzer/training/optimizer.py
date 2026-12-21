"""AdamW parameter groups and warmup + cosine learning-rate schedule."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def build_optimizer(
    model: nn.Module,
    *,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> AdamW:
    """Create AdamW with no weight decay on 1D params (norms, biases)."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=learning_rate, betas=betas, eps=eps)


def cosine_with_warmup_lambda(
    warmup_steps: int, total_steps: int, min_lr_ratio: float
) -> callable:
    """Lambda for LambdaLR: linear warmup then cosine decay to min_lr_ratio."""

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return min_lr_ratio
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def build_scheduler(
    optimizer: AdamW,
    *,
    warmup_steps: int = 500,
    total_steps: int = 30000,
    min_lr: float = 1e-6,
    base_lr: float | None = None,
):
    if base_lr is None:
        base_lr = optimizer.param_groups[0]["lr"]
    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    if min_lr < 0 or min_lr > base_lr:
        raise ValueError("min_lr must be in [0, base_lr]")
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    ratio = min_lr / base_lr
    return LambdaLR(
        optimizer,
        lr_lambda=cosine_with_warmup_lambda(warmup_steps, total_steps, ratio),
    )


def set_scheduler_position(
    scheduler: LambdaLR,
    optimizer: torch.optim.Optimizer,
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr: float,
    base_lr: float,
) -> float:
    """Place a freshly built cosine scheduler at ``step`` without replaying.

    Used by warm-start runs that start at a non-zero optimizer step (e.g. the
    v1 30k checkpoint continuing to the 40k schedule horizon).
    """
    if step < 0:
        raise ValueError("step must be >= 0")
    if base_lr <= 0 or min_lr < 0 or min_lr > base_lr:
        raise ValueError("invalid learning rate bounds")
    ratio = min_lr / base_lr
    lr = float(
        base_lr
        * cosine_with_warmup_lambda(warmup_steps, total_steps, ratio)(int(step))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    scheduler.last_epoch = int(step)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = [lr for _ in optimizer.param_groups]
    return lr


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
