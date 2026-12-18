"""Rectified Flow velocity-prediction loss."""

from __future__ import annotations

import torch


def rectified_flow_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """L = E[||v_pred - v_target||_2^2].

    Computed in float32 for numerical stability under fp16/bf16 autocast.
    """
    if v_pred.shape != v_target.shape:
        raise ValueError(
            f"v_pred shape {tuple(v_pred.shape)} != v_target shape {tuple(v_target.shape)}"
        )
    diff = v_pred.float() - v_target.float()
    if reduction == "mean":
        return diff.pow(2).mean()
    if reduction == "sum":
        return diff.pow(2).sum()
    if reduction == "none":
        return diff.pow(2)
    raise ValueError(f"Unknown reduction: {reduction!r}")


def per_sample_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
    """Per-example mean squared velocity error: returns (B,)."""
    if v_pred.shape != v_target.shape:
        raise ValueError("v_pred and v_target shapes differ")
    diff = v_pred.float() - v_target.float()
    return diff.pow(2).flatten(1).mean(dim=1)
