"""Rectified Flow interpolation and velocity targets.

Convention (locked and shared with the sampler):
    x0 ~ N(0, I)   (Gaussian noise latent)
    x1             (real image latent)
    t ~ p(t) on [0, 1]
    x_t = (1 - t) * x0 + t * x1
    v_target = x1 - x0 = d x_t / d t

The network predicts v_theta(x_t, t, c) and the sampler integrates from t=0
(noise) to t=1 (data) with positive time steps.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def sample_time(
    batch_size: int,
    device: torch.device,
    distribution: str = "uniform",
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample t in [0, 1].

    uniform: t ~ U(0, 1) (default, documented in the paper/config).
    logit_normal: t = sigmoid(N(0, 1)), which concentrates training on
    intermediate noise levels (optional alternative).
    """
    if distribution == "uniform":
        if generator is not None:
            t = torch.rand(batch_size, device=generator.device, generator=generator)
            t = t.to(device=device, dtype=dtype)
        else:
            t = torch.rand(batch_size, device=device, dtype=dtype)
        return t
    if distribution == "logit_normal":
        if generator is not None:
            z = torch.randn(batch_size, device=generator.device, generator=generator)
            z = z.to(device=device)
        else:
            z = torch.randn(batch_size, device=device)
        t = torch.sigmoid(z).to(dtype=dtype)
        return t.clamp(1e-4, 1.0 - 1e-4)
    raise ValueError(f"Unknown time distribution: {distribution!r}")


def interpolate(
    x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """Linear interpolation x_t = (1 - t) x0 + t x1 with t broadcast over pixels."""
    if x0.shape != x1.shape:
        raise ValueError(f"x0 {tuple(x0.shape)} and x1 {tuple(x1.shape)} must match")
    if t.shape[0] != x0.shape[0]:
        raise ValueError(f"t batch {t.shape[0]} != x batch {x0.shape[0]}")
    view_shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
    tb = t.to(device=x1.device, dtype=x1.dtype).view(view_shape)
    return (1.0 - tb) * x0 + tb * x1


def velocity_target(x1: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    if x1.shape != x0.shape:
        raise ValueError("x1 and x0 must have identical shapes")
    return x1 - x0


def rectified_flow_batch(
    x1: torch.Tensor,
    *,
    time_distribution: str = "uniform",
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Construct one Rectified Flow training tuple from real latents x1."""
    if x1.ndim != 4:
        raise ValueError(f"x1 must be a 4D latent batch (B,C,H,W), got {tuple(x1.shape)}")
    if generator is not None:
        x0 = torch.randn(
            x1.shape, generator=generator, device=generator.device, dtype=x1.dtype
        ).to(device=x1.device)
    else:
        x0 = torch.randn_like(x1)
    t = sample_time(
        x1.shape[0], x1.device, distribution=time_distribution, generator=generator
    )
    x_t = interpolate(x0, x1, t)
    v_target = velocity_target(x1, x0)
    # Explicit invariants: all tensors share the latent shape and differ only
    # in time dimensions where expected.
    assert x_t.shape == x1.shape
    assert v_target.shape == x1.shape
    assert t.shape == (x1.shape[0],)
    return {
        "x0": x0,
        "x1": x1,
        "t": t,
        "x_t": x_t,
        "v_target": v_target,
    }
