"""Euler and Heun integrators for Rectified Flow.

Because training uses x0 ~ noise at t=0 and x1 = data at t=1 with target
v = x1 - x0, generation integrates d x / d t = v_theta(x, t, c) from t=0 to
t=1 with positive dt: x_{t+dt} = x_t + dt * v_theta(x_t, t, c).

The Heun integrator is a second-order predictor-corrector upgrade of Euler:
each step evaluates the velocity field twice, which is exact for fields
linear in t and more accurate for curved fields at 2N network evaluations
for N steps.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def euler_integrate(
    velocity_fn: VelocityFn,
    x0: torch.Tensor,
    steps: int = 30,
    *,
    t_start: float = 0.0,
    t_end: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if t_end <= t_start:
        raise ValueError("t_end must be > t_start for forward (noise->data) integration")
    b = x0.shape[0]
    dt = (t_end - t_start) / steps
    x = x0
    traj: list[torch.Tensor] = [x] if return_trajectory else []
    for i in range(steps):
        t_val = t_start + i * dt
        t = torch.full((b,), t_val, device=x0.device, dtype=torch.float32)
        v = velocity_fn(x, t)
        if v.shape != x.shape:
            raise ValueError(f"velocity shape {tuple(v.shape)} != x shape {tuple(x.shape)}")
        x = x + dt * v
        if return_trajectory:
            traj.append(x)
    if return_trajectory:
        return x, traj
    return x


def heun_integrate(
    velocity_fn: VelocityFn,
    x0: torch.Tensor,
    steps: int = 30,
    *,
    t_start: float = 0.0,
    t_end: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Second-order Heun (improved Euler) integration of d x / d t = v(x, t).

    Per step, from (x_t, t):

        k1 = v(x_t, t)                 # predictor slope
        x_pred = x_t + dt * k1
        k2 = v(x_pred, t + dt)         # corrector slope at the step end
        x_{t+dt} = x_t + dt/2 * (k1 + k2)

    Costs two velocity evaluations per step (2N network calls for N steps).
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if t_end <= t_start:
        raise ValueError("t_end must be > t_start for forward (noise->data) integration")
    b = x0.shape[0]
    dt = (t_end - t_start) / steps
    x = x0
    traj: list[torch.Tensor] = [x] if return_trajectory else []
    for i in range(steps):
        t_val = t_start + i * dt
        t = torch.full((b,), t_val, device=x0.device, dtype=torch.float32)
        t_next = torch.full((b,), t_val + dt, device=x0.device, dtype=torch.float32)
        v1 = velocity_fn(x, t)
        if v1.shape != x.shape:
            raise ValueError(f"velocity shape {tuple(v1.shape)} != x shape {tuple(x.shape)}")
        x_pred = x + dt * v1
        v2 = velocity_fn(x_pred, t_next)
        if v2.shape != x.shape:
            raise ValueError(f"velocity shape {tuple(v2.shape)} != x shape {tuple(x.shape)}")
        x = x + 0.5 * dt * (v1 + v2)
        if return_trajectory:
            traj.append(x)
    if return_trajectory:
        return x, traj
    return x


def euler_sample(
    velocity_fn: VelocityFn,
    x0: torch.Tensor,
    steps: int = 30,
    *,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Convenience wrapper integrating the full [0, 1] flow interval."""
    return euler_integrate(
        velocity_fn,
        x0,
        steps=steps,
        t_start=0.0,
        t_end=1.0,
        return_trajectory=return_trajectory,
    )


def heun_sample(
    velocity_fn: VelocityFn,
    x0: torch.Tensor,
    steps: int = 30,
    *,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Convenience wrapper integrating the full [0, 1] flow interval with Heun."""
    return heun_integrate(
        velocity_fn,
        x0,
        steps=steps,
        t_start=0.0,
        t_end=1.0,
        return_trajectory=return_trajectory,
    )


def make_guided_velocity_fn(
    model_forward: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    null_cond: torch.Tensor,
    null_mask: torch.Tensor,
    guidance_scale: float = 1.0,
) -> VelocityFn:
    """Classifier-free guidance velocity for Rectified Flow.

    v = v_uncond + scale * (v_cond - v_uncond). With scale = 1 this is the
    conditional velocity; with scale > 1 it extrapolates away from the
    unconditional field. Training drops all conditioning with probability
    cond_dropout so both passes are meaningful.
    """
    if guidance_scale < 0:
        raise ValueError("guidance_scale must be >= 0")

    def velocity_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        v_cond = model_forward(x, t, cond, cond_mask)
        if guidance_scale == 1.0:
            return v_cond
        v_uncond = model_forward(x, t, null_cond, null_mask)
        return v_uncond + guidance_scale * (v_cond - v_uncond)

    return velocity_fn
