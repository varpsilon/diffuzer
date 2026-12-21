"""Rectified Flow mathematics, loss, time embedding, and sampler tests."""

from __future__ import annotations

import math

import pytest
import torch

from diffuzer.flow import (
    euler_integrate,
    euler_sample,
    heun_integrate,
    heun_sample,
    interpolate,
    make_guided_velocity_fn,
    per_sample_loss,
    rectified_flow_batch,
    rectified_flow_loss,
    sample_time,
    velocity_target,
)
from diffuzer.models.time_embedding import TimestepEmbedder, sinusoidal_embedding


def test_interpolation_endpoints_and_formula():
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 8, 8)
    x1 = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.0, 1.0])
    assert torch.allclose(interpolate(x0, x1, t)[0], x0[0])
    assert torch.allclose(interpolate(x0, x1, t)[1], x1[1])
    t = torch.tensor([0.25, 0.75])
    xt = interpolate(x0, x1, t)
    expected = (1 - t.view(2, 1, 1, 1)) * x0 + t.view(2, 1, 1, 1) * x1
    assert torch.allclose(xt, expected)
    with pytest.raises(ValueError):
        interpolate(x0, x1[:1], t)


def test_velocity_target_and_linear_relation():
    torch.manual_seed(1)
    x1 = torch.randn(3, 4, 8, 8)
    x0 = torch.randn(3, 4, 8, 8)
    v = velocity_target(x1, x0)
    assert v.shape == x1.shape
    assert torch.allclose(v, x1 - x0)
    t = torch.rand(3)
    xt = interpolate(x0, x1, t)
    # d x_t / d t = x1 - x0 exactly
    eps = 1e-3
    num = (interpolate(x0, x1, t + eps) - interpolate(x0, x1, t - eps)) / (2 * eps)
    assert torch.allclose(num, v, atol=5e-3)
    with pytest.raises(ValueError):
        velocity_target(x1, x0[:1])


def test_loss_values_and_stability():
    v_pred = torch.zeros(2, 4, 4, 4)
    v_target = torch.ones(2, 4, 4, 4) * 2.0
    loss = rectified_flow_loss(v_pred, v_target)
    assert float(loss) == pytest.approx(4.0)
    assert float(rectified_flow_loss(v_target, v_target)) == 0.0
    assert float(rectified_flow_loss(v_pred, v_target, reduction="sum")) == pytest.approx(
        4.0 * v_pred.numel()
    )
    ps = per_sample_loss(v_pred, v_target)
    assert ps.shape == (2,) and torch.allclose(ps, torch.full((2,), 4.0))
    with pytest.raises(ValueError):
        rectified_flow_loss(v_pred, v_target[:1])
    # fp16 inputs produce a finite float32 loss
    loss16 = rectified_flow_loss(v_pred.half(), v_target.half())
    assert torch.isfinite(loss16) and loss16.dtype == torch.float32


def test_rectified_flow_batch_shapes_and_generator_determinism():
    x1 = torch.randn(3, 4, 32, 32)
    g1 = torch.Generator().manual_seed(9)
    g2 = torch.Generator().manual_seed(9)
    b1 = rectified_flow_batch(x1, generator=g1)
    b2 = rectified_flow_batch(x1, generator=g2)
    assert b1["x_t"].shape == x1.shape
    assert b1["v_target"].shape == x1.shape
    assert b1["x0"].shape == x1.shape
    assert b1["t"].shape == (3,)
    assert torch.equal(b1["x0"], b2["x0"])
    assert torch.equal(b1["t"], b2["t"])
    assert torch.allclose(
        b1["x_t"], interpolate(b1["x0"], b1["x1"], b1["t"])
    )
    assert torch.allclose(b1["v_target"], b1["x1"] - b1["x0"])
    # Reconstruct x1 from xt and target: x1 = xt + (1-t)*v
    recon = b1["x_t"] + (1 - b1["t"].view(3, 1, 1, 1)) * b1["v_target"]
    assert torch.allclose(recon, x1, atol=1e-6)
    assert ((b1["t"] >= 0) & (b1["t"] <= 1)).all()
    with pytest.raises(ValueError):
        rectified_flow_batch(torch.randn(2, 4, 8))


def test_time_sampling_distributions():
    g = torch.Generator().manual_seed(3)
    t = sample_time(1000, torch.device("cpu"), "uniform", generator=g)
    assert t.shape == (1000,)
    assert t.min() >= 0.0 and t.max() <= 1.0
    assert t.std() > 0.2
    g = torch.Generator().manual_seed(4)
    tl = sample_time(1000, torch.device("cpu"), "logit_normal", generator=g)
    assert tl.min() > 0.0 and tl.max() < 1.0
    # logit-normal concentrates near 0.5
    assert abs(float(tl.mean()) - 0.5) < 0.1
    with pytest.raises(ValueError):
        sample_time(4, torch.device("cpu"), "bad")


def test_time_embedding_shapes_and_distinctness():
    emb = sinusoidal_embedding(torch.tensor([0.0, 0.5, 1.0]), 32)
    assert emb.shape == (3, 32)
    assert torch.isfinite(emb).all()
    assert not torch.allclose(emb[0], emb[1])
    assert not torch.allclose(emb[1], emb[2])
    # determinism
    assert torch.equal(emb, sinusoidal_embedding(torch.tensor([0.0, 0.5, 1.0]), 32))
    torch.manual_seed(0)
    mlp = TimestepEmbedder(32, freq_dim=16)
    out = mlp(torch.tensor([0.1, 0.9]))
    assert out.shape == (2, 32)
    assert not torch.allclose(out[0], out[1])
    with pytest.raises(ValueError):
        sinusoidal_embedding(torch.tensor([0.5]), 31)


def test_euler_direction_and_analytic_exactness():
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 32, 32)
    x1 = torch.randn(2, 4, 32, 32)
    v = x1 - x0
    # Constant velocity field dx/dt = v integrates exactly over [0,1].
    out = euler_sample(lambda x, t: v, x0, steps=1)
    assert torch.allclose(out, x1, atol=1e-6)
    out30 = euler_sample(lambda x, t: v, x0, steps=30)
    assert torch.allclose(out30, x1, atol=1e-5)
    # Wrong sign would move away from the data latent.
    wrong = x0 - v
    assert not torch.allclose(out30, wrong, atol=1e-2)
    # Time passed to velocity_fn starts at 0 and increases.
    times = []
    euler_sample(lambda x, t: (times.append(float(t[0])), v)[1], x0, steps=4)
    assert times == pytest.approx([0.0, 0.25, 0.5, 0.75])
    # Trajectory has steps+1 tensors
    _, traj = euler_integrate(lambda x, t: v, x0, steps=3, return_trajectory=True)
    assert len(traj) == 4
    with pytest.raises(ValueError):
        euler_integrate(lambda x, t: v, x0, steps=0)
    with pytest.raises(ValueError):
        euler_integrate(lambda x, t: v, x0, steps=3, t_start=1.0, t_end=0.0)
    with pytest.raises(ValueError):
        euler_sample(lambda x, t: x[:, :1], x0, steps=2)


def test_heun_exact_for_constant_and_linear_in_time_fields():
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 16, 16)
    x1 = torch.randn(2, 4, 16, 16)
    v_const = x1 - x0
    # Constant field: Heun is exact in a single step (same as Euler).
    out = heun_sample(lambda x, t: v_const, x0, steps=1)
    assert torch.allclose(out, x1, atol=1e-6)

    # Field v(x, t) = t (x-independent): exact solution is x0 + 1/2.
    # Heun telescopes to the exact integral for fields linear in t.
    exact = x0 + 0.5
    out_lin = heun_sample(lambda x, t: t.view(-1, 1, 1, 1).expand_as(x), x0, steps=30)
    assert torch.allclose(out_lin, exact, atol=1e-6)
    # Euler on the same field carries an O(dt) discretization error.
    out_euler = euler_sample(lambda x, t: t.view(-1, 1, 1, 1).expand_as(x), x0, steps=30)
    assert not torch.allclose(out_euler, exact, atol=1e-4)
    assert (out_euler - exact).abs().max() > (out_lin - exact).abs().max()


def test_heun_more_accurate_than_euler_on_curved_field():
    torch.manual_seed(0)
    x0 = torch.randn(1, 4, 8, 8)
    # Field v(x, t) = x has the analytic solution x0 * e^t on [0, 1].
    exact = x0 * math.e
    euler_out = euler_sample(lambda x, t: x, x0, steps=10)
    heun_out = heun_sample(lambda x, t: x, x0, steps=10)
    euler_err = (euler_out - exact).abs().max().item()
    heun_err = (heun_out - exact).abs().max().item()
    assert heun_err < euler_err
    assert heun_err < 0.05  # second-order convergence at this step count


def test_heun_validation_times_and_trajectory():
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 8, 8)
    v = torch.randn_like(x0)
    with pytest.raises(ValueError):
        heun_integrate(lambda x, t: v, x0, steps=0)
    with pytest.raises(ValueError):
        heun_integrate(lambda x, t: v, x0, steps=3, t_start=1.0, t_end=0.0)
    with pytest.raises(ValueError):
        heun_sample(lambda x, t: x[:, :1], x0, steps=2)
    # Predictor evaluated at t_i, corrector at t_i + dt, interleaved per step.
    seen: list[float] = []

    def velocity_fn(x, t):
        seen.append(float(t[0]))
        return v

    _, traj = heun_integrate(velocity_fn, x0, steps=4, return_trajectory=True)
    assert len(traj) == 5
    assert seen == pytest.approx([0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0])


def test_cfg_guided_velocity_formula():
    x = torch.zeros(1, 4, 4, 4)
    cond = torch.full((1, 1, 4), 3.0)
    null = torch.full((1, 1, 4), 1.0)
    mask = torch.ones(1, 1, dtype=torch.bool)

    def forward(xx, tt, c, m):
        return torch.full_like(xx, float(c.flatten()[0]))

    for scale in (0.0, 1.0, 3.5, 5.0):
        fn = make_guided_velocity_fn(forward, cond, mask, null, mask, guidance_scale=scale)
        v = fn(x, torch.zeros(1))
        expected = 1.0 + scale * (3.0 - 1.0)
        assert torch.allclose(v, torch.full_like(v, expected))
    # scale=1 is exactly conditional (does not even need unconditional pass)
    fn1 = make_guided_velocity_fn(forward, cond, mask, null, mask, guidance_scale=1.0)
    assert torch.allclose(fn1(x, torch.zeros(1)), torch.full_like(x, 3.0))
    with pytest.raises(ValueError):
        make_guided_velocity_fn(forward, cond, mask, null, mask, guidance_scale=-1.0)
