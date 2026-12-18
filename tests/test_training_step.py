"""Training step, optimizer, clipping, EMA, AMP, accumulation, and recovery tests."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch

from diffuzer.config import DiffuzerConfig
from diffuzer.data.dataset import ManifestDataset
from diffuzer.flow import rectified_flow_batch, rectified_flow_loss
from diffuzer.models import Diffuzer
from diffuzer.training.checkpoint import resolve_resume_path, save_checkpoint, verify_checkpoint
from diffuzer.training.ema import EMA
from diffuzer.training.optimizer import build_optimizer, build_scheduler, cosine_with_warmup_lambda
from diffuzer.training.trainer import Trainer
from diffuzer.utils.reproducibility import seed_everything

from conftest import make_config, make_tiny_dataset


def _datasets(cfg: DiffuzerConfig):
    train = ManifestDataset(
        cfg.data.manifest,
        "train",
        latent_cache_dir=cfg.data.latent_cache_dir,
        text_cache_dir=cfg.data.text_cache_dir,
        scene_max_tokens=cfg.model.scene_max_tokens,
        scene_vocab_size=cfg.model.scene_vocab_size,
        expected_text_dim=cfg.model.text_dim,
        expected_text_max_len=cfg.model.text_max_len,
        expected_latent_size=cfg.model.latent_size,
    )
    val = ManifestDataset(
        cfg.data.manifest,
        "val",
        latent_cache_dir=cfg.data.latent_cache_dir,
        text_cache_dir=cfg.data.text_cache_dir,
        scene_max_tokens=cfg.model.scene_max_tokens,
        scene_vocab_size=cfg.model.scene_vocab_size,
        expected_text_dim=cfg.model.text_dim,
        expected_text_max_len=cfg.model.text_max_len,
        expected_latent_size=cfg.model.latent_size,
    )
    return train, val


def _trainer(tmp_path, dataset, model_cfg, **overrides):
    cfg = make_config(
        tmp_path,
        model_cfg,
        manifest=dataset["manifest"],
        latent_dir=dataset["latent_dir"],
        text_dir=dataset["text_dir"],
        **overrides,
    )
    train_ds, val_ds = _datasets(cfg)
    seed_everything(cfg.training.seed)
    model = Diffuzer(cfg.model)
    trainer = Trainer(cfg, model, train_ds, val_ds, device="cpu")
    return cfg, trainer


def test_forward_backward_loss_and_optimizer_update(tmp_path, tiny_model_config, tiny_dataset):
    cfg = make_config(
        tmp_path,
        tiny_model_config,
        manifest=tiny_dataset["manifest"],
        latent_dir=tiny_dataset["latent_dir"],
        text_dir=tiny_dataset["text_dir"],
    )
    train_ds, _ = _datasets(cfg)
    batch = torch.utils.data.default_collate([train_ds[i] for i in range(2)])
    seed_everything(0)
    model = Diffuzer(tiny_model_config)
    model.train()
    flow = rectified_flow_batch(batch["x1"])
    text_emb = batch["text_emb"]
    text_mask = batch["text_mask"]
    scene = batch["scene"]
    v_pred = model(flow["x_t"], flow["t"], text_emb, text_mask, scene, cond_dropout=0.0)
    assert v_pred.shape == flow["v_target"].shape
    loss = rectified_flow_loss(v_pred, flow["v_target"])
    assert torch.isfinite(loss) and float(loss.detach()) > 0
    optimizer = build_optimizer(model, learning_rate=1e-3)
    optimizer.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)
    before = [p.detach().clone() for p in model.parameters()]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    changed = any(not torch.allclose(a, b.detach()) for a, b in zip(before, model.parameters()))
    assert changed


def test_gradient_checkpointing_matches_plain(tiny_model_config, tiny_dataset, tmp_path):
    cfg = make_config(
        tmp_path,
        tiny_model_config,
        manifest=tiny_dataset["manifest"],
        latent_dir=tiny_dataset["latent_dir"],
        text_dir=tiny_dataset["text_dir"],
    )
    train_ds, _ = _datasets(cfg)
    batch = torch.utils.data.default_collate([train_ds[i] for i in range(2)])
    seed_everything(11)
    m_plain = Diffuzer(tiny_model_config)
    seed_everything(11)
    m_ckpt = Diffuzer(tiny_model_config)
    m_plain.train()
    m_ckpt.train()
    m_ckpt.set_gradient_checkpointing(True)
    x1 = batch["x1"]
    gen = torch.Generator().manual_seed(5)
    flow = rectified_flow_batch(x1, generator=gen)
    loss1 = rectified_flow_loss(
        m_plain(flow["x_t"], flow["t"], batch["text_emb"], batch["text_mask"], batch["scene"], cond_dropout=0.0),
        flow["v_target"],
    )
    loss2 = rectified_flow_loss(
        m_ckpt(flow["x_t"], flow["t"], batch["text_emb"], batch["text_mask"], batch["scene"], cond_dropout=0.0),
        flow["v_target"],
    )
    assert torch.allclose(loss1, loss2, atol=1e-5)
    loss1.backward()
    loss2.backward()
    for p1, p2 in zip(m_plain.parameters(), m_ckpt.parameters()):
        if p1.grad is not None:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_scheduler_warmup_and_cosine_decay():
    lam = cosine_with_warmup_lambda(warmup_steps=4, total_steps=14, min_lr_ratio=0.1)
    vals = [lam(s) for s in range(15)]
    assert vals[0] == pytest.approx(0.25)
    assert vals[3] == pytest.approx(1.0)
    assert vals[4] == pytest.approx(1.0)
    assert vals[9] == pytest.approx(0.55, abs=1e-6)  # 0.1 + 0.9*0.5*(1+cos(pi/2)) = 0.55
    assert vals[-1] == pytest.approx(0.1)
    # Monotonic non-increasing after warmup
    assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(4, 14))

    model = torch.nn.Linear(4, 4)
    opt = build_optimizer(model, learning_rate=1e-3, weight_decay=0.01)
    sched = build_scheduler(opt, warmup_steps=2, total_steps=4, min_lr=1e-4, base_lr=1e-3)
    lrs = []
    for _ in range(4):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    # warmup reaches base lr, then cosine decays to min_lr
    assert lrs[0] == pytest.approx(1e-3, rel=1e-6)
    assert lrs[1] == pytest.approx(1e-3, rel=1e-6)
    assert lrs[2] >= lrs[3]
    assert lrs[-1] == pytest.approx(1e-4, rel=1e-6)
    with pytest.raises(ValueError):
        build_scheduler(opt, total_steps=4, min_lr=1.0, base_lr=1e-3)


def test_ema_update_math_and_state_restore(tmp_path, tiny_model_config):
    seed_everything(0)
    model = Diffuzer(tiny_model_config)
    ema = EMA(model, decay=0.9)
    assert all(not p.requires_grad for p in ema.ema_model.parameters())
    first_name, first_param = next(model.named_parameters())
    old_ema = dict(ema.ema_model.named_parameters())[first_name].detach().clone()
    with torch.no_grad():
        first_param.add_(1.0)
    new_val = first_param.detach().clone()
    ema.update(model)
    updated = dict(ema.ema_model.named_parameters())[first_name].detach()
    assert torch.allclose(updated, 0.9 * old_ema + 0.1 * new_val)
    assert ema.num_updates == 1
    # state dict restores
    ema2 = EMA(model, decay=0.9)
    ema2.load_state_dict(ema.state_dict())
    for p1, p2 in zip(ema.ema_model.parameters(), ema2.ema_model.parameters()):
        assert torch.allclose(p1, p2)


def test_gradient_clipping_bounds_norm(tiny_model, tiny_model_config):
    model = tiny_model
    x = torch.randn(2, 4, 32, 32)
    t = torch.rand(2)
    text = torch.randn(2, 16, tiny_model_config.text_dim)
    mask = torch.ones(2, 16, dtype=torch.bool)
    loss = rectified_flow_loss(
        model(x, t, text, mask, None, cond_dropout=0.0), torch.randn_like(x)
    )
    loss.backward()
    total_before = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
    assert float(total_before) > 0.25
    total_after = torch.sqrt(
        sum((p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None), torch.tensor(0.0))
    )
    assert float(total_after) <= 0.25 + 1e-4


def test_mixed_precision_cpu_bf16(tiny_model, tiny_model_config):
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            x = torch.randn(2, 4, 32, 32)
            t = torch.rand(2)
            text = torch.randn(2, 16, tiny_model_config.text_dim)
            mask = torch.ones(2, 16, dtype=torch.bool)
            v = tiny_model(x, t, text, mask, None, cond_dropout=0.0)
            loss = rectified_flow_loss(v, torch.randn_like(x))
        loss.backward()
    except Exception as e:  # pragma: no cover - depends on CPU bf16 support
        pytest.skip(f"CPU bf16 autocast unsupported: {e}")
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in tiny_model.parameters())


def test_trainer_step_counting_and_accumulation(tmp_path, tiny_model_config, tiny_dataset):
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=4,
        effective_batch_size=4,
        micro_batch_size=2,
        validate_every=2,
        val_batches=1,
        checkpoint_every=2,
    )
    assert trainer.grad_accum_steps == 2
    assert trainer.resolved_precision == "fp32"
    calls = {"n": 0}
    orig_step = trainer.optimizer.step

    def counted_step(*args, **kwargs):
        calls["n"] += 1
        return orig_step(*args, **kwargs)

    trainer.optimizer.step = counted_step
    with warnings.catch_warnings():
        # Overriding optimizer.step on the instance triggers a benign PyTorch
        # optimizer/scheduler ordering warning.
        warnings.filterwarnings("ignore", message="Seems like `optimizer.step\\(\\)` has been overridden")
        result = trainer.train()
    assert result["step"] == 4
    assert calls["n"] == 4  # one optimizer step per effective batch
    assert result["images_processed"] == 4 * 4
    assert trainer.scheduler.last_epoch == 4
    # AdamW state step count confirms each parameter received 4 optimizer updates.
    opt_state = trainer.optimizer.state_dict()["state"]
    first_param = next(iter(opt_state.values()))
    assert int(first_param["step"]) == 4
    assert trainer.last_saved_step == 4
    latest = resolve_resume_path(cfg.training.output_dir, "auto")
    assert latest is not None and verify_checkpoint(latest)
    records = [
        json.loads(line)
        for line in (Path(cfg.training.output_dir) / "logs" / "metrics.jsonl").read_text().splitlines()
    ]
    train_records = [r for r in records if r["type"] == "train"]
    assert [r["step"] for r in train_records] == [1, 2, 3, 4]
    val_records = [r for r in records if r["type"] == "validation"]
    assert len(val_records) == 2
    assert all(r["val_loss"] > 0 for r in val_records)
    assert all(p.requires_grad for p in trainer.raw_model.parameters() if p.numel() > 0)


def test_checkpoint_resume_reproduces_uninterrupted_training(
    tmp_path, tiny_model_config, tiny_dataset
):
    # A: uninterrupted 4 steps
    cfg_a, trainer_a = _trainer(
        tmp_path / "a",
        tiny_dataset,
        tiny_model_config,
        max_steps=4,
        effective_batch_size=4,
        micro_batch_size=2,
        warmup_steps=2,
        validate_every=2,
        val_batches=1,
        checkpoint_every=2,
        gradient_checkpointing=False,
        seed=777,
    )
    res_a = trainer_a.train()
    assert res_a["step"] == 4

    # B: same 4-step schedule horizon, but stopped after 2 steps (simulated
    # session interruption); C: resume from latest to step 4.
    cfg_b, trainer_b = _trainer(
        tmp_path / "b",
        tiny_dataset,
        tiny_model_config,
        max_steps=4,
        effective_batch_size=4,
        micro_batch_size=2,
        warmup_steps=2,
        validate_every=2,
        val_batches=1,
        checkpoint_every=2,
        gradient_checkpointing=False,
        seed=777,
    )
    trainer_b.train(stop_at_step=2)
    assert trainer_b.step == 2
    ckpt = resolve_resume_path(cfg_b.training.output_dir, "auto")
    assert ckpt is not None and verify_checkpoint(ckpt)

    cfg_c = make_config(
        tmp_path / "b",
        tiny_model_config,
        manifest=tiny_dataset["manifest"],
        latent_dir=tiny_dataset["latent_dir"],
        text_dir=tiny_dataset["text_dir"],
        max_steps=4,
        effective_batch_size=4,
        micro_batch_size=2,
        warmup_steps=2,
        validate_every=2,
        val_batches=1,
        checkpoint_every=2,
        gradient_checkpointing=False,
        seed=777,
        resume="auto",
    )
    train_c, val_c = _datasets(cfg_c)
    seed_everything(777)
    model_c = Diffuzer(cfg_c.model)
    trainer_c = Trainer(cfg_c, model_c, train_c, val_c, device="cpu")
    assert trainer_c.step == 2
    res_c = trainer_c.train()
    assert res_c["step"] == 4

    # Model weights, EMA weights, optimizer and scheduler match uninterrupted run.
    for p_a, p_c in zip(trainer_a.raw_model.parameters(), trainer_c.raw_model.parameters()):
        assert torch.allclose(p_a, p_c, atol=1e-6, rtol=1e-5)
    for p_a, p_c in zip(trainer_a.ema.ema_model.parameters(), trainer_c.ema.ema_model.parameters()):
        assert torch.allclose(p_a, p_c, atol=1e-6, rtol=1e-5)
    assert trainer_a.scheduler.last_epoch == trainer_c.scheduler.last_epoch == 4
    sd_a, sd_c = trainer_a.optimizer.state_dict(), trainer_c.optimizer.state_dict()
    for key in sd_a["state"]:
        s_a = sd_a["state"][key]["step"]
        s_c = sd_c["state"][key]["step"]
        assert torch.equal(torch.as_tensor(s_a), torch.as_tensor(s_c))


def test_resume_rejects_mismatched_model_config(tmp_path, tiny_model_config, tiny_dataset):
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=1,
        effective_batch_size=4,
        micro_batch_size=2,
        checkpoint_every=1,
    )
    trainer.train()
    cfg_bad = make_config(
        tmp_path,
        tiny_model_config.model_copy(update={"depth": 3}),
        manifest=tiny_dataset["manifest"],
        latent_dir=tiny_dataset["latent_dir"],
        text_dir=tiny_dataset["text_dir"],
        max_steps=2,
        effective_batch_size=4,
        micro_batch_size=2,
        checkpoint_every=1,
        resume="auto",
    )
    train_bad, val_bad = _datasets(cfg_bad)
    with pytest.raises(ValueError, match="configuration does not match"):
        Trainer(cfg_bad, Diffuzer(cfg_bad.model), train_bad, val_bad, device="cpu")


def test_text_only_ablation_training_path(tmp_path, tiny_model_config, tiny_dataset):
    model_cfg = tiny_model_config.model_copy(update={"use_scene": False})
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        model_cfg,
        max_steps=2,
        effective_batch_size=4,
        micro_batch_size=2,
    )
    assert trainer.raw_model.scene_encoder is None
    result = trainer.train()
    assert result["step"] == 2
    # Checkpoint config records use_scene=False
    ckpt = resolve_resume_path(cfg.training.output_dir, "auto")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload["config"]["model"]["use_scene"] is False


def test_all_parameters_receive_grad_for_static_ddp_graph(
    tmp_path, tiny_model_config, tiny_dataset
):
    """find_unused_parameters=False requires every parameter in each backward."""
    for use_scene in (True, False):
        cfg = make_config(
            tmp_path / f"static_{use_scene}",
            tiny_model_config.model_copy(update={"use_scene": use_scene}),
            manifest=tiny_dataset["manifest"],
            latent_dir=tiny_dataset["latent_dir"],
            text_dir=tiny_dataset["text_dir"],
            max_steps=1,
            effective_batch_size=4,
            micro_batch_size=2,
        )
        seed_everything(0)
        model = Diffuzer(cfg.model)
        model.train()
        x = torch.randn(2, 4, 32, 32)
        t = torch.rand(2)
        text = torch.randn(2, 16, cfg.model.text_dim)
        mask = torch.ones(2, 16, dtype=torch.bool)
        loss = rectified_flow_loss(
            model(x, t, text, mask, None, cond_dropout=0.0), torch.randn_like(x)
        )
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        assert not missing, f"use_scene={use_scene} missing grads: {missing}"


def test_trainer_with_gradient_checkpointing_runs(tmp_path, tiny_model_config, tiny_dataset):
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=2,
        effective_batch_size=4,
        micro_batch_size=2,
        gradient_checkpointing=True,
    )
    result = trainer.train()
    assert result["step"] == 2
    assert all(torch.isfinite(p).all() for p in trainer.raw_model.parameters())


def test_best_validation_save_does_not_skip_final_step_checkpoint(
    tmp_path, tiny_model_config, tiny_dataset
):
    # Validation lands on a non-checkpoint step and produces the first best
    # value. Saving best.pt must not mark the step as saved, otherwise the
    # end-of-training checkpoint/latest link/state.json would be skipped.
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=2,
        effective_batch_size=4,
        micro_batch_size=2,
        validate_every=2,
        val_batches=1,
        checkpoint_every=10,
    )
    result = trainer.train()
    assert result["step"] == 2
    ckpt_dir = Path(cfg.training.output_dir) / "checkpoints"
    assert (ckpt_dir / "best.pt").exists()
    latest = resolve_resume_path(cfg.training.output_dir, "auto")
    assert latest is not None and latest.name == "latest.pt"
    payload = torch.load(latest, map_location="cpu", weights_only=False)
    assert payload["step"] == 2
    state = json.loads((ckpt_dir / "state.json").read_text())
    assert state["step"] == 2
    assert state["best_val_loss"] == pytest.approx(result["best_val_loss"])
    assert trainer.last_saved_step == 2


def test_resume_prefers_state_json_best_for_same_step(
    tmp_path, tiny_model_config, tiny_dataset, monkeypatch
):
    import diffuzer.training.trainer as trainer_mod

    losses = iter([2.0, 1.0])

    def fake_validation(*args, **kwargs):
        return {"val_loss": next(losses), "val_samples": 1}

    monkeypatch.setattr(trainer_mod, "compute_validation_loss", fake_validation)
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=2,
        effective_batch_size=4,
        micro_batch_size=2,
        validate_every=1,
        val_batches=1,
        checkpoint_every=2,
    )
    result = trainer.train()
    assert result["best_val_loss"] == pytest.approx(1.0)
    ckpt_dir = Path(cfg.training.output_dir) / "checkpoints"
    # Periodic step_2 checkpoint is written before its validation: its metadata
    # still carries 2.0, while state.json is updated to 1.0 by that validation.
    latest = resolve_resume_path(cfg.training.output_dir, "auto")
    assert latest is not None
    payload = torch.load(latest, map_location="cpu", weights_only=False)
    assert payload["step"] == 2
    assert payload["metadata"]["best_val_loss"] == pytest.approx(2.0)
    state = json.loads((ckpt_dir / "state.json").read_text())
    assert state["step"] == 2
    assert state["best_val_loss"] == pytest.approx(1.0)

    train_ds, val_ds = _datasets(cfg)
    model2 = Diffuzer(cfg.model)
    resumed = Trainer(
        cfg, model2, train_ds, val_ds, device="cpu", resume_path=latest
    )
    assert resumed.step == 2
    assert resumed.best_val_loss == pytest.approx(1.0)


def test_resume_reads_checkpoint_payload_once(
    tmp_path, tiny_model_config, tiny_dataset, monkeypatch
):
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=1,
        effective_batch_size=4,
        micro_batch_size=2,
        checkpoint_every=1,
    )
    trainer.train()
    ckpt = resolve_resume_path(cfg.training.output_dir, "auto")
    assert ckpt is not None

    calls = {"n": 0}
    orig_load = torch.load

    def counted_load(*args, **kwargs):
        calls["n"] += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted_load)
    train_ds, val_ds = _datasets(cfg)
    seed_everything(cfg.training.seed)
    model2 = Diffuzer(cfg.model)
    resumed = Trainer(
        cfg, model2, train_ds, val_ds, device="cpu", resume_path=ckpt
    )
    assert resumed.step == 1
    assert calls["n"] == 1


def test_amp_skipped_step_skips_ema_and_records_flag(
    tmp_path, tiny_model_config, tiny_dataset
):
    cfg, trainer = _trainer(
        tmp_path,
        tiny_dataset,
        tiny_model_config,
        max_steps=3,
        effective_batch_size=4,
        micro_batch_size=2,
        validate_every=0,
        checkpoint_every=0,
        gradient_checkpointing=False,
    )

    class FakeScaler:
        """Simulate GradScaler backoff on overflow during optimizer step 2."""

        def __init__(self):
            self.scale_value = 1024.0
            self.step_calls = 0
            self._skip_current = False

        def is_enabled(self):
            return True

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            return None

        def step(self, optimizer):
            self.step_calls += 1
            self._skip_current = self.step_calls == 2
            if not self._skip_current:
                optimizer.step()

        def update(self):
            if self._skip_current:
                self.scale_value *= 0.5
                self._skip_current = False

        def get_scale(self):
            return self.scale_value

        def state_dict(self):
            return {"scale": self.scale_value}

        def load_state_dict(self, state):
            self.scale_value = float(state["scale"])

    scaler = FakeScaler()
    trainer.scaler = scaler
    result = trainer.train()
    assert result["step"] == 3
    assert scaler.step_calls == 3
    # EMA skipped on step 2, scheduler still aligned to the step count.
    assert trainer.ema.num_updates == 2
    assert trainer.scheduler.last_epoch == 3
    first_opt_state = next(iter(trainer.optimizer.state_dict()["state"].values()))
    assert int(first_opt_state["step"]) == 2
    records = [
        json.loads(line)
        for line in (Path(cfg.training.output_dir) / "logs" / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    train_records = [r for r in records if r["type"] == "train"]
    assert [r["step"] for r in train_records] == [1, 2, 3]
    assert [r["skipped_step"] for r in train_records] == [False, True, False]
