"""Checkpoint save/load, integrity, resume resolution, and export tests."""

from __future__ import annotations

import json
import random
import shutil

import numpy as np
import pytest
import torch

from diffuzer.models import Diffuzer
from diffuzer.models.scene_encoder import collate_scene_tokens
from diffuzer.training.checkpoint import (
    export_weights,
    load_checkpoint,
    load_weights,
    prune_step_checkpoints,
    read_model_config_from_weights,
    resolve_resume_path,
    save_checkpoint,
    update_latest_link,
    verify_checkpoint,
    warm_start_from,
)
from diffuzer.training.ema import EMA
from diffuzer.training.optimizer import build_optimizer, build_scheduler
from diffuzer.utils.reproducibility import capture_rng_state, restore_rng_state, seed_everything


def _build_parts(tiny_model_config):
    seed_everything(0)
    model = Diffuzer(tiny_model_config)
    ema = EMA(model, decay=0.9)
    optimizer = build_optimizer(model, learning_rate=1e-3, weight_decay=0.01)
    scheduler = build_scheduler(optimizer, warmup_steps=2, total_steps=10, min_lr=1e-4)
    return model, ema, optimizer, scheduler


def _config_dict(tiny_model_config):
    return {"model": tiny_model_config.model_dump(mode="json")}


def test_save_load_roundtrip_and_rng_restore(tmp_path, tiny_model_config):
    model, ema, optimizer, scheduler = _build_parts(tiny_model_config)
    # Perform one optimizer step so optimizer/scheduler state is non-trivial.
    loss = sum(p.float().pow(2).sum() for p in model.parameters())
    loss.backward()
    optimizer.step()
    scheduler.step()
    ema.update(model)

    path = tmp_path / "checkpoints" / "step_0000001.pt"
    save_checkpoint(
        path,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        step=1,
        config=_config_dict(tiny_model_config),
        metadata={"best_val_loss": 0.5},
    )
    assert path.exists() and path.with_name(path.name + ".sha256").exists()
    assert verify_checkpoint(path)

    # RNG state captured in checkpoint should reproduce the next draw.
    seed_everything(123)
    save_checkpoint(
        tmp_path / "rng.pt",
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        step=2,
        config=_config_dict(tiny_model_config),
    )
    expected = torch.rand(4)
    restore_rng_state(capture_rng_state())  # no-op sanity
    payload_rng = torch.load(tmp_path / "rng.pt", map_location="cpu", weights_only=False)["rng_state"]
    restore_rng_state(payload_rng)
    assert torch.allclose(torch.rand(4), expected)

    model2, ema2, optimizer2, scheduler2 = _build_parts(tiny_model_config)
    # Corrupt model2 weights first so we can verify restoration
    with torch.no_grad():
        for p in model2.parameters():
            p.zero_()
    payload = load_checkpoint(
        path,
        model=model2,
        ema=ema2,
        optimizer=optimizer2,
        scheduler=scheduler2,
        restore_rng=False,
    )
    assert payload["step"] == 1
    assert payload["metadata"]["best_val_loss"] == 0.5
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
    for p1, p2 in zip(ema.ema_model.parameters(), ema2.ema_model.parameters()):
        assert torch.allclose(p1, p2)
    assert scheduler2.last_epoch == scheduler.last_epoch
    assert optimizer2.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
    # optimizer state step matches
    first_key = next(iter(optimizer.state_dict()["state"].keys()))
    assert (
        optimizer2.state_dict()["state"][first_key]["step"]
        == optimizer.state_dict()["state"][first_key]["step"]
    )


def test_checkpoint_integrity_detects_tampering(tmp_path, tiny_model_config):
    model, ema, optimizer, scheduler = _build_parts(tiny_model_config)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        step=1,
        config=_config_dict(tiny_model_config),
    )
    assert verify_checkpoint(path)
    # Tamper file bytes -> checksum mismatch
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF
    path.write_bytes(bytes(data))
    assert not verify_checkpoint(path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path, model=model)

    # Random garbage -> verify false
    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a checkpoint")
    assert not verify_checkpoint(garbage)


def test_resolve_resume_path_and_fallback(tmp_path, tiny_model_config):
    model, ema, optimizer, scheduler = _build_parts(tiny_model_config)
    ckpt_dir = tmp_path / "run" / "checkpoints"
    paths = []
    for step in (1, 2, 3):
        p = ckpt_dir / f"step_{step:07d}.pt"
        save_checkpoint(
            p,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
            step=step,
            config=_config_dict(tiny_model_config),
        )
        paths.append(p)
    update_latest_link(ckpt_dir, paths[-1])
    assert resolve_resume_path(tmp_path / "run", "auto") == ckpt_dir / "latest.pt"
    assert resolve_resume_path(tmp_path / "run", None) is None
    assert resolve_resume_path(tmp_path / "run", str(paths[0])) == paths[0]
    with pytest.raises(FileNotFoundError):
        resolve_resume_path(tmp_path / "run", "does_not_exist.pt")

    # Corrupt latest.pt: resolver should skip it and return newest valid step file.
    latest = ckpt_dir / "latest.pt"
    latest.write_bytes(b"corrupted latest")
    resolved = resolve_resume_path(tmp_path / "run", "auto")
    assert resolved == paths[-1]


def test_prune_keeps_last_n(tmp_path, tiny_model_config):
    model, ema, optimizer, scheduler = _build_parts(tiny_model_config)
    ckpt_dir = tmp_path / "checkpoints"
    for step in (1, 2, 3, 4):
        save_checkpoint(
            ckpt_dir / f"step_{step:07d}.pt",
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
            step=step,
            config=_config_dict(tiny_model_config),
        )
    removed = prune_step_checkpoints(ckpt_dir, keep_last=2)
    assert len(removed) == 2
    remaining = sorted(p.name for p in ckpt_dir.glob("step_*.pt"))
    assert remaining == ["step_0000003.pt", "step_0000004.pt"]
    assert all(not p.with_name(p.name + ".sha256").exists() for p in removed)


def test_export_and_load_weights_ema_vs_model(tmp_path, tiny_model_config):
    model, ema, optimizer, scheduler = _build_parts(tiny_model_config)
    with torch.no_grad():
        for i, (p_model, p_ema) in enumerate(zip(model.parameters(), ema.ema_model.parameters())):
            p_model.add_(0.5 * (i + 1))
            p_ema.add_(0.25)
    # Export model-only weights
    wpath = export_weights(
        tmp_path / "export" / "weights.pt",
        model=model,
        config=_config_dict(tiny_model_config),
        step=7,
        source="model",
    )
    model2 = Diffuzer(tiny_model_config)
    payload = load_weights(wpath, model2)
    assert payload["step"] == 7
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
    cfg, _ = read_model_config_from_weights(wpath)
    assert cfg.model_dump() == tiny_model_config.model_dump()

    # Full checkpoint load_weights prefers EMA when prefer_ema=True
    ckpt = tmp_path / "full.pt"
    save_checkpoint(
        ckpt,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        step=9,
        config=_config_dict(tiny_model_config),
    )
    model_ema = Diffuzer(tiny_model_config)
    payload_ema = load_weights(ckpt, model_ema, prefer_ema=True)
    assert payload_ema["source"] == "ema"
    for p1, p2 in zip(ema.ema_model.parameters(), model_ema.parameters()):
        assert torch.allclose(p1, p2)
    model_raw = Diffuzer(tiny_model_config)
    payload_raw = load_weights(ckpt, model_raw, prefer_ema=False)
    assert payload_raw["source"] == "model"
    for p1, p2 in zip(model.parameters(), model_raw.parameters()):
        assert torch.allclose(p1, p2)
    # Tamper exported weights -> load must refuse
    side = wpath.with_name(wpath.name + ".sha256")
    side.write_text("deadbeef")
    with pytest.raises(RuntimeError):
        load_weights(wpath, Diffuzer(tiny_model_config))


def test_restore_rng_state_trims_cuda_states_to_device_count(monkeypatch):
    from diffuzer.utils import reproducibility

    states = [
        torch.tensor([1, 2, 3], dtype=torch.uint8),
        torch.tensor([4, 5, 6], dtype=torch.uint8),
    ]
    captured: dict[str, list[torch.Tensor]] = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "set_rng_state_all", lambda s: captured.setdefault("states", list(s))
    )
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": states,
    }
    reproducibility.restore_rng_state(state)
    assert len(captured["states"]) == 1
    assert torch.equal(captured["states"][0], states[0])


def test_capture_rng_state_tracks_active_cuda_device(monkeypatch):
    from diffuzer.utils import reproducibility

    seen: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state",
        lambda idx: (seen.append(int(idx)), torch.tensor([9, 8], dtype=torch.uint8))[1],
    )
    state = reproducibility.capture_rng_state(device="cuda:1")
    assert seen == [1]
    assert "cuda_current" in state and "cuda" not in state
    assert torch.equal(state["cuda_current"], torch.tensor([9, 8], dtype=torch.uint8))
    # CPU device must not touch CUDA RNG state.
    seen.clear()
    cpu_state = reproducibility.capture_rng_state(device="cpu")
    assert not seen and "cuda_current" not in cpu_state


def test_restore_rng_state_sets_active_cuda_device(monkeypatch):
    from diffuzer.utils import reproducibility

    calls: list[tuple[torch.Tensor, object]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fake_set(state, device=None):
        calls.append((state.clone(), device))

    monkeypatch.setattr(torch.cuda, "set_rng_state", fake_set)
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda_current": torch.tensor([7, 6], dtype=torch.uint8),
    }
    reproducibility.restore_rng_state(state, device="cuda:1")
    assert len(calls) == 1
    assert calls[0][1] == 1
    assert torch.equal(calls[0][0], state["cuda_current"])
    # CPU target must skip CUDA RNG restoration entirely.
    calls.clear()
    reproducibility.restore_rng_state(state, device="cpu")
    assert calls == []


def test_restore_rng_state_per_rank_envelope_restores_selected_rank():
    from diffuzer.utils.reproducibility import restore_rng_state

    seed_everything(0)
    state0 = capture_rng_state(device="cpu")
    seed_everything(99)
    state1 = capture_rng_state(device="cpu")
    envelope = {
        "format": "per_rank_v1",
        "world_size": 2,
        "ranks": [state0, state1],
    }
    # Expected next draws after rank 1's snapshot.
    restore_rng_state(state1, device="cpu")
    exp_py = random.random()
    exp_np = np.random.rand()
    exp_t = torch.rand(3)
    # Rank 1 gets state1, not rank 0's stream.
    seed_everything(123)
    restore_rng_state(envelope, rank=1, device="cpu")
    assert random.random() == exp_py
    assert np.random.rand() == exp_np
    assert torch.equal(torch.rand(3), exp_t)
    # Out-of-range rank falls back to rank 0 safely.
    restore_rng_state(state0, device="cpu")
    exp0 = torch.rand(3)
    seed_everything(5)
    restore_rng_state(envelope, rank=9, device="cpu")
    assert torch.equal(torch.rand(3), exp0)


def _save_dense_source(tmp_path, tiny_model_config, *, moe_blocks=0, perturb=True):
    """Save a source checkpoint from a (possibly MoE) model for warm-start tests."""
    seed_everything(0)
    src_cfg = tiny_model_config.model_copy(update={"moe_blocks": moe_blocks})
    src_model = Diffuzer(src_cfg)
    if perturb:
        with torch.no_grad():
            for p in src_model.parameters():
                p.add_(torch.randn_like(p) * 0.01)
    ckpt = tmp_path / "checkpoints" / "step_0000005.pt"
    save_checkpoint(
        ckpt,
        model=src_model,
        ema=None,
        optimizer=None,
        scheduler=None,
        scaler=None,
        step=5,
        config=_config_dict(src_cfg),
        metadata={},
    )
    return ckpt, src_model, src_cfg


def _warm_forward_inputs(cfg, b=2):
    torch.manual_seed(11)
    x_t = torch.randn(b, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
    t = torch.rand(b)
    text_emb = torch.randn(b, 8, cfg.text_dim)
    text_mask = torch.ones(b, 8, dtype=torch.bool)
    scene = collate_scene_tokens(
        [None, None], cfg.scene_max_tokens, cfg.scene_vocab_size
    )
    return x_t, t, text_emb, text_mask, scene


def test_warm_start_expansion_copies_weights_and_identity_initializes_new_blocks(
    tmp_path, tiny_model_config
):
    ckpt, src_model, src_cfg = _save_dense_source(tmp_path, tiny_model_config)

    # Expanded target: one extra DiT block (MoE), one extra scene block.
    expanded_cfg = tiny_model_config.model_copy(
        update={"depth": 3, "moe_blocks": 1, "scene_depth": 3}
    )
    torch.manual_seed(7)
    tgt_model = Diffuzer(expanded_cfg)
    summary = warm_start_from(ckpt, tgt_model)

    assert summary["loaded_keys"] > 0
    assert summary["new_dit_blocks"] == [2]
    assert summary["new_scene_blocks"] == [2]
    assert summary["identity_initialized"] is True
    assert summary["source_weights"] == "model"  # no EMA in the source checkpoint
    assert summary["source_step"] == 5

    # Every source tensor was copied verbatim into the target.
    src_state = src_model.state_dict()
    tgt_state = tgt_model.state_dict()
    for key, val in src_state.items():
        assert torch.equal(tgt_state[key], val), f"key not copied: {key}"

    # Newly appended blocks are exact identity: eval-mode outputs match the
    # dense source model bit-for-bit on identical inputs.
    src_model.eval()
    tgt_model.eval()
    x_t, t, text_emb, text_mask, scene = _warm_forward_inputs(expanded_cfg)
    with torch.no_grad():
        v_src = src_model(x_t, t, text_emb, text_mask, scene)
        v_tgt = tgt_model(x_t, t, text_emb, text_mask, scene)
    assert v_tgt.shape == v_src.shape
    assert torch.allclose(v_src, v_tgt, atol=1e-6)


def test_warm_start_rejects_incompatible_targets(tmp_path, tiny_model_config):
    ckpt, _, _ = _save_dense_source(tmp_path, tiny_model_config)

    # Shrinking depth is not an expansion.
    with pytest.raises(ValueError):
        warm_start_from(
            ckpt, Diffuzer(tiny_model_config.model_copy(update={"depth": 1}))
        )
    # Shrinking scene depth is not an expansion either.
    with pytest.raises(ValueError):
        warm_start_from(
            ckpt,
            Diffuzer(tiny_model_config.model_copy(update={"scene_depth": 1})),
        )
    # Source blocks must not overlap target MoE blocks.
    with pytest.raises(ValueError):
        warm_start_from(
            ckpt,
            Diffuzer(
                tiny_model_config.model_copy(update={"depth": 3, "moe_blocks": 2})
            ),
        )
    # Hidden size is not an allowed expansion diff.
    with pytest.raises(ValueError):
        warm_start_from(
            ckpt, Diffuzer(tiny_model_config.model_copy(update={"hidden_size": 64}))
        )


def test_warm_start_rejects_moe_source(tmp_path, tiny_model_config):
    ckpt, _, _ = _save_dense_source(tmp_path, tiny_model_config, moe_blocks=1)
    with pytest.raises(ValueError, match="dense"):
        warm_start_from(ckpt, Diffuzer(tiny_model_config))


def test_warm_start_rejects_missing_file(tmp_path, tiny_model_config):
    with pytest.raises(FileNotFoundError):
        warm_start_from(tmp_path / "nope.pt", Diffuzer(tiny_model_config))
