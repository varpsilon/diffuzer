"""Distributed (DDP) sharding and 2-process CPU-gloo training integration tests.

Kaggle's default "GPU T4 x2" accelerator is driven through ``torchrun`` DDP by
the notebook. This test validates the distributed trainer lifecycle on a
2-process CPU gloo group (no GPU required): sharded data loading, validation,
checkpointing, exact resume to a longer horizon, main-rank-only sampling and
export, and a single metrics producer.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from conftest import make_tiny_dataset
from diffuzer.training.checkpoint import resolve_resume_path, verify_checkpoint
from diffuzer.training.distributed import DistributedInfo, wrap_ddp
from diffuzer.training.trainer import Trainer


class _ShardDummy:
    pass


def test_local_indices_partition_global_batches_across_ranks():
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(0))
    per_rank: list[list[int]] = []
    for rank in range(2):
        dummy = _ShardDummy()
        dummy.dist = DistributedInfo(
            rank=rank, world_size=2, local_rank=rank, is_distributed=True
        )
        dummy.world_size = 2
        dummy.micro_batch_size = 2
        dummy.grad_accum_steps = 2
        dummy.global_batch_size = 8
        idx = Trainer._local_indices_for_epoch(
            dummy, perm, epoch=0, start_step=0, steps_per_epoch=2
        )
        assert len(idx) == 8
        per_rank.append(idx)
    assert sorted(per_rank[0] + per_rank[1]) == sorted(perm[:16].tolist())
    assert set(per_rank[0]).isdisjoint(per_rank[1])

    # A resumed rank starting mid-epoch receives only the remaining steps.
    dummy = _ShardDummy()
    dummy.dist = DistributedInfo(
        rank=1, world_size=2, local_rank=1, is_distributed=True
    )
    dummy.world_size = 2
    dummy.micro_batch_size = 2
    dummy.grad_accum_steps = 2
    dummy.global_batch_size = 8
    resumed_idx = Trainer._local_indices_for_epoch(
        dummy, perm, epoch=0, start_step=1, steps_per_epoch=2
    )
    assert len(resumed_idx) == 4
    assert resumed_idx == per_rank[1][4:]


def test_wrap_ddp_noop_when_not_distributed():
    model = torch.nn.Linear(2, 2)
    assert wrap_ddp(model, DistributedInfo()) is model


_DDP_CHILD = r'''
import json
import os
import sys
from pathlib import Path

import torch

repo = Path(os.environ["DDP_REPO"])
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "tests"))

from conftest import make_config
from diffuzer.config import ModelConfig
from diffuzer.data.dataset import ManifestDataset
from diffuzer.models import Diffuzer
from diffuzer.training.checkpoint import (
    export_weights,
    resolve_resume_path,
    verify_checkpoint,
)
from diffuzer.training.distributed import cleanup_distributed, setup_distributed, barrier
from diffuzer.training.trainer import Trainer
from diffuzer.utils.reproducibility import seed_everything

DATA = Path(os.environ["DDP_DATA"])
BASE = Path(os.environ["DDP_OUT"])
OUT = BASE / "run"
RANK = int(os.environ.get("RANK", "0"))

model_cfg = ModelConfig(
    hidden_size=32, depth=2, num_heads=4, mlp_ratio=2.0,
    latent_channels=4, latent_size=32, patch_size=2, text_dim=16,
    text_max_len=16, time_embed_dim=16, use_scene=True,
    scene_hidden_size=32, scene_depth=2, scene_heads=4,
    scene_mlp_ratio=2.0, scene_max_tokens=12, scene_vocab_size=64,
    scene_kind_size=16, scene_num_freqs=4, cond_dropout=0.1,
)

def ds(split):
    return ManifestDataset(
        DATA / "manifest.jsonl", split,
        latent_cache_dir=DATA / "latents", text_cache_dir=DATA / "text",
        scene_max_tokens=model_cfg.scene_max_tokens,
        scene_vocab_size=model_cfg.scene_vocab_size,
        expected_text_dim=model_cfg.text_dim,
        expected_text_max_len=model_cfg.text_max_len,
        expected_latent_size=model_cfg.latent_size,
    )

def cfg(max_steps, resume=None):
    return make_config(
        BASE, model_cfg,
        manifest=DATA / "manifest.jsonl",
        latent_dir=DATA / "latents", text_dir=DATA / "text",
        max_steps=max_steps, effective_batch_size=8, micro_batch_size=2,
        validate_every=2, val_batches=1, checkpoint_every=2,
        keep_last_checkpoints=1, sample_every=2,
        gradient_checkpointing=True, num_workers=0, resume=resume,
    )

def sample_fn(step, ema_model):
    marker = OUT / f"sample_rank0_step{step}.txt"
    marker.write_text(f"rank={RANK} step={step}")

def forbid_sample_fn(step, ema_model):
    raise AssertionError("sample_fn called on non-main rank")

dist = setup_distributed()
try:
    c1 = cfg(4)
    seed_everything(c1.training.seed)
    t1 = Trainer(
        c1, Diffuzer(model_cfg), ds("train"), ds("val"),
        device="cpu", dist_info=dist,
    )
    # Diverge per-rank CPU RNG streams so resume must restore each rank's own
    # snapshot (not rank 0's stream on every worker).
    for _ in range(RANK + 1):
        torch.rand(1)
    t1.sample_fn = sample_fn if t1.dist.is_main else forbid_sample_fn
    r1 = t1.train()
    assert r1["step"] == 4, (RANK, r1)
    saved_next_state = torch.get_rng_state()
    expected_next_draw = torch.rand(3)
    torch.set_rng_state(saved_next_state)

    c2 = cfg(6, resume="auto")
    t2 = Trainer(
        c2, Diffuzer(model_cfg), ds("train"), ds("val"),
        device="cpu", dist_info=dist,
    )
    assert t2.step == 4, (RANK, t2.step)
    assert torch.equal(torch.rand(3), expected_next_draw), (
        RANK,
        "resumed rank RNG stream mismatch",
    )
    t2.sample_fn = sample_fn if t2.dist.is_main else forbid_sample_fn
    r2 = t2.train()
    assert r2["step"] == 6, (RANK, r2)

    barrier(dist)
    if dist.is_main:
        latest = resolve_resume_path(OUT, "auto")
        assert latest is not None and verify_checkpoint(latest), latest
        export_weights(
            OUT / "export" / "ema.pt",
            model=t2.ema.ema_model,
            config=c2.to_dict(),
            step=t2.step,
        )
        records = [
            json.loads(line)
            for line in (OUT / "logs" / "metrics.jsonl").read_text().splitlines()
        ]
        train_steps = [r["step"] for r in records if r.get("type") == "train"]
        assert train_steps == [1, 2, 3, 4, 5, 6], train_steps
        assert sorted(p.name for p in OUT.glob("sample_rank0_step*.txt")) == [
            "sample_rank0_step2.txt",
            "sample_rank0_step4.txt",
            "sample_rank0_step6.txt",
        ]
    barrier(dist)
    print(f"rank {RANK} OK", flush=True)
finally:
    cleanup_distributed()
'''


def test_two_rank_cpu_gloo_train_checkpoint_resume_and_main_only_side_effects(
    tmp_path,
):
    if not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    if importlib.util.find_spec("torch.distributed.run") is None:
        pytest.skip("torch.distributed.run launcher unavailable")

    repo = Path(__file__).resolve().parents[1]
    make_tiny_dataset(tmp_path / "data", n_train=16, n_val=4)
    out = tmp_path / "out"
    child = tmp_path / "ddp_child.py"
    child.write_text(_DDP_CHILD, encoding="utf-8")

    env = os.environ.copy()
    for key in (
        "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
        "MASTER_ADDR", "MASTER_PORT",
    ):
        env.pop(key, None)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONUNBUFFERED": "1",
            "DDP_REPO": str(repo),
            "DDP_DATA": str(tmp_path / "data"),
            "DDP_OUT": str(out),
        }
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            "2",
            str(child),
        ],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "rank 0 OK" in proc.stdout and "rank 1 OK" in proc.stdout

    run_dir = out / "run"
    latest = resolve_resume_path(run_dir, "auto")
    assert latest is not None and verify_checkpoint(latest)
    exported = run_dir / "export" / "ema.pt"
    assert exported.exists() and exported.with_name("ema.pt.sha256").exists()
    records = [
        json.loads(line)
        for line in (run_dir / "logs" / "metrics.jsonl").read_text().splitlines()
    ]
    train_steps = [r["step"] for r in records if r.get("type") == "train"]
    assert train_steps == [1, 2, 3, 4, 5, 6]
    assert sorted(p.name for p in run_dir.glob("sample_rank0_step*.txt")) == [
        "sample_rank0_step2.txt",
        "sample_rank0_step4.txt",
        "sample_rank0_step6.txt",
    ]
