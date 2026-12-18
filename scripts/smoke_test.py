#!/usr/bin/env python3
"""CPU pipeline smoke test using synthetic data + TEST DOUBLE encoders.

This validates the real Diffuzer model, Rectified Flow training loop,
checkpointing, resume, and inference code end-to-end on CPU. It does NOT use
pretrained VAE/T5 weights and does NOT constitute scientific training results.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from diffuzer.config import (
    DatasetConfig,
    DiffuzerConfig,
    ModelConfig,
    TrainingConfig,
)
from diffuzer.data.caching import write_latent_cache, write_text_cache
from diffuzer.data.dataset import ManifestDataset
from diffuzer.data.manifest import write_manifest
from diffuzer.data.validation import assign_splits
from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.models.diffuzer import Diffuzer
from diffuzer.testing.fakes import SyntheticTextEncoder, SyntheticVAE
from diffuzer.training.checkpoint import (
    export_weights,
    resolve_resume_path,
    verify_checkpoint,
)
from diffuzer.training.trainer import Trainer
from diffuzer.vae.interface import VAEInterface

DOMAINS = ["physics", "mathematics", "biology", "chemistry", "engineering", "earth_space"]


def make_synthetic_image(path: Path, idx: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed + idx)
    size = 256
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    # Colored gradient background + simple geometric primitives (synthetic only).
    y = np.linspace(0, 1, size)[:, None]
    x = np.linspace(0, 1, size)[None, :]
    c1 = rng.integers(40, 220, size=3)
    c2 = rng.integers(40, 220, size=3)
    arr[..., 0] = (c1[0] * (1 - x) + c2[0] * x).astype(np.uint8)
    arr[..., 1] = (c1[1] * (1 - y) + c2[1] * y).astype(np.uint8)
    arr[..., 2] = (200 * (0.5 - 0.5 * np.cos(y * 6.28))).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    for _ in range(4):
        cx, cy = rng.integers(40, 216, size=2)
        r = int(rng.integers(15, 50))
        color = tuple(int(v) for v in rng.integers(0, 255, size=3))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=4)
        draw.line([cx, cy, int(rng.integers(0, 256)), int(rng.integers(0, 256))], fill=color, width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def make_scene(domain: str, idx: int) -> dict:
    return {
        "domain": domain,
        "style": "educational_diagram" if idx % 2 == 0 else "schematic",
        "objects": [
            {"id": "a", "type": "primary_object", "properties": [{"name": "size", "value": 1.0 + idx, "unit": "m"}]},
            {"id": "b", "type": "secondary_object"},
        ],
        "relationships": [{"subject": "a", "predicate": "connected_to", "object": "b"}],
        "spatial": [{"subject": "a", "relation": "left_of", "object": "b"}],
        "geometry": {"coordinate_system": "cartesian", "dimensions": [2.0, 1.0], "view": "front"},
        "constraints": [{"kind": "conservation", "description": "mass is conserved"}],
    }


def build_smoke_config(work_dir: Path, max_steps: int, resume: str | None) -> DiffuzerConfig:
    model = ModelConfig(
        hidden_size=64,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        latent_channels=4,
        latent_size=32,
        patch_size=2,
        text_dim=768,
        text_max_len=128,
        time_embed_dim=32,
        use_scene=True,
        scene_hidden_size=64,
        scene_depth=2,
        scene_heads=4,
        scene_mlp_ratio=2.0,
        scene_max_tokens=16,
        scene_vocab_size=128,
        scene_kind_size=16,
        scene_num_freqs=4,
        cond_dropout=0.1,
    )
    training = TrainingConfig(
        seed=7,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        grad_clip=1.0,
        ema_decay=0.9,
        effective_batch_size=4,
        micro_batch_size=2,
        max_steps=max_steps,
        precision="fp32",
        gradient_checkpointing=True,
        num_workers=0,
        log_every=1,
        validate_every=3,
        val_batches=1,
        checkpoint_every=3,
        keep_last_checkpoints=2,
        sample_every=3,
        sample_count=2,
        resume=resume,
        output_dir=str(work_dir / "run"),
        cache_dir=str(work_dir / "cache"),
        sampling_steps=4,
        guidance_scale=2.0,
    )
    data = DatasetConfig(
        manifest=str(work_dir / "manifest.jsonl"),
        resolution=256,
        text_max_len=128,
        scene_max_tokens=16,
        latent_cache_dir=str(work_dir / "cache" / "latents"),
        text_cache_dir=str(work_dir / "cache" / "text"),
    )
    return DiffuzerConfig(model=model, training=training, data=data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", default="runs/smoke_cpu")
    ap.add_argument("--keep", action="store_true", help="keep generated work dir")
    args = ap.parse_args()
    work = Path(args.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    print("[1/7] Creating synthetic dataset (test data only)")
    records = []
    for idx in range(12):
        domain = DOMAINS[idx % len(DOMAINS)]
        rid = f"{domain}_{idx:03d}"
        image_rel = f"images/{rid}.png"
        make_synthetic_image(work / image_rel, idx)
        records.append(
            {
                "id": rid,
                "image": image_rel,
                "caption": f"A synthetic {domain} diagram number {idx} with two connected objects.",
                "domain": domain,
                "style": "educational_diagram" if idx % 2 == 0 else "schematic",
                "scene": make_scene(domain, idx),
                "source_id": f"source_{idx % 4}",
                "license": "CC0-1.0",
                "width": 256,
                "height": 256,
            }
        )
    records = assign_splits(records, {"train": 0.65, "val": 0.2, "test": 0.15}, seed=7)
    manifest_path = work / "manifest.jsonl"
    write_manifest(manifest_path, records)
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    print(f"  records: train={len(train_records)} val={len(val_records)}")

    from diffuzer.data.preprocessing import load_image_tensor

    print("[2/7] Caching latents/text with TEST DOUBLE encoders")
    vae_raw = SyntheticVAE()
    vae = VAEInterface(vae_raw)
    text_encoder = SyntheticTextEncoder()
    cfg = build_smoke_config(work, max_steps=3, resume=None)
    for split, recs in (("train", train_records), ("val", val_records)):
        imgs = torch.stack(
            [load_image_tensor(manifest_path.parent / r["image"], 256) for r in recs]
        )
        with torch.no_grad():
            latents = vae.encode(imgs).numpy()
        write_latent_cache(
            cfg.data.latent_cache_dir,
            split,
            [r["id"] for r in recs],
            latents,
            vae_model="synthetic-vae-test-double",
            resolution=256,
            scaling_factor=vae.scaling_factor,
        )
        emb, mask = text_encoder.encode([r["caption"] for r in recs])
        write_text_cache(
            cfg.data.text_cache_dir,
            split,
            [r["id"] for r in recs],
            emb.numpy(),
            mask.numpy(),
            text_model="synthetic-t5-test-double",
            max_length=128,
            hidden_size=768,
        )
    print(f"  latent shape: {latents.shape} (expected N,4,32,32)")

    print("[3/7] Training smoke run (3 optimizer steps, CPU, tiny model)")
    model = Diffuzer(cfg.model)
    param_count = sum(p.numel() for p in model.parameters())
    train_ds = ManifestDataset(
        manifest_path,
        "train",
        latent_cache_dir=cfg.data.latent_cache_dir,
        text_cache_dir=cfg.data.text_cache_dir,
        scene_max_tokens=cfg.model.scene_max_tokens,
        scene_vocab_size=cfg.model.scene_vocab_size,
        expected_text_dim=cfg.model.text_dim,
        expected_text_max_len=cfg.model.text_max_len,
        expected_latent_size=cfg.model.latent_size,
    )
    val_ds = ManifestDataset(
        manifest_path,
        "val",
        latent_cache_dir=cfg.data.latent_cache_dir,
        text_cache_dir=cfg.data.text_cache_dir,
        scene_max_tokens=cfg.model.scene_max_tokens,
        scene_vocab_size=cfg.model.scene_vocab_size,
        expected_text_dim=cfg.model.text_dim,
        expected_text_max_len=cfg.model.text_max_len,
        expected_latent_size=cfg.model.latent_size,
    )
    trainer = Trainer(cfg, model, train_ds, val_ds, device="cpu")
    sample_prompts = [
        "A clear physics diagram of electromagnetic induction.",
        "A labeled biology diagram of an animal cell.",
    ]
    sample_scenes = [make_scene("physics", 0), make_scene("biology", 2)]

    def sample_fn(step: int, ema_model):
        gen = DiffuzerGenerator(ema_model, vae, text_encoder, device="cpu")
        out = work / "run" / "samples" / f"step_{step:07d}"
        meta = gen.generate_to_dir(
            sample_prompts,
            out,
            scenes=sample_scenes,
            seeds=[0, 1],
            steps=4,
            guidance_scale=2.0,
            metadata_extra={"step": step},
        )
        print(f"  sample step {step}: {[m['image'] for m in meta]}")

    trainer.sample_fn = sample_fn
    result = trainer.train()
    print(f"  result: {result}")
    assert result["step"] == 3
    assert trainer.last_saved_step == 3
    print("[4/7] Verifying checkpoint + final state")
    latest = resolve_resume_path(cfg.training.output_dir, "auto")
    assert latest is not None, "no resumable checkpoint found"
    assert verify_checkpoint(latest), "checkpoint integrity check failed"
    metrics_lines = (Path(cfg.training.output_dir) / "logs" / "metrics.jsonl").read_text().strip().splitlines()
    has_train = any(json.loads(l).get("type") == "train" for l in metrics_lines)
    has_val = any(json.loads(l).get("type") == "validation" for l in metrics_lines)
    assert has_train and has_val, "expected train + validation metric records"
    print(f"  checkpoint={latest} verified; metrics records={len(metrics_lines)}")

    print("[5/7] Resuming to step 6 from latest checkpoint")
    cfg2 = build_smoke_config(work, max_steps=6, resume="auto")
    model2 = Diffuzer(cfg2.model)
    trainer2 = Trainer(cfg2, model2, train_ds, val_ds, device="cpu")
    assert trainer2.step == 3, f"expected resume step 3, got {trainer2.step}"
    result2 = trainer2.train()
    print(f"  resumed result: {result2}")
    assert result2["step"] == 6

    print("[6/7] Exporting weights + loading inference pipeline")
    export_path = export_weights(
        work / "run" / "export" / "smoke_ema.pt",
        model=trainer2.ema.ema_model,
        config=cfg2.to_dict(),
        step=trainer2.step,
        source="ema",
    )
    gen = DiffuzerGenerator.from_checkpoint(
        export_path,
        cfg2.model,
        vae,
        text_encoder,
        device="cpu",
        autocast_dtype=None,
    )
    out_dir = work / "run" / "inference"
    recs = gen.generate_to_dir(
        sample_prompts,
        out_dir,
        scenes=sample_scenes,
        seeds=[42, 43],
        steps=4,
        guidance_scale=2.0,
    )
    for rec in recs:
        assert Path(rec["image"]).exists(), "generated image missing"
    meta = json.loads((out_dir / "generation_meta.json").read_text())
    print(f"  generated {len(recs)} images at {out_dir}; meta keys={sorted(meta.keys())}")

    print("[7/7] Smoke test summary")
    summary = {
        "note": "CPU pipeline verification with synthetic data and TEST DOUBLE VAE/T5; not scientific results",
        "model_parameters": param_count,
        "train_steps": result["step"],
        "resumed_steps": result2["step"],
        "checkpoint": str(latest),
        "metrics_records": len(metrics_lines),
        "inference_samples": len(recs),
        "sample_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2))
    if not args.keep:
        # Keep the summary but remove bulky artifacts.
        shutil.rmtree(work)
        print("Removed work dir (use --keep to inspect artifacts).")
    else:
        print(f"Work dir kept at {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
