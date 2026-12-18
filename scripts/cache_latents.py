#!/usr/bin/env python3
"""Encode dataset images into cached VAE latents (float16 .npy memmap).

Streams rows directly into a temporary .npy memory map and checkpoints progress
after every batch, so long CPU runs can resume after interruption.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from diffuzer.config import load_config
from diffuzer.data.caching import (
    latent_cache_matches,
    write_latent_cache_meta,
)
from diffuzer.data.manifest import load_manifest, resolve_image_path
from diffuzer.data.preprocessing import load_image_tensor
from diffuzer.vae.interface import VAEInterface


def resolve_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[name]


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fingerprint(ids: list[str], **params) -> str:
    h = hashlib.sha256()
    h.update("\n".join(ids).encode("utf-8"))
    h.update(b"\0")
    h.update(json.dumps(params, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--vae-model", default=None)
    ap.add_argument("--resolution", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--vae-dtype", default="float32")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    cfg = load_config(dataset_path=args.dataset_config).data
    manifest = Path(args.manifest or cfg.manifest)
    vae_model = args.vae_model or cfg.vae_model
    resolution = args.resolution or cfg.resolution
    cache_dir = Path(args.cache_dir or cfg.latent_cache_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    vae_dtype = resolve_dtype(args.vae_dtype)

    records = load_manifest(manifest, validate=True)
    per_split = {}
    for split in splits:
        recs = [r for r in records if r.split == split]
        if args.limit is not None:
            recs = recs[: args.limit]
        if not recs:
            print(f"[{split}] no records, skipping")
            continue
        ids = [r.id for r in recs]
        if args.overwrite:
            for name in (
                f"latents_{split}.npy",
                f"latents_{split}_ids.json",
                f"latents_{split}_meta.json",
                f"latents_{split}.partial.npy",
                f"latents_{split}.partial.json",
            ):
                p = cache_dir / name
                if p.exists():
                    p.unlink()
        elif latent_cache_matches(
            cache_dir,
            split,
            ids,
            vae_model=vae_model,
            resolution=resolution,
        ):
            print(f"[{split}] cache already complete and matching ({len(ids)} records), skipping")
            continue
        per_split[split] = recs

    if not per_split:
        print("Nothing to do.")
        return 0

    print(f"Loading VAE {vae_model} on {device} ({vae_dtype})")
    vae = VAEInterface.from_pretrained(vae_model, device=device, dtype=vae_dtype)
    print(
        f"VAE loaded: scaling_factor={vae.scaling_factor}, shift_factor={vae.shift_factor}, "
        f"latent_channels={vae.latent_channels}"
    )
    vae_param_dtype = next(vae.vae.parameters()).dtype

    latent_size = resolution // 8
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split, recs in per_split.items():
        ids = [r.id for r in recs]
        if not args.overwrite and latent_cache_matches(
            cache_dir,
            split,
            ids,
            vae_model=vae_model,
            resolution=resolution,
            scaling_factor=vae.scaling_factor,
        ):
            print(f"[{split}] cache matches after VAE load, skipping")
            continue

        n = len(recs)
        fp = _fingerprint(
            ids,
            vae_model=vae_model,
            resolution=resolution,
            scaling_factor=vae.scaling_factor,
            latent_channels=vae.latent_channels,
        )
        partial_path = cache_dir / f"latents_{split}.partial.npy"
        state_path = cache_dir / f"latents_{split}.partial.json"
        shape = (n, vae.latent_channels, latent_size, latent_size)

        resume_from = 0
        if partial_path.exists() and state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state.get("fingerprint") == fp and int(state.get("rows_done", 0)) <= n:
                    existing = np.load(partial_path, mmap_mode="r")
                    try:
                        if existing.shape == shape and existing.dtype == np.float16:
                            resume_from = int(state.get("rows_done", 0))
                    finally:
                        del existing
            except Exception:
                resume_from = 0
        if resume_from > 0:
            latents = np.lib.format.open_memmap(partial_path, mode="r+")
            print(f"[{split}] resuming from {resume_from}/{n}")
        else:
            if partial_path.exists():
                partial_path.unlink()
            if state_path.exists():
                state_path.unlink()
            latents = np.lib.format.open_memmap(
                partial_path, mode="w+", dtype=np.float16, shape=shape
            )

        started = time.time()
        done_since = resume_from
        last_log = time.time()
        if resume_from < n and not args.overwrite:
            _atomic_write_json(
                state_path, {"fingerprint": fp, "rows_done": resume_from, "count": n}
            )
        for start in range(resume_from, n, args.batch_size):
            end = min(start + args.batch_size, n)
            batch_recs = recs[start:end]
            imgs = []
            for rec in batch_recs:
                img_path = resolve_image_path(manifest, rec.image)
                imgs.append(load_image_tensor(img_path, resolution=resolution))
            batch = torch.stack(imgs, dim=0).to(device=device, dtype=vae_param_dtype)
            with torch.inference_mode():
                z = vae.encode(batch)
            latents[start:end] = z.detach().float().cpu().numpy().astype(np.float16)
            latents.flush()
            done_since = end
            _atomic_write_json(
                state_path, {"fingerprint": fp, "rows_done": end, "count": n}
            )
            now = time.time()
            if now - last_log >= 10.0 or end == n:
                rate = (end - resume_from) / max(now - started, 1e-6)
                remaining = (n - end) / rate if rate > 0 else 0.0
                print(
                    f"[{split}] encoded {end}/{n} ({100.0 * end / n:.1f}%) | "
                    f"{rate:.2f} img/s | eta {_fmt_eta(remaining)}",
                    flush=True,
                )
                last_log = now

        latents.flush()
        del latents
        os.replace(partial_path, cache_dir / f"latents_{split}.npy")
        if state_path.exists():
            state_path.unlink()
        meta_path = write_latent_cache_meta(
            cache_dir,
            split,
            ids,
            shape,
            vae_model=vae_model,
            resolution=resolution,
            scaling_factor=vae.scaling_factor,
        )
        print(f"[{split}] wrote {meta_path} ({n} latents)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
