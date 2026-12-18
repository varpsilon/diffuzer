#!/usr/bin/env python3
"""One-command dataset preparation pipeline for Diffuzer v1.

Stages (each is idempotent and skips already-complete matching caches):
  1. validate  - validate manifest/images/duplicates/splits (writes JSON report)
  2. latents   - cache frozen-VAE latents for train/val (resumable, streamed)
  3. text      - cache frozen-T5 embeddings for train/val (resumable, streamed)
  4. verify    - instantiate ManifestDataset per split and check cache coverage

Examples:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --offline --threads 4 --latent-batch-size 2
    python scripts/prepare_dataset.py --stages verify
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import os
import subprocess
import time

from diffuzer.config import load_config
from diffuzer.data.dataset import ManifestDataset, collate_batch
from diffuzer.data.manifest import load_manifest


def _run(cmd: list[str], *, env: dict[str, str], label: str) -> int:
    print(f"\n=== [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    print(f"=== [{label}] exit={proc.returncode} ({time.time() - t0:.1f}s)", flush=True)
    return proc.returncode


def _verify(
    cfg,
    model_cfg,
    manifest: Path,
    splits: list[str],
    latent_cache_dir: Path,
    text_cache_dir: Path,
) -> int:
    print("\n=== [verify] loading ManifestDataset for each split", flush=True)
    records = load_manifest(manifest, validate=True)
    rc = 0
    for split in splits:
        recs = [r for r in records if r.split == split]
        if not recs:
            print(f"[{split}] no records in manifest; skipping")
            continue
        try:
            ds = ManifestDataset(
                manifest,
                split,
                latent_cache_dir=latent_cache_dir,
                text_cache_dir=text_cache_dir,
                scene_max_tokens=model_cfg.scene_max_tokens,
                scene_vocab_size=model_cfg.scene_vocab_size,
                expected_text_dim=model_cfg.text_dim,
                expected_text_max_len=model_cfg.text_max_len,
                expected_latent_size=model_cfg.latent_size,
            )
            item = ds[0]
            batch = collate_batch([ds[0], ds[min(1, len(ds) - 1)]])
            shapes = {
                "x1": tuple(item["x1"].shape),
                "text_emb": tuple(item["text_emb"].shape),
                "text_mask": tuple(item["text_mask"].shape),
                "scene_kind": tuple(item["scene"]["kind_ids"].shape),
                "batch_x1": tuple(batch["x1"].shape),
            }
            print(f"[{split}] OK records={len(ds)} shapes={shapes}", flush=True)
        except Exception as e:
            rc = 1
            print(f"[{split}] FAILED: {type(e).__name__}: {e}", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--training-config", default="configs/training.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument(
        "--stages",
        default="validate,latents,text,verify",
        help="comma-separated subset of: validate,latents,text,verify",
    )
    ap.add_argument("--vae-model", default=None)
    ap.add_argument("--text-model", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--latent-batch-size", type=int, default=4)
    ap.add_argument("--text-batch-size", type=int, default=16)
    ap.add_argument("--vae-dtype", default="float32")
    ap.add_argument("--text-dtype", default="float32")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--offline",
        action="store_true",
        help="set HF_HUB_OFFLINE=1 for pretrained model loading (use cached weights only)",
    )
    ap.add_argument("--report", default="validation_report.json")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - {"validate", "latents", "text", "verify"}
    if unknown:
        raise SystemExit(f"Unknown stages: {sorted(unknown)}")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    cfg = load_config(
        model_path=args.model_config,
        training_path=args.training_config,
        dataset_path=args.dataset_config,
    )
    model_cfg = cfg.model
    data_cfg = cfg.data
    manifest = Path(args.manifest or data_cfg.manifest)
    latent_cache_dir = Path(data_cfg.latent_cache_dir)
    text_cache_dir = Path(data_cfg.text_cache_dir)
    vae_model = args.vae_model or data_cfg.vae_model
    text_model = args.text_model or data_cfg.text_model

    env = dict(os.environ)
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"

    if not manifest.exists():
        print(f"Manifest not found: {manifest}", file=sys.stderr)
        print(
            "Run the downloader first: python scripts/download_wikimedia_dataset.py --out-dir data",
            file=sys.stderr,
        )
        return 2

    py = sys.executable
    rc = 0

    if "validate" in stages:
        cmd = [
            py,
            str(_ROOT / "scripts" / "validate_dataset.py"),
            "--manifest",
            str(manifest),
            "--dataset-config",
            args.dataset_config,
        ]
        if args.report:
            cmd += ["--report", args.report]
        code = _run(cmd, env=env, label="validate")
        if code != 0:
            print("Validation reported errors; fix the manifest before caching.", file=sys.stderr)
            return code

    if "latents" in stages:
        cmd = [
            py,
            str(_ROOT / "scripts" / "cache_latents.py"),
            "--dataset-config",
            args.dataset_config,
            "--manifest",
            str(manifest),
            "--splits",
            ",".join(splits),
            "--vae-model",
            vae_model,
            "--cache-dir",
            str(latent_cache_dir),
            "--device",
            args.device,
            "--vae-dtype",
            args.vae_dtype,
            "--batch-size",
            str(args.latent_batch_size),
        ]
        if args.threads > 0:
            cmd += ["--threads", str(args.threads)]
        if args.overwrite:
            cmd.append("--overwrite")
        code = _run(cmd, env=env, label="latents")
        if code != 0:
            return code

    if "text" in stages:
        cmd = [
            py,
            str(_ROOT / "scripts" / "cache_text.py"),
            "--dataset-config",
            args.dataset_config,
            "--model-config",
            args.model_config,
            "--manifest",
            str(manifest),
            "--splits",
            ",".join(splits),
            "--text-model",
            text_model,
            "--cache-dir",
            str(text_cache_dir),
            "--device",
            args.device,
            "--text-dtype",
            args.text_dtype,
            "--batch-size",
            str(args.text_batch_size),
        ]
        if args.threads > 0:
            cmd += ["--threads", str(args.threads)]
        if args.overwrite:
            cmd.append("--overwrite")
        code = _run(cmd, env=env, label="text")
        if code != 0:
            return code

    if "verify" in stages:
        rc = _verify(
            cfg,
            model_cfg,
            manifest,
            splits,
            latent_cache_dir,
            text_cache_dir,
        )

    print("\nDataset preparation stages complete." if rc == 0 else "\nDataset verification failed.")
    if rc == 0:
        print(
            "Ready to train: python scripts/train.py --no-samples "
            "(or use the Kaggle notebook on a GPU)."
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
