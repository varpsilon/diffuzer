#!/usr/bin/env python3
"""One-command fresh Kaggle GPU pipeline for Diffuzer v1.

Runs, in order:
  1. Resolve the bundled dataset manifest/cache paths under /kaggle/working
  2. Validate the manifest/images, cache VAE latents + T5 text embeddings, verify caches
  3. Train the full 30,000-step schedule with DDP across all visible GPUs
  4. Export EMA weights and run fixed-prompt evaluation (non-fatal if evaluation fails)

Intended to be launched from a single Kaggle notebook cell (see README section
"On Kaggle"). Use Save Version -> Save & Run All (Commit), not an interactive
session, so /kaggle/working is persisted with the Notebook version.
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

import torch
import yaml

from diffuzer.config import load_config
from diffuzer.data.manifest import iter_manifest_lines, resolve_image_path, write_manifest
from diffuzer.data.validation import assign_splits


def run_streaming(cmd: list[str | Path], *, env: dict[str, str]) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"\n>>> {printable}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    print(f">>> exit={rc} ({time.time() - t0:.1f}s)", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {printable}")


def resolve_dataset(work_root: Path, cache_root: Path) -> Path:
    """Resolve manifest and cache paths into a writable dataset YAML."""
    model_config = _ROOT / "configs" / "model.yaml"
    training_config = _ROOT / "configs" / "training.yaml"
    dataset_config = _ROOT / "configs" / "dataset.yaml"

    dataset_yaml = yaml.safe_load(dataset_config.read_text(encoding="utf-8")) or {}
    configured_manifest = Path(dataset_yaml["manifest"])
    manifest_path = (
        configured_manifest
        if configured_manifest.is_absolute()
        else (_ROOT / configured_manifest).resolve()
    )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. "
            "Clone the full https://github.com/varpsilon/diffuzer repository (it includes data/)."
        )

    cfg = load_config(
        model_path=model_config,
        training_path=training_config,
        dataset_path=dataset_config,
    )
    raw_records = [obj for _, obj in iter_manifest_lines(manifest_path)]
    valid_splits = {"train", "val", "test"}
    if raw_records and all(r.get("split") in valid_splits for r in raw_records):
        split_counts = {
            s: sum(1 for r in raw_records if r.get("split") == s)
            for s in sorted(valid_splits)
        }
        print(f"Using existing manifest splits: {split_counts}", flush=True)
    else:
        records = assign_splits(
            raw_records,
            cfg.data.split_ratios,
            seed=cfg.data.split_seed,
        )
        for rec in records:
            rec["image"] = str(resolve_image_path(manifest_path, rec["image"]))
        manifest_path = work_root / "manifest.jsonl"
        write_manifest(manifest_path, records)
        split_counts = {
            s: sum(1 for r in records if r.get("split") == s)
            for s in sorted(valid_splits)
        }
        print(f"Assigned group-aware splits -> {manifest_path}: {split_counts}", flush=True)

    dataset_yaml["manifest"] = str(manifest_path)
    dataset_yaml["latent_cache_dir"] = str(cache_root / "latents")
    dataset_yaml["text_cache_dir"] = str(cache_root / "text")
    resolved = work_root / "dataset_resolved.yaml"
    resolved.write_text(yaml.safe_dump(dataset_yaml), encoding="utf-8")
    print(f"Resolved dataset config: {resolved}", flush=True)
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--work-root",
        default=os.environ.get("DIFFUZER_WORK_ROOT", "/kaggle/working/diffuzer_v1"),
    )
    ap.add_argument(
        "--cache-root",
        default=os.environ.get("DIFFUZER_CACHE_ROOT", "/kaggle/working/cache"),
    )
    ap.add_argument("--stop-at-step", type=int, default=None)
    ap.add_argument("--no-eval", action="store_true", help="skip evaluation after training")
    args = ap.parse_args()

    work_root = Path(args.work_root)
    cache_root = Path(args.cache_root)
    work_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(
        f"PyTorch {torch.__version__} | CUDA available={torch.cuda.is_available()} | "
        f"visible GPUs={torch.cuda.device_count()}",
        flush=True,
    )
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            "No GPU detected. In Kaggle Settings select Accelerator -> GPU T4 x2 "
            "and ensure Internet is enabled."
        )
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)

    model_config = _ROOT / "configs" / "model.yaml"
    training_config = _ROOT / "configs" / "training.yaml"
    kaggle_overlay = _ROOT / "configs" / "kaggle.yaml"

    cfg = load_config(
        model_path=model_config,
        training_path=training_config,
        dataset_path=_ROOT / "configs" / "dataset.yaml",
        overlay_paths=[kaggle_overlay],
        overrides=[f"training.output_dir={work_root}"],
    )
    print(
        f"Schedule: max_steps={cfg.training.max_steps} | effective_batch={cfg.training.effective_batch_size} "
        f"| micro_batch={cfg.training.micro_batch_size} | precision={cfg.training.precision}",
        flush=True,
    )

    resolved_dataset_yaml = resolve_dataset(work_root, cache_root)

    # Validate, cache and verify in a single idempotent pipeline.
    run_streaming(
        [
            sys.executable,
            _ROOT / "scripts" / "prepare_dataset.py",
            "--dataset-config",
            resolved_dataset_yaml,
            "--model-config",
            model_config,
            "--training-config",
            training_config,
            "--stages",
            "validate,latents,text,verify",
            "--splits",
            "train,val",
            "--report",
            work_root / "validation_report.json",
        ],
        env=env,
    )

    train_args = [
        _ROOT / "scripts" / "train.py",
        "--model-config",
        model_config,
        "--training-config",
        training_config,
        "--dataset-config",
        resolved_dataset_yaml,
        "--overlay",
        kaggle_overlay,
        "--set",
        f"training.output_dir={work_root}",
    ]
    if args.stop_at_step is not None:
        train_args += ["--stop-at-step", str(args.stop_at_step)]

    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2:
        cmd: list[str | Path] = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(n_gpus),
            *train_args,
        ]
        print(f"\nLaunching DDP training across {n_gpus} GPUs", flush=True)
    else:
        cmd = [sys.executable, *train_args]
        print(f"\nLaunching single-GPU training on {n_gpus} GPU", flush=True)

    run_streaming(cmd, env=env)

    export_path = work_root / "export" / "diffuzer_v1_ema.pt"
    state_path = work_root / "checkpoints" / "state.json"
    if not export_path.exists():
        raise RuntimeError(f"Training finished without export: {export_path}")
    print(f"\nEMA export ready: {export_path}", flush=True)
    if state_path.exists():
        print(f"Checkpoint state: {state_path.read_text(encoding='utf-8')}", flush=True)

    if not args.no_eval:
        eval_dir = work_root / "evaluation"
        try:
            run_streaming(
                [
                    sys.executable,
                    _ROOT / "scripts" / "evaluate.py",
                    "--weights",
                    export_path,
                    "--out-dir",
                    eval_dir,
                    "--prompts",
                    _ROOT / "configs" / "eval_prompts.json",
                    "--seeds",
                    "0,1,2,3",
                    "--steps",
                    "30",
                    "--guidance-scale",
                    "4.0",
                    "--vae-model",
                    cfg.data.vae_model,
                    "--text-model",
                    cfg.data.text_model,
                    "--latent-cache-dir",
                    cache_root / "latents",
                ],
                env=env,
            )
            comparison = eval_dir / "comparison.md"
            if comparison.exists():
                print(comparison.read_text(encoding="utf-8"), flush=True)
        except Exception as exc:  # training/export already succeeded
            print(f"\nWARNING: evaluation failed after successful training: {exc}", flush=True)

    summary = {
        "export": str(export_path),
        "samples": str(work_root / "samples"),
        "logs": str(work_root / "logs" / "metrics.jsonl"),
        "checkpoints": str(work_root / "checkpoints"),
        "evaluation": str(work_root / "evaluation"),
    }
    (work_root / "final_artifacts.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nAll done. Key artifacts:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
