#!/usr/bin/env python3
"""Generate images from a Diffuzer v1 weights export or training checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json

import torch

from diffuzer.config import load_config
from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.text.encoder import T5TextEncoder
from diffuzer.training.checkpoint import read_model_config_from_weights
from diffuzer.utils.hardware import detect_hardware, select_precision
from diffuzer.vae.interface import VAEInterface


def load_prompts(args) -> tuple[list[str], list]:
    prompts: list[str] = []
    scenes: list = []
    if args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("prompts file must be a JSON list")
        for entry in data:
            if isinstance(entry, str):
                prompts.append(entry)
                scenes.append(None)
            elif isinstance(entry, dict) and "prompt" in entry:
                prompts.append(entry["prompt"])
                scenes.append(entry.get("scene"))
            else:
                raise ValueError(f"Invalid prompts file entry: {entry!r}")
    for p in args.prompt or []:
        prompts.append(p)
        scenes.append(None)
    if not prompts:
        raise SystemExit("Provide --prompt and/or --prompts-file")
    return prompts, scenes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="weights export or full checkpoint")
    ap.add_argument("--model-config", default=None, help="optional override model yaml (validated against checkpoint)")
    ap.add_argument("--vae-model", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--text-model", default="google-t5/t5-base")
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="comma-separated per-prompt seeds")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=4.0)
    ap.add_argument(
        "--sampler",
        choices=["euler", "heun"],
        default="euler",
        help="flow integrator: euler (1st order, N model calls) or heun (2nd order, 2N calls)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto")
    args = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    hw = detect_hardware()
    resolved, autocast_dtype = select_precision(args.precision, hw)
    if device.type != "cuda":
        resolved, autocast_dtype = "fp32", None

    if args.model_config:
        model_cfg = load_config(model_path=args.model_config).model
        ckpt_cfg, payload = read_model_config_from_weights(args.weights)
        del payload
        if ckpt_cfg.model_dump(mode="json") != model_cfg.model_dump(mode="json"):
            raise ValueError("--model-config does not match checkpoint model config")
    else:
        model_cfg, payload = read_model_config_from_weights(args.weights)
        del payload

    prompts, scenes = load_prompts(args)
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        if len(seeds) == 1:
            seeds = seeds * len(prompts)
        if len(seeds) != len(prompts):
            raise ValueError("--seeds must provide 1 or len(prompts) seeds")
    else:
        seeds = [args.seed + i for i in range(len(prompts))]

    print(f"Loading VAE {args.vae_model} and T5 {args.text_model} on {device}")
    vae = VAEInterface.from_pretrained(args.vae_model, device=device, dtype=torch.float32)
    text_encoder = T5TextEncoder.from_pretrained(
        args.text_model,
        max_length=model_cfg.text_max_len,
        device=device,
        dtype=torch.float32,
    )
    generator = DiffuzerGenerator.from_checkpoint(
        args.weights,
        model_cfg,
        vae,
        text_encoder,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    records = generator.generate_to_dir(
        prompts,
        args.out_dir,
        scenes=scenes if model_cfg.use_scene else None,
        seeds=seeds,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        sampler=args.sampler,
        metadata_extra={
            "resolved_precision": resolved,
            "weights": str(args.weights),
        },
    )
    for rec in records:
        print(f"{rec['image']} (seed={rec['seed']})")
    print(f"Metadata: {Path(args.out_dir) / 'generation_meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
