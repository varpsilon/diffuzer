#!/usr/bin/env python3
"""Fixed-prompt evaluation + text-only vs scene-conditioned ablation comparison.

Reports automatic metrics honestly and creates a human structural-rating
template. Does not fabricate scientific correctness scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import time
from typing import Any

import numpy as np
import torch

from diffuzer.data.preprocessing import save_image_tensor
from diffuzer.evaluation import (
    compute_image_metrics,
    memorization_metrics,
    save_contact_sheet,
    score_clip,
    write_human_rating_template,
)
from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.text.encoder import T5TextEncoder
from diffuzer.training.checkpoint import read_model_config_from_weights
from diffuzer.utils.hardware import detect_hardware, select_precision
from diffuzer.vae.interface import VAEInterface


def parse_prompts(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Evaluation prompts must be a non-empty JSON list")
    out = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or "prompt" not in e or "domain" not in e:
            raise ValueError(f"Prompt entry {i} needs at least prompt and domain")
        out.append(
            {
                "id": e.get("id", f"prompt_{i:02d}"),
                "domain": e["domain"],
                "prompt": e["prompt"],
                "style": e.get("style"),
                "scene": e.get("scene"),
            }
        )
    return out


def evaluate_weight_file(
    label: str,
    weights_path: str,
    *,
    entries: list[dict[str, Any]],
    seeds: list[int],
    steps: int,
    guidance_scale: float,
    sampler: str = "euler",
    out_dir: Path,
    vae: VAEInterface,
    text_encoder: T5TextEncoder,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    use_clip: bool,
    latent_cache_dir: str | None,
    train_split: str = "train",
) -> dict[str, Any]:
    model_cfg, payload = read_model_config_from_weights(weights_path)
    del payload  # release state dict; generator re-loads weights for the device
    gen = DiffuzerGenerator.from_checkpoint(
        weights_path,
        model_cfg,
        vae,
        text_encoder,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    prompts_rep, scenes_rep, domains_rep, ids_rep, seeds_rep = [], [], [], [], []
    for e in entries:
        for s in seeds:
            prompts_rep.append(e["prompt"])
            scenes_rep.append(e.get("scene"))
            domains_rep.append(e["domain"])
            ids_rep.append(e["id"])
            seeds_rep.append(int(s))

    t0 = time.time()
    scenes_in = scenes_rep if model_cfg.use_scene else None
    latents, gen_meta = gen.sample_latents(
        prompts_rep,
        scenes=scenes_in,
        seeds=seeds_rep,
        steps=steps,
        guidance_scale=guidance_scale,
        sampler=sampler,
    )
    images = gen.decode_latents(latents)
    label_dir = out_dir / label
    image_dir = label_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    for i in range(len(prompts_rep)):
        fname = f"{ids_rep[i]}_seed{seeds_rep[i]}.png"
        fpath = image_dir / fname
        save_image_tensor(images[i], fpath)
        samples.append(
            {
                "sample_id": f"{ids_rep[i]}_s{seeds_rep[i]}",
                "prompt_id": ids_rep[i],
                "domain": domains_rep[i],
                "prompt": prompts_rep[i],
                "style": entries[[e["id"] for e in entries].index(ids_rep[i])].get("style"),
                "seed": seeds_rep[i],
                "image_path": str(fpath),
                "image": fname,
                "scene": scenes_rep[i] if model_cfg.use_scene else None,
            }
        )

    metrics = compute_image_metrics(images, prompts_rep, domains_rep)
    for ps, s in zip(metrics["per_sample"], samples):
        ps["sample_id"] = s["sample_id"]
        ps["prompt_id"] = s["prompt_id"]
        ps["image"] = s["image"]

    # Counterfactual scene-conditioning effect (same seeds/noise, no scene).
    if model_cfg.use_scene:
        latents_empty, _ = gen.sample_latents(
            prompts_rep,
            scenes=None,
            seeds=seeds_rep,
            steps=steps,
            guidance_scale=guidance_scale,
            sampler=sampler,
        )
        diff = (latents - latents_empty).flatten(1).norm(dim=1)
        scene_effect = {
            "measured": True,
            "mean_latent_l2": float(diff.mean().item()),
            "per_sample": diff.tolist(),
            "note": "Conditioning sensitivity only; does not prove structural correctness.",
        }
    else:
        scene_effect = {
            "measured": False,
            "mean_latent_l2": 0.0,
            "note": "Model checkpoint was trained with use_scene=False (text-only).",
        }
    metrics["scene_conditioning_effect"] = scene_effect

    if use_clip:
        metrics["clip"] = score_clip(
            prompts_rep, images, device=device, batch_size=8
        )
    else:
        metrics["clip"] = {"available": False, "reason": "not requested (--clip disabled)"}

    # Move to host before converting to NumPy: .numpy() raises on CUDA tensors.
    latents_np = latents.detach().float().cpu().numpy()
    np.save(label_dir / "latents.npy", latents_np)
    if latent_cache_dir:
        try:
            metrics["memorization"] = memorization_metrics(
                latents_np, latent_cache_dir, split=train_split
            )
        except Exception as e:
            metrics["memorization"] = {"available": False, "reason": str(e)}
    else:
        metrics["memorization"] = {
            "available": False,
            "reason": "no --latent-cache-dir given",
        }

    # Contact sheet with the first seed for every prompt.
    first_idx = [i for i, s in enumerate(seeds_rep) if s == seeds[0]]
    if first_idx:
        cols = min(4, len(first_idx))
        save_contact_sheet(images[first_idx], label_dir / "contact_sheet.png", cols=cols)

    write_human_rating_template(label_dir / "human_rating_template.csv", samples)

    meta = {
        "label": label,
        "weights": str(weights_path),
        "model_step": gen.weights_meta.get("step"),
        "model_config": model_cfg.model_dump(mode="json"),
        "evaluation": {
            "seeds": seeds,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "sampler": sampler,
            "num_prompts": len(entries),
            "num_samples": len(samples),
            "generation_meta": gen_meta,
            "duration_seconds": time.time() - t0,
        },
        "metrics": metrics,
        "samples": samples,
    }
    with open(label_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


def _fmt(v, digits=4):
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    if v is None:
        return "n/a"
    return str(v)


def write_comparison(out_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    labels = list(results.keys())
    rows = [
        ("clarity_mean", lambda m: m.get("clarity_mean")),
        ("contrast_mean", lambda m: m.get("contrast_mean")),
        ("diversity", lambda m: m.get("diversity")),
        (
            "scene_effect_mean_latent_l2",
            lambda m: m.get("scene_conditioning_effect", {}).get("mean_latent_l2"),
        ),
        (
            "clip_score_mean",
            lambda m: m.get("clip", {}).get("clip_score_mean")
            if m.get("clip", {}).get("available")
            else None,
        ),
        (
            "memorization_gen_to_train_min_l2",
            lambda m: m.get("memorization", {}).get("generated_to_train_mean_min_l2"),
        ),
    ]
    lines = ["# Diffuzer evaluation comparison", ""]
    header = "| metric | " + " | ".join(labels) + " |"
    lines.append(header)
    lines.append("|---|" + "|".join(["---"] * len(labels)) + "|")
    for name, fn in rows:
        vals = [fn(results[l]["metrics"]) for l in labels]
        lines.append(f"| {name} | " + " | ".join(_fmt(v) for v in vals) + " |")

    lines += ["", "## Per-domain clarity / diversity", ""]
    domains = sorted(
        {d for l in labels for d in results[l]["metrics"]["by_domain"].keys()}
    )
    lines.append("| domain | " + " | ".join(f"{l} clarity / diversity" for l in labels) + " |")
    lines.append("|---|" + "|".join(["---"] * len(labels)) + "|")
    for d in domains:
        cells = []
        for l in labels:
            bd = results[l]["metrics"]["by_domain"].get(d)
            if bd:
                cells.append(f"{_fmt(bd['clarity_mean'], 3)} / {_fmt(bd['diversity'], 3)}")
            else:
                cells.append("n/a")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Notes and limitations",
        "",
        "- Automatic clarity/contrast/diversity metrics are generic image statistics and do NOT prove scientific structural correctness.",
        "- `scene_effect_mean_latent_l2` measures output sensitivity to structured scene conditioning on the same seeds; it is not an accuracy score.",
        "- CLIP scores (when enabled) are generic text-image alignment proxies, not scientific correctness metrics.",
        "- Memorization is a coarse nearest-neighbour check in scaled latent space.",
        "- Explicit scientific structural/scientific-consistency evaluation requires the human rating template CSV files (`human_rating_template.csv`) or an external domain checker; no such scores are fabricated here.",
        "",
        "Human rating templates:",
    ]
    for l in labels:
        lines.append(f"- `{l}/human_rating_template.csv`")
    comparison = {
        "labels": labels,
        "summary": {l: results[l]["metrics"] for l in labels},
        "limitations": (
            "Automatic metrics are not scientific correctness scores; use human rating templates."
        ),
    }
    with open(out_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, default=str)
    with open(out_dir / "comparison.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="primary checkpoint (scene-conditioned)")
    ap.add_argument("--weights-text-only", default=None, help="text-only ablation checkpoint")
    ap.add_argument("--prompts", default="configs/eval_prompts.json")
    ap.add_argument("--out-dir", default="eval_output")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance-scale", type=float, default=4.0)
    ap.add_argument(
        "--sampler",
        choices=["euler", "heun"],
        default="euler",
        help="flow integrator: euler (1st order, N model calls) or heun (2nd order, 2N calls)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--vae-model", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--text-model", default="google-t5/t5-base")
    ap.add_argument("--latent-cache-dir", default=None)
    ap.add_argument("--clip", action="store_true", help="also try CLIP similarity (needs transformers+torchvision)")
    ap.add_argument("--max-prompts", type=int, default=None)
    args = ap.parse_args()

    entries = parse_prompts(args.prompts)
    if args.max_prompts:
        entries = entries[: args.max_prompts]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must provide at least one integer seed")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    hw = detect_hardware()
    resolved, autocast_dtype = select_precision("auto", hw)
    if device.type != "cuda":
        resolved, autocast_dtype = "fp32", None

    print(f"Loading VAE {args.vae_model} and text encoder {args.text_model} on {device}")
    vae = VAEInterface.from_pretrained(args.vae_model, device=device, dtype=torch.float32)
    text_encoder = T5TextEncoder.from_pretrained(
        args.text_model, max_length=128, device=device, dtype=torch.float32
    )

    primary_cfg, payload = read_model_config_from_weights(args.weights)
    del payload
    primary_label = "scene_conditioned" if primary_cfg.use_scene else "text_only"
    results: dict[str, dict[str, Any]] = {}
    results[primary_label] = evaluate_weight_file(
        primary_label,
        args.weights,
        entries=entries,
        seeds=seeds,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        sampler=args.sampler,
        out_dir=out_dir,
        vae=vae,
        text_encoder=text_encoder,
        device=device,
        autocast_dtype=autocast_dtype,
        use_clip=args.clip,
        latent_cache_dir=args.latent_cache_dir,
    )
    if args.weights_text_only:
        results["text_only"] = evaluate_weight_file(
            "text_only",
            args.weights_text_only,
            entries=entries,
            seeds=seeds,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            sampler=args.sampler,
            out_dir=out_dir,
            vae=vae,
            text_encoder=text_encoder,
            device=device,
            autocast_dtype=autocast_dtype,
            use_clip=args.clip,
            latent_cache_dir=args.latent_cache_dir,
        )

    if len(results) > 1:
        write_comparison(out_dir, results)
        print(f"Comparison written to {out_dir / 'comparison.md'}")
    for label, meta in results.items():
        m = meta["metrics"]
        print(
            f"[{label}] clarity={m['clarity_mean']:.4f} contrast={m['contrast_mean']:.4f} "
            f"diversity={m['diversity']:.4f} scene_effect={m['scene_conditioning_effect']['mean_latent_l2']:.4f}"
        )
        print(f"  metrics: {out_dir / label / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
