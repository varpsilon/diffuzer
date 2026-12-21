#!/usr/bin/env python3
"""Train Diffuzer v1 from cached latents/text with resume support."""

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
from diffuzer.data.dataset import ManifestDataset
from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.models.diffuzer import Diffuzer
from diffuzer.text.encoder import T5TextEncoder
from diffuzer.training.checkpoint import export_weights
from diffuzer.training.distributed import cleanup_distributed, setup_distributed
from diffuzer.training.trainer import Trainer
from diffuzer.utils.hardware import detect_hardware
from diffuzer.utils.logging import setup_logger
from diffuzer.utils.parameter_count import summarize_parameters
from diffuzer.utils.reproducibility import seed_everything
from diffuzer.vae.interface import VAEInterface


def build_sample_fn(
    trainer_holder: dict,
    cfg,
    device: torch.device,
    logger,
):
    """Load pretrained VAE/T5 and return a periodic sampling callback."""
    data = cfg.data
    model_cfg = cfg.model
    try:
        vae = VAEInterface.from_pretrained(
            data.vae_model, device=device, dtype=torch.float32
        )
        text_encoder = T5TextEncoder.from_pretrained(
            data.text_model,
            max_length=model_cfg.text_max_len,
            device=device,
            dtype=torch.float32,
        )
    except Exception as e:
        logger.warning("Periodic sampling disabled (could not load encoders): %s", e)
        return None

    prompts_path = _ROOT / "configs" / "eval_prompts.json"
    if prompts_path.exists():
        with open(prompts_path, "r", encoding="utf-8") as f:
            benchmark = json.load(f)
        n = max(1, cfg.training.sample_count)
        entries = benchmark[:n]
        prompts = [e["prompt"] for e in entries]
        scenes = [e.get("scene") for e in entries]
    else:
        prompts = ["A scientific diagram of electromagnetic induction."]
        scenes = [None]
    seeds = [1000 + i for i in range(len(prompts))]

    def sample_fn(step: int, ema_model):
        trainer = trainer_holder.get("trainer")
        autocast_dtype = trainer.autocast_dtype if trainer is not None else None
        gen = DiffuzerGenerator(
            ema_model,
            vae,
            text_encoder,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        out_dir = Path(cfg.training.output_dir) / "samples" / f"step_{step:07d}"
        records = gen.generate_to_dir(
            prompts,
            out_dir,
            scenes=scenes if model_cfg.use_scene else None,
            seeds=seeds,
            steps=cfg.training.sampling_steps,
            guidance_scale=cfg.training.guidance_scale,
            sampler=cfg.training.sampling_sampler,
            metadata_extra={"step": step},
        )
        logger.info("Generated %d samples -> %s", len(records), out_dir)

    return sample_fn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--training-config", default="configs/training.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--overlay", action="append", default=[], help="extra YAML overlay")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="key=value override")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-samples", action="store_true", help="disable periodic sample generation")
    ap.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
        help="stop after this optimizer step without changing the LR schedule horizon (for session limits)",
    )
    args = ap.parse_args()

    logger = setup_logger("diffuzer.train")
    cfg = load_config(
        args.model_config,
        args.training_config,
        args.dataset_config,
        overlay_paths=args.overlay,
        overrides=args.overrides,
    )

    if cfg.data.text_max_len != cfg.model.text_max_len:
        raise ValueError(
            f"dataset.text_max_len ({cfg.data.text_max_len}) != "
            f"model.text_max_len ({cfg.model.text_max_len})"
        )
    if cfg.data.scene_max_tokens != cfg.model.scene_max_tokens:
        raise ValueError(
            f"dataset.scene_max_tokens ({cfg.data.scene_max_tokens}) != "
            f"model.scene_max_tokens ({cfg.model.scene_max_tokens})"
        )

    report = detect_hardware()
    logger.info("Hardware report:\n%s", report.summary())
    dist = setup_distributed()
    if dist.is_distributed:
        device = torch.device(
            f"cuda:{dist.local_rank}" if torch.cuda.is_available() else "cpu"
        )
    elif args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        logger.warning(
            "No CUDA device selected; training will run on CPU (not realistic for full training)."
        )

    seed_everything(cfg.training.seed)
    model = Diffuzer(cfg.model)
    params = summarize_parameters(model)
    logger.info(
        "Diffuzer v1 parameters: total=%d (%.2fM) trainable=%d frozen=%d",
        params["total"],
        params["total"] / 1e6,
        params["trainable"],
        params["frozen"],
    )
    logger.info("Parameters by component: %s", params["by_component"])
    logger.info(
        "Architecture check: latent %dx%dx%d -> patch %d -> %d tokens | depth=%d heads=%d dim=%d",
        cfg.model.latent_channels,
        cfg.model.latent_size,
        cfg.model.latent_size,
        cfg.model.patch_size,
        cfg.model.num_image_tokens,
        cfg.model.depth,
        cfg.model.num_heads,
        cfg.model.hidden_size,
    )

    train_ds = ManifestDataset(
        cfg.data.manifest,
        cfg.data.train_split,
        latent_cache_dir=cfg.data.latent_cache_dir,
        text_cache_dir=cfg.data.text_cache_dir,
        scene_max_tokens=cfg.model.scene_max_tokens,
        scene_vocab_size=cfg.model.scene_vocab_size,
        expected_text_dim=cfg.model.text_dim,
        expected_text_max_len=cfg.model.text_max_len,
        expected_latent_size=cfg.model.latent_size,
    )
    val_ds = None
    try:
        val_ds = ManifestDataset(
            cfg.data.manifest,
            cfg.data.val_split,
            latent_cache_dir=cfg.data.latent_cache_dir,
            text_cache_dir=cfg.data.text_cache_dir,
            scene_max_tokens=cfg.model.scene_max_tokens,
            scene_vocab_size=cfg.model.scene_vocab_size,
            expected_text_dim=cfg.model.text_dim,
            expected_text_max_len=cfg.model.text_max_len,
            expected_latent_size=cfg.model.latent_size,
        )
    except Exception as e:
        logger.warning("Validation split disabled: %s", e)

    logger.info(
        "Datasets: train=%d val=%s | effective_batch=%d micro_batch=%d grad_accum=%d",
        len(train_ds),
        len(val_ds) if val_ds is not None else "none",
        cfg.training.effective_batch_size,
        cfg.training.micro_batch_size,
        cfg.training.grad_accum_steps,
    )

    trainer = Trainer(
        cfg,
        model,
        train_ds,
        val_ds,
        device=device,
        dist_info=dist,
    )
    holder = {"trainer": trainer}
    # Only the main rank generates samples; avoiding encoder loading on worker
    # ranks saves frozen T5+VAE VRAM in multi-GPU runs.
    if not args.no_samples and cfg.training.sample_every > 0 and dist.is_main:
        trainer.sample_fn = build_sample_fn(holder, cfg, trainer.device, logger)

    try:
        result = trainer.train(stop_at_step=args.stop_at_step)
    finally:
        cleanup_distributed()

    if dist.is_main:
        export_dir = Path(cfg.training.output_dir) / "export"
        export_path = export_weights(
            export_dir / "diffuzer_v1_ema.pt",
            model=trainer.ema.ema_model,
            config=cfg.to_dict(),
            step=trainer.step,
            source="ema",
        )
        logger.info("Exported EMA weights -> %s", export_path)
        logger.info("Final result: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
