"""Diffuzer inference: text (+ optional scene) -> Rectified Flow -> RGB.

Sampling integrates the learned velocity field with either first-order Euler
or second-order Heun steps (``sampler="euler"|"heun"``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from ..config import ModelConfig
from ..data.preprocessing import save_image_tensor
from ..flow.sampler import euler_sample, heun_sample
from ..models.diffuzer import Diffuzer
from ..models.scene_encoder import collate_scene_tokens
from ..training.checkpoint import load_weights
from ..training.distributed import autocast_context
from ..vae.interface import VAEInterface


class DiffuzerGenerator:
    """Inference wrapper sharing architecture, conditioning and VAE scaling with training."""

    def __init__(
        self,
        model: Diffuzer,
        vae: VAEInterface,
        text_encoder: Any,
        *,
        device: str | torch.device = "cpu",
        autocast_dtype: torch.dtype | None = None,
        weights_meta: dict[str, Any] | None = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.model.set_gradient_checkpointing(False)
        self.vae = vae
        self.text_encoder = text_encoder
        self.autocast_dtype = autocast_dtype
        self.weights_meta = weights_meta or {}
        if int(getattr(text_encoder, "hidden_size", -1)) != self.model.config.text_dim:
            raise ValueError(
                f"Text encoder hidden size {getattr(text_encoder, 'hidden_size', None)} "
                f"!= model text_dim {self.model.config.text_dim}"
            )

    @classmethod
    def from_checkpoint(
        cls,
        weights_path: str | Path,
        model_config: ModelConfig,
        vae: VAEInterface,
        text_encoder: Any,
        *,
        device: str | torch.device = "cpu",
        autocast_dtype: torch.dtype | None = None,
        prefer_ema: bool = True,
    ) -> "DiffuzerGenerator":
        model = Diffuzer(model_config)
        payload = load_weights(weights_path, model, prefer_ema=prefer_ema)
        ckpt_cfg = payload.get("config", {})
        if isinstance(ckpt_cfg, dict) and "model" in ckpt_cfg:
            ckpt_cfg = ckpt_cfg["model"]
        if isinstance(ckpt_cfg, dict):
            # Validate every architecture field recorded in the checkpoint
            # config (not just the obvious shapes) so latent_size/use_scene/etc.
            # can never silently disagree with the allocated model.
            for key in ModelConfig.model_fields:
                if key in ckpt_cfg and ckpt_cfg[key] != getattr(model_config, key):
                    raise ValueError(
                        f"Checkpoint model config mismatch on {key}: "
                        f"{ckpt_cfg[key]} vs {getattr(model_config, key)}"
                    )
        # Keep only lightweight metadata (not the model state tensors) so the
        # generator does not retain a duplicate copy of all weights in RAM.
        weights_meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
        return cls(
            model,
            vae,
            text_encoder,
            device=device,
            autocast_dtype=autocast_dtype,
            weights_meta=weights_meta,
        )

    @torch.no_grad()
    def encode_prompts(
        self,
        prompts: list[str],
        scenes: list[Any] | None = None,
    ) -> dict[str, Any]:
        if not prompts:
            raise ValueError("prompts must be non-empty")
        if scenes is not None and len(scenes) != len(prompts):
            raise ValueError("scenes and prompts must have equal length")
        # Dynamic per-batch padding is mask-equivalent to full padding on the
        # valid tokens and avoids running the text encoder over up to 128
        # padded positions on CPU. Fall back for custom encoders without it.
        encode_fn = getattr(self.text_encoder, "encode_dynamic", None)
        if encode_fn is None:
            encode_fn = self.text_encoder.encode
        text_emb, text_mask = encode_fn(prompts)
        text_emb = text_emb.to(self.device, dtype=torch.float32)
        text_mask = text_mask.to(self.device, dtype=torch.bool)
        scene_tokens: dict[str, torch.Tensor] | None = None
        if self.model.config.use_scene:
            cfg = self.model.config
            if scenes is None:
                scene_source: list[Any] = [None] * len(prompts)
            else:
                scene_source = list(scenes)
            scene_tokens = collate_scene_tokens(
                scene_source,
                max_tokens=cfg.scene_max_tokens,
                vocab_size=cfg.scene_vocab_size,
                device=self.device,
            )
        cond, cond_mask = self.model.encode_condition(text_emb, text_mask, scene_tokens)
        null_cond, null_mask = self.model.null_condition(
            len(prompts), self.device, dtype=cond.dtype
        )
        return {
            "cond": cond,
            "cond_mask": cond_mask,
            "null_cond": null_cond,
            "null_mask": null_mask,
        }

    @torch.no_grad()
    def sample_latents(
        self,
        prompts: list[str],
        *,
        scenes: list[Any] | None = None,
        seeds: list[int] | int = 0,
        steps: int = 30,
        guidance_scale: float = 4.0,
        sampler: str = "euler",
        x0: torch.Tensor | None = None,
        chunk_size: int | None = 8,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        b = len(prompts)
        if b == 0:
            raise ValueError("prompts must be non-empty")
        if sampler not in ("euler", "heun"):
            raise ValueError(f"unknown sampler {sampler!r}; expected 'euler' or 'heun'")
        if scenes is not None and len(scenes) != b:
            raise ValueError("scenes length must match prompts")
        if isinstance(seeds, int):
            seed_list = [seeds] * b
        else:
            seed_list = list(seeds)
            if len(seed_list) != b:
                raise ValueError("seeds length must match prompts")
        cfg = self.model.config
        expected_latent = (cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        if x0 is not None:
            if x0.ndim != 4 or tuple(x0.shape[1:]) != expected_latent:
                raise ValueError(
                    "Provided x0 must have shape (B, "
                    f"{expected_latent[0]}, {expected_latent[1]}, {expected_latent[2]}), "
                    f"got {tuple(x0.shape)}"
                )
            if x0.shape[0] != b:
                raise ValueError("Provided x0 batch size must match prompts")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be >= 1 or None")

        # Bound peak GPU memory for large prompt batches (e.g. evaluation).
        # Per-prompt noise is drawn from its own generator, so chunking yields
        # the same noise tensors as sampling the full batch at once.
        if chunk_size is not None and b > chunk_size:
            chunks: list[torch.Tensor] = []
            for start in range(0, b, chunk_size):
                end = min(start + chunk_size, b)
                lat_chunk, _ = self.sample_latents(
                    prompts[start:end],
                    scenes=scenes[start:end] if scenes is not None else None,
                    seeds=seed_list[start:end],
                    steps=steps,
                    guidance_scale=guidance_scale,
                    sampler=sampler,
                    x0=x0[start:end] if x0 is not None else None,
                    chunk_size=None,
                )
                chunks.append(lat_chunk)
            latents = torch.cat(chunks, dim=0).float()
            return latents, self._latent_meta(latents, seed_list, steps, guidance_scale, sampler)

        if x0 is None:
            noises = []
            for s in seed_list:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(s))
                noises.append(
                    torch.randn(
                        (1, cfg.latent_channels, cfg.latent_size, cfg.latent_size),
                        generator=gen,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
            x0 = torch.cat(noises, dim=0)
        else:
            x0 = x0.to(device=self.device, dtype=torch.float32)

        enc = self.encode_prompts(prompts, scenes)
        cond, cond_mask = enc["cond"], enc["cond_mask"]
        null_cond, null_mask = enc["null_cond"], enc["null_mask"]

        def velocity_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            with autocast_context(self.device, self.autocast_dtype):
                v_cond = self.model.forward_with_cond(x, t, cond, cond_mask)
                if guidance_scale == 1.0:
                    return v_cond.float()
                v_uncond = self.model.forward_with_cond(x, t, null_cond, null_mask)
                return (v_uncond + guidance_scale * (v_cond - v_uncond)).float()

        sample = heun_sample if sampler == "heun" else euler_sample
        latents = sample(velocity_fn, x0, steps=steps).float()
        return latents, self._latent_meta(latents, seed_list, steps, guidance_scale, sampler)

    def _latent_meta(
        self,
        latents: torch.Tensor,
        seed_list: list[int],
        steps: int,
        guidance_scale: float,
        sampler: str = "euler",
    ) -> dict[str, Any]:
        return {
            "seeds": seed_list,
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "sampler": sampler,
            "latent_shape": list(latents.shape),
            "latent_norm_mean": float(latents.float().norm(dim=1).mean().item()),
            "latent_abs_max": float(latents.abs().max().item()),
            "vae_scaling_factor": self.vae.scaling_factor,
        }

    def _vae_device(self) -> torch.device:
        try:
            dev = getattr(self.vae, "device", None)
            if isinstance(dev, torch.device):
                return dev
            return next(self.vae.parameters()).device
        except Exception:
            return self.device

    @torch.no_grad()
    def decode_latents(
        self, latents: torch.Tensor, *, chunk_size: int = 4
    ) -> torch.Tensor:
        """Decode latents in bounded-size chunks to avoid VAE decoder OOM.

        Inputs are moved to the VAE's own device (which may be CPU-offloaded),
        and outputs are always returned as CPU float32 tensors.
        """
        if latents.ndim != 4:
            raise ValueError(
                f"latents must be 4D (B,C,H,W), got {tuple(latents.shape)}"
            )
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        b = latents.shape[0]
        if b == 0:
            return latents.detach().float().cpu()
        vae_device = self._vae_device()
        outputs: list[torch.Tensor] = []
        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            chunk = latents[start:end].to(vae_device, dtype=torch.float32)
            images = self.vae.decode(chunk)
            outputs.append(images.detach().float().cpu())
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def generate_to_dir(
        self,
        prompts: list[str],
        out_dir: str | Path,
        *,
        scenes: list[Any] | None = None,
        seeds: list[int] | int = 0,
        steps: int = 30,
        guidance_scale: float = 4.0,
        sampler: str = "euler",
        metadata_extra: dict[str, Any] | None = None,
        x0: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        latents, meta = self.sample_latents(
            prompts,
            scenes=scenes,
            seeds=seeds,
            steps=steps,
            guidance_scale=guidance_scale,
            sampler=sampler,
            x0=x0,
        )
        images = self.decode_latents(latents)
        seed_list = meta["seeds"]
        records: list[dict[str, Any]] = []
        for i, prompt in enumerate(prompts):
            fname = f"sample_{i:03d}_seed{seed_list[i]}.png"
            fpath = out / fname
            save_image_tensor(images[i], fpath)
            rec = {
                "index": i,
                "image": str(fpath),
                "prompt": prompt,
                "seed": seed_list[i],
                "scene": scenes[i] if scenes is not None else None,
            }
            records.append(rec)
        meta_out = {
            "created_unix": time.time(),
            "model_step": self.weights_meta.get("step"),
            "model_config": self.model.config.model_dump(mode="json"),
            "generation": meta,
            "samples": records,
        }
        if metadata_extra:
            meta_out.update(metadata_extra)
        with open(out / "generation_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2, default=str)
        return records
