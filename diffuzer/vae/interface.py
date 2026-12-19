"""Frozen pretrained VAE interface with explicit latent scaling handling.

The VAE is expected to provide 8x spatial compression and 4 latent channels.
Scaling conventions are read from the loaded VAE config rather than assumed:
    encode: z = (z_raw - shift_factor) * scaling_factor
    decode: x = decode(z / scaling_factor + shift_factor)
For stabilityai/sd-vae-ft-mse, scaling_factor = 0.18215 and shift_factor is
absent (treated as 0).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class VAEInterface:
    def __init__(self, vae: nn.Module, scaling_factor: float | None = None):
        self.vae = vae
        config = getattr(vae, "config", None)
        latent_channels = getattr(config, "latent_channels", None)
        if latent_channels is None:
            raise ValueError(
                "VAE config does not expose latent_channels; cannot verify compatibility"
            )
        if int(latent_channels) != 4:
            raise ValueError(
                f"Diffuzer v1 requires a 4-channel latent VAE, got {latent_channels}"
            )
        self.latent_channels = int(latent_channels)

        if scaling_factor is None:
            scaling_factor = getattr(config, "scaling_factor", None)
        if scaling_factor is None:
            raise ValueError(
                "VAE config has no scaling_factor; pass it explicitly instead of "
                "assuming a convention"
            )
        self.scaling_factor = float(scaling_factor)
        shift = getattr(config, "shift_factor", None)
        self.shift_factor = float(shift) if shift is not None else 0.0

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        scaling_factor: float | None = None,
    ) -> "VAEInterface":
        try:
            from diffusers import AutoencoderKL  # type: ignore
        except ImportError as e:
            raise ImportError(
                "diffusers is required to load the pretrained VAE. Install diffusers."
            ) from e
        # Prefer the local Hugging Face cache first so offline/unreliable
        # network environments do not hang checking the Hub. Fall back to a
        # normal load (which may download) only if the model is not cached.
        try:
            vae = AutoencoderKL.from_pretrained(
                model_name, torch_dtype=dtype, local_files_only=True
            )
        except OSError:
            vae = AutoencoderKL.from_pretrained(model_name, torch_dtype=dtype)
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        wrapped = cls(vae, scaling_factor=scaling_factor)
        wrapped.vae.to(device)
        return wrapped

    @property
    def device(self) -> torch.device:
        return next(self.vae.parameters()).device

    def _raw_encode(self, images: torch.Tensor) -> torch.Tensor:
        out = self.vae.encode(images)
        if torch.is_tensor(out):
            return out
        if hasattr(out, "latent_dist"):
            dist = out.latent_dist
            if hasattr(dist, "mode"):
                return dist.mode()
            if hasattr(dist, "sample"):
                return dist.sample()
        if hasattr(out, "sample"):
            return out.sample
        raise TypeError(f"Cannot extract latent from VAE encode output type {type(out)}")

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) in [-1,1] -> scaled latents (B,4,H/8,W/8)."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images (B,3,H,W), got {tuple(images.shape)}")
        h, w = images.shape[-2:]
        if h % 8 != 0 or w % 8 != 0:
            raise ValueError(f"Image dimensions {h}x{w} must be divisible by 8")
        z = self._raw_encode(images).to(dtype=torch.float32)
        expected = (images.shape[0], self.latent_channels, h // 8, w // 8)
        if tuple(z.shape) != expected:
            raise RuntimeError(
                f"VAE produced latent shape {tuple(z.shape)}, expected {expected} "
                "(8x compression, 4 channels)"
            )
        z = (z - self.shift_factor) * self.scaling_factor
        return z

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latents (B,4,h,w) -> images (B,3,8h,8w) in [-1,1]."""
        if latents.ndim != 4 or latents.shape[1] != self.latent_channels:
            raise ValueError(
                f"Expected latents (B,{self.latent_channels},h,w), got {tuple(latents.shape)}"
            )
        z = latents / self.scaling_factor + self.shift_factor
        out: Any = self.vae.decode(z)
        if torch.is_tensor(out):
            images = out
        elif hasattr(out, "sample"):
            images = out.sample
        else:
            raise TypeError(f"Cannot extract image from VAE decode output type {type(out)}")
        h, w = latents.shape[-2:]
        expected = (latents.shape[0], 3, h * 8, w * 8)
        if tuple(images.shape) != expected:
            raise RuntimeError(
                f"VAE decode produced {tuple(images.shape)}, expected {expected}"
            )
        return images
