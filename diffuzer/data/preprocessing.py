"""Image loading, resizing/cropping to [-1, 1] tensors, and saving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def load_image_tensor(
    path: str | Path,
    resolution: int = 256,
    center_crop: bool = True,
) -> torch.Tensor:
    """Load an RGB image as float32 (3, resolution, resolution) in [-1, 1].

    With center_crop, resize the shortest side to resolution then center crop
    (standard latent diffusion preprocessing). Otherwise resize directly.
    """
    with Image.open(path) as im:
        im.load()  # forces decode; raises on truncated/corrupt files
        im = ImageOps.exif_transpose(im).convert("RGB")
        if center_crop:
            w, h = im.size
            scale = resolution / min(w, h)
            new_w, new_h = max(resolution, round(w * scale)), max(resolution, round(h * scale))
            im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
            left = (new_w - resolution) // 2
            top = (new_h - resolution) // 2
            im = im.crop((left, top, left + resolution, top + resolution))
        else:
            im = im.resize((resolution, resolution), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor * 2.0 - 1.0


def image_tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """(3,H,W) tensor in [-1,1] -> (H,W,3) uint8 array."""
    x = tensor.detach().float().cpu().clamp(-1.0, 1.0)
    x = ((x + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 0).numpy()


def save_image_tensor(tensor: torch.Tensor, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_tensor_to_uint8(tensor), mode="RGB").save(p)


def image_dimensions(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im.load()
        return im.size  # (width, height)
