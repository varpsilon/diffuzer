"""Atomic, verified on-disk caches for VAE latents and T5 text embeddings.

Layout under a cache directory:
    latents_{split}.npy          float16 [N, 4, latent_size, latent_size]
    latents_{split}_ids.json     [id, ...]
    latents_{split}_meta.json    model/resolution/scaling metadata + complete flag

    text_{split}.npy             float16 [N, max_length, text_dim]
    text_{split}_mask.npy        bool    [N, max_length]
    text_{split}_ids.json        [id, ...]
    text_{split}_meta.json       model/max_length/hidden_size metadata + complete flag

Large arrays are read with numpy memory mapping so a 15k-example text cache
(~3 GB float16) does not have to be resident in RAM all at once.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class LatentCache:
    def __init__(self, cache_dir: str | Path, split: str, mmap_mode: str | None = "r"):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.meta_path = self.cache_dir / f"latents_{split}_meta.json"
        self.ids_path = self.cache_dir / f"latents_{split}_ids.json"
        self.data_path = self.cache_dir / f"latents_{split}.npy"
        for p in (self.meta_path, self.ids_path, self.data_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing latent cache file {p}. Run scripts/cache_latents.py first."
                )
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        if not self.meta.get("complete", False):
            raise RuntimeError(f"Incomplete latent cache metadata: {self.meta_path}")
        with open(self.ids_path, "r", encoding="utf-8") as f:
            self.ids: list[str] = json.load(f)
        self.data = np.load(self.data_path, mmap_mode=mmap_mode)
        if self.data.dtype != np.float16:
            raise ValueError(f"Expected float16 latent cache, found {self.data.dtype}")
        if self.data.shape[0] != len(self.ids):
            raise RuntimeError(
                f"Latent cache has {self.data.shape[0]} arrays but {len(self.ids)} ids"
            )
        if self.meta.get("count") != len(self.ids):
            raise RuntimeError("Latent cache metadata count does not match ids")
        self.id_to_index = {rid: i for i, rid in enumerate(self.ids)}
        if len(self.id_to_index) != len(self.ids):
            raise RuntimeError("Duplicate ids in latent cache")
        self.latent_channels = int(self.meta["latent_channels"])
        self.latent_size = int(self.meta["latent_size"])
        self.scaling_factor = float(self.meta["scaling_factor"])

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, rid: str) -> bool:
        return rid in self.id_to_index

    def get(self, rid: str) -> np.ndarray:
        idx = self.id_to_index[rid]
        return np.array(self.data[idx], dtype=np.float32, copy=True)


def write_latent_cache_meta(
    cache_dir: str | Path,
    split: str,
    ids: list[str],
    shape: tuple[int, ...] | list[int],
    *,
    vae_model: str,
    resolution: int,
    scaling_factor: float,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write ids + metadata for an already-written ``latents_{split}.npy``."""
    cache_dir = Path(cache_dir)
    shape = tuple(int(s) for s in shape)
    if len(shape) != 4 or shape[0] != len(ids) or shape[1] != 4:
        raise ValueError(f"Latents must be (N,4,H,W) with N={len(ids)}, got {shape}")
    _atomic_write_json(cache_dir / f"latents_{split}_ids.json", ids)
    meta = {
        "complete": True,
        "split": split,
        "count": len(ids),
        "dtype": "float16",
        "shape": list(shape),
        "latent_channels": int(shape[1]),
        "latent_size": int(shape[2]),
        "vae_model": vae_model,
        "resolution": resolution,
        "scaling_factor": float(scaling_factor),
        "created_unix": time.time(),
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_path = cache_dir / f"latents_{split}_meta.json"
    _atomic_write_json(meta_path, meta)
    return meta_path


def write_latent_cache(
    cache_dir: str | Path,
    split: str,
    ids: list[str],
    latents: np.ndarray | "torch.Tensor",
    *,
    vae_model: str,
    resolution: int,
    scaling_factor: float,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    cache_dir = Path(cache_dir)
    arr = latents.detach().cpu().numpy() if hasattr(latents, "detach") else np.asarray(latents)
    arr = arr.astype(np.float16)
    if arr.ndim != 4 or arr.shape[1] != 4:
        raise ValueError(f"Latents must be (N,4,H,W), got {arr.shape}")
    if arr.shape[0] != len(ids):
        raise ValueError("latents and ids length mismatch")
    _atomic_save_npy(cache_dir / f"latents_{split}.npy", arr)
    return write_latent_cache_meta(
        cache_dir,
        split,
        ids,
        arr.shape,
        vae_model=vae_model,
        resolution=resolution,
        scaling_factor=scaling_factor,
        extra_meta=extra_meta,
    )


def latent_cache_matches(
    cache_dir: str | Path,
    split: str,
    expected_ids: list[str],
    *,
    vae_model: str,
    resolution: int,
    scaling_factor: float | None = None,
) -> bool:
    cache_dir = Path(cache_dir)
    try:
        cache = LatentCache(cache_dir, split)
    except Exception:
        return False
    if cache.ids != expected_ids:
        return False
    if cache.meta.get("vae_model") != vae_model:
        return False
    if int(cache.meta.get("resolution", -1)) != int(resolution):
        return False
    if scaling_factor is not None and not np.isclose(
        float(cache.meta.get("scaling_factor", -1)), float(scaling_factor)
    ):
        return False
    return True


class TextCache:
    def __init__(self, cache_dir: str | Path, split: str, mmap_mode: str | None = "r"):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.meta_path = self.cache_dir / f"text_{split}_meta.json"
        self.ids_path = self.cache_dir / f"text_{split}_ids.json"
        self.data_path = self.cache_dir / f"text_{split}.npy"
        self.mask_path = self.cache_dir / f"text_{split}_mask.npy"
        for p in (self.meta_path, self.ids_path, self.data_path, self.mask_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing text cache file {p}. Run scripts/cache_text.py first."
                )
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        if not self.meta.get("complete", False):
            raise RuntimeError(f"Incomplete text cache metadata: {self.meta_path}")
        with open(self.ids_path, "r", encoding="utf-8") as f:
            self.ids: list[str] = json.load(f)
        self.data = np.load(self.data_path, mmap_mode=mmap_mode)
        self.mask = np.load(self.mask_path, mmap_mode=mmap_mode)
        if self.data.shape[0] != len(self.ids) or self.mask.shape[0] != len(self.ids):
            raise RuntimeError("Text cache array length does not match ids")
        if self.data.dtype != np.float16:
            raise ValueError(f"Expected float16 text cache, found {self.data.dtype}")
        if self.mask.dtype != np.bool_:
            raise ValueError(f"Expected bool mask cache, found {self.mask.dtype}")
        if self.data.shape[:2] != self.mask.shape:
            raise RuntimeError("Text cache embeddings and mask shapes disagree")
        self.id_to_index = {rid: i for i, rid in enumerate(self.ids)}
        if len(self.id_to_index) != len(self.ids):
            raise RuntimeError("Duplicate ids in text cache")
        self.hidden_size = int(self.meta["hidden_size"])
        self.max_length = int(self.meta["max_length"])

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, rid: str) -> bool:
        return rid in self.id_to_index

    def get(self, rid: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self.id_to_index[rid]
        emb = np.array(self.data[idx], dtype=np.float32, copy=True)
        mask = np.array(self.mask[idx], dtype=np.bool_, copy=True)
        return emb, mask


def write_text_cache_meta(
    cache_dir: str | Path,
    split: str,
    ids: list[str],
    shape: tuple[int, ...] | list[int],
    *,
    text_model: str,
    max_length: int,
    hidden_size: int,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write ids + metadata for already-written text/mask ``.npy`` files."""
    cache_dir = Path(cache_dir)
    shape = tuple(int(s) for s in shape)
    if len(shape) != 3 or shape[0] != len(ids):
        raise ValueError(f"Embeddings must be (N,L,D) with N={len(ids)}, got {shape}")
    if shape[1] != int(max_length) or shape[2] != int(hidden_size):
        raise ValueError(
            f"Embedding shape {shape} does not match max_length={max_length}, hidden_size={hidden_size}"
        )
    _atomic_write_json(cache_dir / f"text_{split}_ids.json", ids)
    meta = {
        "complete": True,
        "split": split,
        "count": len(ids),
        "dtype": "float16",
        "shape": list(shape),
        "max_length": int(max_length),
        "hidden_size": int(hidden_size),
        "text_model": text_model,
        "created_unix": time.time(),
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_path = cache_dir / f"text_{split}_meta.json"
    _atomic_write_json(meta_path, meta)
    return meta_path


def write_text_cache(
    cache_dir: str | Path,
    split: str,
    ids: list[str],
    embeddings: np.ndarray | "torch.Tensor",
    mask: np.ndarray | "torch.Tensor",
    *,
    text_model: str,
    max_length: int,
    hidden_size: int,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    cache_dir = Path(cache_dir)
    emb = embeddings.detach().cpu().numpy() if hasattr(embeddings, "detach") else np.asarray(embeddings)
    msk = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
    emb = emb.astype(np.float16)
    msk = msk.astype(np.bool_)
    if emb.shape[0] != len(ids) or msk.shape[0] != len(ids):
        raise ValueError("embeddings/mask/ids length mismatch")
    if emb.ndim != 3:
        raise ValueError(f"Embeddings must be (N,L,D), got {emb.shape}")
    if emb.shape[:2] != msk.shape:
        raise ValueError("Embeddings and mask shapes disagree")
    _atomic_save_npy(cache_dir / f"text_{split}.npy", emb)
    _atomic_save_npy(cache_dir / f"text_{split}_mask.npy", msk)
    return write_text_cache_meta(
        cache_dir,
        split,
        ids,
        emb.shape,
        text_model=text_model,
        max_length=max_length,
        hidden_size=hidden_size,
        extra_meta=extra_meta,
    )


def text_cache_matches(
    cache_dir: str | Path,
    split: str,
    expected_ids: list[str],
    *,
    text_model: str,
    max_length: int,
    hidden_size: int,
) -> bool:
    try:
        cache = TextCache(cache_dir, split)
    except Exception:
        return False
    if cache.ids != expected_ids:
        return False
    if cache.meta.get("text_model") != text_model:
        return False
    if int(cache.meta.get("max_length", -1)) != int(max_length):
        return False
    if int(cache.meta.get("hidden_size", -1)) != int(hidden_size):
        return False
    return True
