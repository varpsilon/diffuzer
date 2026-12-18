"""Manifest-driven training/validation dataset backed by cached latents/text."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..models.scene_encoder import collate_scene_tokens
from .caching import LatentCache, TextCache
from .manifest import ManifestRecord, load_manifest


class ManifestDataset(Dataset):
    """Returns one example dict per manifest record for a given split.

    Requires precomputed latent and text caches (see scripts/cache_latents.py
    and scripts/cache_text.py). Raw images and captions are never read here;
    structured scene metadata is tokenized on the fly from the manifest.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        latent_cache_dir: str | Path,
        text_cache_dir: str | Path,
        scene_max_tokens: int = 96,
        scene_vocab_size: int = 2048,
        expected_text_dim: int = 768,
        expected_text_max_len: int = 128,
        expected_latent_size: int = 32,
    ):
        self.manifest_path = Path(manifest_path)
        self.split = split
        all_records = load_manifest(self.manifest_path, validate=True)
        records: list[ManifestRecord] = [r for r in all_records if r.split == split]
        if not records:
            raise ValueError(f"No records with split={split!r} in {self.manifest_path}")
        self.records = records
        self.scene_max_tokens = scene_max_tokens
        self.scene_vocab_size = scene_vocab_size

        self.latents = LatentCache(latent_cache_dir, split)
        self.texts = TextCache(text_cache_dir, split)
        if self.latents.latent_size != expected_latent_size:
            raise ValueError(
                f"Latent cache size {self.latents.latent_size} != expected {expected_latent_size}"
            )
        if self.latents.latent_channels != 4:
            raise ValueError("Latent cache must have 4 channels")
        if self.texts.hidden_size != expected_text_dim:
            raise ValueError(
                f"Text cache dim {self.texts.hidden_size} != expected {expected_text_dim}"
            )
        if self.texts.max_length != expected_text_max_len:
            raise ValueError(
                f"Text cache max_length {self.texts.max_length} != expected {expected_text_max_len}"
            )
        missing_lat = [r.id for r in records if r.id not in self.latents]
        missing_txt = [r.id for r in records if r.id not in self.texts]
        if missing_lat or missing_txt:
            raise ValueError(
                "Caches do not cover all manifest records for split "
                f"{split!r}: {len(missing_lat)} missing latents, {len(missing_txt)} missing texts. "
                f"Example ids: {(missing_lat + missing_txt)[:5]}. Re-run cache scripts."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        latent = torch.from_numpy(self.latents.get(rec.id))  # (4,32,32) float32
        text_emb_np, text_mask_np = self.texts.get(rec.id)
        text_emb = torch.from_numpy(text_emb_np)
        text_mask = torch.from_numpy(text_mask_np)
        scene = collate_scene_tokens(
            [rec.scene], max_tokens=self.scene_max_tokens, vocab_size=self.scene_vocab_size
        )
        scene = {k: v.squeeze(0) for k, v in scene.items()}
        return {
            "id": rec.id,
            "domain": rec.domain,
            "x1": latent,
            "text_emb": text_emb,
            "text_mask": text_mask,
            "scene": scene,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack a list of ManifestDataset items (also usable with DataLoader)."""
    ids = [b["id"] for b in batch]
    domains = [b["domain"] for b in batch]
    x1 = torch.stack([b["x1"] for b in batch], dim=0)
    text_emb = torch.stack([b["text_emb"] for b in batch], dim=0)
    text_mask = torch.stack([b["text_mask"] for b in batch], dim=0)
    scene_keys = batch[0]["scene"].keys()
    scene = {
        k: torch.stack([b["scene"][k] for b in batch], dim=0) for k in scene_keys
    }
    return {
        "id": ids,
        "domain": domains,
        "x1": x1,
        "text_emb": text_emb,
        "text_mask": text_mask,
        "scene": scene,
    }


def build_epoch_indices(
    num_samples: int,
    effective_batch_size: int,
    seed: int,
    epoch: int,
) -> torch.Tensor:
    """Deterministic per-epoch permutation; last partial batch is dropped."""
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    perm = torch.randperm(num_samples, generator=g)
    usable = (num_samples // effective_batch_size) * effective_batch_size
    return perm[:usable]
