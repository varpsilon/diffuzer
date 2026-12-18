"""Shared pytest fixtures: tiny model configs and synthetic cached datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diffuzer.config import DatasetConfig, DiffuzerConfig, ModelConfig, TrainingConfig
from diffuzer.data.caching import write_latent_cache, write_text_cache
from diffuzer.data.manifest import write_manifest
from diffuzer.models.diffuzer import Diffuzer
from diffuzer.testing.fakes import SyntheticTextEncoder, SyntheticVAE
from diffuzer.vae.interface import VAEInterface


@pytest.fixture
def tiny_model_config() -> ModelConfig:
    return ModelConfig(
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        latent_channels=4,
        latent_size=32,
        patch_size=2,
        text_dim=16,
        text_max_len=16,
        time_embed_dim=16,
        use_scene=True,
        scene_hidden_size=32,
        scene_depth=2,
        scene_heads=4,
        scene_mlp_ratio=2.0,
        scene_max_tokens=12,
        scene_vocab_size=64,
        scene_kind_size=16,
        scene_num_freqs=4,
        cond_dropout=0.1,
        rope_theta=10000.0,
    )


@pytest.fixture
def tiny_model(tiny_model_config) -> Diffuzer:
    torch.manual_seed(0)
    return Diffuzer(tiny_model_config)


@pytest.fixture
def fake_vae() -> VAEInterface:
    return VAEInterface(SyntheticVAE())


@pytest.fixture
def fake_text_encoder() -> SyntheticTextEncoder:
    return SyntheticTextEncoder(hidden_size=768, max_length=128)


def _make_scene(i: int, none_on: int | None = None) -> dict | None:
    if none_on is not None and i == none_on:
        return None
    return {
        "domain": ["physics", "mathematics", "biology"][i % 3],
        "style": "schematic",
        "objects": [
            {"id": "a", "type": "particle", "properties": [{"name": "mass", "value": 1.0 + i, "unit": "kg"}]},
            {"id": "b", "type": "field"},
        ],
        "relationships": [{"subject": "a", "predicate": "interacts_with", "object": "b"}],
        "spatial": [{"subject": "a", "relation": "left_of", "object": "b"}],
        "geometry": {"dimensions": [2.0, 1.0], "coordinate_system": "cartesian"},
        "constraints": [{"kind": "equation", "description": "test constraint", "value": float(i)}],
    }


def make_tiny_dataset(
    root: Path,
    *,
    n_train: int = 8,
    n_val: int = 4,
    text_dim: int = 16,
    text_len: int = 16,
    latent_size: int = 32,
    scene_max_tokens: int = 12,
    include_missing_scene: bool = True,
    seed: int = 123,
):
    """Create manifest + latent/text caches with random synthetic tensors."""
    root = Path(root)
    latent_dir = root / "latents"
    text_dir = root / "text"
    records = []
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val), ("test", 2)):
        ids = []
        latents = np.empty((n, 4, latent_size, latent_size), dtype=np.float32)
        embs = np.empty((n, text_len, text_dim), dtype=np.float32)
        masks = np.zeros((n, text_len), dtype=np.bool_)
        for i in range(n):
            rid = f"{split}_{i:03d}"
            ids.append(rid)
            latents[i] = rng.standard_normal((4, latent_size, latent_size)).astype(np.float32) * 0.5
            embs[i] = rng.standard_normal((text_len, text_dim)).astype(np.float32)
            valid = int(rng.integers(2, text_len + 1))
            masks[i, :valid] = True
            scene = None if (include_missing_scene and split == "train" and i == n - 1) else _make_scene(i)
            records.append(
                {
                    "id": rid,
                    "image": f"images/{rid}.png",
                    "caption": f"Synthetic {split} scientific diagram {i}.",
                    "domain": ["physics", "mathematics", "biology"][i % 3],
                    "style": "schematic",
                    "scene": scene,
                    "source_id": f"src_{split}_{i}",
                    "license": "CC-BY-4.0",
                    "width": 256,
                    "height": 256,
                    "split": split,
                }
            )
        write_latent_cache(
            latent_dir,
            split,
            ids,
            latents,
            vae_model="test-vae",
            resolution=256,
            scaling_factor=0.18215,
        )
        write_text_cache(
            text_dir,
            split,
            ids,
            embs,
            masks,
            text_model="test-text",
            max_length=text_len,
            hidden_size=text_dim,
        )
    manifest = root / "manifest.jsonl"
    write_manifest(manifest, records)
    return {
        "root": root,
        "manifest": manifest,
        "latent_dir": latent_dir,
        "text_dir": text_dir,
        "records": records,
    }


@pytest.fixture
def tiny_dataset(tmp_path) -> dict:
    return make_tiny_dataset(tmp_path / "data")


def make_config(
    tmp_path: Path,
    model_config: ModelConfig,
    *,
    manifest: Path,
    latent_dir: Path,
    text_dir: Path,
    max_steps: int = 2,
    effective_batch_size: int = 4,
    micro_batch_size: int = 2,
    **training_overrides,
) -> DiffuzerConfig:
    train_kwargs = dict(
        seed=42,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        grad_clip=1.0,
        ema_decay=0.9,
        effective_batch_size=effective_batch_size,
        micro_batch_size=micro_batch_size,
        max_steps=max_steps,
        precision="fp32",
        gradient_checkpointing=False,
        num_workers=0,
        log_every=1,
        validate_every=0,
        val_batches=1,
        checkpoint_every=0,
        keep_last_checkpoints=2,
        sample_every=0,
        resume=None,
        output_dir=str(tmp_path / "run"),
        cache_dir=str(tmp_path / "cache"),
        sampling_steps=2,
        guidance_scale=1.0,
    )
    train_kwargs.update(training_overrides)
    training = TrainingConfig(**train_kwargs)
    data = DatasetConfig(
        manifest=str(manifest),
        resolution=256,
        text_max_len=model_config.text_max_len,
        scene_max_tokens=model_config.scene_max_tokens,
        latent_cache_dir=str(latent_dir),
        text_cache_dir=str(text_dir),
    )
    return DiffuzerConfig(model=model_config, training=training, data=data)
