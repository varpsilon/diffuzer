"""Typed configuration for Diffuzer v1.

Configs are loaded from YAML files (model/training/dataset, optionally a Kaggle
overlay) and validated with pydantic. CLI overrides use dotted paths such as
``training.learning_rate=5e-5``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Architecture generation marker (v1 checkpoints omit it; default keeps
    # loading old configs unchanged).
    arch_version: str = "v1"

    latent_channels: int = 4
    latent_size: int = 32
    patch_size: int = 2
    hidden_size: int = 512
    depth: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    # Sparse MoE feed-forward replacement on the last ``moe_blocks`` DiT blocks.
    # Defaults disable MoE so v1 configs remain bit-compatible.
    moe_blocks: int = 0
    moe_num_experts: int = 4
    moe_top_k: int = 1
    moe_shared_expert: bool = True
    moe_aux_loss_coef: float = 0.01

    text_dim: int = 768
    text_max_len: int = 128
    time_embed_dim: int = 256

    use_scene: bool = True
    scene_hidden_size: int = 512
    scene_depth: int = 2
    scene_heads: int = 8
    scene_mlp_ratio: float = 4.0
    scene_max_tokens: int = 96
    scene_vocab_size: int = 2048
    scene_kind_size: int = 16
    scene_num_freqs: int = 32

    cond_dropout: float = 0.1

    @field_validator("hidden_size", "scene_hidden_size")
    @classmethod
    def _head_divisible(cls, v: int, info) -> int:
        # The validator below checks divisibility once both fields exist.
        return v

    @model_validator(mode="after")
    def _check_dims(self) -> "ModelConfig":
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.scene_hidden_size % self.scene_heads != 0:
            raise ValueError("scene_hidden_size must be divisible by scene_heads")
        if (self.hidden_size // self.num_heads) % 2 != 0:
            raise ValueError("head dimension must be even for 2D RoPE")
        if self.latent_size % self.patch_size != 0:
            raise ValueError("latent_size must be divisible by patch_size")
        if not 0.0 <= self.cond_dropout < 1.0:
            raise ValueError("cond_dropout must be in [0, 1)")
        if self.scene_max_tokens < 1:
            raise ValueError("scene_max_tokens must be >= 1")
        if self.moe_blocks < 0 or self.moe_blocks > self.depth:
            raise ValueError("moe_blocks must be in [0, depth]")
        if self.moe_num_experts < 1:
            raise ValueError("moe_num_experts must be >= 1")
        if not 1 <= self.moe_top_k <= self.moe_num_experts:
            raise ValueError("moe_top_k must satisfy 1 <= moe_top_k <= moe_num_experts")
        if self.moe_aux_loss_coef < 0:
            raise ValueError("moe_aux_loss_coef must be >= 0")
        return self

    @property
    def token_grid(self) -> int:
        return self.latent_size // self.patch_size

    @property
    def num_image_tokens(self) -> int:
        return self.token_grid ** 2

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    optimizer: Literal["AdamW"] = "AdamW"
    learning_rate: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 500
    scheduler: Literal["cosine"] = "cosine"
    grad_clip: float = 1.0

    ema_decay: float = 0.999
    effective_batch_size: int = 16
    micro_batch_size: int = 2

    max_steps: int = 30000
    time_distribution: Literal["uniform", "logit_normal"] = "uniform"

    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    gradient_checkpointing: bool = True
    num_workers: int = 2

    log_every: int = 10
    validate_every: int = 250
    val_batches: int = 16
    checkpoint_every: int = 500
    keep_last_checkpoints: int = 3
    sample_every: int = 500
    sample_count: int = 4

    resume: str | None = None
    # Warm-start weights-only loading (incompatible optimizer/scheduler state
    # is intentionally not restored). Ignored when a valid resume checkpoint is
    # found for the run directory.
    init_from: str | None = None
    warm_start_step: int | None = None
    output_dir: str = "runs/diffuzer_v1"
    cache_dir: str = "cache/diffuzer_v1"

    sampling_steps: int = 30
    guidance_scale: float = 4.0
    sampling_sampler: Literal["euler", "heun"] = "euler"

    @model_validator(mode="after")
    def _check_batch(self) -> "TrainingConfig":
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        if self.effective_batch_size < self.micro_batch_size:
            raise ValueError("effective_batch_size must be >= micro_batch_size")
        if self.effective_batch_size % self.micro_batch_size != 0:
            raise ValueError(
                "effective_batch_size must be divisible by micro_batch_size "
                f"({self.effective_batch_size} % {self.micro_batch_size} != 0)"
            )
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.warm_start_step is not None and self.warm_start_step < 0:
            raise ValueError("warm_start_step must be >= 0 or null")
        return self

    @property
    def grad_accum_steps(self) -> int:
        return self.effective_batch_size // self.micro_batch_size


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest: str = "data/manifest.jsonl"
    resolution: int = 256
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"

    vae_model: str = "stabilityai/sd-vae-ft-mse"
    text_model: str = "google-t5/t5-base"
    text_max_len: int = 128
    scene_max_tokens: int = 96

    latent_cache_dir: str = "cache/latents"
    text_cache_dir: str = "cache/text"

    target_counts: dict[str, int] = Field(
        default_factory=lambda: {
            "physics": 3000,
            "mathematics": 2500,
            "biology": 3000,
            "chemistry": 2500,
            "engineering": 2000,
            "earth_space": 2000,
        }
    )
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.90, "val": 0.05, "test": 0.05}
    )
    split_seed: int = 42
    near_duplicate_hamming: int = 2


class DiffuzerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    training: TrainingConfig
    data: DatasetConfig

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _set_dotted(d: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ValueError(f"Override must be key=value, got: {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError:
        value = raw
    return key, value


def load_config(
    model_path: str | Path = "configs/model.yaml",
    training_path: str | Path = "configs/training.yaml",
    dataset_path: str | Path = "configs/dataset.yaml",
    overlay_paths: list[str | Path] | None = None,
    overrides: list[str] | None = None,
) -> DiffuzerConfig:
    """Load YAML configs, merge optional overlay files and key=value overrides."""

    def _read(p: str | Path) -> dict[str, Any]:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file {p} must contain a mapping")
        return data

    merged = {
        "model": _read(model_path),
        "training": _read(training_path),
        "data": _read(dataset_path),
    }
    for overlay in overlay_paths or []:
        merged = _deep_merge(merged, _read(overlay))
    for override in overrides or []:
        key, value = parse_override(override)
        _set_dotted(merged, key, value)
    return DiffuzerConfig.model_validate(merged)
