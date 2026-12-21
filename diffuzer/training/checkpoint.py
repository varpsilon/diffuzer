"""Resumable, atomically written and integrity-checked checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..utils.reproducibility import capture_rng_state

FORMAT_VERSION = 1
# Model fields that may intentionally differ between a warm-start source and
# target: expansion only adds capacity (depth, MoE on new tail blocks) and may
# change the token grid (latent_size) while keeping all copied weights shape-
# and semantics-identical. MoE hyperparameters only apply to new blocks because
# source checkpoints must be dense.
_WARM_START_ALLOWED_DIFFS = {
    "arch_version",
    "latent_size",
    "depth",
    "scene_depth",
    "moe_blocks",
    "moe_num_experts",
    "moe_top_k",
    "moe_shared_expert",
    "moe_aux_loss_coef",
}
_FULL_CHECKPOINT_REQUIRED = {
    "format_version",
    "step",
    "config",
    "model_state_dict",
    "ema_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
}


def _load_verified_payload(path: Path) -> dict[str, Any]:
    """Read a checkpoint once after verifying its optional sha256 sidecar."""
    if not path.exists():
        raise FileNotFoundError(path)
    side = _sidecar(path)
    if side.exists():
        expected = side.read_text(encoding="utf-8").strip()
        if expected != sha256_file(path):
            raise RuntimeError(f"Checkpoint checksum mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Checkpoint payload is not a dict: {path}")
    return payload


def _validate_full_checkpoint(payload: dict[str, Any], path: Path) -> None:
    missing = _FULL_CHECKPOINT_REQUIRED - set(payload.keys())
    if missing:
        raise RuntimeError(
            f"Checkpoint missing required fields {sorted(missing)}: {path}"
        )
    if payload.get("format_version") != FORMAT_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint format {payload.get('format_version')}"
        )


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _write_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    side = _sidecar(path)
    tmp = side.with_name(side.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(digest)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, side)
    return digest


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    ema: nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    scaler: Any | None,
    step: int,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a full training checkpoint plus a .sha256 sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "step": int(step),
        "config": config,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_state": rng_state if rng_state is not None else capture_rng_state(),
        "metadata": metadata or {},
    }
    tmp = path.with_name(path.stem + ".tmp.pt")
    try:
        torch.save(payload, tmp)
        # fsync the temp file before atomic replace.
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        # Never leave a partial temp file behind (e.g. disk full).
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _write_sidecar(path)
    return path


def verify_checkpoint(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        payload = _load_verified_payload(path)
        if payload.get("format_version") != FORMAT_VERSION:
            return False
    except Exception:
        return False
    return _FULL_CHECKPOINT_REQUIRED.issubset(payload.keys())


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module | None = None,
    ema: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    restore_rng: bool = True,
    strict: bool = True,
    payload: dict[str, Any] | None = None,
    rng_rank: int | None = None,
    rng_device: torch.device | str | int | None = None,
) -> dict[str, Any]:
    """Load a trusted local checkpoint produced by save_checkpoint.

    Pass ``payload`` when it was already read/verified by the caller to avoid
    loading a multi-GB checkpoint a second time into host memory.
    """
    path = Path(path)
    if payload is None:
        try:
            payload = _load_verified_payload(path)
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Checkpoint failed integrity verification: {path}"
            ) from exc
    _validate_full_checkpoint(payload, path)
    if model is not None:
        model.load_state_dict(payload["model_state_dict"], strict=strict)
    if ema is not None and payload.get("ema_state_dict") is not None:
        if hasattr(ema, "load_state_dict"):
            ema.load_state_dict(payload["ema_state_dict"])
        else:
            ema.load_state_dict(payload["ema_state_dict"], strict=strict)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng and payload.get("rng_state") is not None:
        from ..utils.reproducibility import restore_rng_state

        restore_rng_state(
            payload["rng_state"], rank=rng_rank, device=rng_device
        )
    return payload


def export_weights(
    path: str | Path,
    *,
    model: nn.Module,
    config: dict[str, Any],
    step: int,
    source: str = "ema",
) -> Path:
    """Export model-only weights for inference (no optimizer state)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "diffuzer_weights_v1",
        "step": int(step),
        "config": config,
        "source": source,
        "model_state_dict": model.state_dict(),
    }
    tmp = path.with_name(path.stem + ".tmp.pt")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _write_sidecar(path)
    return path


def load_weights(
    path: str | Path, model: nn.Module, *, prefer_ema: bool = True
) -> dict[str, Any]:
    """Load model weights from either a weights export or a full checkpoint."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    payload = _load_verified_payload(path)
    if payload.get("format") == "diffuzer_weights_v1":
        state = payload["model_state_dict"]
    elif "model_state_dict" in payload:
        # Full training checkpoint: prefer EMA weights for inference.
        if prefer_ema and payload.get("ema_state_dict") is not None:
            state = payload["ema_state_dict"]
        else:
            state = payload["model_state_dict"]
        # Normalise so callers can inspect a consistent payload shape.
        payload = {
            "format": "diffuzer_weights_v1",
            "step": payload.get("step"),
            "config": payload.get("config"),
            "source": "ema" if (prefer_ema and payload.get("ema_state_dict") is not None) else "model",
            "model_state_dict": state,
        }
    else:
        raise ValueError(f"Unrecognised checkpoint format in {path}")
    model.load_state_dict(state, strict=True)
    return payload


def read_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Read and checksum-verify a checkpoint/weights file without loading a model."""
    return _load_verified_payload(Path(path))


def _model_config_from_payload(
    payload: dict[str, Any], path: str | Path | None = None
) -> ModelConfig:
    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"Checkpoint has no config: {path}")
    if "model" in cfg:
        cfg = cfg["model"]
    return ModelConfig.model_validate(cfg)


def read_model_config_from_weights(path: str | Path):
    """Recover the saved ModelConfig from a weights export or full checkpoint."""
    payload = read_checkpoint_payload(path)
    return _model_config_from_payload(payload, path), payload


def _new_capacity_key_allowed(key: str, src: ModelConfig, target: ModelConfig) -> bool:
    """True when a target-only state key belongs to newly appended blocks."""
    # Both prefixes are "<owner>.blocks.<idx>.<rest>", so the block index is
    # always at parts[2].
    parts = key.split(".")
    if len(parts) >= 3 and parts[2].isdigit():
        idx = int(parts[2])
        if key.startswith("dit.blocks."):
            return src.depth <= idx < target.depth
        if key.startswith("scene_encoder.blocks."):
            return src.scene_depth <= idx < target.scene_depth
    return False


def warm_start_from(
    path: str | Path,
    model: nn.Module,
    *,
    prefer_ema: bool = True,
) -> dict[str, Any]:
    """Partially load a compatible older checkpoint into an expanded model.

    Copies every source model tensor with an exact name/shape match (old DiT
    and scene blocks, embeddings, conditioning, heads) and leaves newly added
    capacity in place. Newly appended DiT and scene blocks are then forced to
    an exact identity residual (zero adaLN modulation / zero residual output
    projections), so a dense v1 model warm-started into the expanded v1.1
    architecture produces bit-equivalent outputs at initialization.

    Returns a JSON-serializable summary suitable for checkpoint metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    payload = _load_verified_payload(path)

    if payload.get("format") == "diffuzer_weights_v1":
        source_state = payload["model_state_dict"]
        weights_source = "weights_export"
    elif "model_state_dict" in payload:
        if "format_version" in payload and payload.get("format_version") != FORMAT_VERSION:
            raise RuntimeError(
                f"Unsupported checkpoint format {payload.get('format_version')}"
            )
        if prefer_ema and payload.get("ema_state_dict") is not None:
            source_state = payload["ema_state_dict"]
            weights_source = "ema"
        else:
            source_state = payload["model_state_dict"]
            weights_source = "model"
    else:
        raise ValueError(f"Unrecognised checkpoint format in {path}")

    if not isinstance(source_state, dict):
        raise ValueError(f"Checkpoint has no model state dict: {path}")

    src = _model_config_from_payload(payload, path)
    tgt = getattr(model, "config", None)
    if not isinstance(tgt, ModelConfig):
        raise TypeError("Target model must expose a ModelConfig as .config")

    if src.moe_blocks != 0:
        raise ValueError(
            "Warm-start source must be a dense checkpoint (moe_blocks=0); "
            f"got moe_blocks={src.moe_blocks}"
        )
    if tgt.depth < src.depth:
        raise ValueError(
            f"Target depth {tgt.depth} is smaller than source depth {src.depth}"
        )
    if tgt.scene_depth < src.scene_depth:
        raise ValueError(
            f"Target scene_depth {tgt.scene_depth} is smaller than "
            f"source scene_depth {src.scene_depth}"
        )
    if src.depth > tgt.depth - tgt.moe_blocks:
        raise ValueError(
            "Warm-start source blocks overlap target MoE blocks: require "
            f"source depth {src.depth} <= target depth - moe_blocks "
            f"({tgt.depth} - {tgt.moe_blocks})"
        )

    src_dump = src.model_dump(mode="json")
    tgt_dump = tgt.model_dump(mode="json")
    mismatches = {
        key: (src_dump[key], tgt_dump[key])
        for key in tgt_dump
        if key not in _WARM_START_ALLOWED_DIFFS
        and src_dump.get(key) != tgt_dump[key]
    }
    if mismatches:
        details = ", ".join(f"{k}: {v[0]!r} != {v[1]!r}" for k, v in sorted(mismatches.items()))
        raise ValueError(f"Incompatible warm-start model config: {details}")

    target_state = model.state_dict()
    missing_in_target: list[str] = []
    shape_mismatch: list[str] = []
    for key, tensor in source_state.items():
        if key not in target_state:
            missing_in_target.append(key)
            continue
        if tuple(tensor.shape) != tuple(target_state[key].shape):
            shape_mismatch.append(
                f"{key}: {tuple(tensor.shape)} != {tuple(target_state[key].shape)}"
            )
    if missing_in_target or shape_mismatch:
        details = []
        if missing_in_target:
            details.append(f"source keys missing in target: {missing_in_target[:5]}")
        if shape_mismatch:
            details.append(f"shape mismatches: {shape_mismatch[:5]}")
        raise ValueError("Incompatible warm-start weights: " + "; ".join(details))

    unexpected_new = [
        key
        for key in target_state
        if key not in source_state and not _new_capacity_key_allowed(key, src, tgt)
    ]
    if unexpected_new:
        raise ValueError(
            "Target has keys not explained by appended capacity: "
            f"{unexpected_new[:5]}"
        )

    model.load_state_dict(source_state, strict=False)

    new_dit_blocks = list(range(src.depth, tgt.depth))
    new_scene_blocks = list(range(src.scene_depth, tgt.scene_depth))
    for idx in new_dit_blocks:
        model.dit.blocks[idx].init_identity_residual()
    if model.scene_encoder is not None:
        for idx in new_scene_blocks:
            model.scene_encoder.blocks[idx].init_identity_residual()

    return {
        "source": str(path),
        "source_step": payload.get("step"),
        "source_arch_version": src.arch_version,
        "source_weights": weights_source,
        "target_arch_version": tgt.arch_version,
        "source_depth": src.depth,
        "target_depth": tgt.depth,
        "source_scene_depth": src.scene_depth,
        "target_scene_depth": tgt.scene_depth,
        "source_latent_size": src.latent_size,
        "target_latent_size": tgt.latent_size,
        "loaded_keys": len(source_state),
        "new_dit_blocks": new_dit_blocks,
        "new_scene_blocks": new_scene_blocks,
        "identity_initialized": True,
    }


def link_or_copy(src: Path, dst: Path) -> None:
    """Place an independent copy at dst (never a hardlink to the source).

    Independent copies keep latest.pt/best.pt usable even if one checkpoint
    file is later found corrupted during resume resolution.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


def update_latest_link(checkpoints_dir: Path, step_path: Path) -> Path:
    latest = checkpoints_dir / "latest.pt"
    link_or_copy(step_path, latest)
    step_side = _sidecar(step_path)
    if step_side.exists():
        link_or_copy(step_side, _sidecar(latest))
    return latest


def prune_step_checkpoints(checkpoints_dir: Path, keep_last: int) -> list[Path]:
    """Delete oldest periodic step checkpoints beyond keep_last."""
    if keep_last <= 0:
        return []
    step_files = sorted(
        checkpoints_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    removed: list[Path] = []
    for p in step_files[:-keep_last]:
        side = _sidecar(p)
        try:
            p.unlink()
            removed.append(p)
        except FileNotFoundError:
            pass
        if side.exists():
            try:
                side.unlink()
            except FileNotFoundError:
                pass
    return removed


def resolve_resume_path(output_dir: str | Path, resume: str | None) -> Path | None:
    """Resolve --resume: explicit path, 'auto' (latest / newest valid), or None."""
    if not resume:
        return None
    out = Path(output_dir)
    if resume != "auto":
        p = Path(resume)
        if not p.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p
    checkpoints_dir = out / "checkpoints"
    candidates: list[Path] = []
    latest = checkpoints_dir / "latest.pt"
    if latest.exists():
        candidates.append(latest)
    step_files = sorted(
        checkpoints_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
        reverse=True,
    )
    candidates.extend(step_files)
    for cand in candidates:
        if verify_checkpoint(cand):
            return cand
    return None


def load_state_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
