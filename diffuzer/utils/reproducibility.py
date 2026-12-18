"""Seeding and RNG state capture/restore for resumable training."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True


def _cuda_device_index(device: torch.device | str | int | None) -> int | None:
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return int(device)
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if dev.index is None:
        return int(torch.cuda.current_device())
    return int(dev.index)


def _as_byte_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8)
    return torch.tensor(value, dtype=torch.uint8)


def _set_cuda_device_rng_state(state: torch.Tensor, index: int) -> None:
    try:
        torch.cuda.set_rng_state(state, device=index)
        return
    except TypeError:
        # Compatibility with PyTorch builds lacking the device keyword.
        pass
    current = int(torch.cuda.current_device())
    if current == index:
        torch.cuda.set_rng_state(state)
        return
    torch.cuda.set_device(index)
    try:
        torch.cuda.set_rng_state(state)
    finally:
        torch.cuda.set_device(current)


def capture_rng_state(
    device: torch.device | str | int | None = None,
) -> dict[str, Any]:
    """Capture Python, NumPy, CPU torch RNG and the active CUDA device RNG.

    In DDP each rank calls this for its own active device; Trainer gathers the
    per-rank snapshots into the checkpoint so every rank resumes its own CUDA
    stream (see ``restore_rng_state``).
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        index = _cuda_device_index(device)
        if index is not None:
            state["cuda_current"] = torch.cuda.get_rng_state(index)
    return state


def restore_rng_state(
    state: dict[str, Any],
    *,
    rank: int | None = None,
    device: torch.device | str | int | None = None,
) -> None:
    """Restore a snapshot produced by ``capture_rng_state``.

    Accepts a single-process snapshot or the per-rank envelope
    ``{"format": "per_rank_v1", "ranks": [...]}`` written by DDP training.
    Legacy checkpoints with ``"cuda": [all device states]`` are also restored.
    """
    if not isinstance(state, dict):
        raise TypeError("RNG state must be a dict")
    if state.get("format") == "per_rank_v1":
        ranks = list(state.get("ranks") or [])
        if not ranks:
            return
        if rank is None:
            rank = int(os.environ.get("RANK", "0"))
        chosen = ranks[rank] if 0 <= rank < len(ranks) else ranks[0]
        restore_rng_state(chosen, device=device)
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_as_byte_tensor(state["torch"]))

    if not torch.cuda.is_available():
        return
    if device is not None:
        if isinstance(device, int):
            dev = torch.device("cuda", device)
        else:
            dev = torch.device(device)
        if dev.type != "cuda":
            return
    if "cuda_current" in state:
        index = _cuda_device_index(device)
        if index is not None:
            _set_cuda_device_rng_state(_as_byte_tensor(state["cuda_current"]), index)
        return
    # Legacy snapshot: all device states captured on the saving machine.
    cuda_states = state.get("cuda")
    if cuda_states:
        n_devices = torch.cuda.device_count()
        restored = [_as_byte_tensor(s) for s in list(cuda_states)[:n_devices]]
        if restored:
            torch.cuda.set_rng_state_all(restored)
