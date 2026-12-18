"""Lightweight distributed helpers (torchrun-style, NCCL when CUDA is present)."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass
class DistributedInfo:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    is_distributed: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def is_distributed_env() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_distributed() -> DistributedInfo:
    if not is_distributed_env():
        return DistributedInfo()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    device_id: torch.device | None = None
    if cuda:
        if local_rank < 0 or local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} is invalid for "
                f"{torch.cuda.device_count()} visible CUDA device(s)"
            )
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        device_id = torch.device("cuda", local_rank)
    else:
        backend = "gloo"
    if not dist.is_initialized():
        try:
            # Newer PyTorch accepts device_id so NCCL binds to the right GPU
            # immediately; older builds do not have this keyword.
            dist.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
                device_id=device_id,
            )
        except TypeError:
            dist.init_process_group(
                backend=backend, rank=rank, world_size=world_size
            )
    return DistributedInfo(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        is_distributed=True,
    )


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_ddp(model: nn.Module, info: DistributedInfo) -> nn.Module:
    if not info.is_distributed:
        return model
    first_param = next(model.parameters(), None)
    on_cuda = first_param is not None and first_param.device.type == "cuda"
    device_ids = [info.local_rank] if torch.cuda.is_available() and on_cuda else None
    from torch.nn.parallel import DistributedDataParallel as DDP

    # apply_condition_dropout is branchless so null_token always receives a
    # gradient; every parameter participates in each training step, allowing
    # DDP to skip the overhead of find_unused_parameters=True.
    return DDP(
        model,
        device_ids=device_ids,
        find_unused_parameters=False,
    )


def barrier(info: DistributedInfo) -> None:
    if info.is_distributed and dist.is_initialized():
        dist.barrier()


def all_gather_object(obj, info: DistributedInfo) -> list:
    """Gather one Python object from every rank (returns [obj] if not DDP)."""
    if not info.is_distributed or not dist.is_initialized():
        return [obj]
    objs = [None] * int(info.world_size)
    dist.all_gather_object(objs, obj)
    return objs


def broadcast_object(obj, info: DistributedInfo):
    if not info.is_distributed or not dist.is_initialized():
        return obj
    objs = [obj]
    dist.broadcast_object_list(objs, src=0)
    return objs[0]


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    """Autocast for CUDA/CPU device types; nullcontext when dtype is None."""
    if dtype is None:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=dtype)
    except (AttributeError, TypeError):
        # Compatibility with older PyTorch builds.
        if device.type == "cuda":
            return torch.cuda.amp.autocast(dtype=dtype)
        if device.type == "cpu":
            return torch.cpu.amp.autocast(dtype=dtype)
        return torch.autocast(device_type=device.type, dtype=dtype)
