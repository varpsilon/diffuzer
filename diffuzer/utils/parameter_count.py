"""Parameter counting and component breakdown."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


def count_parameters(module: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def count_buffers(module: nn.Module) -> int:
    return sum(b.numel() for b in module.buffers())


def parameter_breakdown(module: nn.Module, prefix: str = "") -> dict[str, int]:
    """Recursive parameter count per named child module."""
    out: dict[str, int] = {}
    for name, child in module.named_children():
        key = f"{prefix}.{name}" if prefix else name
        n = sum(p.numel() for p in child.parameters())
        if n:
            out[key] = n
        out.update(parameter_breakdown(child, key))
    direct = sum(
        p.numel() for n, p in module.named_parameters(recurse=False)
    )
    if direct:
        out[prefix or "<root>"] = out.get(prefix or "<root>", 0) + direct
    return out


def summarize_parameters(module: nn.Module, top_level: bool = True) -> dict[str, Any]:
    counts = count_parameters(module)
    if top_level:
        # Only immediate children for a readable major-component breakdown.
        major = {
            name: sum(p.numel() for p in child.parameters())
            for name, child in module.named_children()
            if any(True for _ in child.parameters())
        }
        counts["by_component"] = major
    counts["buffers"] = count_buffers(module)
    return counts
