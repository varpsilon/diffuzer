"""Hardware inspection, precision selection and GPU memory reporting.

Nothing here assumes a specific GPU (T4, P100, dual GPU, ...): the report is
measured at runtime and the training precision is chosen from that report.
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class HardwareReport:
    torch_version: str
    cuda_available: bool
    cuda_runtime: str | None
    gpu_count: int
    gpu_names: list[str]
    vram_gb: list[float]
    bf16_supported: bool
    fp16_supported: bool
    flash_attention_available: bool
    mem_efficient_attention_available: bool
    math_attention_available: bool
    python_version: str
    platform: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"PyTorch: {self.torch_version} (CUDA {self.cuda_runtime or 'n/a'})",
            f"Python: {self.python_version} on {self.platform}",
            f"CUDA available: {self.cuda_available} | GPU count: {self.gpu_count}",
        ]
        for i, (name, vram) in enumerate(zip(self.gpu_names, self.vram_gb)):
            lines.append(f"  GPU {i}: {name} ({vram:.1f} GB VRAM)")
        lines.append(
            f"Precision support: bf16={self.bf16_supported}, fp16={self.fp16_supported}"
        )
        lines.append(
            "SDPA backends: flash="
            f"{self.flash_attention_available}, mem_efficient={self.mem_efficient_attention_available}, "
            f"math={self.math_attention_available}"
        )
        return "\n".join(lines)


def _sdpa_flags() -> tuple[bool, bool, bool]:
    if not torch.cuda.is_available():
        return False, False, True
    try:
        flash = bool(torch.backends.cuda.flash_sdp_enabled())
    except Exception:
        flash = False
    try:
        mem = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    except Exception:
        mem = False
    try:
        math = bool(torch.backends.cuda.math_sdp_enabled())
    except Exception:
        math = True
    return flash, mem, math


def _bf16_native_supported() -> bool:
    """Return whether the current CUDA device natively supports bfloat16.

    ``torch.cuda.is_bf16_supported()`` defaults to
    ``including_emulation=True``, which can report True on pre-Ampere GPUs
    (e.g. T4/P100) where bf16 is only software-emulated and far slower than
    fp16. Only report native support so precision ``auto`` picks bf16 on
    Ampere+ and fp16 (with GradScaler) on older GPUs.
    """
    if not torch.cuda.is_available():
        return False
    fn = getattr(torch.cuda, "is_bf16_supported", None)
    if fn is None:
        try:
            return torch.cuda.get_device_capability()[0] >= 8
        except Exception:
            return False
    try:
        return bool(fn(including_emulation=False))
    except TypeError:
        # Older PyTorch releases had no including_emulation argument and
        # already checked native compute capability >= 8.0.
        try:
            return bool(fn())
        except Exception:
            return False


def detect_hardware() -> HardwareReport:
    cuda = torch.cuda.is_available()
    count = torch.cuda.device_count() if cuda else 0
    names: list[str] = []
    vram: list[float] = []
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        names.append(props.name)
        vram.append(props.total_memory / (1024 ** 3))
    bf16 = _bf16_native_supported()
    fp16 = bool(cuda)
    cuda_runtime = torch.version.cuda if cuda else None
    flash, mem, math_backend = _sdpa_flags()
    return HardwareReport(
        torch_version=torch.__version__,
        cuda_available=cuda,
        cuda_runtime=cuda_runtime,
        gpu_count=count,
        gpu_names=names,
        vram_gb=vram,
        bf16_supported=bf16,
        fp16_supported=fp16,
        flash_attention_available=flash,
        mem_efficient_attention_available=mem,
        math_attention_available=math_backend,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )


def select_precision(requested: str, report: HardwareReport) -> tuple[str, torch.dtype | None]:
    """Return (resolved_precision, autocast_dtype).

    On CPU, mixed precision is disabled (``fp32``) because it is neither a
    training target nor numerically useful for these small CPU validations.
    """
    if not report.cuda_available:
        return "fp32", None
    if requested == "fp32":
        return "fp32", None
    if requested == "bf16":
        if not report.bf16_supported:
            raise RuntimeError("bf16 requested but this GPU does not support bfloat16")
        return "bf16", torch.bfloat16
    if requested == "fp16":
        return "fp16", torch.float16
    # auto
    if report.bf16_supported:
        return "bf16", torch.bfloat16
    if report.fp16_supported:
        return "fp16", torch.float16
    return "fp32", None


def gpu_memory_gb(device: torch.device | None = None) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    if device is None:
        device = torch.device("cuda")
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return {
        "allocated": torch.cuda.memory_allocated(idx) / (1024 ** 3),
        "reserved": torch.cuda.memory_reserved(idx) / (1024 ** 3),
        "max_allocated": torch.cuda.max_memory_allocated(idx) / (1024 ** 3),
    }
