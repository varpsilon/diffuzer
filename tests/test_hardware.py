"""Hardware detection and precision selection tests (CPU-safe, no GPU needed)."""

from __future__ import annotations

import pytest
import torch

from diffuzer.utils.hardware import HardwareReport, _bf16_native_supported, select_precision


def _report(*, cuda: bool = True, bf16: bool = False, fp16: bool = True) -> HardwareReport:
    return HardwareReport(
        torch_version=torch.__version__,
        cuda_available=cuda,
        cuda_runtime="12.1" if cuda else None,
        gpu_count=1 if cuda else 0,
        gpu_names=["Test GPU"] if cuda else [],
        vram_gb=[16.0] if cuda else [],
        bf16_supported=bf16,
        fp16_supported=fp16,
        flash_attention_available=False,
        mem_efficient_attention_available=False,
        math_attention_available=True,
        python_version="3.14",
        platform="test",
    )


def test_select_precision_auto_prefers_native_bf16_then_fp16_then_fp32():
    resolved, dtype = select_precision("auto", _report(bf16=True))
    assert resolved == "bf16" and dtype == torch.bfloat16
    # Pre-Ampere GPU (e.g. T4/P100): no native bf16 -> fp16 with GradScaler.
    resolved, dtype = select_precision("auto", _report(bf16=False))
    assert resolved == "fp16" and dtype == torch.float16
    # CPU: mixed precision disabled.
    resolved, dtype = select_precision(
        "auto", _report(cuda=False, bf16=False, fp16=False)
    )
    assert resolved == "fp32" and dtype is None


def test_select_precision_explicit_requests():
    resolved, dtype = select_precision("fp16", _report(bf16=False))
    assert resolved == "fp16" and dtype == torch.float16
    resolved, dtype = select_precision("fp32", _report(bf16=True))
    assert resolved == "fp32" and dtype is None
    with pytest.raises(RuntimeError, match="bfloat16"):
        select_precision("bf16", _report(bf16=False))
    assert select_precision("bf16", _report(bf16=True)) == ("bf16", torch.bfloat16)


def test_bf16_native_detection_disables_emulation(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = {}

    def fake_is_bf16_supported(including_emulation: bool = True) -> bool:
        seen["including_emulation"] = including_emulation
        # Simulate an emulation-only pre-Ampere GPU: reports True only when
        # emulation is allowed.
        return bool(including_emulation)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_is_bf16_supported)
    assert _bf16_native_supported() is False
    assert seen["including_emulation"] is False


def test_bf16_native_detection_legacy_signature_and_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = {"n": 0}

    def legacy_is_bf16_supported() -> bool:
        calls["n"] += 1
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", legacy_is_bf16_supported)
    assert _bf16_native_supported() is True
    assert calls["n"] == 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _bf16_native_supported() is False
