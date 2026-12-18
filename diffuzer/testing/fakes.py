"""TEST DOUBLES ONLY — never part of production training or inference.

These lightweight deterministic modules implement the same shapes/interfaces as
the frozen pretrained VAE and T5 encoder so that unit tests and CPU smoke tests
can validate the real Diffuzer pipeline without downloading pretrained weights.
They are not generative models and must not be presented as Diffuzer weights.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _LatentDist:
    def __init__(self, mode_tensor: torch.Tensor):
        self._mode = mode_tensor

    def mode(self) -> torch.Tensor:
        return self._mode

    def sample(self) -> torch.Tensor:
        return self._mode


class _EncodeOutput:
    def __init__(self, dist: _LatentDist):
        self.latent_dist = dist


class _DecodeOutput:
    def __init__(self, sample: torch.Tensor):
        self.sample = sample


class SyntheticVAE(nn.Module):
    """Deterministic 8x-downsampling / 8x-upsampling 4-channel VAE test double.

    encode: Conv2d(3 -> 4, kernel 8, stride 8), a true 8x spatial compression.
    decode: nearest upsample 8x + Conv2d(4 -> 3, kernel 1).
    Mimics diffusers' AutoencoderKL output objects and config attributes.
    """

    def __init__(self, scaling_factor: float = 0.18215, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.down = nn.Conv2d(3, 4, kernel_size=8, stride=8)
        self.up = nn.Conv2d(4, 3, kernel_size=1)
        with torch.no_grad():
            self.down.weight.copy_(torch.randn(self.down.weight.shape, generator=g) * 0.05)
            self.down.bias.copy_(torch.randn(self.down.bias.shape, generator=g) * 0.05)
            self.up.weight.copy_(torch.randn(self.up.weight.shape, generator=g) * 0.1)
            self.up.bias.copy_(torch.randn(self.up.bias.shape, generator=g) * 0.05)
        self.config = SimpleNamespace(
            latent_channels=4,
            scaling_factor=scaling_factor,
            shift_factor=None,
        )

    def encode(self, x: torch.Tensor) -> _EncodeOutput:
        return _EncodeOutput(_LatentDist(self.down(x)))

    def decode(self, z: torch.Tensor) -> _DecodeOutput:
        h = F.interpolate(z, scale_factor=8, mode="nearest")
        return _DecodeOutput(self.up(h))


class _HashTokenizerOutput(dict):
    pass


class _HashTokenizer:
    """Minimal tokenizer-like object for the synthetic text encoder."""

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        ids = torch.zeros((len(texts), max_length), dtype=torch.long)
        mask = torch.zeros((len(texts), max_length), dtype=torch.long)
        for bi, text in enumerate(texts):
            words = text.strip().split()
            # Reserve last token for an EOS marker, like T5.
            tokens = []
            for w in words:
                digest = hashlib.blake2b(w.lower().encode(), digest_size=4).digest()
                tokens.append(int.from_bytes(digest, "little") % 1000 + 1)
            tokens = tokens[: max_length - 1] + [1]  # EOS id 1
            for ti, tok in enumerate(tokens):
                ids[bi, ti] = tok
                mask[bi, ti] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _SyntheticT5Model(nn.Module):
    def __init__(self, d_model: int = 768):
        super().__init__()
        self.config = SimpleNamespace(d_model=d_model)
        # A parameter so device/dtype handling exercises like a real model.
        self.embed = nn.Embedding(1001, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        # Positional modulation so tokens are distinguishable by position.
        b, l = input_ids.shape
        pos = torch.arange(l, device=input_ids.device, dtype=torch.float32)
        pos_emb = torch.sin(pos[None, :, None] * 0.01 + torch.arange(
            self.config.d_model, device=input_ids.device, dtype=torch.float32
        )[None, None, :] * 0.001)
        out = self.embed(input_ids) + 0.05 * pos_emb
        out = out * attention_mask.unsqueeze(-1).to(out.dtype)
        return SimpleNamespace(last_hidden_state=out)


class SyntheticTextEncoder:
    """Test double matching T5TextEncoder's encode() contract and dimensions.

    hidden_size=768, max_length=128, deterministic, returns (embeddings, mask).
    """

    def __init__(self, hidden_size: int = 768, max_length: int = 128, device="cpu"):
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.device = torch.device(device)
        self.tokenizer = _HashTokenizer()
        self.model = _SyntheticT5Model(hidden_size)

    @torch.no_grad()
    def encode(self, texts: list[str] | str) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        batch = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        out = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        emb = out.last_hidden_state.float()
        mask = batch["attention_mask"].bool()
        return emb, mask

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
