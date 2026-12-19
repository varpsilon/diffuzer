"""Frozen T5-Base-compatible text encoder interface.

T5-Base outputs 768-dimensional token embeddings. Sequences are padded or
truncated to max_length (128) and an attention mask marks valid tokens.
The encoder is frozen and run without gradients.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class T5TextEncoder:
    def __init__(
        self,
        tokenizer,
        model: nn.Module,
        *,
        max_length: int = 128,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.max_length = max_length
        self.device = torch.device(device)
        self.dtype = dtype
        hidden = getattr(getattr(model, "config", None), "d_model", None)
        if hidden is None:
            raise ValueError("Text model config does not expose d_model")
        self.hidden_size = int(hidden)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.to(self.device)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "google-t5/t5-base",
        *,
        max_length: int = 128,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "T5TextEncoder":
        try:
            from transformers import AutoTokenizer, T5EncoderModel  # type: ignore
        except ImportError as e:
            raise ImportError(
                "transformers is required to load the T5 text encoder. "
                "Install transformers and sentencepiece."
            ) from e
        # Prefer the local Hugging Face cache first: loading a cached model
        # with local_files_only avoids long network timeouts when the Hub is
        # unreachable, then fall back to downloading only if it is not cached.
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = T5EncoderModel.from_pretrained(
                model_name, torch_dtype=dtype, local_files_only=True
            )
        except OSError:
            model = T5EncoderModel.from_pretrained(model_name, torch_dtype=dtype)
        return cls(
            tokenizer, model, max_length=max_length, device=device, dtype=dtype
        )

    @property
    def device_index(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return self.device

    @torch.no_grad()
    def encode(
        self, texts: list[str] | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns embeddings (B, max_length, hidden) float32 and bool mask (B, max_length)."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("texts must be non-empty")
        batch = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device_index)
        attention_mask = batch["attention_mask"].to(self.device_index)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = out.last_hidden_state
        mask = attention_mask.to(dtype=torch.bool, device=embeddings.device)
        return embeddings.float(), mask

    @torch.no_grad()
    def encode_dynamic(
        self, texts: list[str] | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Like encode(), but pads each batch only to its longest caption.

        Returns zero-filled embeddings (B, max_length, hidden) and a bool mask
        (B, max_length). Valid-token embeddings match encode(); padded positions
        are zero and masked out. This cuts CPU/GPU work when captions are much
        shorter than max_length (typical for T5-Base at max_length=128).
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("texts must be non-empty")
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device_index)
        attention_mask = batch["attention_mask"].to(self.device_index)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last = out.last_hidden_state.float()
        b, length, hidden = last.shape
        if length > self.max_length:
            raise RuntimeError(
                f"Tokenizer produced length {length} > max_length {self.max_length}"
            )
        valid = attention_mask.to(dtype=torch.bool, device=last.device)
        last = last * valid.unsqueeze(-1).to(dtype=last.dtype)
        embeddings = last.new_zeros((b, self.max_length, hidden))
        embeddings[:, :length] = last
        mask = torch.zeros((b, self.max_length), dtype=torch.bool, device=last.device)
        mask[:, :length] = valid
        return embeddings, mask

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
