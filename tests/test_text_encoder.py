"""Text encoder interface tests (no pretrained weights required)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from diffuzer.text.encoder import T5TextEncoder


class _DummyTokenizer:
    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        lens = [max(1, min(len(t.split()), max_length)) for t in texts]
        length = max_length if padding == "max_length" else max(lens)
        ids = torch.zeros((len(texts), length), dtype=torch.long)
        mask = torch.zeros((len(texts), length), dtype=torch.long)
        for i, n in enumerate(lens):
            ids[i, :n] = torch.arange(1, n + 1)
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _DummyT5(torch.nn.Module):
    def __init__(self, hidden: int = 4):
        super().__init__()
        self.config = SimpleNamespace(d_model=hidden)
        self.emb = torch.nn.Embedding(32, hidden)

    def forward(self, input_ids, attention_mask):
        h = self.emb(input_ids) * attention_mask.unsqueeze(-1).to(torch.float32)
        return SimpleNamespace(last_hidden_state=h)


def test_encode_dynamic_matches_static_on_valid_tokens_and_zero_pads():
    enc = T5TextEncoder(
        _DummyTokenizer(), _DummyT5(4), max_length=6, device="cpu", dtype=torch.float32
    )
    texts = ["one two three", "single"]
    static_emb, static_mask = enc.encode(texts)
    dyn_emb, dyn_mask = enc.encode_dynamic(texts)
    assert static_emb.shape == dyn_emb.shape == (2, 6, 4)
    assert torch.equal(static_mask, dyn_mask)
    assert dyn_emb.shape[0] == 2
    # padded positions are exactly zero in dynamic output
    assert torch.count_nonzero(dyn_emb[~dyn_mask]) == 0
    # valid-token embeddings agree with static full-length padding
    valid = static_mask.bool()
    assert torch.allclose(static_emb[valid], dyn_emb[valid], atol=1e-6)
    assert dyn_mask.sum(dim=1).tolist() == [3, 1]
