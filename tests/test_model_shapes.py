"""Architecture dimension, RoPE, attention, and parameter-count tests."""

from __future__ import annotations

import gc

import pytest
import torch
import torch.nn.functional as F

from diffuzer.config import ModelConfig, load_config
from diffuzer.models import (
    Attention,
    Diffuzer,
    PatchEmbed,
    RMSNorm,
    RotaryEmbedding2D,
    Scene,
    collate_scene_tokens,
    scene_to_tokens,
    unpatchify,
)
from diffuzer.models.embeddings import rotate_half_per_axis
from diffuzer.models.scene_encoder import (
    KIND_DOMAIN,
    KIND_OBJECT,
    KIND_PROPERTY_VALUE,
    KIND_RELATION_PREDICATE,
    KIND_CONSTRAINT,
)


def test_default_config_locked_dimensions():
    cfg = load_config().model
    assert (cfg.latent_channels, cfg.latent_size, cfg.patch_size) == (4, 64, 2)
    assert cfg.hidden_size == 640
    assert cfg.depth == 14
    assert cfg.num_heads == 10
    assert cfg.head_dim == 64
    assert cfg.mlp_ratio == 4.0
    assert cfg.text_dim == 768
    assert cfg.text_max_len == 128
    assert cfg.scene_depth == 2
    assert cfg.scene_hidden_size == 640
    assert cfg.scene_heads == 8
    assert cfg.token_grid == 32
    assert cfg.num_image_tokens == 1024
    assert 512 // cfg.latent_size == 8  # VAE 8x compression check
    # MoE is disabled in the locked v1 baseline by default.
    assert cfg.moe_blocks == 0


def test_vae_latent_chain_256_to_32x32x4(fake_vae):
    x = torch.randn(2, 3, 256, 256).clamp(-1, 1)
    z = fake_vae.encode(x)
    assert z.shape == (2, 4, 32, 32)
    # Scaling convention is applied: fake raw down output is multiplied by 0.18215.
    raw = fake_vae._raw_encode(x)
    assert torch.allclose(z, raw * fake_vae.scaling_factor)
    decoded = fake_vae.decode(z)
    assert decoded.shape == (2, 3, 256, 256)
    assert torch.isfinite(decoded).all()


def test_vae_interface_rejects_wrong_channels():
    from diffuzer.testing.fakes import SyntheticVAE

    vae = SyntheticVAE()
    vae.config.latent_channels = 8
    from diffuzer.vae.interface import VAEInterface

    with pytest.raises(ValueError):
        VAEInterface(vae)


def test_patch_embed_and_unpatchify_roundtrip(tiny_model_config):
    pe = PatchEmbed(4, 2, tiny_model_config.hidden_size)
    x = torch.randn(2, 4, 32, 32)
    tok = pe(x)
    assert tok.shape == (2, 256, tiny_model_config.hidden_size)
    # Manual patch extraction matching Conv2d weight ordering (C, p, p).
    patches = []
    for r in range(16):
        for c in range(16):
            patch = x[:, :, r * 2 : r * 2 + 2, c * 2 : c * 2 + 2]
            patches.append(patch.reshape(2, -1))
    manual = torch.stack(patches, dim=1)  # (2, 256, 16)
    expected = manual @ pe.proj.weight.reshape(tiny_model_config.hidden_size, -1).T + pe.proj.bias
    assert torch.allclose(tok, expected, atol=1e-5)

    # unpatchify inverse with exact (C,p,p) ordering
    flat = manual  # token vectors in (C,p,p) ordering
    recovered = unpatchify(flat, 4, 32, 2)
    assert torch.allclose(recovered, x, atol=1e-6)
    # unpatchify of conv patch embeddings works with a matching hidden size
    pe16 = PatchEmbed(4, 2, 16)
    tok16 = pe16(x)
    y = unpatchify(tok16, 4, 32, 2)
    assert y.shape == x.shape
    with pytest.raises(ValueError):
        unpatchify(tok, 4, 32, 2)  # hidden 32 != p*p*C = 16


def test_rmsnorm_properties():
    norm = RMSNorm(16)
    x = torch.randn(3, 5, 16)
    y = norm(x)
    # Scaling input leaves RMSNorm output unchanged (up to eps).
    y2 = norm(x * 7.5)
    assert torch.allclose(y, y2, atol=1e-5)
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_2d_rope_norm_and_relative_position():
    rope = RotaryEmbedding2D(head_dim=16, grid_size=4, theta=10000.0)
    n = 16
    q = torch.randn(1, 2, n, 16)
    k = torch.randn(1, 2, n, 16)
    cos, sin = rope.get_rotary(n, q.device, q.dtype)
    q_rot = q * cos + rotate_half_per_axis(q) * sin
    k_rot = k * cos + rotate_half_per_axis(k) * sin
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)
    # Dot product of identical vectors depends only on relative grid offset.
    v = torch.randn(16)
    def score(pos_q, pos_k):
        # use v at single position by placing at index pos
        qv = torch.zeros(1, 1, n, 16)
        kv = torch.zeros(1, 1, n, 16)
        qv[0, 0, pos_q] = v
        kv[0, 0, pos_k] = v
        qr = (qv * cos + rotate_half_per_axis(qv) * sin)[0, 0, pos_q]
        kr = (kv * cos + rotate_half_per_axis(kv) * sin)[0, 0, pos_k]
        return float((qr * kr).sum())
    # delta (row+1, col+1) at different absolute positions
    s1 = score(0 * 4 + 0, 1 * 4 + 1)
    s2 = score(1 * 4 + 1, 2 * 4 + 2)
    assert abs(s1 - s2) < 1e-4
    # different delta should generally differ
    s3 = score(0 * 4 + 0, 1 * 4 + 2)
    assert abs(s1 - s3) > 1e-4


def test_attention_head_dimensions_and_cross_masking():
    attn = Attention(dim=32, num_heads=4, cross_attention_dim=16)
    assert attn.head_dim == 8
    x = torch.randn(2, 5, 32)
    ctx = torch.randn(2, 7, 16)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[:, 4:] = False
    out1 = attn(x, context=ctx, key_padding_mask=mask)
    ctx2 = ctx.clone()
    ctx2[:, 4:] = 1e6  # masked keys must not influence output
    out2 = attn(x, context=ctx2, key_padding_mask=mask)
    assert out1.shape == (2, 5, 32)
    assert torch.allclose(out1, out2, atol=1e-5)
    mask_all_false = torch.zeros(2, 7, dtype=torch.bool)
    out3 = attn(x, context=ctx, key_padding_mask=mask_all_false)
    assert torch.isfinite(out3).all()
    assert torch.allclose(out3, torch.zeros_like(out3), atol=1e-6)


def test_cross_kv_cache_equivalence_and_masking(tiny_model, tiny_model_config):
    b = 2
    x_t = torch.randn(b, 4, 32, 32)
    t = torch.rand(b)
    text_emb = torch.randn(b, 12, tiny_model_config.text_dim)
    text_mask = torch.zeros(b, 12, dtype=torch.bool)
    text_mask[:, :7] = True
    scene = collate_scene_tokens(
        [Scene(domain="physics"), Scene(domain="chemistry")],
        tiny_model_config.scene_max_tokens,
        tiny_model_config.scene_vocab_size,
    )
    cond, cond_mask = tiny_model.encode_condition(text_emb, text_mask, scene)

    with torch.no_grad():
        v_plain = tiny_model.forward_with_cond(x_t, t, cond, cond_mask)
        cache = tiny_model.prepare_cross_kv_cache(cond)
        v_cached = tiny_model.forward_with_cond(
            x_t, t, cond, cond_mask, cross_kv_cache=cache
        )
    assert v_cached.shape == v_plain.shape
    assert torch.allclose(v_plain, v_cached, atol=1e-6)

    # Padded conditioning tokens must not influence the output on either path.
    pad = ~cond_mask
    assert bool(pad.any())
    cond_garbage = cond.masked_fill(pad.unsqueeze(-1), 1e4)
    with torch.no_grad():
        v_garbage = tiny_model.forward_with_cond(x_t, t, cond_garbage, cond_mask)
        cache_g = tiny_model.prepare_cross_kv_cache(cond_garbage)
        v_garbage_cached = tiny_model.forward_with_cond(
            x_t, t, cond_garbage, cond_mask, cross_kv_cache=cache_g
        )
    assert torch.allclose(v_plain, v_garbage, atol=1e-5)
    assert torch.allclose(v_garbage, v_garbage_cached, atol=1e-6)

    # A cache with the wrong number of per-block entries is rejected.
    with pytest.raises(ValueError):
        tiny_model.forward_with_cond(
            x_t, t, cond, cond_mask, cross_kv_cache=cache[:-1]
        )


def test_prepare_cross_kv_rejected_for_self_attention():
    attn = Attention(dim=16, num_heads=4)  # self-attention by default
    with pytest.raises(ValueError):
        attn.prepare_cross_kv(torch.randn(1, 4, 16))


def test_attention_self_head_split_matches_manual():
    torch.manual_seed(0)
    attn = Attention(dim=16, num_heads=4)
    x = torch.randn(1, 3, 16)
    out = attn(x)
    # manual
    qkv = attn.qkv(x).reshape(1, 3, 3, 4, 4).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    scores = torch.softmax((q @ k.transpose(-2, -1)) * (4 ** -0.5), dim=-1)
    manual = (scores @ v).transpose(1, 2).reshape(1, 3, 16)
    manual = attn.out_proj(manual)
    assert torch.allclose(out, manual, atol=1e-5)


def test_dit_velocity_output_shape_matches_input(tiny_model, tiny_model_config):
    b = 2
    x_t = torch.randn(b, 4, 32, 32)
    t = torch.rand(b)
    text_emb = torch.randn(b, 16, tiny_model_config.text_dim)
    text_mask = torch.zeros(b, 16, dtype=torch.bool)
    text_mask[:, :5] = True
    scene = collate_scene_tokens(
        [Scene(domain="physics", objects=[{"id": "a", "type": "mass"}]), None],
        tiny_model_config.scene_max_tokens,
        tiny_model_config.scene_vocab_size,
    )
    v = tiny_model(x_t, t, text_emb, text_mask, scene)
    assert v.shape == x_t.shape
    assert v.shape == (b, 4, 32, 32)
    assert torch.isfinite(v).all()


def test_text_only_model_config_forward(tiny_model_config):
    cfg = tiny_model_config.model_copy(update={"use_scene": False})
    model = Diffuzer(cfg)
    assert model.scene_encoder is None
    b = 1
    x_t = torch.randn(b, 4, 32, 32)
    t = torch.rand(b)
    text_emb = torch.randn(b, 16, cfg.text_dim)
    text_mask = torch.ones(b, 16, dtype=torch.bool)
    v = model(x_t, t, text_emb, text_mask, None)
    assert v.shape == x_t.shape
    # scene tokens are ignored in text-only mode
    scene = collate_scene_tokens(
        [Scene(domain="physics", objects=[{"id": "a", "type": "b"}])],
        cfg.scene_max_tokens,
        cfg.scene_vocab_size,
    )
    v2 = model(x_t, t, text_emb, text_mask, scene)
    assert torch.allclose(v, v2)


def test_parameter_count_within_target():
    cfg = load_config().model
    model = Diffuzer(cfg)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    assert total == trainable
    assert frozen == 0
    assert 130_000_000 <= total <= 150_000_000, total
    assert len(model.dit.blocks) == cfg.depth == 14
    # per-block: self-attn + cross-attn + MLP + adaLN modulation
    d = cfg.hidden_size
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    attn = d * 3 * d + 3 * d + d * d + d
    cross = 4 * (d * d + d)
    mod = d * 6 * d + 6 * d
    norms = 3 * d  # norm1, norm2, norm3 RMSNorm weights
    actual_block = sum(p.numel() for p in model.dit.blocks[0].parameters())
    assert actual_block == attn + cross + mlp + mod + norms
    assert sum(p.numel() for p in model.scene_encoder.parameters()) > 0
    counts = {
        "total": total,
        "dit": sum(p.numel() for p in model.dit.parameters()),
        "conditioning": sum(p.numel() for p in model.conditioning.parameters()),
        "scene_encoder": sum(p.numel() for p in model.scene_encoder.parameters()),
    }
    assert counts["total"] == counts["dit"] + counts["conditioning"] + counts["scene_encoder"]
    del model
    gc.collect()


def test_scene_tokenizer_covers_schema_kinds():
    scene = Scene(
        domain="chemistry",
        style="molecular_structure",
        objects=[
            {
                "id": "o1",
                "type": "oxygen",
                "properties": [{"name": "charge", "value": -2, "unit": "e"}],
            }
        ],
        relationships=[{"subject": "o1", "predicate": "bonds", "object": "h1"}],
        spatial=[{"subject": "h1", "relation": "left_of", "object": "o1"}],
        geometry={"coordinate_system": "cartesian", "dimensions": [1.0, 2.0], "view": "front"},
        properties=[{"name": "temperature", "value": 300.0, "unit": "K"}],
        constraints=[{"kind": "octet_rule", "description": "stable octet"}],
    )
    toks = scene_to_tokens(scene)
    kinds = {t.kind for t in toks}
    assert kinds >= {
        KIND_DOMAIN,
        KIND_OBJECT,
        KIND_PROPERTY_VALUE,
        KIND_RELATION_PREDICATE,
        KIND_CONSTRAINT,
    }
    numeric_vals = [t.numeric for t in toks if t.numeric is not None]
    assert 300.0 in numeric_vals and -2.0 in numeric_vals
    assert scene_to_tokens(scene) == toks  # deterministic
