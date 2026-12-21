"""Sparse MoE feed-forward, DiT MoE integration, and config validation tests."""

from __future__ import annotations

import pytest
import torch

from diffuzer.config import ModelConfig
from diffuzer.models import Diffuzer, MoE
from diffuzer.models.scene_encoder import collate_scene_tokens


def _tiny_inputs(dim, b=2, n=8):
    torch.manual_seed(0)
    return torch.randn(b, n, dim)


def test_moe_single_expert_without_shared_equals_dense_expert():
    torch.manual_seed(0)
    dim, hidden = 16, 32
    layer = MoE(dim, hidden, num_experts=1, top_k=1, shared_expert=False)
    layer.eval()
    x = _tiny_inputs(dim, n=6)
    out = layer(x)
    # top-1 over a single expert has softmax weight exactly 1 -> plain expert output.
    assert torch.allclose(out, layer.experts[0](x), atol=1e-6)


def test_moe_shared_expert_is_additive():
    torch.manual_seed(0)
    dim, hidden = 16, 32
    layer = MoE(dim, hidden, num_experts=1, top_k=1, shared_expert=True)
    layer.eval()
    x = _tiny_inputs(dim, n=6)
    out = layer(x)
    expected = layer.experts[0](x) + layer.shared_expert(x)
    assert torch.allclose(out, expected, atol=1e-6)


def test_moe_output_shape_and_finiteness():
    torch.manual_seed(0)
    layer = MoE(16, 32, num_experts=4, top_k=2)
    layer.train()
    x = _tiny_inputs(16, b=3, n=10)
    out = layer(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_moe_aux_loss_train_only_and_bounded():
    torch.manual_seed(0)
    num_experts, coef = 4, 0.01
    layer = MoE(16, 32, num_experts=num_experts, top_k=1, aux_loss_coef=coef)
    x = _tiny_inputs(16, b=2, n=12)

    layer.train()
    layer(x)
    aux = layer.last_aux_loss
    assert aux is not None and aux.ndim == 0
    # Switch-style balance loss: 0 <= E * sum(frac * mean_prob) * coef <= E * coef.
    aux_val = aux.detach().item()
    assert 0.0 <= aux_val <= num_experts * coef + 1e-6

    layer.eval()
    layer(x)
    assert layer.last_aux_loss is None

    zero_coef = MoE(16, 32, num_experts=4, top_k=1, aux_loss_coef=0.0)
    zero_coef.train()
    zero_coef(x)
    assert zero_coef.last_aux_loss is None


def test_moe_router_receives_gradients():
    torch.manual_seed(0)
    layer = MoE(16, 32, num_experts=4, top_k=1, aux_loss_coef=0.01)
    layer.train()
    x = _tiny_inputs(16, b=2, n=12)
    out = layer(x)
    (out.sum() + layer.last_aux_loss).backward()
    grad = layer.router.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    # Gate weights (top probabilities) feed the main objective, so the router
    # must receive a nonzero gradient even before the aux loss is considered.
    assert grad.abs().sum() > 0.0


def test_moe_layer_validation():
    with pytest.raises(ValueError):
        MoE(16, 32, num_experts=0)
    with pytest.raises(ValueError):
        MoE(16, 32, num_experts=4, top_k=0)
    with pytest.raises(ValueError):
        MoE(16, 32, num_experts=4, top_k=5)
    with pytest.raises(ValueError):
        MoE(16, 32, aux_loss_coef=-1.0)


def _moe_model_config(**overrides) -> ModelConfig:
    base = dict(
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        latent_channels=4,
        latent_size=32,
        patch_size=2,
        text_dim=16,
        text_max_len=16,
        time_embed_dim=16,
        use_scene=True,
        scene_hidden_size=32,
        scene_depth=2,
        scene_heads=4,
        scene_mlp_ratio=2.0,
        scene_max_tokens=12,
        scene_vocab_size=64,
        scene_kind_size=16,
        scene_num_freqs=4,
        cond_dropout=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _forward_inputs(cfg, b=2):
    torch.manual_seed(1)
    x_t = torch.randn(b, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
    t = torch.rand(b)
    text_emb = torch.randn(b, 8, cfg.text_dim)
    text_mask = torch.ones(b, 8, dtype=torch.bool)
    scene = collate_scene_tokens(
        [None, None], cfg.scene_max_tokens, cfg.scene_vocab_size
    )
    return x_t, t, text_emb, text_mask, scene


def test_dit_moe_blocks_last_and_aux_loss_mode_dependent():
    cfg = _moe_model_config(moe_blocks=1)
    torch.manual_seed(0)
    model = Diffuzer(cfg)
    assert [b.is_moe for b in model.dit.blocks] == [False, True]
    x_t, t, text_emb, text_mask, scene = _forward_inputs(cfg)

    model.train()
    v = model(x_t, t, text_emb, text_mask, scene)
    assert v.shape == x_t.shape
    assert torch.isfinite(v).all()
    aux = model.last_aux_loss
    assert aux is not None and torch.isfinite(aux) and aux.detach().item() >= 0.0

    model.eval()
    with torch.no_grad():
        model(x_t, t, text_emb, text_mask, scene)
    assert model.last_aux_loss is None


def test_dit_dense_default_has_no_aux_loss():
    cfg = _moe_model_config()  # moe_blocks defaults to 0
    torch.manual_seed(0)
    model = Diffuzer(cfg)
    assert not any(b.is_moe for b in model.dit.blocks)
    x_t, t, text_emb, text_mask, scene = _forward_inputs(cfg)
    model.train()
    model(x_t, t, text_emb, text_mask, scene)
    assert model.last_aux_loss is None


def test_dit_moe_gradient_checkpointing_equivalence():
    cfg = _moe_model_config(moe_blocks=1)
    torch.manual_seed(0)
    model = Diffuzer(cfg)
    x_t, t, text_emb, text_mask, scene = _forward_inputs(cfg)
    model.train()

    model.set_gradient_checkpointing(False)
    v_plain = model(x_t, t, text_emb, text_mask, scene)
    aux_plain = model.last_aux_loss

    model.set_gradient_checkpointing(True)
    v_ckpt = model(x_t, t, text_emb, text_mask, scene)
    aux_ckpt = model.last_aux_loss

    assert torch.allclose(v_plain, v_ckpt, atol=1e-5)
    assert aux_plain is not None and aux_ckpt is not None
    assert torch.allclose(aux_plain, aux_ckpt, atol=1e-6)
    # Gradients still flow through the checkpointed MoE path.
    (v_ckpt.sum()).backward()
    grad = model.dit.blocks[-1].mlp.router.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_moe_config_validation():
    with pytest.raises(ValueError):
        _moe_model_config(moe_blocks=3)  # > depth
    with pytest.raises(ValueError):
        _moe_model_config(moe_blocks=-1)
    with pytest.raises(ValueError):
        _moe_model_config(moe_num_experts=0)
    with pytest.raises(ValueError):
        _moe_model_config(moe_top_k=0)
    with pytest.raises(ValueError):
        _moe_model_config(moe_top_k=5)  # > moe_num_experts
    with pytest.raises(ValueError):
        _moe_model_config(moe_aux_loss_coef=-0.1)
    # Valid boundary values load fine.
    cfg = _moe_model_config(moe_blocks=2, moe_top_k=2, moe_aux_loss_coef=0.0)
    assert cfg.moe_blocks == 2