"""Structured scene schema, tokenizer, encoder, and conditioning tests."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from diffuzer.models import (
    ConditioningModule,
    Diffuzer,
    Scene,
    SceneEncoder,
    collate_scene_tokens,
    scene_to_tokens,
)
from diffuzer.models.scene_encoder import (
    KIND_END,
    VALUE_EMPTY,
    VALUE_EOS,
)


def test_scene_schema_validation():
    s = Scene.model_validate(
        {
            "domain": "physics",
            "objects": [{"id": "a", "type": "sphere", "properties": [{"name": "radius", "value": 2.0, "unit": "m"}]}],
            "relationships": [{"subject": "a", "predicate": "touches", "object": "b"}],
            "spatial": [{"subject": "a", "relation": "above", "object": "b"}],
            "geometry": {"dimensions": [1, 2], "view": "front"},
            "constraints": [{"kind": "eq", "expression": "x=1"}],
        }
    )
    assert s.objects[0].properties[0].unit == "m"
    assert not s.is_empty()
    with pytest.raises(ValidationError):
        Scene.model_validate({"objects": [{"properties": []}]})  # missing type
    assert Scene().is_empty()


def test_tokenizer_empty_none_and_truncation():
    for scene in (None, Scene()):
        toks = scene_to_tokens(scene)
        assert toks[0].value == "[SCENE]"
        assert any(t.value == "[EMPTY]" for t in toks)
        assert toks[-1].kind == KIND_END
        out = collate_scene_tokens([scene], max_tokens=8, vocab_size=64)
        assert out["value_ids"][0, 1].item() == VALUE_EMPTY
        assert int(out["mask"].sum()) == len(toks)

    big_scene = Scene(
        domain="chemistry",
        objects=[{"id": f"a{i}", "type": "atom"} for i in range(20)],
        relationships=[{"subject": "a0", "predicate": "bonds", "object": "a1"}],
    )
    out = collate_scene_tokens([big_scene], max_tokens=10, vocab_size=64)
    assert out["kind_ids"].shape == (1, 10)
    assert out["kind_ids"][0, -1].item() == KIND_END
    assert out["value_ids"][0, -1].item() == VALUE_EOS
    assert int(out["mask"].sum()) == 10

    # Padding mask is false and ids are zero
    padded = collate_scene_tokens([None, big_scene], max_tokens=10, vocab_size=64)
    assert padded["mask"].shape == (2, 10)
    assert not padded["mask"][0, 5:].any()
    assert (padded["kind_ids"][0, 5:] == 0).all()


def test_scene_encoder_shapes_and_padding_invariance():
    torch.manual_seed(0)
    enc = SceneEncoder(
        hidden_size=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        max_tokens=12,
        vocab_size=64,
        num_freqs=4,
        output_dim=24,
    )
    scenes = [
        Scene(
            domain="physics",
            objects=[{"id": "a", "type": "mass", "properties": [{"name": "m", "value": 2.5}]}],
            geometry={"dimensions": [1.0, 2.0]},
        ),
        None,
    ]
    tok = collate_scene_tokens(scenes, 12, 64)
    out = enc(
        tok["kind_ids"],
        tok["value_ids"],
        tok["numeric"],
        tok["has_numeric"],
        tok["mask"],
    )
    assert out.shape == (2, 12, 24)
    assert torch.isfinite(out).all()
    assert (out[~tok["mask"]] == 0).all()

    # Changing values in masked padding positions must not affect valid outputs.
    tok2 = {k: v.clone() for k, v in tok.items()}
    pad_positions = ~tok2["mask"]
    tok2["value_ids"][pad_positions] = 63
    tok2["numeric"][pad_positions] = 999.0
    tok2["has_numeric"][pad_positions] = True
    out2 = enc(
        tok2["kind_ids"],
        tok2["value_ids"],
        tok2["numeric"],
        tok2["has_numeric"],
        tok2["mask"],
    )
    assert torch.allclose(out, out2, atol=1e-6)

    # Numeric features actually change embeddings of valid tokens.
    tok_no_num = {k: v.clone() for k, v in tok.items()}
    tok_no_num["has_numeric"].zero_()
    out3 = enc(
        tok_no_num["kind_ids"],
        tok_no_num["value_ids"],
        tok_no_num["numeric"],
        tok_no_num["has_numeric"],
        tok_no_num["mask"],
    )
    assert not torch.allclose(out, out3)


def test_conditioning_module_shapes_mask_and_dropout():
    torch.manual_seed(0)
    cm = ConditioningModule(text_dim=16, model_dim=32, use_scene=True)
    b, l, s = 3, 5, 4
    text = torch.randn(b, l, 16)
    tmask = torch.ones(b, l, dtype=torch.bool)
    scene = torch.randn(b, s, 32)
    smask = torch.ones(b, s, dtype=torch.bool)
    smask[0, 2:] = False
    cond, mask = cm(text, tmask, scene, smask)
    assert cond.shape == (b, l + s, 32)
    assert mask.shape == (b, l + s)
    assert mask[0].sum() == l + 2

    null_c, null_m = cm.null_condition(b, text.device, cond.dtype)
    assert null_c.shape == (b, 1, 32)
    assert null_m.all()

    # p=1 drops every row to a single null token
    dropped_c, dropped_m = cm.apply_condition_dropout(cond, mask, 1.0)
    assert (dropped_m.sum(dim=1) == 1).all()
    assert dropped_m[:, 0].all()
    assert torch.allclose(dropped_c[:, 0], cm.null_token[0, 0].expand(b, -1))
    assert (dropped_c[:, 1:] == 0).all()

    # p=0 leaves unchanged
    same_c, same_m = cm.apply_condition_dropout(cond, mask, 0.0)
    assert torch.equal(same_c, cond) and torch.equal(same_m, mask)

    # p=0 must keep null_token in the autograd graph (DDP static graph safe).
    cond_g, mask_g = cm(text, tmask, scene, smask)
    cm.zero_grad(set_to_none=True)
    out_g, out_m = cm.apply_condition_dropout(cond_g, mask_g, 0.0)
    out_g.sum().backward()
    assert cm.null_token.grad is not None
    assert torch.equal(cm.null_token.grad, torch.zeros_like(cm.null_token))

    # deterministic generator behavior
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    c1, m1 = cm.apply_condition_dropout(cond, mask, 0.5, generator=g1)
    c2, m2 = cm.apply_condition_dropout(cond, mask, 0.5, generator=g2)
    assert torch.equal(c1, c2) and torch.equal(m1, m2)

    # text-only conditioning ignores scene
    cm_t = ConditioningModule(text_dim=16, model_dim=32, use_scene=False)
    ct, mt = cm_t(text, tmask, scene, smask)
    assert ct.shape == (b, l, 32) and mt.shape == (b, l)


def test_full_model_conditioning_masking_and_missing_scene(tiny_model, tiny_model_config):
    torch.manual_seed(0)
    model = tiny_model
    model.eval()
    b = 2
    x = torch.randn(b, 4, 32, 32)
    t = torch.rand(b)
    text = torch.randn(b, 16, tiny_model_config.text_dim)
    mask = torch.zeros(b, 16, dtype=torch.bool)
    mask[:, :6] = True
    v = model(x, t, text, mask, None, cond_dropout=0.0)

    # Padded text tokens must not affect the velocity output.
    text2 = text.clone()
    text2[~mask] = 1e4
    v2 = model(x, t, text2, mask, None, cond_dropout=0.0)
    assert torch.allclose(v, v2, atol=1e-5)

    # None scene == explicitly tokenized empty scene.
    empty = collate_scene_tokens([None] * b, tiny_model_config.scene_max_tokens, tiny_model_config.scene_vocab_size)
    v3 = model(x, t, text, mask, empty, cond_dropout=0.0)
    assert torch.allclose(v, v3, atol=1e-6)

    # Scene padding values must not affect output.
    scenes = [
        Scene(domain="physics", objects=[{"id": "a", "type": "mass"}]),
        Scene(domain="math", relationships=[{"subject": "a", "predicate": "p", "object": "b"}]),
    ]
    tok = collate_scene_tokens(scenes, tiny_model_config.scene_max_tokens, tiny_model_config.scene_vocab_size)
    vs = model(x, t, text, mask, tok, cond_dropout=0.0)
    tok2 = {k: v.clone() for k, v in tok.items()}
    tok2["value_ids"][~tok["mask"]] = 63
    vs2 = model(x, t, text, mask, tok2, cond_dropout=0.0)
    assert torch.allclose(vs, vs2, atol=1e-5)

    # Full condition dropout output equals unconditional (null) output.
    with torch.no_grad():
        cond, cmask = model.encode_condition(text, mask, None)
        null_c, null_m = model.null_condition(b, x.device, cond.dtype)
        v_null = model.forward_with_cond(x, t, null_c, null_m)
        v_drop = model(x, t, text, mask, None, cond_dropout=1.0)
    assert torch.allclose(v_drop, v_null, atol=1e-6)
