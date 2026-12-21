"""Inference pipeline tests using test-double VAE/T5 and tiny model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.models import Diffuzer
from diffuzer.testing.fakes import SyntheticTextEncoder, SyntheticVAE
from diffuzer.training.checkpoint import export_weights, read_model_config_from_weights, save_checkpoint
from diffuzer.training.ema import EMA
from diffuzer.training.optimizer import build_optimizer, build_scheduler
from diffuzer.vae.interface import VAEInterface


def _make_encoder(model_cfg):
    return SyntheticTextEncoder(hidden_size=model_cfg.text_dim, max_length=model_cfg.text_max_len)


def _export_tiny(tmp_path, model_cfg, seed=0):
    torch.manual_seed(seed)
    model = Diffuzer(model_cfg)
    ema = EMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    ema.update(model)
    path = export_weights(
        tmp_path / "export" / "tiny.pt",
        model=ema.ema_model,
        config={"model": model_cfg.model_dump(mode="json")},
        step=12,
        source="ema",
    )
    return path, model, ema


def test_generator_sampler_option_euler_vs_heun(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(
        weights, tiny_model_config, fake_vae, text, device="cpu", autocast_dtype=None
    )
    prompts = ["A physics diagram."]
    lat_e, meta_e = gen.sample_latents(
        prompts, seeds=[0], steps=3, guidance_scale=2.0, sampler="euler"
    )
    lat_h, meta_h = gen.sample_latents(
        prompts, seeds=[0], steps=3, guidance_scale=2.0, sampler="heun"
    )
    assert meta_e["sampler"] == "euler"
    assert meta_h["sampler"] == "heun"
    assert lat_e.shape == lat_h.shape == (1, 4, 32, 32)
    assert torch.isfinite(lat_h).all()
    # Each sampler is deterministic for a fixed seed.
    lat_h2, _ = gen.sample_latents(
        prompts, seeds=[0], steps=3, guidance_scale=2.0, sampler="heun"
    )
    assert torch.equal(lat_h, lat_h2)
    # The two integrators follow different trajectories.
    assert not torch.equal(lat_e, lat_h)
    with pytest.raises(ValueError):
        gen.sample_latents(prompts, seeds=[0], steps=2, sampler="midpoint")


def test_generator_sampling_determinism_steps_guidance(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(
        weights, tiny_model_config, fake_vae, text, device="cpu", autocast_dtype=None
    )
    prompts = ["A physics diagram.", "A biology cell diagram."]
    scenes = [
        {"domain": "physics", "objects": [{"id": "a", "type": "magnet"}]},
        None,
    ]
    lat1, meta1 = gen.sample_latents(prompts, scenes=scenes, seeds=[3, 4], steps=3, guidance_scale=2.0)
    lat2, meta2 = gen.sample_latents(prompts, scenes=scenes, seeds=[3, 4], steps=3, guidance_scale=2.0)
    assert lat1.shape == (2, 4, 32, 32)
    assert torch.isfinite(lat1).all()
    assert torch.equal(lat1, lat2), "same seeds must reproduce identical latents"
    assert meta1["seeds"] == [3, 4]
    assert meta1["steps"] == 3 and meta1["guidance_scale"] == 2.0

    # Different seed -> different noise/sample
    lat3, _ = gen.sample_latents(prompts, scenes=scenes, seeds=[5, 6], steps=3, guidance_scale=2.0)
    assert not torch.allclose(lat1, lat3)

    # Guidance scale changes output
    lat_g1, _ = gen.sample_latents(prompts, scenes=scenes, seeds=[3, 4], steps=3, guidance_scale=1.0)
    assert not torch.allclose(lat1, lat_g1)

    # Different step count changes integration
    lat_s6, _ = gen.sample_latents(prompts, scenes=scenes, seeds=[3, 4], steps=6, guidance_scale=2.0)
    assert lat_s6.shape == lat1.shape
    assert not torch.allclose(lat1, lat_s6)

    # Deterministic given explicit x0 and same seed is impossible? sample accepts x0.
    x0 = torch.randn(2, 4, 32, 32)
    a, _ = gen.sample_latents(prompts, scenes=scenes, steps=2, guidance_scale=1.0, x0=x0)
    b, _ = gen.sample_latents(prompts, scenes=scenes, steps=2, guidance_scale=1.0, x0=x0)
    assert torch.allclose(a, b)

    # Scene conditioning influences outputs for scene-enabled model
    lat_scene, _ = gen.sample_latents(prompts, scenes=scenes, seeds=[3, 4], steps=2, guidance_scale=1.0)
    lat_noscene, _ = gen.sample_latents(prompts, scenes=None, seeds=[3, 4], steps=2, guidance_scale=1.0)
    assert not torch.allclose(lat_scene, lat_noscene)


def test_generator_decode_save_and_metadata(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(weights, tiny_model_config, fake_vae, text, device="cpu")
    out_dir = tmp_path / "samples"
    scene = {
        "domain": "chemistry",
        "style": "molecular_structure",
        "objects": [{"id": "o1", "type": "oxygen"}],
        "relationships": [{"subject": "o1", "predicate": "bonds", "object": "h1"}],
        "geometry": {"dimensions": [1.0, 0.5]},
        "constraints": [{"kind": "angle", "value": 104.5, "unit": "degrees"}],
    }
    records = gen.generate_to_dir(
        ["A water molecule."],
        out_dir,
        scenes=[scene],
        seeds=[42],
        steps=4,
        guidance_scale=2.5,
        metadata_extra={"note": "test"},
    )
    assert len(records) == 1
    img_path = Path(records[0]["image"])
    assert img_path.exists()
    with Image.open(img_path) as im:
        im.load()
        assert im.size == (256, 256)
        assert im.mode == "RGB"
    meta_path = out_dir / "generation_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["samples"][0]["prompt"] == "A water molecule."
    assert meta["samples"][0]["seed"] == 42
    assert meta["samples"][0]["scene"] == scene
    assert meta["generation"]["steps"] == 4
    assert meta["generation"]["guidance_scale"] == 2.5
    assert meta["model_step"] == 12
    assert meta["note"] == "test"
    decoded = gen.decode_latents(torch.randn(2, 4, 32, 32))
    assert decoded.shape == (2, 3, 256, 256)
    assert torch.isfinite(decoded).all()


def test_generator_text_only_model_ignores_scene(tmp_path, tiny_model_config, fake_vae):
    cfg = tiny_model_config.model_copy(update={"use_scene": False})
    weights, model, _ = _export_tiny(tmp_path, cfg)
    text = _make_encoder(cfg)
    gen = DiffuzerGenerator.from_checkpoint(weights, cfg, fake_vae, text, device="cpu")
    assert gen.model.scene_encoder is None
    scenes = [{"domain": "physics", "objects": [{"id": "a", "type": "m"}]}]
    a = gen.sample_latents(["prompt"], scenes=scenes, seeds=[1], steps=2, guidance_scale=2.0)[0]
    b = gen.sample_latents(["prompt"], scenes=None, seeds=[1], steps=2, guidance_scale=2.0)[0]
    assert torch.equal(a, b)


def test_generator_rejects_text_dim_mismatch(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    bad_text = SyntheticTextEncoder(hidden_size=768, max_length=8)
    with pytest.raises(ValueError, match="hidden size"):
        DiffuzerGenerator.from_checkpoint(
            weights, tiny_model_config, fake_vae, bad_text, device="cpu"
        )


def test_generator_from_full_checkpoint_prefers_ema(tmp_path, tiny_model_config, fake_vae):
    torch.manual_seed(0)
    model = Diffuzer(tiny_model_config)
    ema = EMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)
    ema.update(model)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    scheduler = build_scheduler(optimizer, warmup_steps=1, total_steps=2, min_lr=1e-4)
    ckpt = tmp_path / "full.pt"
    save_checkpoint(
        ckpt,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        step=5,
        config={"model": tiny_model_config.model_dump(mode="json")},
    )
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(
        ckpt, tiny_model_config, fake_vae, text, device="cpu", prefer_ema=True
    )
    for p1, p2 in zip(ema.ema_model.parameters(), gen.model.parameters()):
        assert torch.allclose(p1, p2)
    cfg, payload = read_model_config_from_weights(ckpt)
    assert cfg.use_scene == tiny_model_config.use_scene
    assert payload["step"] == 5


def test_generator_missing_scene_none_is_explicit_empty_condition(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(weights, tiny_model_config, fake_vae, text, device="cpu")
    enc = gen.encode_prompts(["A diagram."], scenes=None)
    assert enc["cond"].shape[0] == 1
    assert enc["cond_mask"].dtype == torch.bool
    assert enc["null_cond"].shape == (1, 1, tiny_model_config.hidden_size)
    lat, _ = gen.sample_latents(["A diagram."], scenes=None, seeds=[0], steps=2, guidance_scale=1.0)
    assert torch.isfinite(lat).all()


def test_generator_chunked_sampling_and_decoding(tmp_path, tiny_model_config, fake_vae):
    weights, _, _ = _export_tiny(tmp_path, tiny_model_config)
    text = _make_encoder(tiny_model_config)
    gen = DiffuzerGenerator.from_checkpoint(
        weights, tiny_model_config, fake_vae, text, device="cpu"
    )
    # Generator metadata must not retain a duplicate model state dict.
    assert "model_state_dict" not in gen.weights_meta
    prompts = ["Prompt one", "Prompt two", "Prompt three"]
    scenes = [
        None,
        {"domain": "physics", "objects": [{"id": "a", "type": "magnet"}]},
        None,
    ]
    seeds = [10, 11, 12]
    full, meta_full = gen.sample_latents(
        prompts, scenes=scenes, seeds=seeds, steps=2, guidance_scale=2.0, chunk_size=None
    )
    chunked, meta_chunked = gen.sample_latents(
        prompts, scenes=scenes, seeds=seeds, steps=2, guidance_scale=2.0, chunk_size=2
    )
    assert chunked.shape == full.shape == (3, 4, 32, 32)
    assert torch.allclose(chunked, full, atol=1e-5, rtol=1e-5)
    assert meta_chunked["seeds"] == seeds
    assert meta_chunked["latent_shape"] == list(full.shape)
    assert meta_chunked["latent_norm_mean"] == pytest.approx(
        meta_full["latent_norm_mean"], rel=1e-5
    )
    assert meta_chunked["latent_abs_max"] == pytest.approx(
        meta_full["latent_abs_max"], rel=1e-5
    )
    latents = torch.randn(3, 4, 32, 32)
    decoded_chunked = gen.decode_latents(latents, chunk_size=1)
    decoded_full = gen.decode_latents(latents, chunk_size=4)
    assert decoded_chunked.shape == decoded_full.shape == (3, 3, 256, 256)
    assert torch.allclose(decoded_chunked, decoded_full)
    assert gen.decode_latents(latents[:0]).shape[0] == 0
    with pytest.raises(ValueError):
        gen.decode_latents(latents, chunk_size=0)
    with pytest.raises(ValueError):
        gen.sample_latents([], steps=1)
    with pytest.raises(ValueError):
        gen.sample_latents(prompts, chunk_size=0)
    with pytest.raises(ValueError):
        gen.sample_latents(prompts, scenes=[None], steps=1)


def test_generate_script_load_prompts_file(tmp_path):
    """CLI helper must parse --prompts-file JSON (regression: missing json import)."""
    import importlib.util
    from types import SimpleNamespace

    script = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
    spec = importlib.util.spec_from_file_location("diffuzer_generate_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(
        json.dumps(
            [
                "A physics diagram.",
                {"prompt": "A biology cell.", "scene": {"domain": "biology"}},
            ]
        ),
        encoding="utf-8",
    )
    prompts, scenes = module.load_prompts(
        SimpleNamespace(prompts_file=str(prompts_file), prompt=["Extra prompt."])
    )
    assert prompts == ["A physics diagram.", "A biology cell.", "Extra prompt."]
    assert scenes == [None, {"domain": "biology"}, None]
