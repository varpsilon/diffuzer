"""Dataset manifest validation, duplicates, splits, caches, and dataset tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from diffuzer.data.caching import (
    LatentCache,
    TextCache,
    latent_cache_matches,
    text_cache_matches,
    write_latent_cache,
    write_latent_cache_meta,
    write_text_cache,
    write_text_cache_meta,
)
from diffuzer.data.dataset import ManifestDataset, build_epoch_indices, collate_batch
from diffuzer.data.manifest import write_manifest
from diffuzer.data.validation import (
    assign_splits,
    compute_dhash,
    find_near_duplicates,
    validate_manifest,
)
from diffuzer.models.scene_encoder import VALUE_EMPTY

from conftest import make_tiny_dataset


def _save_pattern_image(path: Path, seed: int, size: int = 64) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _valid_record(rid: str, image: str, split: str, **overrides):
    rec = {
        "id": rid,
        "image": image,
        "caption": f"A valid scientific diagram {rid}.",
        "domain": "physics",
        "style": "schematic",
        "scene": {
            "domain": "physics",
            "objects": [{"id": "a", "type": "mass"}],
            "relationships": [{"subject": "a", "predicate": "moves", "object": "b"}],
        },
        "source_id": f"src_{rid}",
        "license": "CC-BY-4.0",
        "width": 64,
        "height": 64,
        "split": split,
    }
    rec.update(overrides)
    return rec


def test_clean_manifest_validates_ok(tmp_path):
    img_dir = tmp_path / "images"
    records = []
    for i, split in enumerate(["train", "val", "test"]):
        name = f"images/img_{i}.png"
        _save_pattern_image(tmp_path / name, seed=100 + i)
        records.append(_valid_record(f"r{i}", name, split))
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, records)
    report = validate_manifest(manifest, near_duplicate_hamming=0, target_counts={"physics": 3}, resolution=64)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["total_records"] == 3
    assert report["counts"]["splits"] == {"train": 1, "val": 1, "test": 1}
    assert report["counts"]["domains"]["physics"]["count"] == 3
    assert report["counts"]["domains"]["physics"]["delta"] == 0
    assert report["counts"]["missing_scene_metadata"] == 0


def test_manifest_validation_detects_all_issue_classes(tmp_path):
    img_dir = tmp_path / "images"
    _save_pattern_image(tmp_path / "images/good1.png", seed=1)
    _save_pattern_image(tmp_path / "images/good2.png", seed=2)
    import shutil

    shutil.copy2(tmp_path / "images/good1.png", tmp_path / "images/dup1.png")
    # near duplicate of good1: modify one pixel
    im = Image.open(tmp_path / "images/good1.png").convert("RGB")
    arr = np.array(im)
    arr[0, 0] = (arr[0, 0].astype(int) + 1).astype(np.uint8)
    Image.fromarray(arr).save(tmp_path / "images/near1.png")
    (tmp_path / "images/corrupt.png").write_bytes(b"not a png file")
    _save_pattern_image(tmp_path / "images/lowres.png", seed=3, size=32)

    records = [
        _valid_record("a", "images/good1.png", "train", source_id="shared"),
        _valid_record("a", "images/good2.png", "train", source_id="dup_id"),  # duplicate id
        _valid_record("b", "images/good2.png", "val", source_id="shared"),  # source split leak
        _valid_record("c", "images/dup1.png", "test", source_id="other"),  # exact+image leak
        _valid_record("near", "images/near1.png", "train", source_id="near_src"),
        _valid_record("missing", "images/does_not_exist.png", "train"),
        _valid_record("corrupt", "images/corrupt.png", "train"),
        _valid_record(
            "lowres",
            "images/lowres.png",
            "train",
            width=64,
            height=64,
        ),
        _valid_record(
            "missingcap",
            "images/good2.png",
            "train",
            caption="",  # schema error (empty caption)
        ),
        _valid_record(
            "badlic",
            "images/near1.png",  # also duplicate-ish, but fine
            "train",
            license="unknown",
            style=None,
            scene=None,
            source_id=None,
            source_url=None,
        ),
        _valid_record(
            "badscene",
            "images/near1.png",
            "train",
            scene={"objects": [{"properties": []}]},
        ),
        _valid_record("invaliddomain", "images/good1.png", "train", domain="astrology"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, records)
    report = validate_manifest(manifest, near_duplicate_hamming=2, target_counts={"physics": 100}, resolution=64)
    assert report["ok"] is False
    error_types = set(report["error_counts"].keys())
    for expected in [
        "schema_error",
        "duplicate_id",
        "split_leak_source",
        "exact_duplicate",
        "split_leak_image",
        "missing_image",
        "corrupt_image",
        "dimension_mismatch",
        "invalid_scene",
    ]:
        assert expected in error_types, f"missing error type {expected}: {error_types}"
    warning_types = set(report["warning_counts"].keys())
    for expected in [
        "placeholder_license",
        "missing_scene_metadata",
        "missing_style",
        "low_resolution",
        "near_duplicate",
    ]:
        assert expected in warning_types, f"missing warning type {expected}: {warning_types}"
    assert report["counts"]["missing_scene_metadata"] >= 1
    assert "badlic" in report["counts"]["missing_scene_ids"]
    assert report["counts"]["exact_duplicate_groups"] >= 1
    assert report["counts"]["near_duplicate_pairs"] >= 1
    assert report["counts"]["domains"]["physics"]["delta"] < 0


def test_near_duplicate_detection_and_dhash():
    hashes = {"a": 0, "b": 1, "c": 15}
    pairs = find_near_duplicates(hashes, threshold=2)
    assert {"a": "a", "b": "b", "distance": 1} in pairs
    assert all(not (p["a"] == "a" and p["b"] == "c") for p in pairs)
    assert len(pairs) == 1

    tmp = Path("/tmp") / "diffuzer_dhash_test.png"
    arr = np.zeros((32, 32), dtype=np.uint8)
    arr[:, 16:] = 255
    Image.fromarray(arr, mode="L").save(tmp)
    h1 = compute_dhash(tmp)
    h2 = compute_dhash(tmp)
    assert h1 == h2
    tmp.unlink()


def test_assign_splits_group_aware_and_deterministic():
    records = []
    for source in range(10):
        for j in range(3):
            records.append({"id": f"{source}_{j}", "image": f"img_{source}_{j}.png", "source_id": f"source_{source}"})
    out1 = assign_splits([dict(r) for r in records], {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42)
    out2 = assign_splits([dict(r) for r in records], {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42)
    assert [r["split"] for r in out1] == [r["split"] for r in out2]
    # group integrity
    by_source: dict[str, set[str]] = {}
    for r in out1:
        by_source.setdefault(r["source_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_source.values())
    counts = {s: sum(1 for r in out1 if r["split"] == s) for s in ("train", "val", "test")}
    assert counts["train"] > counts["val"] and counts["val"] > 0 and counts["test"] > 0
    # distinct sources -> non-empty val/test even with small n
    small = [{"id": f"r{i}", "image": f"{i}.png", "source_id": f"s{i}"} for i in range(10)]
    out = assign_splits(small, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=1)
    assert all(any(r["split"] == s for r in out) for s in ("train", "val", "test"))
    for r in out:
        assert r["split"] in {"train", "val", "test"}


def test_cache_roundtrip_and_verification(tmp_path):
    lat_dir = tmp_path / "latents"
    ids = ["a", "b", "c"]
    latents = np.random.randn(3, 4, 32, 32).astype(np.float32)
    write_latent_cache(
        lat_dir,
        "train",
        ids,
        latents,
        vae_model="vae-x",
        resolution=256,
        scaling_factor=0.18215,
    )
    cache = LatentCache(lat_dir, "train")
    assert len(cache) == 3
    assert cache.ids == ids
    assert cache.latent_channels == 4 and cache.latent_size == 32
    assert cache.scaling_factor == pytest.approx(0.18215)
    got = cache.get("b")
    assert got.dtype == np.float32
    assert np.allclose(got, latents[1], atol=1e-2)  # float16 storage
    assert cache.data.dtype == np.float16
    assert latent_cache_matches(
        lat_dir, "train", ids, vae_model="vae-x", resolution=256, scaling_factor=0.18215
    )
    assert not latent_cache_matches(
        lat_dir, "train", ids, vae_model="other", resolution=256, scaling_factor=0.18215
    )
    assert not latent_cache_matches(
        lat_dir, "train", ["a", "b"], vae_model="vae-x", resolution=256
    )
    with pytest.raises(FileNotFoundError):
        LatentCache(lat_dir, "val")
    # incomplete metadata rejected
    meta_path = lat_dir / "latents_train_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["complete"] = False
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="Incomplete"):
        LatentCache(lat_dir, "train")
    with pytest.raises(ValueError):
        write_latent_cache(
            tmp_path / "bad", "train", ["x"], np.zeros((1, 3, 8, 8)), vae_model="v", resolution=64, scaling_factor=1.0
        )

    text_dir = tmp_path / "text"
    emb = np.random.randn(3, 16, 16).astype(np.float32)
    mask = np.ones((3, 16), dtype=np.bool_)
    mask[0, 10:] = False
    write_text_cache(
        text_dir,
        "train",
        ids,
        emb,
        mask,
        text_model="t5",
        max_length=16,
        hidden_size=16,
    )
    tc = TextCache(text_dir, "train")
    e, m = tc.get("a")
    assert e.shape == (16, 16) and m.shape == (16,)
    assert e.dtype == np.float32 and m.dtype == np.bool_
    assert np.allclose(e, emb[0], atol=1e-2)
    assert m[:10].all() and not m[10:].any()
    assert text_cache_matches(
        text_dir, "train", ids, text_model="t5", max_length=16, hidden_size=16
    )
    assert not text_cache_matches(
        text_dir, "train", ids, text_model="t5", max_length=32, hidden_size=16
    )
    with pytest.raises(FileNotFoundError):
        TextCache(text_dir, "val")


def test_manifest_dataset_and_collation(tmp_path):
    ds_root = make_tiny_dataset(tmp_path / "ds")
    ds = ManifestDataset(
        ds_root["manifest"],
        "train",
        latent_cache_dir=ds_root["latent_dir"],
        text_cache_dir=ds_root["text_dir"],
        scene_max_tokens=12,
        scene_vocab_size=64,
        expected_text_dim=16,
        expected_text_max_len=16,
        expected_latent_size=32,
    )
    assert len(ds) == 8
    item = ds[0]
    assert item["x1"].shape == (4, 32, 32) and item["x1"].dtype == torch.float32
    assert item["text_emb"].shape == (16, 16)
    assert item["text_mask"].shape == (16,) and item["text_mask"].dtype == torch.bool
    assert item["scene"]["kind_ids"].shape == (12,)
    assert item["scene"]["mask"].shape == (12,)
    # record index 7 is the missing-scene record in conftest
    missing_item = ds[7]
    assert missing_item["scene"]["mask"].sum().item() == 3
    assert missing_item["scene"]["value_ids"][1].item() == VALUE_EMPTY

    batch = collate_batch([ds[0], ds[1]])
    assert batch["x1"].shape == (2, 4, 32, 32)
    assert batch["text_emb"].shape == (2, 16, 16)
    assert batch["scene"]["numeric"].shape == (2, 12)
    assert batch["id"] == ["train_000", "train_001"]

    # Missing cache coverage raises a clear error
    records = [json.loads(l) for l in ds_root["manifest"].read_text().splitlines()]
    records.append(
        {
            "id": "uncovered",
            "image": "images/x.png",
            "caption": "Uncovered sample.",
            "domain": "physics",
            "license": "CC0-1.0",
            "split": "train",
        }
    )
    write_manifest(ds_root["manifest"], records)
    with pytest.raises(ValueError, match="Caches do not cover"):
        ManifestDataset(
            ds_root["manifest"],
            "train",
            latent_cache_dir=ds_root["latent_dir"],
            text_cache_dir=ds_root["text_dir"],
            scene_max_tokens=12,
            scene_vocab_size=64,
            expected_text_dim=16,
            expected_text_max_len=16,
            expected_latent_size=32,
        )


def test_cache_meta_helpers_roundtrip(tmp_path):
    """Streaming cache writers save .npy files first, then ids/metadata via helpers."""
    lat_dir = tmp_path / "latents"
    lat_dir.mkdir()
    ids = ["a", "b"]
    lat = np.zeros((2, 4, 32, 32), dtype=np.float16)
    np.save(lat_dir / "latents_train.npy", lat)
    meta_path = write_latent_cache_meta(
        lat_dir,
        "train",
        ids,
        lat.shape,
        vae_model="vae-x",
        resolution=256,
        scaling_factor=0.18215,
    )
    assert meta_path.exists()
    cache = LatentCache(lat_dir, "train")
    assert cache.ids == ids and len(cache) == 2
    assert latent_cache_matches(
        lat_dir, "train", ids, vae_model="vae-x", resolution=256, scaling_factor=0.18215
    )
    with pytest.raises(ValueError):
        write_latent_cache_meta(
            lat_dir, "bad", ["x"], (1, 3, 8, 8),
            vae_model="vae-x", resolution=64, scaling_factor=1.0,
        )

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    emb = np.zeros((2, 4, 8), dtype=np.float16)
    mask = np.ones((2, 4), dtype=np.bool_)
    np.save(text_dir / "text_train.npy", emb)
    np.save(text_dir / "text_train_mask.npy", mask)
    tmeta = write_text_cache_meta(
        text_dir, "train", ids, emb.shape, text_model="t5", max_length=4, hidden_size=8
    )
    assert tmeta.exists()
    tc = TextCache(text_dir, "train")
    assert tc.ids == ids and tc.hidden_size == 8 and tc.max_length == 4
    assert text_cache_matches(
        text_dir, "train", ids, text_model="t5", max_length=4, hidden_size=8
    )
    with pytest.raises(ValueError):
        write_text_cache_meta(
            text_dir, "bad", ids, emb.shape, text_model="t5", max_length=4, hidden_size=9
        )


def test_build_epoch_indices_deterministic_and_drops_remainder():
    p1 = build_epoch_indices(10, 4, seed=42, epoch=0)
    p2 = build_epoch_indices(10, 4, seed=42, epoch=0)
    p3 = build_epoch_indices(10, 4, seed=42, epoch=1)
    assert len(p1) == 8
    assert torch.equal(p1, p2)
    assert not torch.equal(p1, p3)
    assert len(set(p1.tolist())) == 8
    assert all(0 <= i < 10 for i in p1.tolist())
