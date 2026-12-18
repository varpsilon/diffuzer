"""Evaluation metric utility tests and fixed prompt benchmark integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diffuzer.data.caching import LatentCache
from diffuzer.evaluation import (
    compute_image_metrics,
    diversity_score,
    memorization_metrics,
    per_image_clarity,
    per_image_contrast,
    save_contact_sheet,
    write_human_rating_template,
)
from diffuzer.models import Scene

from conftest import make_tiny_dataset


def test_image_metrics_behaviour():
    const = torch.zeros(2, 3, 32, 32)
    noise = torch.randn(4, 3, 32, 32)
    assert all(v == 0.0 for v in per_image_clarity(const))
    assert all(v == 0.0 for v in per_image_contrast(const))
    assert max(per_image_clarity(noise)) > 0.0
    assert max(per_image_contrast(noise)) > 0.0
    assert diversity_score(const) == 0.0
    assert diversity_score(noise) > 0.0
    # Metrics grouping
    imgs = torch.cat([const[:2], noise[:2]], dim=0)
    prompts = ["p1", "p2", "p3", "p4"]
    domains = ["physics", "physics", "biology", "biology"]
    m = compute_image_metrics(imgs, prompts, domains)
    assert m["num_images"] == 4
    assert set(m["by_domain"].keys()) == {"physics", "biology"}
    assert m["by_domain"]["physics"]["clarity_mean"] == 0.0
    assert m["by_domain"]["biology"]["clarity_mean"] > 0.0
    assert len(m["per_sample"]) == 4
    assert m["per_sample"][0]["domain"] == "physics"


def test_contact_sheet_and_rating_template(tmp_path):
    imgs = torch.randn(3, 3, 16, 16)
    p = save_contact_sheet(imgs, tmp_path / "sheet.png", cols=2)
    assert p.exists()
    with Image.open(p) as im:
        im.load()
        # 2 cols x 16 + padding, 2 rows x 16 + padding
        assert im.size == (2 * 16 + 3 * 4, 2 * 16 + 3 * 4)
    samples = [
        {"sample_id": "s1", "prompt_id": "physics_01", "domain": "physics", "image_path": "s1.png"}
    ]
    csv_path = write_human_rating_template(tmp_path / "ratings.csv", samples)
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "s1"
    assert rows[0]["structural_correctness_1_5"] == ""
    assert "scientific_consistency_1_5" in rows[0]


def test_memorization_metrics_identical_latents(tmp_path):
    root = make_tiny_dataset(tmp_path / "ds")
    cache = LatentCache(root["latent_dir"], "train")
    generated = np.stack([cache.get(cache.ids[i]) for i in range(4)], axis=0)
    m = memorization_metrics(
        generated, root["latent_dir"], split="train", subset_size=8, query_size=3, seed=1
    )
    assert m["available"] is True
    assert m["generated_to_train_mean_min_l2"] == 0.0
    assert m["generated_to_train_min_l2"] == 0.0
    assert m["ratio_gen_over_train"] == 0.0
    assert m["train_to_train_mean_min_l2"] > 0.0


def test_fixed_prompt_benchmark_file():
    path = Path("configs/eval_prompts.json")
    assert path.exists()
    entries = json.loads(path.read_text())
    assert len(entries) == 12
    expected_domains = {
        "physics",
        "mathematics",
        "biology",
        "chemistry",
        "engineering",
        "earth_space",
    }
    domains = [e["domain"] for e in entries]
    assert set(domains) == expected_domains
    assert all(domains.count(d) == 2 for d in expected_domains)
    for e in entries:
        assert e["id"] and e["prompt"] and e["style"]
        scene = Scene.model_validate(e["scene"])
        assert not scene.is_empty()
        assert scene.objects or scene.properties or scene.constraints
