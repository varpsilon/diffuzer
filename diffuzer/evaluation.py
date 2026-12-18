"""Automatic evaluation utilities + explicit human structural-rating protocol.

Generic image metrics (sharpness, contrast, diversity, optional CLIP similarity)
do NOT prove scientific structural correctness. This module reports them
honestly alongside a counterfactual scene-conditioning effect and a template
for explicit human structural ratings.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data.caching import LatentCache


def _luminance(images: torch.Tensor) -> torch.Tensor:
    # images: (B,3,H,W)
    weights = torch.tensor([0.299, 0.587, 0.114], device=images.device, dtype=images.dtype)
    return (images * weights[None, :, None, None]).sum(dim=1, keepdim=True)


def per_image_clarity(images: torch.Tensor) -> list[float]:
    """Mean absolute Laplacian response on luminance (sharpness proxy)."""
    lum = _luminance(images.float())
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=images.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(lum, kernel, padding=1)
    return lap.abs().flatten(1).mean(dim=1).tolist()


def per_image_contrast(images: torch.Tensor) -> list[float]:
    lum = _luminance(images.float())
    return lum.flatten(1).std(dim=1, unbiased=False).tolist()


def diversity_score(images: torch.Tensor, downsample: int = 16) -> float:
    """Mean pairwise L2 distance between downsampled normalized images."""
    if images.shape[0] < 2:
        return 0.0
    x = images.float().clamp(-1, 1)
    x = (x + 1.0) / 2.0
    x = F.adaptive_avg_pool2d(x, (downsample, downsample)).flatten(1)
    dists = torch.cdist(x, x, p=2)
    b = x.shape[0]
    off_diag = dists[
        torch.triu(torch.ones((b, b), dtype=torch.bool, device=dists.device), diagonal=1)
    ]
    return float(off_diag.mean().item())


def compute_image_metrics(
    images: torch.Tensor,
    prompts: list[str],
    domains: list[str],
) -> dict[str, Any]:
    """images: (B,3,H,W) in [-1,1]."""
    b = images.shape[0]
    if len(prompts) != b or len(domains) != b:
        raise ValueError("prompts/domains must match image batch size")
    clarity = per_image_clarity(images)
    contrast = per_image_contrast(images)
    per_sample = []
    for i in range(b):
        per_sample.append(
            {
                "index": i,
                "domain": domains[i],
                "prompt": prompts[i],
                "clarity": clarity[i],
                "contrast": contrast[i],
            }
        )
    by_domain: dict[str, Any] = {}
    for dom in sorted(set(domains)):
        idxs = [i for i in range(b) if domains[i] == dom]
        by_domain[dom] = {
            "count": len(idxs),
            "clarity_mean": float(np.mean([clarity[i] for i in idxs])),
            "contrast_mean": float(np.mean([contrast[i] for i in idxs])),
            "diversity": diversity_score(images[idxs]) if len(idxs) > 1 else 0.0,
        }
    return {
        "num_images": b,
        "clarity_mean": float(np.mean(clarity)),
        "contrast_mean": float(np.mean(contrast)),
        "diversity": diversity_score(images),
        "by_domain": by_domain,
        "per_sample": per_sample,
    }


def score_clip(
    prompts: list[str],
    images: torch.Tensor,
    *,
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Optional CLIP text-image similarity (generic alignment proxy only).

    Returns {"available": False, ...} if transformers/CLIP weights are not
    available. Never substitutes a fabricated score.
    """
    try:
        import torchvision  # noqa: F401
        from transformers import CLIPModel, CLIPProcessor  # type: ignore
    except Exception as e:  # pragma: no cover - optional dependency
        return {"available": False, "reason": f"CLIP dependencies unavailable: {e}"}
    try:
        model = CLIPModel.from_pretrained(model_name).to(device).eval()
        processor = CLIPProcessor.from_pretrained(model_name)
    except Exception as e:  # pragma: no cover - network/weights
        return {"available": False, "reason": f"CLIP model unavailable: {e}"}

    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            end = min(start + batch_size, len(prompts))
            batch_imgs = images[start:end].detach().cpu()
            pil_imgs = []
            for i in range(batch_imgs.shape[0]):
                arr = ((batch_imgs[i].clamp(-1, 1) + 1.0) * 127.5).round().byte()
                arr = arr.permute(1, 2, 0).numpy()
                pil_imgs.append(Image.fromarray(arr, mode="RGB"))
            inputs = processor(
                text=prompts[start:end],
                images=pil_imgs,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            img_feat = model.get_image_features(**{k: v for k, v in inputs.items() if k == "pixel_values"})
            txt_inputs = {k: v for k, v in inputs.items() if k != "pixel_values"}
            txt_feat = model.get_text_features(**txt_inputs)
            img_feat = F.normalize(img_feat.float(), dim=-1)
            txt_feat = F.normalize(txt_feat.float(), dim=-1)
            cos = (img_feat * txt_feat).sum(dim=-1).cpu().tolist()
            scores.extend([float(c) * 100.0 for c in cos])
    return {"available": True, "clip_score_mean": float(np.mean(scores)), "per_sample": scores}


def memorization_metrics(
    generated_latents: np.ndarray,
    cache_dir: str | Path,
    *,
    split: str = "train",
    subset_size: int = 500,
    query_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Nearest-neighbour latent distances of generations vs training latents.

    Reports generated->train mean minimum L2 distance and a train->train
    baseline (held-out subset querying the same reference subset excluding
    itself). High generated values relative to baseline suggest less direct
    memorization; this is a coarse latent-space check, not a guarantee.
    """
    cache = LatentCache(cache_dir, split)
    n = len(cache.ids)
    rng = np.random.default_rng(seed)
    ref_idx = rng.choice(n, size=min(subset_size, n), replace=False)
    ref = np.stack([cache.get(cache.ids[i]) for i in ref_idx], axis=0).reshape(len(ref_idx), -1)
    gen = np.asarray(generated_latents, dtype=np.float32).reshape(generated_latents.shape[0], -1)
    if gen.shape[0] == 0:
        return {"available": False, "reason": "no generated latents"}

    def min_l2(query: np.ndarray, ref: np.ndarray, chunk: int = 16) -> np.ndarray:
        out = np.empty(query.shape[0], dtype=np.float32)
        for i in range(0, query.shape[0], chunk):
            q = query[i : i + chunk]
            d = np.linalg.norm(q[:, None, :] - ref[None, :, :], axis=-1)
            out[i : i + chunk] = d.min(axis=1)
        return out

    gen_min = min_l2(gen, ref)
    q_n = min(query_size, len(ref_idx))
    query_idx = ref_idx[:q_n]
    query = np.stack([cache.get(cache.ids[i]) for i in query_idx], axis=0).reshape(q_n, -1)
    # Exclude exact self matches for the train-to-train baseline.
    train_min = []
    for i in range(q_n):
        d = np.linalg.norm(ref - query[i][None, :], axis=1)
        d[i] = np.inf
        train_min.append(float(d.min()))
    train_min_arr = np.array(train_min)
    result = {
        "available": True,
        "generated_to_train_mean_min_l2": float(gen_min.mean()),
        "generated_to_train_min_l2": float(gen_min.min()),
        "train_to_train_mean_min_l2": float(train_min_arr.mean()),
        "ratio_gen_over_train": float(gen_min.mean() / max(float(train_min_arr.mean()), 1e-8)),
        "reference_subset_size": int(len(ref_idx)),
        "query_size": int(q_n),
    }
    return result


def save_contact_sheet(
    images: torch.Tensor,
    path: str | Path,
    *,
    cols: int = 4,
    padding: int = 4,
) -> Path:
    """Save a simple grid of images for visual inspection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = []
    for i in range(images.shape[0]):
        x = images[i].detach().float().cpu().clamp(-1, 1)
        x = ((x + 1.0) * 127.5).round().byte().permute(1, 2, 0).numpy()
        arrs.append(x)
    if not arrs:
        raise ValueError("No images to save")
    h, w, _ = arrs[0].shape
    rows = (len(arrs) + cols - 1) // cols
    canvas = Image.new(
        "RGB",
        (cols * w + (cols + 1) * padding, rows * h + (rows + 1) * padding),
        (255, 255, 255),
    )
    for i, arr in enumerate(arrs):
        r, c = divmod(i, cols)
        canvas.paste(
            Image.fromarray(arr, mode="RGB"),
            (padding + c * (w + padding), padding + r * (h + padding)),
        )
    canvas.save(path)
    return path


def write_human_rating_template(path: str | Path, samples: list[dict[str, Any]]) -> Path:
    """Create a CSV template for explicit human structural evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "prompt_id",
        "domain",
        "image_path",
        "visual_clarity_1_5",
        "prompt_alignment_1_5",
        "structural_correctness_1_5",
        "scientific_consistency_1_5",
        "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in samples:
            writer.writerow(
                {
                    "sample_id": s.get("sample_id", ""),
                    "prompt_id": s.get("prompt_id", ""),
                    "domain": s.get("domain", ""),
                    "image_path": s.get("image_path", ""),
                    "visual_clarity_1_5": "",
                    "prompt_alignment_1_5": "",
                    "structural_correctness_1_5": "",
                    "scientific_consistency_1_5": "",
                    "notes": "",
                }
            )
    return path
