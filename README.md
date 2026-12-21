# diffuzer

a small research model that **draws scientific pictures, from scratch**.

you hand it a text prompt (and optionally a structured description of what's in the scene), it hands back a 512×512 image. under the hood it's a custom latent diffusion transformer trained with **rectified flow** — it learns to carry noise all the way to an image, one velocity step at a time.

the actual question this project asks: **does giving the model a structured "scene" — domain, objects, relationships — produce better scientific structure than plain text conditioning?** that's answered by a controlled ablation (text-only vs scene-conditioned), never assumed.

![v1 samples from the 30k-step run](docs/assets/v1-samples.jpg)

*v1 samples from the 30k-step Kaggle run — see [status](#status) for what we do and don't claim.*

## how it works

| piece | what it is |
|---|---|
| backbone | custom DiT — 14 blocks, hidden 640, 10 heads, ~139M params, 2D RoPE, adaLN-Zero |
| latents | 512² image → frozen SD VAE (8×) → 64×64×4 → 2×2 patches → 1024 tokens |
| conditioning | frozen T5 text + a trainable scene encoder over typed scene tokens; cross-attn in every block; 10% condition dropout → classifier-free guidance |
| objective | rectified flow: predict velocity v ≈ x₁ − x₀ along x_t = (1−t)·x₀ + t·x₁, MSE loss |
| sampling | Euler or Heun (2nd order), t=0 (noise) → t=1 (image), with CFG |

frozen VAE/T5 weights are downloaded on first use, never bundled, and never part of the checkpoint.

## quickstart

```bash
pip install -e ".[pretrained]"        # or: pip install -r requirements.txt

# 1. validate the dataset and cache latents + text embeddings
python scripts/prepare_dataset.py

# 2. train (auto-resumes; add --no-samples on small GPUs)
python scripts/train.py

# 3. generate images
python scripts/generate.py \
  --weights runs/diffuzer_v1/export/diffuzer_v1_ema.pt \
  --prompt "A scientific diagram of electromagnetic induction." \
  --out-dir generated --steps 30 --guidance-scale 4.0   # add --sampler heun for 2nd-order

# 4. fixed-prompt evaluation: 12 prompts × N seeds, scene-conditioned vs text-only
python scripts/evaluate.py --weights <ema.pt> --weights-text-only <text_only_ema.pt> --out-dir eval_output
```

the 15k-image dataset (manifest + images) already lives in `data/`. train the text-only ablation with:

```bash
python scripts/train.py --set model.use_scene=false --set training.output_dir=runs/text_only
```

everything is configurable via `configs/*.yaml` and `--set key=value` overrides; unknown keys are rejected.

## training on kaggle

use `notebooks/Diffuzer_Kaggle_Training.ipynb` top to bottom on **GPU T4 ×2** with Internet enabled:

1. it clones this repo (or uses attached Kaggle datasets), validates the manifest, and builds fp16 caches on GPU (minutes).
2. training runs 40k steps (~0.9 s/step on T4 ×2, DDP + fp16) with checkpointing every 500 steps. session limits are fine — `resume: auto` reproduces an uninterrupted run exactly.
3. finish with **Save Version → Save & Run All** (never an interactive session — idle Kaggle sessions get wiped), then download the export from the version's Output tab.

details and storage layout: [docs/engineering_report.md](docs/engineering_report.md).

## status

honest version:

**done & verified**

- full pipeline implemented and tested: 102 CPU tests + an end-to-end smoke test (train → checkpoint → resume → export → generate)
- a 30k-step run completed on Kaggle (fp16, ~7.5 h): final validation loss **0.459**, checkpoints + EMA export + evaluation artifacts downloaded (see `kaggle_output/` locally)
- 15k-record dataset validated with 0 errors, leakage-free splits, real licenses recorded
- CI runs the test suite + smoke test on every push

**not claimed**

- image quality or scientific accuracy — the 30k model is a baseline; the ablation decides whether scene conditioning helps
- anything GPU-specific beyond the Kaggle runs (no local CUDA here)

**in progress**

- the 40k-step schedule (now the default) and **v1.1 capacity expansion**: sparse MoE blocks + warm-starting from the 30k checkpoint, plus a KV-cached sampler. implemented and tested, training runs not done yet.

## repo tour

```
diffuzer/     the package: models, flow, data, training, inference, evaluation
configs/      model / training / dataset / kaggle yaml + eval prompts
scripts/      dataset → cache → train → generate → evaluate one-liners
tests/        102 pytest tests (CPU, tiny models, synthetic data)
notebooks/    the Kaggle training notebook
docs/         dataset format, engineering report, sample assets
data/         manifest + 15k images (tracked in git)
```

## tests

```bash
python -m pytest -q           # ~15 s, CPU only, no pretrained weights needed
python scripts/smoke_test.py  # end-to-end pipeline on synthetic data
```

deeper docs: [docs/dataset_format.md](docs/dataset_format.md) · [docs/engineering_report.md](docs/engineering_report.md)
