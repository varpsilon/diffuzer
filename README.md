# Diffuzer v1

Diffuzer is a scientific image-generation research model built as a **custom latent diffusion transformer trained from scratch** with a **Rectified Flow velocity objective** and **structured scientific scene conditioning**.

The research hypothesis is that structured scientific scene conditioning improves structural accuracy and consistency compared with ordinary text conditioning alone. This hypothesis is **evaluated by a controlled ablation, not assumed proven**.

The first deliverable is a functioning, tested research system — not a commercially competitive image generator.

---

## 1. What is implemented

| Component | Implementation |
|---|---|
| Backbone | Custom Latent Diffusion Transformer (`diffuzer/models/dit.py`) with 12 blocks, hidden 512, 8 heads, head dim 64, MLP ratio 4, RMSNorm, GELU, 2D RoPE |
| Latent interface | 256×256×3 → frozen pretrained VAE (8× compression, 4 channels) → 32×32×4; explicit VAE scaling/shift handling |
| Text conditioning | Frozen T5-Base-compatible encoder, 768-dim, max length 128, padding masks, cached embeddings |
| Scene conditioning | Custom trainable 2-block transformer `SceneEncoder` over typed scientific scene tokens; pydantic schema; numeric Fourier features; hashed extensible vocabulary |
| Conditioning mechanism | Cross-attention in every DiT block on concatenated text + scene tokens with token-type embeddings and key-padding masks; learned null token for classifier-free guidance; 10% condition dropout during training |
| Objective | Rectified Flow: x_t = (1−t)x₀ + t x₁, target velocity v = x₁ − x₀, velocity MSE loss |
| Sampler | Euler integration of velocity from t=0 (noise) to t=1 (data), with classifier-free guidance |
| Training | Auto hardware detection, BF16/FP16/FP32 selection, gradient accumulation, gradient checkpointing, AdamW + warmup/cosine LR, grad clipping, EMA, validation, periodic full checkpoints with checksums, exact resume |
| Data | Manifest JSONL schema, validation (schema/images/duplicates/licenses/splits/domain balance/missing scenes), group-aware reproducible splits, float16 memory-mapped latent and text caches |
| Inference | Shared architecture/conditioning/VAE-scaling path, fixed seeds, step/guidance controls, PNG + metadata export |
| Evaluation | 12 fixed prompts across 6 domains, generic image metrics, optional CLIP proxy, counterfactual scene-effect measure, latent memorization probe, contact sheets, human structural-rating templates, text-only vs scene-conditioned comparison |
| Kaggle | End-to-end `notebooks/Diffuzer_Kaggle_Training.ipynb`, `/kaggle/input` vs `/kaggle/working` storage separation |
| Tests | 60 automated pytest tests on CPU with tiny models and synthetic data/test doubles |

---

## 2. Architecture (locked baseline)

```
RGB image 256×256×3
        │ frozen VAE (8× spatial compression, scaling from config)
        ▼
latent x₁: 32×32×4
        │ patchify 2×2                 ┌── T5 text (frozen, 768-d, len 128) ── Linear 768→512
        ▼                              ├── structured scene ── SceneEncoder (2 blocks, 512-d, trainable)
256 tokens × 512                      ▼
        │                    conditioning tokens (text + scene) with mask
        ▼                              │
12 × TransformerBlock <──────── cross-attention + adaLN-Zero time modulation
  RMSNorm → self-attn (2D RoPE) → cross-attn (text+scene) → MLP
        │
        ▼
RMSNorm → Linear 512→16 → unpatchify 2×2×4
        ▼
predicted velocity v̂: 32×32×4  (same shape as x_t)
```

- **VAE**: `stabilityai/sd-vae-ft-mse` by default. `VAEInterface` reads `latent_channels` and `scaling_factor` (and optional `shift_factor`) from the loaded config rather than assuming them. Encode multiplies by `scaling_factor`; decode divides by it. The VAE is frozen and never part of the Diffuzer checkpoint.
- **Text**: `google-t5/t5-base` by default, frozen, 768-dim, padded/truncated to 128 tokens with an attention mask. The DiT projects 768→512. Embeddings are cached to disk as float16 memmaps.
- **Scene encoder**: 2 transformer blocks, 512 hidden, 8 heads, trainable. Input is a deterministic token sequence produced from the typed `Scene` schema by `scene_to_tokens` / `collate_scene_tokens`: domain, style, objects, object types, properties, relationships, spatial relations, geometry, constraints. Token values map into a fixed hashed vocabulary (blake2b, 2048 entries) so new terms remain representable without a closed ontology; numeric values use log-compressed Fourier features. Missing scene metadata becomes an explicit `[EMPTY]` scene token, never invented content.
- **Conditioning integration**: text tokens are projected to 512 and concatenated with scene embeddings; learned token-type embeddings distinguish the two; cross-attention uses a boolean key-padding mask; padded tokens cannot affect outputs. During training, 10% of examples replace the entire condition with one learned null token for classifier-free guidance. Config flag `use_scene: false` builds a text-only model (Model A) for the ablation.
- **2D RoPE**: each attention head is split into height and width halves (each 32 dims), rotated independently by grid row/column positions; norm-preserving and relative-position dependent.

### Parameter breakdown (default `configs/model.yaml`)

| Component | Parameters |
|---|---:|
| Patch embedding | 8,704 |
| Time embedder (sinusoidal + MLP) | 394,240 |
| 12 DiT blocks (5,778,432 each) | 69,341,184 |
| Final norm + velocity head | 8,720 |
| Conditioning (text projection, type emb, null token, norm) | 395,776 |
| Scene encoder (2 blocks + token/kinds/value/numeric/position embeddings) | 7,442,432 |
| **Total trainable** | **77,591,056 (77.59M)** |
| **Frozen (in Diffuzer model)** | **0** |
| Text-only ablation (`use_scene: false`) | 70,148,624 (70.15M) |

External frozen pretrained VAE and T5 weights are **not** part of the checkpoint and are not counted above. They are loaded separately at caching/inference time and all their parameters are frozen (`requires_grad=False`).

---

## 3. Rectified Flow mathematics

Let `x₀ ~ N(0, I)` be the noise latent, `x₁` the real (scaled VAE) image latent, and `t ~ U(0, 1)` (configurable `logit_normal` is also implemented):

```
x_t = (1 - t) x₀ + t x₁
v_target = x₁ - x₀ = d x_t / d t
v̂ = v_θ(x_t, t, c)
L = E[ ||v̂ - v_target||₂² ]          (computed in float32 for stability)
```

The target and prediction have identical shape `(B, 4, 32, 32)`, verified in tests. The sampler integrates forward in time:

```
x_{t+dt} = x_t + dt · v_guided(x_t, t),   t: 0 → 1,   dt = 1/N > 0
v_guided = v_uncond + s · (v_cond - v_uncond)
```

Direction and sign are tested against analytic constant/linear fields. Default sampling: Euler, 30 steps, guidance 3.5–5.0 (config default 4.0), EMA weights.

---

## 4. Repository layout

```
configs/            model.yaml, training.yaml, dataset.yaml, kaggle.yaml, eval_prompts.json
diffuzer/
  config.py         typed pydantic config + YAML/CLI overrides
  models/           attention, embeddings (patch/RMSNorm/2D RoPE), time_embedding,
                    transformer_block, scene_encoder (schema+tokenizer+encoder),
                    conditioning, dit, diffuzer
  vae/interface.py  frozen pretrained VAE wrapper (explicit scaling checks)
  text/encoder.py   frozen T5-Base encoder wrapper
  flow/             rectified_flow, loss, sampler (Euler + CFG)
  data/             manifest schema, preprocessing, validation/splits,
                    latent/text caches, ManifestDataset
  training/         optimizer/scheduler, EMA, checkpoint, validation,
                    distributed helpers, trainer
  inference/        generate.py (DiffuzerGenerator)
  evaluation.py     generic metrics, optional CLIP, memorization, rating template
  utils/            hardware detection, logging, reproducibility, parameter counts
  testing/fakes.py  clearly marked TEST DOUBLES (never production weights)
scripts/            download_wikimedia_dataset, validate_dataset, prepare_dataset,
                    cache_latents, cache_text, train, generate, evaluate, smoke_test
tests/              60 automated tests (pytest)
notebooks/Diffuzer_Kaggle_Training.ipynb
docs/               dataset_format.md, engineering_report.md
```

---

## 5. Dependencies and pretrained weights

`requirements.txt`: `torch>=2.1`, `numpy`, `Pillow`, `PyYAML`, `pydantic>=2`, `tqdm`, plus `diffusers>=0.27`, `transformers>=4.40`, `sentencepiece`, `safetensors` for the pretrained VAE/T5, and `pytest`.

- Pretrained weights are **not bundled**. `stabilityai/sd-vae-ft-mse` and `google-t5/t5-base` are downloaded by `diffusers`/`transformers` on first caching/inference (internet or local model directories required).
- On Kaggle, keep the preinstalled CUDA PyTorch; the notebook installs only missing packages.
- Unit tests do **not** need diffusers/transformers, the 15k dataset, or a GPU; they use synthetic tensors and clearly labelled test-double encoders with matching interfaces/shapes.

---

## 6. Dataset format and validation

Manifest is JSONL (one record per line). Full schema, scene schema, cache layout and validation details are in [`docs/dataset_format.md`](docs/dataset_format.md).

Minimal example record:

```json
{
  "id": "physics_000001",
  "image": "images/physics_000001.png",
  "caption": "A scientific illustration of electromagnetic induction.",
  "domain": "physics",
  "style": "educational_diagram",
  "scene": {
    "objects": [{"id": "m", "type": "magnet", "properties": [{"name": "strength", "value": 2.0, "unit": "T"}]}],
    "relationships": [{"subject": "m", "predicate": "moves_through", "object": "coil"}],
    "properties": []
  },
  "source_id": "source_identifier",
  "license": "CC-BY-4.0",
  "width": 512,
  "height": 512,
  "split": "train"
}
```

Target domain distribution (targets, not fabricated contents): physics 3000, mathematics 2500, biology 3000, chemistry 2500, engineering 2000, earth_space 2000 (total 15,000). Smaller datasets work.

**Dataset currently in this workspace:** `data/manifest.jsonl` is the full 15,000-record manifest and `data/images/` holds all 15,000 images (575 MB) across the six domains. Splits are already assigned (13,500 train / 750 val / 750 test) with no source or image leakage; `validation_report.json` records 0 errors and 6,460 warnings (6,260 low-resolution thumbnails, 200 near-duplicate pairs). Scene metadata in this dataset is minimal: every record has verified `domain` + `style` only (no object-level annotations), so the ablation on this dataset tests domain/style scene conditioning vs text-only conditioning. `data/_precache/` contains an older ad-hoc partial cache (not in the `LatentCache`/`TextCache` format) and is not used by any script. Caches are generated by the cache scripts below (on Kaggle this takes minutes on GPU).

Validation and split assignment:

```bash
python scripts/validate_dataset.py --manifest data/manifest.jsonl --report report.json
python scripts/validate_dataset.py --manifest raw.jsonl --assign-splits --output data/manifest.jsonl
```

Checks: JSON/schema, missing/empty captions, missing licenses (placeholder licenses warned), image existence/readability/corruption, actual dimensions vs metadata, low resolution warnings, duplicate IDs, exact SHA-256 duplicates, dHash near-duplicates (16-bit band bucketing + Hamming threshold), source/image split leakage, domain distribution vs targets, missing/incomplete scene metadata reports. Problems are reported, never silently repaired or invented.

---

## 7. Local workflow

Run commands from the repository root (scripts add the project root to `sys.path`).

```bash
# 1. Validate / assign splits
python scripts/validate_dataset.py --manifest data/manifest.jsonl --assign-splits --output data/manifest.jsonl
python scripts/validate_dataset.py --manifest data/manifest.jsonl --report validation_report.json

# 2. Cache frozen VAE latents and T5 text embeddings (train + val)
python scripts/cache_latents.py --dataset-config configs/dataset.yaml --splits train,val
python scripts/cache_text.py    --dataset-config configs/dataset.yaml --splits train,val
# Or run validate + latents + text + dataset verification in one command:
# python scripts/prepare_dataset.py --threads 4 --latent-batch-size 2

# 3. Train (configs/model.yaml + training.yaml + dataset.yaml)
python scripts/train.py --no-samples
# with periodic sample generation (requires VAE/T5 weights):
python scripts/train.py

# 4. Resume an interrupted run (or use training.resume: auto / --set training.resume=auto)
python scripts/train.py --set training.resume=auto

# 5. Generate images from exported weights or a full checkpoint
python scripts/generate.py \
  --weights runs/diffuzer_v1/export/diffuzer_v1_ema.pt \
  --prompts-file configs/eval_prompts.json \
  --out-dir generated --seeds 0 --steps 30 --guidance-scale 4.0

# 6. Fixed-prompt evaluation and text-only vs scene-conditioned comparison
python scripts/evaluate.py \
  --weights runs/diffuzer_v1/export/diffuzer_v1_ema.pt \
  --weights-text-only runs/diffuzer_v1_text_only/export/diffuzer_v1_ema.pt \
  --out-dir eval_output --seeds 0,1,2,3 --steps 30 --guidance-scale 4.0
```

Text-only ablation training (Model A):

```bash
python scripts/train.py --set model.use_scene=false --set training.output_dir=runs/diffuzer_v1_text_only
```

All overrides use dotted `key=value` with `--set`; YAML overlays use `--overlay`. Config validation rejects unknown keys and invalid dimensions/batch settings.

Caching is resumable and memory-bounded: both scripts stream rows into
`.partial.npy` memory maps, checkpoint progress in `.partial.json` after every
batch (with a model/ID fingerprint), and atomically rename to the final `.npy`
plus ids/metadata once complete. Interrupted runs resume automatically; reruns
skip caches whose model, shape, and ordered ID list match. `cache_text.py` uses
dynamic per-batch padding by default (valid-token embeddings match full
`max_length` padding; padded positions are zero and masked) and also supports
`--padding static`. Both scripts accept `--threads`, `--batch-size`, `--limit`,
and `--overwrite`.

### Session limits and resume semantics

- `training.max_steps` defines the LR schedule horizon and must stay consistent across resumes.
- `--stop-at-step N` stops early (e.g. Kaggle session limit) **without changing the schedule horizon**, so resuming with `resume: auto` reproduces uninterrupted training (tested exactly on CPU).
- A full checkpoint contains model, EMA, optimizer, scheduler, scaler (when used), step, config, RNG states, metadata, plus a `.sha256` sidecar. `latest.pt` is an independent copy; if it is corrupted, resume resolution falls back to the newest valid periodic checkpoint. Architecture mismatch on resume raises an error before loading state.
- `export/diffuzer_v1_ema.pt` is model-only weights for inference (`load_weights` also accepts full checkpoints and prefers EMA).

---

## 8. Kaggle instructions

Use `notebooks/Diffuzer_Kaggle_Training.ipynb` top to bottom:

### One-time local preparation: build the two upload folders

```bash
python scripts/build_kaggle_uploads.py          # builds kaggle_upload/code and kaggle_upload/dataset
# optional: python scripts/build_kaggle_uploads.py --zip   -> also creates .zip archives
```

- `kaggle_upload/code` is the repository (configs, package, scripts, notebook, tests, docs).
- `kaggle_upload/dataset` is `manifest.jsonl` + `images/` with the exact relative paths the manifest expects (images are hardlinked locally, so no extra disk space is used).

### On Kaggle

**Fast path (GitHub repo `https://github.com/varpsilon/hazard`):** the repo contains the full project plus `data/manifest.jsonl` and `data/images/` (15,000 images, ~600 MB). On Kaggle, create a notebook from that repo (or import `notebooks/Diffuzer_Kaggle_Training.ipynb` directly from GitHub), select **GPU T4 x2**, enable Internet, and run top to bottom. If project files are not already present, the first configuration cell clones the public repo once into `/kaggle/working/hazard` and auto-detects the bundled `data/` dataset. No separate Kaggle dataset inputs are required on this path.

**Alternative (attached Kaggle datasets):**

1. Upload `kaggle_upload/code` as a Kaggle Dataset (e.g. `diffuzer-code`) and `kaggle_upload/dataset` as another (e.g. `diffuzer-dataset`).
2. Open `notebooks/Diffuzer_Kaggle_Training.ipynb`, set *Accelerator → GPU* (T4 x2 on the default option) and enable *Internet* for pretrained VAE/T5 download (or attach local model dirs).
3. Attach both Kaggle datasets to the notebook. Section 2 auto-detects them under `/kaggle/input`; `PROJECT_OVERRIDE` / `DATASET_OVERRIDE` are only needed for unusual names.
4. Run cells sequentially: hardware inspection → dependency check → manifest resolution/splits → validation → GPU caching (train/val only, float16 ≈ 3 GB text + 0.12 GB latents) → cache verification → training → checkpoint inspection → generation → evaluation/ablation → export.

The Kaggle overlay (`configs/kaggle.yaml`) sets `resume: auto` and `keep_last_checkpoints: 2`, so caches (~3 GB) plus latest/best/periodic checkpoints (~5 GB) fit comfortably in the 20 GB `/kaggle/working` limit. The default schedule is a single smooth **30,000 optimizer steps** (16 images/step, full cosine horizon) in one run; checkpoints every 500 steps provide interruption safety without changing the schedule. Expect roughly 7.5–8 hours on T4 x2 including caching/sampling/evaluation, safely under the 12-hour session limit. Use `STOP_AT_STEP` only if a session limit forces an early pause; resuming is exact and keeps the same 30,000-step LR horizon.

Storage strategy:

| Location | Use |
|---|---|
| `/kaggle/input/...` | Read-only attached code/dataset/pretrained models |
| `/kaggle/working/diffuzer_v1` | Manifests, checkpoints, logs, samples, exports, evaluation |
| `/kaggle/working/cache` | float16 latent and text caches |
| `/kaggle/temp` / `/tmp` | Temporary only — never relied on for persistence |

**Persist long runs with `Save Version → Save & Run All` (Commit), not an interactive session.** An interactive Kaggle session stops after ~20 idle minutes and `/kaggle/working` can be wiped on reload/expiry; anything not downloaded or committed as a Notebook version is lost. `Save & Run All` runs the notebook top-to-bottom in its own background session (12-hour limit) and saves its `/kaggle/working` output with the version when it finishes, even if the browser is closed. Before committing: remove extra/experiment cells, set **GPU T4 x2**, enable **Internet**, and set **Settings → Persistence → Files only** (or Variables & Files) as extra protection. After completion, download `diffuzer_v1/export/diffuzer_v1_ema.pt` and checkpoints from the version Output tab. On Kaggle's default **GPU T4 x2** accelerator the training and ablation cells launch `torchrun --standalone --nproc_per_node=2` so both GPUs run DDP (FP16 + GradScaler on T4, BF16 on Ampere+); single-GPU accelerators run one process. Per-rank RNG states are gathered into checkpoints so each rank resumes its own stream, and validation/sampling/exports are rank-0 only. DDP lifecycle (sharding, 2-rank CPU-gloo train→resume→export→main-only sampling) is tested; real CUDA/NCCL multi-GPU hardware execution is not available locally.

---

## 9. Tests and verification status

Run:

```bash
python -m pytest -q
python scripts/smoke_test.py --keep
```

Tested in this development environment (Python 3.14, PyTorch 2.15.0+cpu, CPU only, `diffusers` 0.43 and `transformers` 5.27 installed with cached `sd-vae-ft-mse` / `t5-base` weights):

- **82 tests passed** (`python3 -m pytest -q -o addopts=''`) covering architecture dimensions/parameter count, patch/unpatchify, RMSNorm, 2D RoPE, attention masking, scene schema/tokenizer/encoder, conditioning/dropout, Rectified Flow math/loss/time/Euler/CFG, dataset validation/duplicates/splits/caches/dataset, EMA, optimizer/scheduler, gradient clipping, gradient checkpointing equivalence, CPU bf16 autocast, gradient accumulation/step counting, checkpoint save/load/tamper detection/pruning/export, exact checkpoint resume reproducibility, per-rank RNG capture/restore, static-graph DDP all-parameter gradients, 2-rank CPU-gloo DDP train/resume/export/main-only sampling integration, text-only path, inference determinism/steps/guidance/scene effect/save/load, and script prompt-file parsing.
- **CPU smoke test passed**: tiny real Diffuzer model trained 3 optimizer steps on synthetic data with test-double VAE/T5, checkpoint verified, resumed to step 6, weights exported, inference generated 256×256 PNGs with metadata.
- **Real-encoder path executed on CPU**: `VAEInterface` and `T5TextEncoder` loaded `stabilityai/sd-vae-ft-mse` and `google-t5/t5-base`, produced 32×32×4 latents and 128×768 embeddings with float16 caches, and a 4-image subset was cached, trained for one step with the real 77.59M model, exported, and generated with the real VAE/T5.
- **Notebook** JSON is valid and every code cell compiles; `scripts/build_kaggle_uploads.py` builds the two upload folders.

**Not executed / not validated here (be explicit):**

- No CUDA GPU was available (`torch.cuda.is_available() == False`); GPU BF16/FP16 autocast, GradScaler, FlashAttention/SDPA CUDA backends, VRAM behavior, and real-hardware training were **not** run. Hardware/precision selection logic was exercised only in CPU mode.
- Caches for the full 15,000-record dataset were not built locally (CPU-only); the Kaggle notebook builds them on GPU.
- No full training run was executed and no image-quality or ablation results are claimed; the 15,000-record dataset and `validation_report.json` are real and validation passes with 0 errors.
- The Kaggle notebook was **not executed on Kaggle**.
- CUDA/NCCL multi-GPU execution on a real T4 x2 (or any GPU), CLIP scoring (needs transformers+torchvision+weights), and periodic sample generation in `train.py` with real pretrained VAE/T5 were not executed. DDP was validated on a 2-process CPU-gloo subprocess integration test, not on GPU hardware.
- No claim is made about achieved image quality after 30,000 steps or whether structured conditioning improves structural accuracy — that is the purpose of the controlled ablation.

---

## 10. Known limitations

- Uniform time sampling and standard Euler integration are simple baselines; no minibatch optimal-transport coupling or second-order sampler is implemented.
- The scene tokenizer is a compact extensible schema with hashed value vocabulary (collisions possible) and a 96-token truncation limit; it is not a full scientific ontology.
- Condition dropout drops the whole condition (text+scene together) for CFG; there is no separate scene-only dropout or dedicated scene guidance scale.
- Missing scene metadata is represented by an explicit empty-scene token; a model trained with scene metadata may still behave differently for empty scenes vs scene dropout.
- **Scene metadata is minimal on the bundled dataset:** all 15,000 records carry only `domain` + `style` (no objects/relationships/spatial/geometry/constraints), because the Wikimedia source does not provide structured annotations and none were fabricated. On this dataset the scene encoder sees domain/style tokens only; the ablation therefore tests domain/style conditioning vs text-only, not object-level structural conditioning.
- Text cache stores T5 last hidden states as float16 (~3 GB for 15k×128×768), read via memory mapping; both cache scripts stream to `.partial.npy` memory maps, checkpoint progress every batch, and resume after interruption.
- Checkpoints are large (full state ≈ 1.2 GB; final weights export is much smaller). Loading trusted local checkpoints uses `torch.load(..., weights_only=False)`; do not load untrusted checkpoint files.
- Validation loss is computed in scaled latent space with fixed noise/time seeds; it is a training signal, not a scientific correctness metric.
- Automatic evaluation metrics are generic proxies; explicit human structural ratings or an external domain checker are required for scientific claims. CLIP is optional and not used by default.
- `scripts/train.py` periodic sampling loads frozen VAE/T5 onto the training device; on very small GPUs disable it with `--no-samples` and sample separately.
- DDP is wired for Kaggle T4 x2 via `torchrun` (and tested end-to-end on 2-process CPU-gloo), but real CUDA/NCCL multi-GPU execution has not been hardware-verified here; do a short `STOP_AT_STEP=10` smoke run on Kaggle first.
