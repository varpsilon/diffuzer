# Diffuzer v1 — Engineering Report

> **Note:** this document is the original implementation/verification report from the
> initial build session (CPU-only, dataset not yet downloaded). For the current
> workspace status (15,000-image dataset + images present, **82 tests**, real
> `sd-vae-ft-mse`/`t5-base` encoder paths verified on CPU, 2-rank CPU-gloo DDP
> integration + T4 x2 torchrun notebook launch, Kaggle upload builder) see
> `README.md` sections 6, 8, 9 and 10. CUDA/NCCL hardware execution remains
> unverified locally.

Date of implementation/verification: current session.
Environment used for verification: CPU-only Linux, Python 3.14.4, PyTorch 2.15.0+cpu,
8 CPU cores, ~2.5 GB free RAM, no CUDA device, no `diffusers`/`transformers`
installed, no pretrained weights downloaded. All code, tests, and artifacts were
executed in this environment except where explicitly marked **not executed**.

---

## 1. Design review and corrections made before/while implementing

| Topic | Decision / issue found | Resolution |
|---|---|---|
| T5 → DiT dimension compatibility | T5-Base outputs 768-d token states; DiT hidden is 512 | Explicit `text_proj: Linear(768→512)` + RMSNorm in `ConditioningModule`; runtime check of encoder hidden size against `model.text_dim` |
| Scene encoder output dimension | Scene encoder hidden 512 matches DiT cross-attention dim by default but must stay safe if hidden differs | Optional output projection in `SceneEncoder`; default identical (no extra params) |
| Conditioning mechanism | Cross-attention every block vs feature injection | Cross-attention in all 12 blocks (adds ~12.6M params); keeps DiT backbone standard and fits 50–80M target; explicit key-padding masks; learned null token for CFG |
| 2D RoPE correctness | Head dim 64 split into height/width halves; naive rotate-half across the full head would mix axes | `rotate_half_per_axis` rotates within each 32-d axis half (16 pairs per axis); norm preservation and relative-position invariance tested |
| VAE scaling convention | Diffusers VAE scaling must not be assumed | `VAEInterface` reads `latent_channels`, `scaling_factor`, optional `shift_factor` from config; verifies 4 channels and 8× spatial shape; explicit encode/decode scaling; raises if scaling factor missing |
| Unpatchify ordering | Conv2d kernel flatten order is `(C, p, p)`; wrong ordering breaks exact inversion | `unpatchify` reshapes tokens `(B, grid, grid, C, p, p)` and permutes to `(B, C, H, W)`; verified against manual patch extraction |
| Parameter count target | Need 50–80M with locked hidden 512 / depth 12 / heads 8 | Measured 77,591,056 trainable params (grounded in actual per-block formula test), within target |
| time conditioning | Noise-size scale and t∈[0,1] | Sinusoidal features use `t*1000` then 2-layer GELU MLP; adaLN-Zero modulation zero-initialized so blocks start as identity residual |
| Attention all-masked rows | SDPA softmax on all-false mask would NaN; zeroing pre-projection output leaves bias | Zero outputs (after `out_proj`, including bias) for rows with no valid keys; tested |
| Condition dropout semantics | Dropping tokens individually leaves variable sequences | Drop row-wise to a single learned null-token position with mask `[True, False, …]`; tested equivalence to unconditional pass |
| Resume determinism | DataLoader iterator creation consumes global torch RNG, causing resumed step fluctuations; validation loader must not perturb training RNG | Dedicated `torch.Generator` per train epoch/val loader; local generator for validation flow noise; exact resume test passes |
| Scheduler horizon vs interruption | Lowering `max_steps` to simulate interruption changes the LR cosine horizon and breaks schedule equivalence on resume | Config `max_steps` is always the schedule horizon; added `Trainer.train(stop_at_step=...)` / `scripts/train.py --stop-at-step` for session limits without changing the horizon |
| Checkpoint `latest.pt` integrity | Hardlinking `latest.pt` to step file meant corruption of one corrupted both | Independent copy for `latest.pt`/`best.pt`; resolver skips corrupted latest and falls back to newest valid periodic checkpoint |
| Group-aware split fallback | Moving a single record to fill empty val/test broke source grouping | Groups stored as units; fallback moves one whole group; validated by test + synthetic manifest validation |
| Scene tokenizer extensibility | Fixed closed vocabulary would reject new scientific terms | Deterministic blake2b hashing into fixed vocab with reserved special ids; numeric Fourier features; collisions documented |
| Checkpoint file safety | `torch.load(weights_only=False)` needed for RNG state, fails on untrusted input | Only load trusted local checkpoints; `.sha256` sidecar verification before load; architecture config checked before state load |

---

## 2. Final measured results

| Item | Actual result |
|---|---|
| Total model parameters (default config) | **77,591,056 (77.59M)** |
| Trainable parameters | **77,591,056** |
| Frozen parameters (inside Diffuzer model) | **0** (frozen pretrained VAE/T5 are external, not included in checkpoint) |
| Parameters by component | patch embed 8,704; time embedder 394,240; 12 DiT blocks 69,341,184 (5,778,432 each); final norm + head 8,720; conditioning 395,776; scene encoder 7,442,432 |
| Text-only ablation model parameters | **70,148,624 (70.15M)** (`use_scene: false`) |
| Transformer blocks | **12** |
| Attention heads | **8** (head dim 64) |
| Hidden dimension | **512** |
| MLP ratio / activation / norm | 4.0 / GELU / RMSNorm |
| Input resolution | **256×256** |
| Latent dimensions | **32×32×4**, patch 2×2 → 16×16 grid → **256 tokens** (verified programmatically with 8×-compression test-double VAE and patch/unpatchify tests; real pretrained VAE not downloaded) |
| Text conditioning | T5-Base-compatible interface 768-d, max len 128, masks; projection 768→512; cached float16 memmap; real T5 weights not downloaded |
| Scene encoder | 2 transformer blocks, 512 hidden, 8 heads, trainable; typed schema + deterministic tokenizer + numeric Fourier features |
| Effective batch size | **16 configured** (micro-batch 2 × gradient accumulation 8); tested with effective batch 4 / micro 2 in unit/smoke tests |
| GPU tested | **None** — CUDA unavailable (`torch 2.15.0+cpu`); hardware detection + precision selection executed on CPU only; GPU BF16/FP16+GradScaler path implemented but not run on hardware |
| Training smoke test | **PASSED** on CPU with tiny 285,520-parameter Diffuzer, synthetic 12-image dataset, test-double VAE/T5: 3 optimizer steps, checkpoint saved/verified, resumed from latest to step 6, EMA updated, validation logged, samples generated |
| Checkpoint recovery | **PASSED**: unit test proves 2-step checkpoint resume reproduces uninterrupted 4-step run (model/EMA weights, optimizer moments/step, scheduler state) on CPU; tamper detection, fallback resolution, pruning and weight export tested; smoke resume also passed |
| Inference smoke test | **PASSED** with test-double VAE/T5: exported EMA weights loaded, Euler sampling with CFG, deterministic seeds, decoded to 256×256 RGB PNG, `generation_meta.json` written; real VAE/T5 inference not executed |
| Unit tests | **82 passed** (current workspace; see README section 9) |
| Dataset validation CLI | Executed on synthetic 12-image manifest (0 errors, 0 warnings after split fix); 15,000-image dataset not present and not fabricated |
| Kaggle notebook | JSON schema validated and every code cell compiled; **not executed on Kaggle** |
| Real dataset training / benchmark scores | **Not produced** — dataset and GPU unavailable; no fabricated results |

### Unit test breakdown

| File | Tests |
|---|---:|
| `tests/test_model_shapes.py` | 12 |
| `tests/test_scene_encoder.py` | 5 |
| `tests/test_flow.py` | 8 |
| `tests/test_training_step.py` | 11 |
| `tests/test_checkpoint.py` | 5 |
| `tests/test_inference.py` | 6 |
| `tests/test_dataset.py` | 7 |
| `tests/test_evaluation.py` | 4 |
| **Total** | **58** |

Test coverage includes: locked config dimensions; VAE scaling/8× compression with
test double; patch embedding + unpatchify; RMSNorm; 2D RoPE norm/relative
position; attention head split, masking and all-masked rows; parameter count and
per-block formula; scene schema validation; tokenizer empty/truncation/kinds;
scene encoder shape/padding invariance/numeric effect; conditioning masks/dropout;
full-model padded-token invariance and missing-scene equivalence; CFG equals null
under full dropout; Rectified Flow interpolation/target/loss/shapes/time; time
embedding; Euler direction/exactness/validation; CFG formula; EMA math; scheduler
warmup/cosine; gradient clipping; gradient checkpointing gradient equivalence;
CPU bf16 autocast; gradient accumulation/step counting; exact resume; config
mismatch rejection; text-only training path; checkpoint tamper/checksum/pruning/
export; inference determinism/seeds/steps/guidance/scene effect/decode/save;
manifest error/warning classes; dHash near duplicates; group-aware splits; cache
round-trip/verification; dataset shapes/collation/missing-scene token/coverage
error; deterministic epoch permutations; evaluation metrics/contact sheet/human
template/memorization; fixed 12-prompt benchmark integrity.

---

## 3. Dependency and environment design

- `requirements.txt` pins lower bounds suitable for Kaggle: PyTorch ≥2.1 (Kaggle
  preinstalled CUDA build kept), numpy, Pillow, PyYAML, pydantic ≥2, tqdm,
  diffusers ≥0.27, transformers ≥4.40, sentencepiece, safetensors, pytest.
- Not installed in this environment: `diffusers`, `transformers`,
  `sentencepiece`, `safetensors`. Lazy imports in `VAEInterface.from_pretrained`
  and `T5TextEncoder.from_pretrained` raise clear `ImportError` instructions.
- Pretrained weights (`stabilityai/sd-vae-ft-mse`, `google-t5/t5-base`) are
  downloaded at runtime only; nothing in this repository pretends weights are
  bundled.
- Test doubles in `diffuzer/testing/fakes.py` are explicitly labelled
  TEST DOUBLE ONLY. They implement the same shapes/output objects/scaling
  interface and are used only for tests and the CPU smoke test.

---

## 4. Phase-by-phase status

| Phase | Status |
|---|---|
| 1. Technical design review | Completed; decisions and corrections documented above |
| 2. Environment/dependency design | Completed; Kaggle-first dependency policy documented |
| 3. Core math components | Implemented and tested (time embedding, RMSNorm, patch embed, 2D RoPE, attention, blocks, velocity head, Rectified Flow) |
| 4. Conditioning | Implemented and tested (T5 interface, scene schema/tokenizer/encoder, cross-attention integration, masking, dropout, null condition) |
| 5. Model assembly | Implemented; tiny forward/backward and full parameter count verified; full-size CPU forward not run (not required by tests; full model constructed for param count) |
| 6. Data pipeline | Implemented and tested with synthetic data; validation CLI executed; real dataset absent |
| 7. Training | Implemented; Trainer/AMP paths tested on CPU; CUDA/GPU run not available |
| 8. Inference | Implemented; end-to-end tested with test doubles; real weights not available |
| 9. Kaggle integration | Notebook written, JSON-validated, all code cells compile; not executed on Kaggle |
| 10. Final engineering audit | Completed: imports/cycles checked, tensor shapes tested, RNG isolation fixed, checkpoint integrity fixed, group split fixed, documentation/report written |

---

## 5. Explicit limitations and untested claims

1. No GPU was available. CUDA BF16/FP16 training, GradScaler, FlashAttention
   availability, VRAM usage on T4/P100, and actual throughput are unverified.
2. `diffusers`/`transformers` were unavailable; real VAE/T5 loading, VAE scaling
   against the actual `sd-vae-ft-mse` config, and real text embeddings are
   unverified (the interface logic and dimension/masking contracts are tested).
3. The 15,000 curated scientific dataset is not present; no dataset contents,
   captions, licenses, or scientific structures were fabricated.
4. No real training run was performed beyond the tiny CPU smoke test; no
   generated scientific image quality or benchmark score is claimed.
5. The Kaggle notebook was not executed on Kaggle; it was statically validated.
6. Multi-GPU DDP is wired and validated on a 2-process CPU-gloo integration test (sharding, exact per-rank RNG resume, main-rank checkpoint/sampling/export); real CUDA/NCCL multi-GPU hardware execution (e.g. Kaggle T4 x2) is still unverified locally.
7. Periodic sample generation inside `scripts/train.py` was not run because it
   needs pretrained VAE/T5.
8. CLIP scoring is optional and was not executed (needs transformers,
   torchvision, weights, and network).
9. The structured scientific conditioning hypothesis remains untested on real
   data until Model A (text-only) and Model B (text+scene) are trained on the
   same dataset and evaluated with the fixed benchmark + human structural
   ratings. Automatic metrics are generic proxies, not proof of scientific
   correctness.
