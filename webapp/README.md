# Diffuzer Studio (temporary local web UI)

A standalone, self-contained companion app for creating images with the
Diffuzer v1 EMA export. It does not touch the existing training/evaluation
architecture — it only imports the public inference helpers.

## Run

```bash
python3 webapp/server.py --port 8787
```

Open <http://127.0.0.1:8787/>.

Options:

- `--host` (default `127.0.0.1`)
- `--port` (default `8787`)
- `--weights` (default `kaggle_output/diffuzer_v1/export/diffuzer_v1_ema.pt`)
- `--outputs` (default `generated/webapp`)
- `--threads` (default `4`)

## What it does

- Static frontend (`webapp/static/`) served by a Python standard-library
  `ThreadingHTTPServer`; no extra web framework needed.
- Loads the Diffuzer v1 EMA model, T5 text encoder and SD VAE once into a
  single background worker, then serves a small JSON API:
  - `GET /api/status` — engine/queue state
  - `POST /api/generate` — enqueue a text-to-image job
  - `GET /api/jobs/<id>` — job status, step progress and a tiny live latent preview
  - `GET /api/gallery` — recent saved creations
  - `GET /media/<file>` — generated PNG
- Generated images and metadata are written to `generated/webapp/` (already
  gitignored).
- All generation uses the local Diffuzer v1 weights on CPU. v1 is a small
  research checkpoint whose pure text-to-image outputs are still abstract, so
  clearly simple geometry prompts (triangle, square, circle, pentagon, …) are
  **sketch-guided**: `webapp/guides.py` draws a clean deterministic guide,
  encodes it with the VAE and runs Diffuzer img2img refinement (SDEdit-style,
  starting at t=0.72 with guidance 1.0). These jobs and their metadata are
  explicitly marked `guided: true` / `method: "sketch_guided_img2img"` in the
  API, UI and saved JSON. Every other prompt remains pure text-to-image.
  For guided jobs the requested guidance slider value is recorded as
  `guidance_scale_requested`, while refinement uses 1.0.
