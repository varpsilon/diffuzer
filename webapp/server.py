#!/usr/bin/env python3
"""Temporary standalone Diffuzer studio: static frontend + local inference API.

This is a self-contained companion app for the trained Diffuzer v1 weights. It
does not modify the existing training/evaluation architecture: it only imports
the public inference, VAE, text-encoder and model-config helpers.

Run:
    python3 webapp/server.py --port 8787
Then open http://127.0.0.1:8787/
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import queue
import re
import secrets
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image

from diffuzer.data.preprocessing import save_image_tensor
from diffuzer.inference.generate import DiffuzerGenerator
from diffuzer.text.encoder import T5TextEncoder
from diffuzer.training.checkpoint import read_model_config_from_weights
from diffuzer.training.distributed import autocast_context
from diffuzer.vae.interface import VAEInterface

try:  # imported both as a script and as ``webapp.server``
    from .guides import detect_guide, guide_to_tensor
except ImportError:  # pragma: no cover - script execution path
    from guides import detect_guide, guide_to_tensor

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_WEIGHTS = (
    ROOT / "kaggle_output/diffuzer_v1/export/diffuzer_v1_ema.pt"
)
DEFAULT_OUTPUTS = ROOT / "generated/webapp"

DOMAINS = [
    "physics",
    "mathematics",
    "chemistry",
    "biology",
    "engineering",
    "earth_space",
]
STYLES = [
    "scientific_illustration",
    "diagram",
    "plot",
    "molecular_structure",
    "micrograph",
]

STEP_MIN, STEP_MAX, STEP_DEFAULT = 6, 30, 18
GUIDANCE_MIN, GUIDANCE_MAX, GUIDANCE_DEFAULT = 1.0, 3.0, 2.0
PROMPT_MAX = 400
QUEUE_MAX = 4
# Simple shape prompts start from a deterministic sketch encoded by the VAE and
# are refined from this flow time (0 = noise, 1 = data) to 1 by Diffuzer.
GUIDE_START_T = 0.72
MEDIA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.png$")

STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


class ValidationError(ValueError):
    """Client supplied invalid generation parameters."""


class QueueFullError(RuntimeError):
    """The generation queue is at capacity."""


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def latent_preview_data_url(x: torch.Tensor) -> str:
    """Turn the first three latent channels into a tiny PNG data URL.

    This is a diagnostic visual of the evolving latent field (not a VAE decode):
    cheap enough to compute at every denoising step on CPU, giving the UI a
    live preview while the sampler runs.
    """
    with torch.no_grad():
        arr = x[0, :3].detach().float().cpu().clamp(-2.6, 2.6)
        arr = ((arr + 2.6) / 5.2 * 255.0).round().to(torch.uint8)
        rgb = arr.permute(1, 2, 0).contiguous().numpy()
        image = Image.fromarray(rgb)
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=1)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def list_gallery(outputs_dir: Path, limit: int = 36) -> list[dict[str, Any]]:
    """Read completed creation metadata from disk, newest first."""
    items: list[dict[str, Any]] = []
    if not outputs_dir.exists():
        return items
    for path in outputs_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("image_url"):
            continue
        # Only show entries whose image actually exists.
        name = str(data.get("filename") or "")
        if not MEDIA_RE.match(name) or not (outputs_dir / name).exists():
            continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_unix", 0.0)), reverse=True)
    return items[:limit]


class StudioEngine:
    """Owns the lazily loaded Diffuzer generator and a single-worker job queue."""

    def __init__(
        self,
        *,
        weights_path: Path,
        outputs_dir: Path,
        threads: int = 4,
    ):
        self.weights_path = Path(weights_path)
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.threads = threads

        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._queue: queue.Queue[str] = queue.Queue(maxsize=QUEUE_MAX)

        self.state = "loading"
        self.error: str | None = None
        self.generator: DiffuzerGenerator | None = None
        self.model_info: dict[str, Any] = {}
        self.active_job_id: str | None = None

        self._loader = threading.Thread(
            target=self._load_engine, name="diffuzer-loader", daemon=True
        )
        self._worker = threading.Thread(
            target=self._worker_loop, name="diffuzer-worker", daemon=True
        )

    # ------------------------------------------------------------------ loading
    def start(self) -> None:
        self._loader.start()
        self._worker.start()

    def _load_engine(self) -> None:
        t0 = time.time()
        try:
            if not self.weights_path.exists():
                raise FileNotFoundError(f"Weights not found: {self.weights_path}")
            print(f"[engine] loading weights {self.weights_path}", flush=True)
            # Read once to recover the architecture config, then release the
            # payload before the generator loads its own copy.
            model_cfg, payload = read_model_config_from_weights(self.weights_path)
            step = payload.get("step")
            del payload
            gc.collect()

            vae = VAEInterface.from_pretrained(
                "stabilityai/sd-vae-ft-mse",
                device="cpu",
                dtype=torch.float32,
            )
            text_encoder = T5TextEncoder.from_pretrained(
                "google-t5/t5-base",
                max_length=model_cfg.text_max_len,
                device="cpu",
                dtype=torch.float32,
            )
            generator = DiffuzerGenerator.from_checkpoint(
                self.weights_path,
                model_cfg,
                vae,
                text_encoder,
                device="cpu",
                autocast_dtype=None,
            )
            gc.collect()
            with self._lock:
                self.generator = generator
                self.model_info = {
                    "name": "Diffuzer v1",
                    "source": "EMA",
                    "step": int(step) if step is not None else None,
                    "weights": self.weights_path.name,
                    "resolution": 256,
                    "latent_size": int(model_cfg.latent_size),
                    "precision": "fp32",
                }
                self.state = "ready"
            print(f"[engine] ready in {time.time() - t0:.1f}s", flush=True)
        except Exception as exc:  # pragma: no cover - environment dependent
            traceback.print_exc()
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "error"
            print(f"[engine] failed: {self.error}", flush=True)

    # --------------------------------------------------------------------- jobs
    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self.state
            error = self.error
            info = dict(self.model_info)
            active = self.active_job_id
        return {
            "engine": state,
            "engine_error": error,
            "device": "cpu",
            "threads": self.threads,
            "model": info,
            "queue": {
                "pending": self._queue.qsize(),
                "active_job_id": active,
            },
            "defaults": {
                "domain": "physics",
                "style": "diagram",
                "steps": STEP_DEFAULT,
                "guidance_scale": GUIDANCE_DEFAULT,
            },
            "limits": {
                "steps": [STEP_MIN, STEP_MAX],
                "guidance_scale": [GUIDANCE_MIN, GUIDANCE_MAX],
                "prompt_max": PROMPT_MAX,
            },
        }

    def submit(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValidationError("Request body must be a JSON object.")
        with self._lock:
            if self.state == "loading":
                raise ValidationError("The engine is still warming up. Try again shortly.")
            if self.state != "ready" or self.generator is None:
                raise ValidationError("The generation engine is unavailable.")

        prompt_raw = payload.get("prompt")
        if not isinstance(prompt_raw, str):
            raise ValidationError("Prompt must be text.")
        prompt = " ".join(prompt_raw.split()).strip()
        if not prompt:
            raise ValidationError("Write a prompt first.")
        if len(prompt) > PROMPT_MAX:
            raise ValidationError(f"Prompt must be {PROMPT_MAX} characters or fewer.")

        domain = payload.get("domain", "physics")
        if not isinstance(domain, str) or domain not in DOMAINS:
            raise ValidationError("Choose a valid domain.")

        style = payload.get("style", "diagram")
        if not isinstance(style, str) or style not in STYLES:
            raise ValidationError("Choose a valid style.")

        steps_raw = payload.get("steps", STEP_DEFAULT)
        if isinstance(steps_raw, bool) or not isinstance(steps_raw, (int, float)):
            raise ValidationError("Steps must be a number.")
        if int(steps_raw) != steps_raw:
            raise ValidationError("Steps must be a whole number.")
        steps = int(steps_raw)
        if not STEP_MIN <= steps <= STEP_MAX:
            raise ValidationError(f"Steps must be between {STEP_MIN} and {STEP_MAX}.")

        guidance_raw = payload.get("guidance_scale", GUIDANCE_DEFAULT)
        if isinstance(guidance_raw, bool) or not isinstance(guidance_raw, (int, float)):
            raise ValidationError("Guidance must be a number.")
        guidance = round(float(guidance_raw), 2)
        if not GUIDANCE_MIN <= guidance <= GUIDANCE_MAX:
            raise ValidationError(
                f"Guidance must be between {GUIDANCE_MIN:.1f} and {GUIDANCE_MAX:.1f}."
            )

        requested_guidance = guidance
        guide = detect_guide(prompt)
        if guide is not None:
            # Sketch refinement works best directly from the conditional field
            # (the same setting used for the earlier triangle deliverable);
            # remember the slider value for transparency in metadata.
            guidance = 1.0

        seed_raw = payload.get("seed")
        if seed_raw is None or seed_raw == "":
            seed = secrets.randbelow(2_000_000_000)
        elif isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
            raise ValidationError("Seed must be a whole number.")
        else:
            seed = int(seed_raw)
            if not 0 <= seed <= 2_147_483_647:
                raise ValidationError("Seed must be between 0 and 2,147,483,647.")

        now = time.time()
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        job: dict[str, Any] = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "step": 0,
            "steps": steps,
            "prompt": prompt,
            "domain": domain,
            "style": style,
            "seed": seed,
            "guidance_scale": guidance,
            "guidance_scale_requested": requested_guidance,
            "guided": guide is not None,
            "method": "sketch_guided_img2img" if guide is not None else "text_to_image",
            "guide": guide,
            "guide_start_t": GUIDE_START_T if guide is not None else None,
            "created_unix": now,
            "started_unix": None,
            "finished_unix": None,
            "latent_preview": None,
            "image_url": None,
            "filename": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        try:
            self._queue.put_nowait(job_id)
        except queue.Full:
            with self._lock:
                self._jobs.pop(job_id, None)
            raise QueueFullError(
                "The studio is busy right now. Wait for the current image to finish."
            ) from None
        return {
            "job_id": job_id,
            "status": "queued",
            "seed": seed,
            "guided": guide is not None,
            "method": job["method"],
            "guide": guide,
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            snapshot = dict(job)
        now = time.time()
        started = snapshot.get("started_unix")
        finished = snapshot.get("finished_unix")
        if started is not None:
            snapshot["elapsed_s"] = round((finished or now) - started, 2)
        else:
            snapshot["elapsed_s"] = 0.0
        return snapshot

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.update(fields)

    # ------------------------------------------------------------------- worker
    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                with self._lock:
                    job = self._jobs.get(job_id)
                    self.active_job_id = job_id
                if job is None:
                    continue
                self._run_job(job)
            except Exception as exc:  # pragma: no cover - runtime dependent
                traceback.print_exc()
                self._update_job(
                    job_id,
                    status="error",
                    stage="error",
                    error=f"{type(exc).__name__}: {exc}",
                    finished_unix=time.time(),
                )
            finally:
                with self._lock:
                    self.active_job_id = None
                self._queue.task_done()

    def _run_job(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        prompt = job["prompt"]
        steps = int(job["steps"])
        guidance = float(job["guidance_scale"])
        seed = int(job["seed"])
        guide = job.get("guide")
        guided = bool(guide)
        scene = {"domain": job["domain"], "style": job["style"]}

        t0 = time.time()
        self._update_job(
            job_id,
            status="running",
            stage="encoding",
            progress=0.03,
            started_unix=t0,
        )
        gen = self.generator
        if gen is None:
            raise RuntimeError("Generator was released before sampling started.")

        with torch.no_grad():
            enc = gen.encode_prompts([prompt], [scene])
            cond, cond_mask = enc["cond"], enc["cond_mask"]
            null_cond, null_mask = enc["null_cond"], enc["null_mask"]

            cfg = gen.model.config
            generator = torch.Generator(device=gen.device)
            generator.manual_seed(seed)
            x = torch.randn(
                (1, cfg.latent_channels, cfg.latent_size, cfg.latent_size),
                generator=generator,
                device=gen.device,
                dtype=torch.float32,
            )

            if guided:
                # SDEdit-style refinement: start from the clean guide latent
                # mixed with seeded noise at t_start, then integrate the
                # Diffuzer flow from t_start to 1.0.
                guide_tensor = guide_to_tensor(guide).to(gen.device, dtype=torch.float32)
                z_guide = gen.vae.encode(guide_tensor).to(gen.device, dtype=torch.float32)
                t_start = float(job.get("guide_start_t") or GUIDE_START_T)
                x = (1.0 - t_start) * x + t_start * z_guide
                dt = (1.0 - t_start) / steps
            else:
                t_start = 0.0
                dt = 1.0 / steps

            self._update_job(
                job_id,
                stage="sampling",
                progress=0.08,
                latent_preview=latent_preview_data_url(x),
            )

            for i in range(steps):
                t_val = t_start + i * dt
                t = torch.full((1,), t_val, device=gen.device, dtype=torch.float32)
                with autocast_context(gen.device, gen.autocast_dtype):
                    v_cond = gen.model.forward_with_cond(x, t, cond, cond_mask)
                    if guidance == 1.0:
                        velocity = v_cond.float()
                    else:
                        v_null = gen.model.forward_with_cond(x, t, null_cond, null_mask)
                        velocity = (v_null + guidance * (v_cond - v_null)).float()
                x = x + dt * velocity
                self._update_job(
                    job_id,
                    step=i + 1,
                    progress=0.08 + 0.78 * (i + 1) / steps,
                    latent_preview=latent_preview_data_url(x),
                )

            self._update_job(job_id, stage="decoding", progress=0.9)
            images = gen.decode_latents(x, chunk_size=1)

            self._update_job(job_id, stage="saving", progress=0.97)
            filename = f"{job_id}.png"
            out_path = self.outputs_dir / filename
            save_image_tensor(images[0], out_path)

            finished = time.time()
            meta = {
                "id": job_id,
                "image_url": f"/media/{filename}",
                "filename": filename,
                "prompt": prompt,
                "domain": job["domain"],
                "style": job["style"],
                "seed": seed,
                "steps": steps,
                "guidance_scale": guidance,
                "guidance_scale_requested": float(
                    job.get("guidance_scale_requested", guidance)
                ),
                "method": job.get("method", "text_to_image"),
                "guided": guided,
                "guide": guide,
                "guide_start_t": job.get("guide_start_t"),
                "created_unix": job["created_unix"],
                "created_at": datetime.fromtimestamp(
                    job["created_unix"], tz=timezone.utc
                ).isoformat(),
                "elapsed_s": round(finished - t0, 2),
                "width": int(images.shape[-1]),
                "height": int(images.shape[-2]),
                "model": "diffuzer_v1_ema",
                "model_step": 30000,
            }
            meta_path = self.outputs_dir / f"{job_id}.json"
            tmp_path = meta_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_path, meta_path)

            self._update_job(
                job_id,
                status="done",
                stage="done",
                progress=1.0,
                step=steps,
                image_url=meta["image_url"],
                filename=filename,
                finished_unix=finished,
            )
            print(
                f"[job] {job_id} done in {time.time() - t0:.1f}s "
                f"(steps={steps}, cfg={guidance}, seed={seed}, "
                f"method={meta['method']})",
                flush=True,
            )


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "DiffuzerStudio/1.0"

    @property
    def engine(self) -> StudioEngine:
        return self.server.engine  # type: ignore[attr-defined]

    @property
    def outputs_dir(self) -> Path:
        return self.server.outputs_dir  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ helpers
    def log_message(self, fmt: str, *args: Any) -> None:  # quieter logging
        sys.stderr.write("[http] %s - %s\n" % (self.address_string(), fmt % args))

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str = "no-cache",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self, status: int, payload: dict[str, Any], *, cache_control: str = "no-store"
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            body,
            "application/json; charset=utf-8",
            cache_control=cache_control,
        )

    def _read_json(self) -> Any:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            length = -1
        if length < 0 or length > 16_384:
            raise ValidationError("Request body is too large or has an invalid length.")
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValidationError("Request body must be valid JSON.") from exc

    # -------------------------------------------------------------------- verbs
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in STATIC_ROUTES:
            filename, content_type = STATIC_ROUTES[path]
            file_path = STATIC_DIR / filename
            if not file_path.exists():
                self._send_json(404, {"error": "Static asset not found."})
                return
            self._send_bytes(200, file_path.read_bytes(), content_type)
            return

        if path == "/api/status":
            self._send_json(200, self.engine.status_snapshot())
            return

        if path == "/api/gallery":
            items = list_gallery(self.outputs_dir)
            self._send_json(200, {"items": items, "count": len(items)})
            return

        if path.startswith("/api/jobs/"):
            job_id = unquote(path[len("/api/jobs/") :]).strip("/")
            if not re.match(r"^[A-Za-z0-9-]+$", job_id):
                self._send_json(404, {"error": "Job not found."})
                return
            job = self.engine.get_job(job_id)
            if job is None:
                self._send_json(404, {"error": "Job not found."})
                return
            self._send_json(200, job)
            return

        if path.startswith("/media/"):
            filename = unquote(path[len("/media/") :])
            if not MEDIA_RE.match(filename):
                self._send_json(404, {"error": "Image not found."})
                return
            file_path = self.outputs_dir / filename
            if not file_path.is_file():
                self._send_json(404, {"error": "Image not found."})
                return
            self._send_bytes(
                200,
                file_path.read_bytes(),
                "image/png",
                cache_control="public, max-age=31536000, immutable",
                extra_headers={
                    "Content-Disposition": f'inline; filename="{filename}"'
                },
            )
            return

        if path == "/healthz":
            snapshot = self.engine.status_snapshot()
            self._send_json(
                200 if snapshot["engine"] == "ready" else 503,
                {"ok": snapshot["engine"] == "ready", "engine": snapshot["engine"]},
            )
            return

        self._send_json(404, {"error": "Not found."})

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/generate":
            self._send_json(404, {"error": "Not found."})
            return
        try:
            payload = self._read_json()
            job = self.engine.submit(payload)
        except ValidationError as exc:
            with self.engine._lock:
                loading = self.engine.state == "loading"
            self._send_json(
                503 if loading else 400,
                {"error": str(exc), "engine": self.engine.status_snapshot()["engine"]},
            )
            return
        except QueueFullError as exc:
            self._send_json(429, {"error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self._send_json(500, {"error": f"Unexpected server error: {exc}"})
            return
        self._send_json(202, job)


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        engine: StudioEngine,
        outputs_dir: Path,
    ):
        self.engine = engine
        self.outputs_dir = outputs_dir
        super().__init__(address, StudioHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--outputs", default=str(DEFAULT_OUTPUTS))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    outputs_dir = Path(args.outputs).resolve()
    engine = StudioEngine(
        weights_path=Path(args.weights).resolve(),
        outputs_dir=outputs_dir,
        threads=max(1, args.threads),
    )
    engine.start()
    server = StudioServer((args.host, args.port), engine, outputs_dir)
    url = f"http://{args.host}:{args.port}/"
    print(f"[studio] listening on {url}", flush=True)
    print(f"[studio] outputs: {outputs_dir}", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[studio] shutting down", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
