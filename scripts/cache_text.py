#!/usr/bin/env python3
"""Encode dataset captions into cached T5 embeddings (float16 .npy memmap).

Streams rows into temporary .npy memory maps (bounded RAM) and checkpoints
progress after each batch so long runs can resume. By default uses dynamic
per-batch padding (zero-padded to max_length in the cache), which produces
identical valid-token embeddings to static padding but is much faster on CPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from diffuzer.config import load_config
from diffuzer.data.caching import text_cache_matches, write_text_cache_meta
from diffuzer.data.manifest import load_manifest
from diffuzer.text.encoder import T5TextEncoder


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fingerprint(ids: list[str], **params) -> str:
    h = hashlib.sha256()
    h.update("\n".join(ids).encode("utf-8"))
    h.update(b"\0")
    h.update(json.dumps(params, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--text-model", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--text-dtype", default="float32")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument(
        "--padding",
        choices=["dynamic", "static"],
        default="dynamic",
        help="dynamic: pad each batch to its longest caption then zero-pad; static: always pad to max_length",
    )
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    model_cfg = load_config(model_path=args.model_config).model
    cfg = load_config(dataset_path=args.dataset_config).data
    manifest = Path(args.manifest or cfg.manifest)
    text_model = args.text_model or cfg.text_model
    max_length = args.max_length or cfg.text_max_len
    hidden_size = model_cfg.text_dim
    cache_dir = Path(args.cache_dir or cfg.text_cache_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dtype = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.text_dtype]

    records = load_manifest(manifest, validate=True)
    per_split = {}
    for split in splits:
        recs = [r for r in records if r.split == split]
        if args.limit is not None:
            recs = recs[: args.limit]
        if not recs:
            print(f"[{split}] no records, skipping")
            continue
        ids = [r.id for r in recs]
        if args.overwrite:
            for name in (
                f"text_{split}.npy",
                f"text_{split}_mask.npy",
                f"text_{split}_ids.json",
                f"text_{split}_meta.json",
                f"text_{split}.partial.npy",
                f"text_{split}.partial_mask.npy",
                f"text_{split}.partial.json",
            ):
                p = cache_dir / name
                if p.exists():
                    p.unlink()
        elif text_cache_matches(
            cache_dir,
            split,
            ids,
            text_model=text_model,
            max_length=max_length,
            hidden_size=hidden_size,
        ):
            print(f"[{split}] cache already complete and matching ({len(ids)} records), skipping")
            continue
        per_split[split] = recs

    if not per_split:
        print("Nothing to do.")
        return 0

    print(f"Loading text encoder {text_model} on {device} ({dtype})")
    encoder = T5TextEncoder.from_pretrained(
        text_model, max_length=max_length, device=device, dtype=dtype
    )
    if encoder.hidden_size != hidden_size:
        raise ValueError(
            f"Text encoder hidden size {encoder.hidden_size} != model text_dim {hidden_size}"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    encode_fn = encoder.encode_dynamic if args.padding == "dynamic" else encoder.encode

    for split, recs in per_split.items():
        ids = [r.id for r in recs]
        n = len(recs)
        fp = _fingerprint(
            ids, text_model=text_model, max_length=max_length, hidden_size=hidden_size
        )
        emb_partial = cache_dir / f"text_{split}.partial.npy"
        mask_partial = cache_dir / f"text_{split}.partial_mask.npy"
        state_path = cache_dir / f"text_{split}.partial.json"
        emb_shape = (n, max_length, hidden_size)
        mask_shape = (n, max_length)

        resume_from = 0
        if emb_partial.exists() and mask_partial.exists() and state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state.get("fingerprint") == fp and int(state.get("rows_done", 0)) <= n:
                    e = np.load(emb_partial, mmap_mode="r")
                    m = np.load(mask_partial, mmap_mode="r")
                    try:
                        if (
                            e.shape == emb_shape
                            and e.dtype == np.float16
                            and m.shape == mask_shape
                            and m.dtype == np.bool_
                        ):
                            resume_from = int(state.get("rows_done", 0))
                    finally:
                        del e, m
            except Exception:
                resume_from = 0

        if resume_from > 0:
            embeddings = np.lib.format.open_memmap(emb_partial, mode="r+")
            masks = np.lib.format.open_memmap(mask_partial, mode="r+")
            print(f"[{split}] resuming from {resume_from}/{n}")
        else:
            for p in (emb_partial, mask_partial, state_path):
                if p.exists():
                    p.unlink()
            embeddings = np.lib.format.open_memmap(
                emb_partial, mode="w+", dtype=np.float16, shape=emb_shape
            )
            masks = np.lib.format.open_memmap(
                mask_partial, mode="w+", dtype=np.bool_, shape=mask_shape
            )

        if resume_from < n:
            _atomic_write_json(
                state_path, {"fingerprint": fp, "rows_done": resume_from, "count": n}
            )
        started = time.time()
        last_log = time.time()
        for start in range(resume_from, n, args.batch_size):
            end = min(start + args.batch_size, n)
            captions = [r.caption for r in recs[start:end]]
            emb, mask = encode_fn(captions)
            embeddings[start:end] = emb.detach().float().cpu().numpy().astype(np.float16)
            masks[start:end] = mask.detach().cpu().numpy().astype(np.bool_)
            embeddings.flush()
            masks.flush()
            _atomic_write_json(state_path, {"fingerprint": fp, "rows_done": end, "count": n})
            now = time.time()
            if now - last_log >= 10.0 or end == n:
                rate = (end - resume_from) / max(now - started, 1e-6)
                remaining = (n - end) / rate if rate > 0 else 0.0
                print(
                    f"[{split}] encoded {end}/{n} ({100.0 * end / n:.1f}%) | "
                    f"{rate:.2f} cap/s | eta {_fmt_eta(remaining)}",
                    flush=True,
                )
                last_log = now

        embeddings.flush()
        masks.flush()
        del embeddings, masks
        os.replace(emb_partial, cache_dir / f"text_{split}.npy")
        os.replace(mask_partial, cache_dir / f"text_{split}_mask.npy")
        if state_path.exists():
            state_path.unlink()
        meta_path = write_text_cache_meta(
            cache_dir,
            split,
            ids,
            emb_shape,
            text_model=text_model,
            max_length=max_length,
            hidden_size=hidden_size,
        )
        print(f"[{split}] wrote {meta_path} ({n} text embeddings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
