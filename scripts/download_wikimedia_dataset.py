#!/usr/bin/env python3
"""Download a real, openly licensed scientific diagram dataset from Wikimedia Commons.

Every record stores the actual Commons file page URL, license short name and
license URL, real description-derived caption (no fabricated captions), and
heuristic style label. Structured `scene` metadata is deliberately minimal
(domain + style only) unless object-level annotations exist; no scientific
objects or relationships are invented.

Usage:
    python scripts/download_wikimedia_dataset.py --out-dir data
    python scripts/download_wikimedia_dataset.py --out-dir data_small \
        --targets physics=5,mathematics=5,biology=5,chemistry=5,engineering=5,earth_space=5

Resume: accepted records are appended to <out-dir>/_download_state.jsonl and
existing images are reused on restart.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PIL import Image

from diffuzer.data.manifest import write_manifest
from diffuzer.data.validation import assign_splits

API_URL = "https://commons.wikimedia.org/w/api.php"
UA = (
    "DiffuzerDatasetPrep/1.0 (https://example.org/diffuzer-dataset; "
    "research scientific-image dataset preparation; contact: diffuzer-research@example.org) "
    "python-urllib/3.14"
)

DEFAULT_DOMAINS = (
    "physics",
    "mathematics",
    "biology",
    "chemistry",
    "engineering",
    "earth_space",
)

DOMAIN_ROOTS: dict[str, list[str]] = {
    "physics": [
        "Category:Physics diagrams",
    ],
    "mathematics": [
        "Category:Mathematical diagrams",
    ],
    "biology": [
        "Category:Biology diagrams",
        "Category:Biological illustrations",
        "Category:Marine biology diagrams",
    ],
    "chemistry": [
        "Category:Chemistry diagrams",
        "Category:Chemical structures",
    ],
    "engineering": [
        "Category:Engineering diagrams",
        "Category:Circuit diagrams",
        "Category:Electrical diagrams",
        "Category:Mechanical diagrams",
    ],
    "earth_space": [
        "Category:Solar System diagrams",
        "Category:Solar System charts",
        "Category:Earth science diagrams",
        "Category:Earth science charts",
        "Category:Geological diagrams",
        "Category:Geological cross sections",
        "Category:Marine geology diagrams",
    ],
}

ALLOWED_MIMES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/svg+xml",
    "image/tiff",
    "image/webp",
    "application/pdf",
}

_api_lock = threading.Lock()
_last_api_time = [0.0]
_api_delay = 0.45


def api_call(params: dict, retries: int = 4) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    url = API_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        with _api_lock:
            wait = _api_delay - (time.time() - _last_api_time[0])
            if wait > 0:
                time.sleep(wait)
            _last_api_time[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code == 429:
                retry_after = None
                try:
                    retry_after = float(exc.headers.get("Retry-After", ""))
                except Exception:
                    retry_after = None
                time.sleep(retry_after if retry_after else 15.0 * (attempt + 1))
            elif attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
            else:
                raise
    raise RuntimeError(f"Wikimedia API request failed: {params}")


def _stable_key(text: str, seed: int) -> bytes:
    return hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=12).digest()


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\[[0-9\]]+\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_caption(raw_desc: str, object_name: str = "", max_chars: int = 360) -> str:
    caption = strip_html(raw_desc or "")
    if len(caption) < 20:
        caption = strip_html(object_name or "")
    if len(caption) < 15:
        return ""
    # Prefer English-like captions for the English T5-Base encoder.
    ascii_ratio = sum(1 for ch in caption if ord(ch) < 128) / max(1, len(caption))
    if ascii_ratio < 0.80:
        return ""
    if len(caption) > max_chars:
        cut = caption[:max_chars]
        sp = cut.rfind(" ")
        if sp > max_chars * 0.6:
            cut = cut[:sp]
        caption = cut.rstrip(" ,;:-") + "..."
    return caption


def license_allowed(short_name: str, usage_terms: str = "", restrictions: str = "") -> bool:
    name = (short_name or "").strip()
    if not name:
        return False
    low = name.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", low) if t]
    reject_tokens = {"nc", "nd", "noncommercial", "nonfree", "gfdl", "copyright", "proprietary"}
    if any(t in reject_tokens for t in tokens):
        return False
    for phrase in ("fair use", "non-free", "all rights reserved", "no license"):
        if phrase in low:
            return False
    allowed = (
        "public domain" in low
        or low.startswith("pd")
        or low.startswith("cc0")
        or low.startswith("cc by")
        or low.startswith("cc-by")
    )
    return allowed


def classify_style(title: str, caption: str) -> str:
    text = f"{title} {caption}".lower()
    if any(k in text for k in ("micrograph", "microscopy", "sem image", "tem image", "histolog")):
        return "micrograph"
    if any(
        k in text
        for k in (
            "molecule",
            "molecular",
            "chemical structure",
            "ball-and-stick",
            "ball and stick",
            "structural formula",
            "skeletal formula",
            "space-filling",
        )
    ):
        return "molecular_structure"
    if any(k in text for k in ("graph", "plot", "chart", "curve", "coordinate", "spectrum")):
        return "plot"
    if any(
        k in text
        for k in ("diagram", "schematic", "illustration", "drawing", "cross section", "cross-section")
    ):
        return "diagram"
    return "scientific_illustration"


def gather_category_titles(
    roots: list[str],
    *,
    name: str,
    max_depth: int,
    max_categories: int,
    max_pool: int,
    seed: int,
    log,
) -> list[str]:
    seen_cats: set[str] = set()
    queue: deque[tuple[str, int]] = deque((r, 0) for r in roots)
    titles: set[str] = set()
    processed = 0
    while queue and processed < max_categories and len(titles) < max_pool:
        cat, depth = queue.popleft()
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        processed += 1
        cont = None
        while True:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file|subcat",
                "cmlimit": "500",
                "cmprop": "title|type",
            }
            if cont:
                params["cmcontinue"] = cont
            try:
                data = api_call(params)
            except Exception as exc:
                log(f"[{name}] category error {cat}: {exc}")
                break
            members = data.get("query", {}).get("categorymembers", [])
            for m in members:
                mtype = m.get("type")
                title = m.get("title", "")
                if mtype == "file":
                    titles.add(title)
                elif mtype == "subcat" and depth < max_depth and title not in seen_cats:
                    queue.append((title, depth + 1))
                if len(titles) >= max_pool:
                    break
            if len(titles) >= max_pool:
                break
            cont = data.get("continue", {}).get("cmcontinue")
            if not cont:
                break
        if processed % 5 == 0:
            log(f"[{name}] categories={processed} files_pool={len(titles)}")
    ordered = sorted(titles, key=lambda t: _stable_key(f"{name}:{t}", seed))
    return ordered


def metadata_to_candidate(page: dict, domain: str, min_dim: int, max_aspect: float):
    if page.get("missing"):
        return None, "missing"
    infos = page.get("imageinfo") or []
    if not infos:
        return None, "no_imageinfo"
    ii = infos[0]
    mime = (ii.get("mime") or "").lower()
    if mime not in ALLOWED_MIMES:
        return None, "mime"
    width = int(ii.get("width") or 0)
    height = int(ii.get("height") or 0)
    if min(width, height) < min_dim:
        return None, "small"
    aspect = max(width, height) / max(1, min(width, height))
    if aspect > max_aspect:
        return None, "aspect"
    thumb_url = ii.get("thumburl")
    if not thumb_url:
        return None, "no_thumb"
    # Wikimedia rate-limits unscaled/original downloads aggressively; only use
    # real pre-standardized thumbnails (width < original width).
    if "thumbnail_unscaled" in thumb_url:
        return None, "unscaled"
    em = ii.get("extmetadata") or {}

    def ev(key: str) -> str:
        val = em.get(key, {}).get("value", "")
        return strip_html(str(val)) if val is not None else ""

    license_short = ev("LicenseShortName") or strip_html(str(em.get("License", {}).get("value", "")))
    license_url = ev("LicenseUrl")
    usage_terms = ev("UsageTerms")
    restrictions = ev("Restrictions")
    if not license_allowed(license_short, usage_terms, restrictions):
        return None, "license"
    caption = clean_caption(ev("ImageDescription"), ev("ObjectName"))
    if not caption:
        return None, "caption"
    title = page.get("title", "")
    style = classify_style(title, caption)
    description_url = ii.get("descriptionurl") or ""
    if not description_url:
        return None, "no_source_url"
    return {
        "pageid": int(page.get("pageid") or 0),
        "title": title,
        "mime": mime,
        "original_width": width,
        "original_height": height,
        "thumb_url": thumb_url,
        "description_url": description_url,
        "license": license_short,
        "license_url": license_url,
        "usage_terms": usage_terms,
        "restrictions": restrictions,
        "artist": ev("Artist")[:200],
        "categories": ev("Categories")[:500],
        "caption": caption,
        "style": style,
    }, "ok"


def fetch_thumbnail(url: str, max_bytes: int = 12_000_000, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read(max_bytes + 1)
            if len(data) > max_bytes:
                return {"ok": False, "error": "too_large"}
            im = Image.open(io.BytesIO(data))
            im.load()
            fmt = (im.format or "").upper()
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            ):
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            if min(im.size) < 160:
                return {"ok": False, "error": "too_small_decoded"}
            buf = io.BytesIO()
            if fmt == "JPEG":
                im.save(buf, format="JPEG", quality=95)
                ext = "jpg"
            else:
                im.save(buf, format="PNG")
                ext = "png"
            out = buf.getvalue()
            return {
                "ok": True,
                "bytes": out,
                "ext": ext,
                "width": im.width,
                "height": im.height,
                "sha256": hashlib.sha256(out).hexdigest(),
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                time.sleep(2.5 * (attempt + 1))
            elif exc.code in (404, 403):
                return {"ok": False, "error": f"http_{exc.code}"}
            else:
                time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            if attempt == retries - 1:
                return {"ok": False, "error": f"{type(exc).__name__}:{exc}"}
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": "retries_exhausted"}


def parse_targets(text: str | None) -> dict[str, int]:
    if not text:
        # Defaults match configs/dataset.yaml target distribution.
        return {
            "physics": 3000,
            "mathematics": 2500,
            "biology": 3000,
            "chemistry": 2500,
            "engineering": 2000,
            "earth_space": 2000,
        }
    out: dict[str, int] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        if key not in DEFAULT_DOMAINS:
            raise ValueError(f"Unknown domain {key!r}")
        out[key] = int(val)
    return out


def load_existing_state(state_path: Path) -> list[dict]:
    if not state_path.exists():
        return []
    records = []
    with open(state_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "id" in rec and "image" in rec:
                records.append(rec)
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--targets", default=None, help="domain=count list; default 15000 target distribution")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--thumb-width", type=int, default=330, help="Wikimedia standard thumbnail width (330px is a standard allowed size)")
    ap.add_argument("--min-original-dim", type=int, default=340)
    ap.add_argument("--max-aspect", type=float, default=1.6)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--max-categories", type=int, default=200)
    ap.add_argument("--pool-factor", type=float, default=4.0)
    ap.add_argument("--api-delay", type=float, default=1.0)
    ap.add_argument("--restart", action="store_true", help="discard existing state and start over")
    args = ap.parse_args()

    global _api_delay
    _api_delay = args.api_delay
    targets = parse_targets(args.targets)
    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    state_path = out_dir / "_download_state.jsonl"
    summary_path = out_dir / "dataset_summary.json"
    manifest_path = out_dir / "manifest.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    def log(*args) -> None:
        print(*args, flush=True)

    if args.restart and state_path.exists():
        log("Restart requested: clearing previous state file (images are kept).")
        state_path.unlink()

    existing = load_existing_state(state_path)
    records_by_pageid: dict[int, dict] = {}
    domain_counts: Counter = Counter()
    seen_shas: set[str] = set()
    next_index: dict[str, int] = {d: 1 for d in DEFAULT_DOMAINS}
    for rec in existing:
        pid = int(rec.get("quality", {}).get("commons_pageid") or 0)
        if pid and pid in records_by_pageid:
            continue
        if pid:
            records_by_pageid[pid] = rec
        dom = rec.get("domain", "")
        if dom in targets:
            domain_counts[dom] += 1
            suffix = int(rec["id"].split("_")[-1])
            next_index[dom] = max(next_index[dom], suffix + 1)
        sha = rec.get("quality", {}).get("sha256")
        if sha:
            seen_shas.add(sha)
    log(
        f"Resume state: {len(records_by_pageid)} accepted records | counts="
        f"{dict(domain_counts)} | targets={targets}"
    )

    state_fh = open(state_path, "a", encoding="utf-8")
    download_stats: dict[str, Counter] = {d: Counter() for d in targets}

    def append_record(rec: dict) -> None:
        state_fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        state_fh.flush()

    try:
        for domain in DEFAULT_DOMAINS:
            target = targets.get(domain, 0)
            if target <= 0:
                continue
            already = domain_counts[domain]
            needed = target - already
            if needed <= 0:
                log(f"[{domain}] target {target} already satisfied ({already} accepted)")
                continue
            log(f"\n=== Domain {domain}: have {already}, need {needed} more (target {target}) ===")
            max_pool = max(int(needed * args.pool_factor), 500)
            titles = gather_category_titles(
                DOMAIN_ROOTS[domain],
                name=domain,
                max_depth=args.max_depth,
                max_categories=args.max_categories,
                max_pool=max_pool,
                seed=args.seed,
                log=log,
            )
            log(f"[{domain}] gathered {len(titles)} unique file titles from categories")
            if not titles:
                log(f"[{domain}] no titles found; skipping")
                continue

            stats = download_stats[domain]
            metadata_index = 0
            pending_candidates: list[dict] = []
            candidate_buffer_target = max(25, min(200, needed // 5 + 25))

            def fetch_candidates_until(count: int) -> None:
                nonlocal metadata_index
                while len(pending_candidates) < count and metadata_index < len(titles):
                    batch_titles = titles[metadata_index : metadata_index + 50]
                    metadata_index += len(batch_titles)
                    params = {
                        "action": "query",
                        "titles": "|".join(batch_titles),
                        "prop": "imageinfo",
                        "iiprop": "url|size|mime|extmetadata",
                        "iiurlwidth": str(args.thumb_width),
                        "iiextmetadatafilter": (
                            "ImageDescription|LicenseShortName|LicenseUrl|License|Artist|"
                            "ObjectName|Categories|UsageTerms|Restrictions"
                        ),
                    }
                    try:
                        data = api_call(params)
                    except Exception as exc:
                        log(f"[{domain}] metadata batch failed: {exc}")
                        continue
                    pages = data.get("query", {}).get("pages", [])
                    for page in pages:
                        stats["metadata_pages"] += 1
                        pid = int(page.get("pageid") or 0)
                        if pid and pid in records_by_pageid:
                            stats["already_have"] += 1
                            continue
                        cand, reason = metadata_to_candidate(
                            page,
                            domain,
                            min_dim=args.min_original_dim,
                            max_aspect=args.max_aspect,
                        )
                        if cand is None:
                            stats[f"reject_{reason}"] += 1
                            continue
                        # Check duplicate title/pageid inside candidate buffer.
                        if any(c["pageid"] == cand["pageid"] for c in pending_candidates):
                            continue
                        pending_candidates.append(cand)
                        if len(pending_candidates) >= count and len(pending_candidates) >= candidate_buffer_target:
                            # allow finishing the current batch but not huge buffers
                            if len(pending_candidates) >= count + 50:
                                break
                    if metadata_index % 500 < 50:
                        log(
                            f"[{domain}] metadata {metadata_index}/{len(titles)} | "
                            f"valid_pending={len(pending_candidates)} | accepted={domain_counts[domain]}"
                        )

            accepted_this_run = 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                while domain_counts[domain] < target:
                    need_now = target - domain_counts[domain]
                    if len(pending_candidates) < min(candidate_buffer_target, need_now + 10):
                        fetch_candidates_until(min(candidate_buffer_target, need_now + 25))
                    if not pending_candidates:
                        if metadata_index >= len(titles):
                            log(
                                f"[{domain}] candidate pool exhausted; accepted "
                                f"{domain_counts[domain]}/{target}"
                            )
                            break
                        continue
                    chunk_size = min(len(pending_candidates), max(args.workers * 3, 12))
                    chunk = pending_candidates[:chunk_size]
                    del pending_candidates[:chunk_size]
                    results = list(
                        pool.map(lambda c: fetch_thumbnail(c["thumb_url"]), chunk)
                    )
                    for cand, res in zip(chunk, results):
                        if domain_counts[domain] >= target:
                            break
                        if not res.get("ok"):
                            stats[f"download_{res.get('error', 'failed')}"] += 1
                            continue
                        if res["sha256"] in seen_shas:
                            stats["reject_duplicate_sha"] += 1
                            continue
                        # Skip if this pageid was accepted meanwhile (shouldn't happen).
                        if cand["pageid"] in records_by_pageid:
                            stats["already_have"] += 1
                            continue
                        idx = next_index[domain]
                        next_index[domain] = idx + 1
                        rid = f"{domain}_{idx:06d}"
                        rel_image = f"images/{domain}/{rid}.{res['ext']}"
                        abs_image = out_dir / rel_image
                        abs_image.parent.mkdir(parents=True, exist_ok=True)
                        tmp_path = abs_image.with_suffix(abs_image.suffix + ".tmp")
                        tmp_path.write_bytes(res["bytes"])
                        os.replace(tmp_path, abs_image)
                        record = {
                            "id": rid,
                            "image": rel_image,
                            "caption": cand["caption"],
                            "domain": domain,
                            "style": cand["style"],
                            "scene": {"domain": domain, "style": cand["style"]},
                            "source_url": cand["description_url"],
                            "source_id": f"wikimedia_commons:{cand['pageid']}",
                            "license": cand["license"],
                            "width": res["width"],
                            "height": res["height"],
                            "quality": {
                                "commons_title": cand["title"],
                                "commons_pageid": cand["pageid"],
                                "license_url": cand["license_url"],
                                "usage_terms": cand["usage_terms"],
                                "artist": cand["artist"],
                                "original_width": cand["original_width"],
                                "original_height": cand["original_height"],
                                "original_mime": cand["mime"],
                                "stored_width": res["width"],
                                "stored_height": res["height"],
                                "sha256": res["sha256"],
                                "categories_excerpt": cand["categories"],
                                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                                "caption_source": "Wikimedia Commons ImageDescription/ObjectName",
                                "style_source": "deterministic keyword heuristic on title+caption",
                                "scene_annotation": "minimal: verified domain+style only; no object-level scene annotated",
                                "thumb_width_requested": args.thumb_width,
                            },
                        }
                        append_record(record)
                        records_by_pageid[cand["pageid"]] = record
                        seen_shas.add(res["sha256"])
                        domain_counts[domain] += 1
                        accepted_this_run += 1
                        stats["accepted"] += 1
                        if domain_counts[domain] % 50 == 0 or domain_counts[domain] == target:
                            log(
                                f"[{domain}] accepted {domain_counts[domain]}/{target} "
                                f"(this run {accepted_this_run})"
                            )
            log(
                f"[{domain}] done: accepted total {domain_counts[domain]}/{target} | stats="
                f"{dict(stats)}"
            )
    finally:
        state_fh.close()

    all_records = list(records_by_pageid.values())
    if not all_records:
        log("No records downloaded; nothing to write.")
        return 1
    log(f"\nAssigning group-aware splits for {len(all_records)} records...")
    all_records = assign_splits(
        [{k: v for k, v in r.items() if k != "split"} for r in all_records],
        {"train": 0.90, "val": 0.05, "test": 0.05},
        seed=args.seed,
    )
    ordered = []
    for domain in DEFAULT_DOMAINS:
        dom_recs = [r for r in all_records if r["domain"] == domain]
        dom_recs.sort(key=lambda r: r["id"])
        ordered.extend(dom_recs)
    write_manifest(manifest_path, ordered)

    summary = {
        "source": "Wikimedia Commons API (commons.wikimedia.org)",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "targets": targets,
        "actual_counts": dict(Counter(r["domain"] for r in ordered)),
        "split_counts": dict(Counter(r["split"] for r in ordered)),
        "license_counts": dict(Counter(r["license"] for r in ordered)),
        "download_stats": {d: dict(c) for d, c in download_stats.items()},
        "manifest": str(manifest_path),
        "notes": [
            "Captions come from Commons ImageDescription/ObjectName metadata, not fabricated.",
            "Licenses are Commons LicenseShortName values; see quality.license_url per record.",
            "scene metadata is minimal (domain+style only); object-level structure is not annotated.",
            "style labels are deterministic keyword heuristics from title+caption.",
            "Thumbnails were rendered by Wikimedia at requested width; attribution/license terms apply per file.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("\nDataset manifest written:", manifest_path)
    log("Summary:", json.dumps({k: summary[k] for k in ("actual_counts", "split_counts")}, indent=2))
    log("License distribution:", json.dumps(summary["license_counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
