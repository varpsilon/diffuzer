"""Dataset validation: schema, images, duplicates, splits, distributions.

Nothing is silently repaired or invented: every problem is reported by type and
record ID so a dataset engineer can fix the source manifest.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .manifest import (
    DOMAIN_VOCAB,
    SPLIT_VOCAB,
    ManifestRecord,
    iter_manifest_lines,
    resolve_image_path,
)

PLACEHOLDER_LICENSES = {"unknown", "none", "tbd", "n/a", "na", "?", "-"}


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: str | Path, hash_size: int = 8) -> int:
    """64-bit difference hash of the grayscale image (perceptual fingerprint)."""
    with Image.open(path) as im:
        im.load()
        g = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(g, dtype="int16")
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming_distance(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def find_near_duplicates(
    hashes: dict[str, int], threshold: int = 2, max_pairs: int = 200
) -> list[dict[str, Any]]:
    """Near-duplicate pairs via 4-band 16-bit bucketing + Hamming verification."""
    if threshold < 0:
        return []
    bands: list[dict[int, list[str]]] = [defaultdict(list) for _ in range(4)]
    for rec_id, h in hashes.items():
        for bi in range(4):
            band = (h >> (16 * bi)) & 0xFFFF
            bands[bi][band].append(rec_id)
    candidate_pairs: set[tuple[str, str]] = set()
    for band_map in bands:
        for ids in band_map.values():
            if len(ids) < 2:
                continue
            ids_sorted = sorted(ids)
            for i in range(len(ids_sorted)):
                for j in range(i + 1, len(ids_sorted)):
                    candidate_pairs.add((ids_sorted[i], ids_sorted[j]))
                    if len(candidate_pairs) > 500_000:
                        break
    pairs: list[dict[str, Any]] = []
    for a, b in sorted(candidate_pairs):
        if b in hashes and a in hashes:
            d = hamming_distance(hashes[a], hashes[b])
            if d <= threshold:
                pairs.append({"a": a, "b": b, "distance": d})
                if len(pairs) >= max_pairs:
                    break
    return pairs


def validate_manifest(
    manifest_path: str | Path,
    *,
    check_images: bool = True,
    near_duplicate_hamming: int = 2,
    target_counts: dict[str, int] | None = None,
    resolution: int = 256,
) -> dict[str, Any]:
    """Run full validation and return a structured report."""
    manifest_path = Path(manifest_path)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    valid_records: list[ManifestRecord] = []

    def err(kind: str, message: str, **extra: Any) -> None:
        errors.append({"type": kind, "message": message, **extra})

    def warn(kind: str, message: str, **extra: Any) -> None:
        warnings.append({"type": kind, "message": message, **extra})

    for line_no, obj in iter_manifest_lines(manifest_path):
        try:
            rec = ManifestRecord.model_validate(obj)
        except Exception as e:
            err("schema_error", str(e), line=line_no, id=obj.get("id"))
            continue
        records.append(rec.to_dict())
        valid_records.append(rec)

    # Duplicate IDs
    id_counts = Counter(r.id for r in valid_records)
    for rid, count in id_counts.items():
        if count > 1:
            err("duplicate_id", f"id {rid!r} appears {count} times", id=rid)

    # Domain / split distributions
    domain_counts = Counter(r.domain for r in valid_records)
    for d in DOMAIN_VOCAB:
        if d not in domain_counts:
            warn("missing_domain", f"domain {d!r} has 0 records", domain=d)
    split_counts = Counter(r.split for r in valid_records)
    for s in SPLIT_VOCAB:
        if split_counts.get(s, 0) == 0:
            warn("empty_split", f"split {s!r} has 0 records", split=s)

    domain_report: dict[str, Any] = {}
    for d in DOMAIN_VOCAB:
        entry: dict[str, Any] = {"count": domain_counts.get(d, 0)}
        if target_counts and d in target_counts:
            entry["target"] = target_counts[d]
            entry["delta"] = entry["count"] - target_counts[d]
        domain_report[d] = entry

    # License and style presence
    license_counts = Counter(r.license for r in valid_records)
    for lic, count in license_counts.items():
        if lic.strip().lower() in PLACEHOLDER_LICENSES:
            warn("placeholder_license", f"license value {lic!r} is a placeholder ({count} records)", license=lic)
    for r in valid_records:
        if not r.style:
            warn("missing_style", "style label missing", id=r.id)
        if not r.source_url and not r.source_id:
            warn("missing_source", "neither source_url nor source_id present", id=r.id)

    # Structured scene metadata
    missing_scene_records: list[str] = []
    incomplete_scene_records: list[str] = []
    for r in valid_records:
        if r.scene is None:
            missing_scene_records.append(r.id)
            continue
        try:
            from ..models.scene_encoder import Scene

            scene = Scene.model_validate(r.scene)
            if scene.is_empty():
                missing_scene_records.append(r.id)
            elif not scene.objects and not scene.properties and not scene.constraints:
                incomplete_scene_records.append(r.id)
        except Exception as e:
            err("invalid_scene", f"scene failed schema validation: {e}", id=r.id)
    if missing_scene_records:
        warn(
            "missing_scene_metadata",
            f"{len(missing_scene_records)} records have no structured scene metadata",
            count=len(missing_scene_records),
            ids=missing_scene_records[:20],
        )

    # Image checks + duplicates
    sha_map: dict[str, list[str]] = defaultdict(list)
    dhash_map: dict[str, int] = {}
    actual_dims: dict[str, tuple[int, int]] = {}
    if check_images:
        for r in valid_records:
            img_path = resolve_image_path(manifest_path, r.image)
            if not img_path.exists():
                err("missing_image", f"image file not found: {img_path}", id=r.id)
                continue
            try:
                with Image.open(img_path) as im:
                    im.load()
                    w, h = im.size
                    mode = im.mode
            except Exception as e:
                err("corrupt_image", f"cannot read image {img_path}: {e}", id=r.id)
                continue
            actual_dims[r.id] = (w, h)
            if r.width is not None and r.height is not None:
                if (r.width, r.height) != (w, h):
                    err(
                        "dimension_mismatch",
                        f"manifest says {r.width}x{r.height}, file is {w}x{h}",
                        id=r.id,
                    )
            if min(w, h) < resolution:
                warn(
                    "low_resolution",
                    f"image {w}x{h} smaller than target {resolution}px",
                    id=r.id,
                )
            try:
                sha = compute_sha256(img_path)
                sha_map[sha].append(r.id)
                dhash_map[r.id] = compute_dhash(img_path)
            except Exception as e:
                warn("hashing_failed", f"could not hash {img_path}: {e}", id=r.id)

    exact_duplicates = [
        {"sha256": sha, "ids": ids}
        for sha, ids in sha_map.items()
        if len(ids) > 1
    ]
    for group in exact_duplicates:
        err(
            "exact_duplicate",
            f"byte-identical images share ids {group['ids']}",
            ids=group["ids"],
            sha256=group["sha256"],
        )
    near_duplicates = find_near_duplicates(dhash_map, threshold=near_duplicate_hamming)
    for pair in near_duplicates:
        warn(
            "near_duplicate",
            f"ids {pair['a']} and {pair['b']} have dHash distance {pair['distance']}",
            **pair,
        )

    # Split integrity: identical image bytes or shared source across splits
    id_to_split = {r.id: r.split for r in valid_records}
    for sha, ids in sha_map.items():
        splits = {id_to_split[i] for i in ids}
        if len(splits) > 1:
            err(
                "split_leak_image",
                f"identical image data appears in splits {sorted(splits)}: ids {ids}",
                ids=ids,
                splits=sorted(splits),
            )
    source_to_records: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in valid_records:
        if r.source_id:
            source_to_records[f"id:{r.source_id}"].append(r)
        elif r.source_url:
            source_to_records[f"url:{r.source_url}"].append(r)
    for key, recs in source_to_records.items():
        splits = {r.split for r in recs}
        if len(splits) > 1:
            err(
                "split_leak_source",
                f"source {key} spans splits {sorted(splits)}",
                source=key,
                ids=[r.id for r in recs[:20]],
                splits=sorted(splits),
            )

    report = {
        "manifest": str(manifest_path),
        "ok": len(errors) == 0,
        "total_records": len(valid_records),
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "splits": dict(split_counts),
            "domains": domain_report,
            "licenses": dict(license_counts),
            "missing_scene_metadata": len(missing_scene_records),
            "missing_scene_ids": missing_scene_records[:50],
            "incomplete_scene_metadata": len(incomplete_scene_records),
            "exact_duplicate_groups": len(exact_duplicates),
            "near_duplicate_pairs": len(near_duplicates),
        },
        "duplicates": {
            "exact": exact_duplicates[:50],
            "near": near_duplicates[:50],
        },
        "error_counts": dict(Counter(e["type"] for e in errors)),
        "warning_counts": dict(Counter(w["type"] for w in warnings)),
    }
    return report


def _stable_hash(text: str, seed: int) -> str:
    return hashlib.blake2b(f"{seed}:{text}".encode(), digest_size=16).hexdigest()


def assign_splits(
    records: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int = 42,
    split_keys: tuple[str, ...] = ("train", "val", "test"),
) -> list[dict[str, Any]]:
    """Deterministic group-aware split assignment.

    Records sharing source_id/source_url are kept in one split so that related
    images do not leak across train/val/test. Groups are hash-shuffled
    deterministically and greedily assigned toward target proportions.
    """
    if not records:
        return []
    total = len(records)
    ratio_sum = sum(ratios[s] for s in split_keys)
    targets = {s: total * ratios[s] / ratio_sum for s in split_keys}

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("source_id"):
            key = f"id:{rec['source_id']}"
        elif rec.get("source_url"):
            key = f"url:{rec['source_url']}"
        elif rec.get("id"):
            key = f"record:{rec['id']}"
        else:
            key = f"image:{rec.get('image')}"
        groups[key].append(rec)

    group_items = sorted(groups.items(), key=lambda kv: _stable_hash(kv[0], seed))
    current = {s: 0 for s in split_keys}
    assigned: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {
        s: [] for s in split_keys
    }
    for key, recs in group_items:
        best_split = None
        best_score = None
        for s in split_keys:
            remaining = targets[s] - current[s]
            score = (remaining, -split_keys.index(s))
            if best_score is None or score > best_score:
                best_score = score
                best_split = s
        assert best_split is not None
        assigned[best_split].append((key, recs))
        current[best_split] += len(recs)

    def _group_count(groups_list: list[tuple[str, list[dict[str, Any]]]]) -> int:
        return sum(len(recs) for _, recs in groups_list)

    # Guarantee non-empty val/test when enough groups exist by moving one whole
    # group out of the largest split (keeps group integrity intact).
    if len(group_items) >= len(split_keys):
        for s in split_keys:
            if not assigned[s]:
                donors = [x for x in split_keys if len(assigned[x]) > 1]
                if donors:
                    donor = max(donors, key=lambda x: _group_count(assigned[x]))
                    moved = assigned[donor].pop()
                    assigned[s].append(moved)

    split_by_id: dict[str, str] = {}
    for s, groups_list in assigned.items():
        for _key, recs in groups_list:
            for r in recs:
                split_by_id[r["id"]] = s

    # Preserve original record order and return copies with split assigned.
    out: list[dict[str, Any]] = []
    for rec in records:
        new_rec = dict(rec)
        new_rec["split"] = split_by_id[rec["id"]]
        out.append(new_rec)
    return out
