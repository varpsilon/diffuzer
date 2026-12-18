#!/usr/bin/env python3
"""Validate a Diffuzer manifest and optionally assign reproducible splits."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from diffuzer.config import load_config
from diffuzer.data.manifest import iter_manifest_lines, write_manifest
from diffuzer.data.validation import assign_splits, validate_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--no-images", action="store_true", help="skip image/duplicate checks")
    ap.add_argument("--assign-splits", action="store_true")
    ap.add_argument("--output", default=None, help="output manifest when assigning splits")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--report", default=None, help="write JSON validation report")
    ap.add_argument("--near-duplicate-hamming", type=int, default=None)
    ap.add_argument("--resolution", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(dataset_path=args.dataset_config).data
    manifest_path = Path(args.manifest)

    if args.assign_splits:
        records = [obj for _, obj in iter_manifest_lines(manifest_path)]
        records = assign_splits(records, cfg.split_ratios, seed=cfg.split_seed)
        counts = Counter(r["split"] for r in records)
        print(f"Assigned splits (group-aware, seed={cfg.split_seed}): {dict(counts)}")
        if args.in_place:
            out_path = manifest_path
        elif args.output:
            out_path = Path(args.output)
        else:
            raise SystemExit("--assign-splits requires --output PATH or --in-place")
        write_manifest(out_path, records)
        manifest_path = out_path
        print(f"Wrote {manifest_path}")

    report = validate_manifest(
        manifest_path,
        check_images=not args.no_images,
        near_duplicate_hamming=args.near_duplicate_hamming
        if args.near_duplicate_hamming is not None
        else cfg.near_duplicate_hamming,
        target_counts=cfg.target_counts,
        resolution=args.resolution or cfg.resolution,
    )
    print(
        f"Validated {report['total_records']} records | "
        f"errors={len(report['errors'])} warnings={len(report['warnings'])}"
    )
    print(f"Splits: {report['counts']['splits']}")
    print("Domains:")
    for dom, info in report["counts"]["domains"].items():
        delta = f" (delta {info['delta']:+d})" if "delta" in info else ""
        print(f"  {dom}: {info['count']}{delta}")
    print(
        f"Missing scene metadata: {report['counts']['missing_scene_metadata']} | "
        f"Exact dup groups: {report['counts']['exact_duplicate_groups']} | "
        f"Near dup pairs: {report['counts']['near_duplicate_pairs']}"
    )
    for e in report["errors"][:20]:
        print(f"ERROR [{e['type']}] id={e.get('id')}: {e['message']}")
    for w in report["warnings"][:10]:
        print(f"WARN  [{w['type']}] id={w.get('id')}: {w['message']}")
    if len(report["errors"]) > 20:
        print(f"... and {len(report['errors']) - 20} more errors")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"Report written to {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
