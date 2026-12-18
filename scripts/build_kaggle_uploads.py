#!/usr/bin/env python3
"""Build Kaggle-upload-ready folders for Diffuzer v1 (code + dataset).

Kaggle expects two inputs:
  1. a code dataset  -> the repository (configs, diffuzer/, scripts/, notebooks/, ...)
  2. a data dataset  -> manifest.jsonl + images/ with the exact relative paths
                        referenced by the manifest

This script assembles both under ``kaggle_upload/`` (hardlinks images when
possible, so no extra disk space is used). Upload the two folders as separate
Kaggle datasets (or pass --zip to also create zip archives).

Examples:
    python scripts/build_kaggle_uploads.py
    python scripts/build_kaggle_uploads.py --out-dir kaggle_upload --zip
    python scripts/build_kaggle_uploads.py --skip-code
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import os
import shutil

from diffuzer.data.manifest import iter_manifest_lines, resolve_image_path

CODE_ITEMS = [
    "configs",
    "diffuzer",
    "scripts",
    "notebooks",
    "docs",
    "tests",
    "pyproject.toml",
    "requirements.txt",
    "README.md",
]

IGNORE_DIRS = {"__pycache__", ".pytest_cache", ".git", "*.egg-info"}


def _ignore(directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for n in names:
        if n in IGNORE_DIRS or n.endswith((".pyc", ".pyo")):
            ignored.add(n)
    return ignored


def _link_or_copy(src: Path, dst: Path, *, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def build_code(out: Path) -> Path:
    code_dir = out / "code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    code_dir.mkdir(parents=True)
    for item in CODE_ITEMS:
        src = _ROOT / item
        if not src.exists():
            print(f"[code] skipping missing {item}")
            continue
        dst = code_dir / item
        if src.is_dir():
            shutil.copytree(src, dst, ignore=_ignore)
        else:
            shutil.copy2(src, dst)
    n_files = sum(1 for p in code_dir.rglob("*") if p.is_file())
    print(f"[code] wrote {code_dir} ({n_files} files)")
    return code_dir


def build_dataset(out: Path, manifest: Path, *, copy: bool) -> Path:
    dataset_dir = out / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True)
    shutil.copy2(manifest, dataset_dir / "manifest.jsonl")

    n = 0
    missing: list[str] = []
    for _line_no, rec in iter_manifest_lines(manifest):
        image = rec["image"]
        img_path = Path(image)
        if img_path.is_absolute():
            raise SystemExit(
                f"Manifest record {rec.get('id')!r} has an absolute image path ({image!r}). "
                "Kaggle datasets need relative paths such as images/<domain>/<file>."
            )
        src = resolve_image_path(manifest, image)
        if not src.exists():
            missing.append(image)
            continue
        dst = (dataset_dir / image).resolve()
        if not str(dst).startswith(str(dataset_dir.resolve()) + os.sep):
            raise SystemExit(f"Unsafe image path in manifest: {image!r}")
        _link_or_copy(src, dst, copy=copy)
        n += 1
    if missing:
        raise SystemExit(
            f"{len(missing)} images referenced by {manifest} are missing "
            f"(e.g. {missing[:5]})."
        )
    manifest_mb = (dataset_dir / "manifest.jsonl").stat().st_size / 1e6
    print(
        f"[dataset] wrote {dataset_dir} (manifest {manifest_mb:.1f} MB, "
        f"{n} image files {'copied' if copy else 'hardlinked'})"
    )
    return dataset_dir


def make_zip(folder: Path, zip_path: Path) -> Path:
    if zip_path.exists():
        zip_path.unlink()
    archive = shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=folder)
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"[zip] {archive} ({size_mb:.1f} MB)")
    return Path(archive)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", default="kaggle_upload")
    ap.add_argument("--manifest", default="data/manifest.jsonl")
    ap.add_argument("--skip-code", action="store_true")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--copy", action="store_true", help="copy images instead of hardlinking")
    ap.add_argument("--zip", action="store_true", help="also create zip archives for upload")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest)
    if not manifest.is_absolute():
        manifest = _ROOT / manifest

    made: list[Path] = []
    if not args.skip_code:
        made.append(build_code(out))
    if not args.skip_dataset:
        if not manifest.exists():
            raise SystemExit(f"Manifest not found: {manifest}")
        made.append(build_dataset(out, manifest, copy=args.copy))
    if args.zip:
        for folder in made:
            make_zip(folder, out / f"diffuzer-{folder.name}.zip")

    print(
        "\nNext steps:\n"
        "  1. Upload kaggle_upload/code as a Kaggle Dataset (e.g. 'diffuzer-code').\n"
        "  2. Upload kaggle_upload/dataset as a Kaggle Dataset (e.g. 'diffuzer-dataset').\n"
        "  3. Attach both to the Kaggle notebook (notebooks/Diffuzer_Kaggle_Training.ipynb),\n"
        "     enable Internet + GPU accelerator, and run the cells top to bottom."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
