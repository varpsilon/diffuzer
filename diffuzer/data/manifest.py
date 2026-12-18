"""Manifest JSONL schema and loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DOMAIN_VOCAB: tuple[str, ...] = (
    "physics",
    "mathematics",
    "biology",
    "chemistry",
    "engineering",
    "earth_space",
)
SPLIT_VOCAB: tuple[str, ...] = ("train", "val", "test")


class ManifestRecord(BaseModel):
    """One dataset record in manifest.jsonl.

    Required: id, image, caption, domain, license, split.
    Optional: style, structured scene, source identifiers, dimensions, quality.
    Extra keys are preserved (extra="allow") for extensibility.
    """

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    image: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    domain: Literal[
        "physics", "mathematics", "biology", "chemistry", "engineering", "earth_space"
    ]
    style: str | None = None
    scene: dict[str, Any] | None = None
    source_url: str | None = None
    source_id: str | None = None
    license: str = Field(min_length=1)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    split: Literal["train", "val", "test"]
    quality: dict[str, Any] | None = None

    @field_validator("id", "image", "caption", "license")
    @classmethod
    def _strip_nonempty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must be non-empty")
        return v

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def iter_manifest_lines(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line_number, raw_dict) for each non-empty JSONL line."""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no}: record must be a JSON object")
            yield line_no, obj


def load_manifest(path: str | Path, validate: bool = True) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    for line_no, obj in iter_manifest_lines(path):
        if validate:
            try:
                records.append(ManifestRecord.model_validate(obj))
            except Exception as e:
                raise ValueError(f"Manifest line {line_no} invalid: {e}") from e
        else:
            records.append(obj)  # type: ignore[arg-type]
    return records


def load_validated_records(
    path: str | Path, split: str | None = None
) -> list[ManifestRecord]:
    records = load_manifest(path, validate=True)
    if split is not None:
        records = [r for r in records if r.split == split]
    return records


def resolve_image_path(manifest_path: str | Path, image: str) -> Path:
    p = Path(image)
    if p.is_absolute():
        return p
    return Path(manifest_path).resolve().parent / p


def write_manifest(path: str | Path, records: list[dict[str, Any]]) -> None:
    """Atomically write JSONL records."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=True, sort_keys=False) + "\n")
    tmp.replace(p)
