"""Structured scientific scene schema, tokenizer and trainable scene encoder.

The schema is intentionally small and extensible. It expresses a scientific
domain, object types and properties, relationships, spatial arrangements,
geometry, visual style and optional constraints without inventing a large
ontology for v1.

The tokenizer turns a structured scene into a deterministic sequence of typed
tokens. Values are mapped into a fixed-size hashed vocabulary using blake2b
(platform-independent), so new vocabulary terms remain representable without a
fixed closed word list. Hash collisions are possible and documented.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Literal, Union

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from .attention import Attention
from .embeddings import RMSNorm
from .moe import MLP

# ---------------------------------------------------------------------------
# Token kinds (must match scene_kind_size >= 16)
# ---------------------------------------------------------------------------
KIND_SPECIAL = 0
KIND_SCENE = 1
KIND_DOMAIN = 2
KIND_STYLE = 3
KIND_OBJECT = 4
KIND_OBJECT_TYPE = 5
KIND_PROPERTY_KEY = 6
KIND_PROPERTY_VALUE = 7
KIND_RELATION_SUBJECT = 8
KIND_RELATION_PREDICATE = 9
KIND_RELATION_OBJECT = 10
KIND_GEOMETRY_KEY = 11
KIND_GEOMETRY_VALUE = 12
KIND_SPATIAL = 13
KIND_CONSTRAINT = 14
KIND_END = 15
NUM_TOKEN_KINDS = 16

VALUE_PAD = 0
VALUE_EMPTY = 1
VALUE_BOS = 2
VALUE_EOS = 3
HASH_OFFSET = 4


# ---------------------------------------------------------------------------
# Typed schema (pydantic)
# ---------------------------------------------------------------------------
class Property(BaseModel):
    name: str
    value: Union[str, float, int, bool, None] = None
    unit: str | None = None


class SceneObject(BaseModel):
    id: str | None = None
    type: str
    properties: list[Property] = Field(default_factory=list)


class Relationship(BaseModel):
    subject: str
    predicate: str
    object: str


class SpatialRelation(BaseModel):
    subject: str
    relation: str
    object: str


class Geometry(BaseModel):
    coordinate_system: str | None = None
    dimensions: list[float] | None = None
    bounds: list[float] | None = None
    view: str | None = None
    camera: str | None = None
    units: str | None = None
    parameters: list[Property] = Field(default_factory=list)


class Constraint(BaseModel):
    kind: str
    description: str | None = None
    expression: str | None = None
    value: float | None = None
    unit: str | None = None


class Scene(BaseModel):
    """Structured scientific scene description.

    All fields are optional so partial scene annotations are accepted and
    reported explicitly rather than silently invented.
    """

    domain: str | None = None
    style: str | None = None
    objects: list[SceneObject] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    spatial: list[SpatialRelation] = Field(default_factory=list)
    geometry: Geometry | None = None
    properties: list[Property] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not any(
            [
                self.domain,
                self.style,
                self.objects,
                self.relationships,
                self.spatial,
                self.properties,
                self.constraints,
                self.geometry is not None
                and any(
                    v is not None and v != [] and v != {}
                    for v in self.geometry.model_dump().values()
                ),
            ]
        )


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneToken:
    kind: int
    value: str
    numeric: float | None = None


def hash_value(text: str, vocab_size: int) -> int:
    if vocab_size <= HASH_OFFSET:
        raise ValueError("scene_vocab_size too small")
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    n = int.from_bytes(digest, "little")
    return HASH_OFFSET + (n % (vocab_size - HASH_OFFSET))


def _is_numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _emit_property(tokens: list[SceneToken], prop: Property, prefix: str = "") -> None:
    name = f"{prefix}{prop.name}" if prefix else prop.name
    tokens.append(SceneToken(KIND_PROPERTY_KEY, name))
    raw = prop.value
    if _is_numeric(raw):
        unit = f" {prop.unit}" if prop.unit else ""
        tokens.append(SceneToken(KIND_PROPERTY_VALUE, f"{name}={raw}{unit}", float(raw)))
    elif isinstance(raw, bool):
        tokens.append(SceneToken(KIND_PROPERTY_VALUE, f"{name}={'true' if raw else 'false'}"))
    else:
        val = "null" if raw is None else str(raw)
        unit = f" {prop.unit}" if prop.unit else ""
        tokens.append(SceneToken(KIND_PROPERTY_VALUE, f"{name}={val}{unit}"))


def _emit_geometry(tokens: list[SceneToken], geometry: Geometry) -> None:
    scalar_fields = {
        "coordinate_system": geometry.coordinate_system,
        "view": geometry.view,
        "camera": geometry.camera,
        "units": geometry.units,
    }
    for key, val in scalar_fields.items():
        if val is not None:
            tokens.append(SceneToken(KIND_GEOMETRY_KEY, f"geometry.{key}"))
            tokens.append(SceneToken(KIND_GEOMETRY_VALUE, f"geometry.{key}={val}"))
    for key in ("dimensions", "bounds"):
        vals = getattr(geometry, key)
        if vals:
            tokens.append(SceneToken(KIND_GEOMETRY_KEY, f"geometry.{key}"))
            for i, v in enumerate(vals):
                tokens.append(
                    SceneToken(KIND_GEOMETRY_VALUE, f"geometry.{key}[{i}]", float(v))
                )
    for p in geometry.parameters:
        _emit_property(tokens, p, prefix="geometry.")


def scene_to_tokens(scene: Scene | dict[str, Any] | None) -> list[SceneToken]:
    """Deterministically convert a Scene (or dict/None) to typed tokens."""
    tokens: list[SceneToken] = [SceneToken(KIND_SCENE, "[SCENE]")]
    if scene is None:
        tokens.append(SceneToken(KIND_SPECIAL, "[EMPTY]"))
        tokens.append(SceneToken(KIND_END, "[END]"))
        return tokens
    if isinstance(scene, dict):
        scene = Scene.model_validate(scene)
    if scene.is_empty():
        tokens.append(SceneToken(KIND_SPECIAL, "[EMPTY]"))
        tokens.append(SceneToken(KIND_END, "[END]"))
        return tokens

    if scene.domain:
        tokens.append(SceneToken(KIND_DOMAIN, f"domain:{scene.domain}"))
    if scene.style:
        tokens.append(SceneToken(KIND_STYLE, f"style:{scene.style}"))

    for prop in scene.properties:
        _emit_property(tokens, prop)

    for obj in scene.objects:
        obj_id = obj.id or obj.type
        tokens.append(SceneToken(KIND_OBJECT, f"object:{obj_id}"))
        tokens.append(SceneToken(KIND_OBJECT_TYPE, f"type:{obj.type}"))
        prefix = f"{obj_id}." if obj.id else ""
        for prop in obj.properties:
            _emit_property(tokens, prop, prefix=prefix)

    for rel in scene.relationships:
        tokens.append(SceneToken(KIND_RELATION_SUBJECT, f"subject:{rel.subject}"))
        tokens.append(SceneToken(KIND_RELATION_PREDICATE, f"predicate:{rel.predicate}"))
        tokens.append(SceneToken(KIND_RELATION_OBJECT, f"object:{rel.object}"))

    for sp in scene.spatial:
        tokens.append(SceneToken(KIND_RELATION_SUBJECT, f"subject:{sp.subject}"))
        tokens.append(SceneToken(KIND_SPATIAL, f"spatial:{sp.relation}"))
        tokens.append(SceneToken(KIND_RELATION_OBJECT, f"object:{sp.object}"))

    if scene.geometry is not None:
        _emit_geometry(tokens, scene.geometry)

    for con in scene.constraints:
        tokens.append(SceneToken(KIND_CONSTRAINT, f"constraint:{con.kind}"))
        if con.description:
            tokens.append(SceneToken(KIND_CONSTRAINT, f"description:{con.description}"))
        if con.expression:
            tokens.append(SceneToken(KIND_CONSTRAINT, f"expression:{con.expression}"))
        if con.value is not None:
            unit = f" {con.unit}" if con.unit else ""
            tokens.append(
                SceneToken(KIND_CONSTRAINT, f"value={con.value}{unit}", float(con.value))
            )

    tokens.append(SceneToken(KIND_END, "[END]"))
    return tokens


def collate_scene_tokens(
    scenes: list[Scene | dict[str, Any] | None],
    max_tokens: int,
    vocab_size: int,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Pad/truncate tokenized scenes into fixed-length tensors.

    Truncation keeps the first max_tokens-1 tokens and replaces the last slot
    with [END] so the sequence remains explicitly terminated.
    """
    b = len(scenes)
    kind_ids = torch.zeros((b, max_tokens), dtype=torch.long)
    value_ids = torch.zeros((b, max_tokens), dtype=torch.long)
    numeric = torch.zeros((b, max_tokens), dtype=torch.float32)
    has_numeric = torch.zeros((b, max_tokens), dtype=torch.bool)
    mask = torch.zeros((b, max_tokens), dtype=torch.bool)

    for bi, scene in enumerate(scenes):
        toks = scene_to_tokens(scene)
        if len(toks) > max_tokens:
            toks = toks[: max_tokens - 1] + [SceneToken(KIND_END, "[END]")]
        for ti, tok in enumerate(toks):
            kind_ids[bi, ti] = tok.kind
            if tok.value == "[EMPTY]":
                vid = VALUE_EMPTY
            elif tok.value == "[SCENE]":
                vid = VALUE_BOS
            elif tok.value == "[END]":
                vid = VALUE_EOS
            else:
                vid = hash_value(tok.value, vocab_size)
            value_ids[bi, ti] = vid
            mask[bi, ti] = True
            if tok.numeric is not None and math.isfinite(tok.numeric):
                numeric[bi, ti] = tok.numeric
                has_numeric[bi, ti] = True

    out = {
        "kind_ids": kind_ids,
        "value_ids": value_ids,
        "numeric": numeric,
        "has_numeric": has_numeric,
        "mask": mask,
    }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


def pack_single_scene(
    scene: Scene | dict[str, Any] | None,
    max_tokens: int,
    vocab_size: int,
) -> dict[str, torch.Tensor]:
    """Single-example tokenization with leading batch dimension 1."""
    return collate_scene_tokens([scene], max_tokens, vocab_size)


# ---------------------------------------------------------------------------
# Scene encoder
# ---------------------------------------------------------------------------
class SceneBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, norm_eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=norm_eps)
        self.attn = Attention(dim, num_heads)
        self.norm2 = RMSNorm(dim, eps=norm_eps)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def init_identity_residual(self) -> None:
        """Zero both residual branches so this block is exactly an identity."""
        with torch.no_grad():
            self.attn.out_proj.weight.zero_()
            self.attn.out_proj.bias.zero_()
            self.mlp.fc2.weight.zero_()
            self.mlp.fc2.bias.zero_()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask=mask)
        x = x + self.mlp(self.norm2(x))
        return x


class SceneEncoder(nn.Module):
    """Custom 2-block transformer encoder for structured scene tokens."""

    def __init__(
        self,
        hidden_size: int = 512,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_tokens: int = 96,
        vocab_size: int = 2048,
        kind_size: int = 16,
        num_freqs: int = 32,
        output_dim: int | None = None,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if kind_size < NUM_TOKEN_KINDS:
            raise ValueError(f"kind_size must be >= {NUM_TOKEN_KINDS}")
        self.hidden_size = hidden_size
        self.max_tokens = max_tokens
        self.vocab_size = vocab_size
        self.num_freqs = num_freqs

        self.kind_embedding = nn.Embedding(kind_size, hidden_size)
        self.value_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=VALUE_PAD)
        self.position_embedding = nn.Embedding(max_tokens, hidden_size)
        self.numeric_proj = nn.Linear(2 * num_freqs, hidden_size)
        # Log-spaced frequencies spanning ~1e0..1e3; values are compressed with
        # sign(x)*log1p(|x|) before projection.
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_freqs))
        self.register_buffer("numeric_freqs", freqs, persistent=False)

        self.blocks = nn.ModuleList(
            [SceneBlock(hidden_size, num_heads, mlp_ratio, norm_eps) for _ in range(depth)]
        )
        self.norm = RMSNorm(hidden_size, eps=norm_eps)
        if output_dim is not None and output_dim != hidden_size:
            self.out_proj: nn.Module = nn.Linear(hidden_size, output_dim)
        else:
            self.out_proj = nn.Identity()

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.kind_embedding.weight, std=0.02)
        nn.init.normal_(self.value_embedding.weight, std=0.02)
        with torch.no_grad():
            self.value_embedding.weight[VALUE_PAD].zero_()
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.normal_(self.numeric_proj.weight, std=0.02)
        nn.init.zeros_(self.numeric_proj.bias)

    def forward(
        self,
        kind_ids: torch.Tensor,
        value_ids: torch.Tensor,
        numeric: torch.Tensor,
        has_numeric: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b, s = kind_ids.shape
        if s > self.max_tokens:
            raise ValueError(f"Scene token length {s} exceeds max_tokens={self.max_tokens}")
        device = kind_ids.device
        pos = torch.arange(s, device=device)
        x = (
            self.kind_embedding(kind_ids)
            + self.value_embedding(value_ids)
            + self.position_embedding(pos)[None, :, :]
        )
        x_f = numeric.float()
        compressed = torch.sign(x_f) * torch.log1p(torch.abs(x_f))
        angles = compressed[..., None] * self.numeric_freqs[None, None, :]
        feats = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        num_emb = self.numeric_proj(feats.to(x.dtype))
        x = x + num_emb * has_numeric.unsqueeze(-1).to(x.dtype)

        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        x = self.out_proj(x)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x
