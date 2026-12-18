# Diffuzer Dataset Format

## 1. Manifest JSONL

Each line of `manifest.jsonl` is one JSON object. Paths in `image` are resolved
relative to the manifest file's directory unless absolute.

### Fields

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string, non-empty | yes | Unique record identifier (duplicates are validation errors) |
| `image` | string, non-empty | yes | Relative or absolute image path |
| `caption` | string, non-empty | yes | Natural-language scientific description (T5, max 128 tokens) |
| `domain` | enum | yes | `physics`, `mathematics`, `biology`, `chemistry`, `engineering`, `earth_space` |
| `style` | string or null | optional | Visual style label, e.g. `educational_diagram`, `schematic`, `molecular_structure` |
| `scene` | object or null | optional | Structured scientific scene (see below). Missing metadata is reported explicitly |
| `source_url` | string or null | optional | Source URL |
| `source_id` | string or null | optional | Source group identifier; used for group-aware splitting and leakage checks |
| `license` | string, non-empty | yes | Documented license. Placeholder values (`unknown`, `none`, `tbd`, `n/a`) are warned |
| `width` | int > 0 or null | optional | If present, validated against the actual decoded image size |
| `height` | int > 0 or null | optional | If present, validated against the actual decoded image size |
| `split` | enum | yes | `train`, `val`, or `test` (missing/invalid is a schema error; use `--assign-splits`) |
| `quality` | object or null | optional | Free-form quality metadata preserved as-is |

Extra keys are allowed and preserved (manifest schema uses `extra="allow"`).

### Conceptual example

```json
{
  "id": "physics_000001",
  "image": "images/physics_000001.png",
  "caption": "A scientific illustration of electromagnetic induction.",
  "domain": "physics",
  "style": "educational_diagram",
  "scene": {
    "domain": "physics",
    "style": "educational_diagram",
    "objects": [
      {"id": "magnet", "type": "bar_magnet", "properties": [{"name": "strength", "value": 2.0, "unit": "T"}]},
      {"id": "coil", "type": "copper_coil", "properties": [{"name": "turns", "value": 20}]}
    ],
    "relationships": [
      {"subject": "magnet", "predicate": "moves_through", "object": "coil"}
    ],
    "spatial": [
      {"subject": "magnet", "relation": "along_axis_of", "object": "coil"}
    ],
    "geometry": {
      "coordinate_system": "cartesian",
      "dimensions": [2.0, 1.2],
      "view": "side_cutaway"
    },
    "properties": [],
    "constraints": [
      {"kind": "physical_law", "description": "Faraday's law", "expression": "emf = -dPhi/dt"}
    ]
  },
  "source_id": "source_identifier",
  "license": "CC-BY-4.0",
  "width": 512,
  "height": 512,
  "split": "train"
}
```

## 2. Structured scene schema

Defined with pydantic v2 in `diffuzer/models/scene_encoder.py`:

- `Scene`: `domain`, `style`, `objects: [SceneObject]`, `relationships: [Relationship]`,
  `spatial: [SpatialRelation]`, `geometry: Geometry | None`, `properties: [Property]`,
  `constraints: [Constraint]`.
- `SceneObject`: `id` (optional), `type` (required), `properties: [Property]`.
- `Property`: `name`, `value` (string/number/bool/null), `unit` (optional).
- `Relationship`: `subject`, `predicate`, `object`.
- `SpatialRelation`: `subject`, `relation`, `object`.
- `Geometry`: `coordinate_system`, `dimensions`, `bounds`, `view`, `camera`, `units`,
  `parameters: [Property]`.
- `Constraint`: `kind`, `description`, `expression`, `value`, `unit`.

All fields are optional/defaulted so partial annotations are accepted and reported
(`missing_scene_metadata` / `incomplete_scene_metadata`), never silently invented.
A scene is considered empty if it has no domain/style/objects/relationships/
spatial/properties/constraints/geometry content; empty or null scenes tokenize to
an explicit `[EMPTY]` scene token.

### Tokenization

`scene_to_tokens` deterministically emits typed tokens:

| Kind | Meaning |
|---|---|
| 0 `KIND_SPECIAL` | `[EMPTY]` marker |
| 1 `KIND_SCENE` | `[SCENE]` start token |
| 2 `KIND_DOMAIN` | scientific domain |
| 3 `KIND_STYLE` | visual style |
| 4 `KIND_OBJECT` | object declaration |
| 5 `KIND_OBJECT_TYPE` | object type |
| 6/7 `KIND_PROPERTY_KEY/VALUE` | property name/value (numeric value also gets Fourier features) |
| 8/9/10 `KIND_RELATION_*` | relationship subject/predicate/object |
| 11/12 `KIND_GEOMETRY_KEY/VALUE` | geometry fields and numeric components |
| 13 `KIND_SPATIAL` | spatial relation predicate |
| 14 `KIND_CONSTRAINT` | constraint kind/description/expression/value |
| 15 `KIND_END` | `[END]` terminator |

- Value strings are hashed with blake2b into a fixed vocabulary (`scene_vocab_size`,
  default 2048, ids `>= 4`; ids 0–3 are PAD/EMPTY/BOS/EOS). This allows new terms
  without a closed ontology, with documented collision possibility.
- Numeric values are attached to their token and encoded by log-compressed
  sin/cos Fourier features (`scene_num_freqs` pairs, default 32).
- Sequences are truncated to `scene_max_tokens` (default 96), keeping the first
  `max_tokens-1` tokens and replacing the last slot with `[END]`.
- Padding uses id 0 and `mask=False`; attention masks padded keys so padded
  content cannot affect valid outputs.

`scripts/cache_latents.py` and `scripts/cache_text.py` do not cache scene tokens;
`ManifestDataset` tokenizes `scene` from the manifest on the fly.

## 3. Splits

- Recommended proportions: train 90% / val 5% / test 5% (YAML `split_ratios`).
- `assign_splits(records, ratios, seed)` is deterministic and **group-aware**:
  records sharing `source_id` (or `source_url`) are kept in one split. Groups are
  hash-ordered by seeded blake2b and greedily assigned toward target proportions.
  If enough groups exist, non-empty val/test are guaranteed by moving one whole
  group from the largest split (group integrity preserved).
- Validation flags split leakage when byte-identical images or the same
  `source_id`/`source_url` appear in more than one split.
- Only the `train` split updates parameters; only `val` is used for validation
  loss/sampling checks; `test` never enters training or caches by default.

## 4. Caches

Caches are written atomically (temp file + fsync + `os.replace`) under the
configured directories. The caching scripts stream into temporary
`*.partial.npy` / `*.partial.json` files and checkpoint progress after each
batch, so an interrupted run resumes from the last completed row. Only the
final files below are read by `LatentCache`/`TextCache`; partial files are
ignored. Final `.npy` data are renamed into place before ids/metadata are
written, so a cache is considered complete/matching only when its metadata and
ordered IDs match the manifest.

### Latent cache (`latent_cache_dir`)

```
latents_{split}.npy        float16 [N, 4, 32, 32]  (scaled VAE latents)
latents_{split}_ids.json   [id, ...]
latents_{split}_meta.json  complete flag, count, shape, dtype, latent_channels,
                           latent_size, vae_model, resolution, scaling_factor, created_unix
```

### Text cache (`text_cache_dir`)

```
text_{split}.npy           float16 [N, 128, 768]
text_{split}_mask.npy      bool    [N, 128]
text_{split}_ids.json      [id, ...]
text_{split}_meta.json     complete flag, count, shape, dtype, max_length,
                           hidden_size, text_model, created_unix
```

Arrays are loaded with `numpy.load(..., mmap_mode="r")`, so the text cache does not
need to be fully resident in RAM. A cache is skipped only when metadata, model id,
resolution/length/dimension and the ordered ID list match; otherwise it is
recomputed atomically. Missing coverage for a split raises a clear error listing
example missing IDs.

## 5. Validation checks

`diffuzer/data/validation.py` reports errors/warnings by type and record ID:

- Schema errors (missing/empty required fields, invalid domain/split, invalid scene).
- Duplicate IDs.
- Missing image file, corrupt/unreadable image, dimension mismatch vs manifest metadata,
  low-resolution warning.
- Exact duplicate groups (SHA-256 of image bytes) and near-duplicate pairs
  (64-bit dHash, 4-band 16-bit bucketing with Hamming verification, default threshold 2).
- Split leakage via identical image bytes or shared source identifier.
- Domain distribution vs target counts with delta.
- Missing/incomplete structured scene metadata, missing style, missing source,
  placeholder license warnings.
- Revision reports `ok` only when there are zero errors.

## 6. Preprocessing

`load_image_tensor(path, resolution=256, center_crop=True)`:
- Open with PIL, force full decode (detects truncated/corrupt files), apply EXIF
  orientation, convert to RGB.
- Resize shortest side to 256 (bicubic), center crop 256×256.
- Scale to float32 tensor `(3, 256, 256)` in `[-1, 1]`.

The VAE interface encodes this to `(4, 32, 32)` scaled latent using the VAE config's
own `scaling_factor`/`shift_factor`; decode reverses the scaling and restores
`(3, 256, 256)`.
