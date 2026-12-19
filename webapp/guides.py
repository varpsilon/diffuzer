"""Deterministic sketch guides for simple geometry prompts.

Diffuzer v1 is a small research checkpoint: pure text-to-image sampling does
not reliably produce basic geometric shapes yet (the same prompt can collapse
into faint fragments). For clearly simple shape requests we therefore draw a
clean, deterministic sketch and refine it with Diffuzer via image-to-image
(SDEdit-style) sampling. The result is always labelled as sketch-guided in the
API response, saved metadata and UI; every other prompt stays pure text-to-image.

This module only depends on Pillow, NumPy and PyTorch and is standalone to the
temporary web app (it does not touch the training/evaluation architecture).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SIZE = 256

# Shape detection. Order matters only for matching; only one shape is allowed
# per guided prompt (if several shapes are named, we leave it to pure T2I).
SHAPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("triangle", re.compile(r"\btriangles?\b")),
    ("rectangle", re.compile(r"\brectangles?\b")),
    ("square", re.compile(r"\bsquares?\b")),
    ("pentagon", re.compile(r"\bpentagons?\b")),
    ("hexagon", re.compile(r"\bhexagons?\b")),
    ("parallelogram", re.compile(r"\bparallelograms?\b")),
    ("trapezoid", re.compile(r"\btrapezoids?\b")),
    ("rhombus", re.compile(r"\b(?:rhombus|rhombuses|rhombi)\b")),
    ("circle", re.compile(r"\bcircles?\b")),
    ("ellipse", re.compile(r"\b(?:ellipses?|ovals?)\b")),
]

COMPLEX_RE = re.compile(
    r"\b(?:circuit|circuits|schematic|schematics|molecule|molecules|molecular|"
    r"prism|prisms|pyramid|pyramids|cube|cubes|cone|cones|cylinder|cylinders|"
    r"sphere|spheres|tetrahedron|octahedron|map|maps|chart|charts|graph|graphs|"
    r"plot|plots|apparatus|experiment|experiments|wave|waves|fractal|fractals|"
    r"sierpinski|logo|logos|flag|flags|face|faces|house|houses|car|cars|rocket|"
    r"rockets|machine|machines|network|networks|flowchart|flowcharts|mesh|"
    r"triangulation|mountain|mountains|tree|trees|flower|flowers|animal|animals|"
    r"cat|cats|dog|dogs|person|people|portrait|scene|landscape|city|cities|"
    r"building|buildings|bridge|bridges|clock|clocks|compass|orbit|orbits|"
    r"planet|planets|solar|system|systems|cell|cells|dna|protein|proteins|atom|"
    r"atoms|orbital|orbitals|force|forces|vector|vectors|freebody|3d|"
    r"three-dimensional|perspective|isometric)\b"
)

# Vocabulary allowed around a simple shape request. Anything outside this set
# (besides single-letter labels and numbers) makes the prompt non-trivial, so
# it is routed to ordinary text-to-image instead of getting a plain sketch.
ALLOWED_WORDS = set(
    """
    a an the this that these those please can could would will you your i me my
    we us want need like love to of for with and or on in at as by is are be it
    its draw create make generate give show render produce design sketch paint
    illustrate image images picture pictures pic illustration illustrations
    diagram diagrams drawing drawings figure figures graphic graphics geometry
    geometric geometry geometry educational maths math mathematics mathematical
    simple basic clean minimal minimalist flat 2d outline outlined fill filled
    filled-in shade shaded colored coloured color colour colors colours blue
    red green black navy white dark light thin thick bold line lines stroke
    strokes side sides edge edges vertex vertices corner corners angle angles
    interior arc arcs mark marked marks marks label labeled labelled labels
    letter letters name named center centre radius diameter midpoint dot dots
    point points one two three four five six seven eight nine ten single just
    only pure background plain shape shapes equilateral isosceles right scalene
    acute obtuse internal triangle triangles square squares rectangle
    rectangles circle circles pentagon pentagons hexagon hexagons ellipse
    ellipses oval ovals parallelogram parallelograms trapezoid trapezoids
    rhombus rhombuses rhombi no without not any text number numbers around
    inside outside above below left right top bottom middle
    """.split()
)

COLOR_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "blue": ((220, 233, 247), (26, 73, 122)),
    "red": ((248, 225, 220), (165, 48, 36)),
    "green": ((222, 240, 228), (32, 108, 67)),
    "black": ((232, 232, 232), (28, 28, 30)),
    "navy": ((221, 229, 242), (21, 47, 92)),
}
DEFAULT_PALETTE = COLOR_PALETTES["blue"]
FONT_VERTEX = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_LABEL = "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"
FONT_FALLBACK = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _normalize_prompt(prompt: str) -> str:
    return " ".join(str(prompt or "").lower().split())


def detect_guide(prompt: str) -> dict[str, Any] | None:
    """Return a sketch spec when the prompt is a simple shape request.

    Returns ``None`` for anything that is not clearly a single basic shape, so
    those prompts continue through pure text-to-image Diffuzer sampling.
    """
    p = _normalize_prompt(prompt)
    if not p or len(p) > 320:
        return None
    if COMPLEX_RE.search(p):
        return None

    matches: list[str] = []
    for shape, pattern in SHAPE_PATTERNS:
        if pattern.search(p):
            matches.append(shape)
    # Also catch prompts listing multiple shapes only via the patterns above.
    if len(matches) != 1:
        return None
    shape = matches[0]

    tokens = re.findall(r"[a-z]+|\d+", p)
    if len(tokens) > 42:
        return None
    for tok in tokens:
        if tok.isdigit() or len(tok) == 1:
            continue
        if tok not in ALLOWED_WORDS:
            return None

    if shape == "triangle":
        if re.search(r"\bright[-\s]?angled?\b", p) or re.search(
            r"\bright[-\s]triangle\b", p
        ):
            variant = "right"
        elif re.search(r"\bequilateral\b", p):
            variant = "equilateral"
        elif re.search(r"\bisosceles\b", p):
            variant = "isosceles"
        else:
            variant = "generic"
    else:
        variant = "generic"

    neg_labels = bool(
        re.search(
            r"\b(?:no|without|not)\s+(?:any\s+)?(?:labels?|letters?|names?|text|"
            r"numbers?|annotations?)\b|\bunlabell?ed\b",
            p,
        )
    )
    neg_angles = bool(
        re.search(r"\b(?:no|without|not)\s+(?:any\s+)?(?:angles?|arcs?)\b", p)
    )
    neg_radius = bool(re.search(r"\b(?:no|without|not)\s+(?:any\s+)?radius\b", p))
    neg_diameter = bool(
        re.search(r"\b(?:no|without|not)\s+(?:any\s+)?diameter\b", p)
    )

    vertex_word = bool(
        re.search(
            r"\b(?:vertex|vertices|corner|corners|label|labels|labeled|labelled|"
            r"letter|letters|name|named)\b",
            p,
        )
    )
    wants_vertices = vertex_word and not neg_labels
    wants_sides = bool(re.search(r"\b(?:sides?|edges?)\b", p)) and not neg_labels
    wants_angles = (
        bool(re.search(r"\b(?:angles?|arcs?|interior)\b", p)) and not neg_angles
    )
    wants_radius = bool(re.search(r"\bradius\b", p)) and not neg_radius
    wants_diameter = bool(re.search(r"\bdiameter\b", p)) and not neg_diameter
    wants_center = bool(re.search(r"\b(?:center|centre|midpoint)\b", p))

    # "label(s)" without naming vertices/sides/angles requests the full
    # textbook annotation (works naturally for triangles and other polygons).
    generic_label = bool(
        re.search(r"\b(?:label|labels|labeled|labelled|marked|mark)\b", p)
    ) and not neg_labels
    if generic_label and not (
        wants_vertices or wants_sides or wants_angles or wants_radius or wants_diameter
    ):
        wants_vertices = True
        if shape == "triangle":
            wants_sides = True
            wants_angles = True

    color = "blue"
    for name in ("blue", "red", "green", "black", "navy"):
        if re.search(rf"\b{name}\b", p):
            color = name
            break

    return {
        "shape": shape,
        "variant": variant,
        "labels": bool(wants_vertices or wants_sides),
        "vertices": bool(wants_vertices),
        "sides": bool(wants_sides),
        "angles": bool(wants_angles),
        "radius": bool(wants_radius),
        "diameter": bool(wants_diameter),
        "center": bool(wants_center),
        "color": color,
    }


# --------------------------------------------------------------------- drawing
S = 4  # supersample factor for clean anti-aliased strokes


def _px(value: float) -> int:
    return int(round(value * S))


def _pt(x: float, y: float) -> tuple[int, int]:
    return (_px(x), _px(y))


def _font(size: float, label: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_LABEL if label else FONT_VERTEX
    for candidate in (path, FONT_VERTEX, FONT_FALLBACK):
        try:
            return ImageFont.truetype(candidate, _px(size))
        except Exception:
            continue
    return ImageFont.load_default()


class _Sketch:
    def __init__(self, fill: tuple[int, int, int], stroke: tuple[int, int, int]):
        self.fill = fill
        self.stroke = stroke
        self.image = Image.new("RGB", (SIZE * S, SIZE * S), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.image)
        self.vertex_font = _font(18)
        self.label_font = _font(17, label=True)
        self.small_font = _font(15)
        self.centroid = (128.0, 128.0)

    def polygon(
        self,
        pts: list[tuple[float, float]],
        width: float = 5.6,
        fill: bool = True,
        dots: bool = False,
    ) -> None:
        scaled = [_pt(x, y) for x, y in pts]
        if fill:
            self.draw.polygon(scaled, fill=self.fill)
        w = max(1, _px(width))
        self.draw.line(scaled + [scaled[0]], fill=self.stroke, width=w, joint="curve")
        # Round the corners slightly so the hand-off to the VAE stays smooth.
        r = w * 0.48
        for x, y in scaled:
            self.draw.ellipse(
                (x - r, y - r, x + r, y + r), fill=self.stroke
            )
        if dots:
            r = _px(4.6)
            for x, y in scaled:
                self.draw.ellipse(
                    (x - r, y - r, x + r, y + r), fill=self.stroke
                )

    def ellipse(
        self,
        bbox: tuple[float, float, float, float],
        width: float = 5.6,
        fill: bool = True,
    ) -> None:
        x0, y0, x1, y1 = (_px(v) for v in bbox)
        self.draw.ellipse(
            (x0, y0, x1, y1),
            fill=self.fill if fill else None,
            outline=self.stroke,
            width=max(1, _px(width)),
        )

    def line(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        width: float = 4.0,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        self.draw.line(
            [_pt(*p0), _pt(*p1)],
            fill=color or self.stroke,
            width=max(1, _px(width)),
        )

    def dot(
        self, center: tuple[float, float], radius: float = 4.4, color: tuple[int, int, int] | None = None
    ) -> None:
        x, y = _pt(*center)
        r = _px(radius)
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=color or self.stroke)

    def text(
        self,
        pos: tuple[float, float],
        value: str,
        *,
        label: bool = False,
        anchor: str = "mm",
        color: tuple[int, int, int] | None = None,
        small: bool = False,
    ) -> None:
        font = self.small_font if small else (self.label_font if label else self.vertex_font)
        self.draw.text(
            _pt(*pos),
            value,
            font=font,
            fill=color or self.stroke,
            anchor=anchor,
        )

    def polygon_labels(
        self,
        pts: list[tuple[float, float]],
        names: str,
        *,
        show_dots: bool,
        sides: bool = False,
        angles: bool = False,
        right_vertex: int | None = None,
    ) -> None:
        n = len(pts)
        cx = sum(x for x, _ in pts) / n
        cy = sum(y for _, y in pts) / n
        self.centroid = (cx, cy)

        if angles:
            angle_colors = [
                (192, 57, 43),
                (40, 132, 86),
                (190, 132, 30),
                (118, 76, 160),
            ]
            for i, vertex in enumerate(pts):
                if right_vertex is not None and i == right_vertex:
                    continue
                prev_pt = pts[(i - 1) % n]
                next_pt = pts[(i + 1) % n]
                color = angle_colors[i % len(angle_colors)]
                self._arc_between(vertex, prev_pt, next_pt, 25.0, color)

        if sides and n == 3:
            # Standard triangle convention: lowercase side opposite its vertex.
            side_names = ("a", "b", "c")
            for i in range(3):
                v_prev = pts[(i - 1) % 3]
                v_next = pts[(i + 1) % 3]
                mx = (v_prev[0] + v_next[0]) / 2.0
                my = (v_prev[1] + v_next[1]) / 2.0
                dx, dy = mx - cx, my - cy
                length = math.hypot(dx, dy) or 1.0
                off = 16.5
                pos = (mx + dx / length * off, my + dy / length * off)
                self.text(pos, side_names[i], label=True)

        if show_dots:
            for x, y in pts:
                self.dot((x, y), 4.3)

        want_vertex_labels = bool(names)
        if want_vertex_labels:
            for i, (x, y) in enumerate(pts):
                dx, dy = x - cx, y - cy
                length = math.hypot(dx, dy) or 1.0
                off = 15.0
                pos = (x + dx / length * off, y + dy / length * off)
                # Nudge labels near the canvas edge back inside the frame.
                pos = (min(max(pos[0], 12.0), 244.0), min(max(pos[1], 13.0), 243.0))
                self.text(pos, names[i])

        if right_vertex is not None:
            self._right_angle(pts, right_vertex)

    def _arc_between(
        self,
        vertex: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
        radius: float,
        color: tuple[int, int, int],
    ) -> None:
        a1 = math.atan2(p1[1] - vertex[1], p1[0] - vertex[0])
        a2 = math.atan2(p2[1] - vertex[1], p2[0] - vertex[0])
        delta = a2 - a1
        while delta > math.pi:
            delta -= 2 * math.pi
        while delta < -math.pi:
            delta += 2 * math.pi
        steps = 18
        pts = []
        for k in range(steps + 1):
            ang = a1 + delta * k / steps
            pts.append(
                _pt(
                    vertex[0] + math.cos(ang) * radius,
                    vertex[1] + math.sin(ang) * radius,
                )
            )
        self.draw.line(pts, fill=color, width=max(1, _px(3.6)), joint="curve")

    def _right_angle(self, pts: list[tuple[float, float]], index: int) -> None:
        v = pts[index]
        p1 = pts[(index - 1) % len(pts)]
        p2 = pts[(index + 1) % len(pts)]
        u = (p1[0] - v[0], p1[1] - v[1])
        w = (p2[0] - v[0], p2[1] - v[1])
        lu = math.hypot(*u) or 1.0
        lw = math.hypot(*w) or 1.0
        u = (u[0] / lu, u[1] / lu)
        w = (w[0] / lw, w[1] / lw)
        size = 15.0
        q1 = (v[0] + u[0] * size, v[1] + u[1] * size)
        q2 = (v[0] + (u[0] + w[0]) * size, v[1] + (u[1] + w[1]) * size)
        q3 = (v[0] + w[0] * size, v[1] + w[1] * size)
        self.draw.line(
            [_pt(*q1), _pt(*q2), _pt(*q3)],
            fill=self.stroke,
            width=max(1, _px(3.4)),
            joint="curve",
        )


def _normalize_palette(color: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return COLOR_PALETTES.get(color, DEFAULT_PALETTE)


def _draw_triangle(sk: _Sketch, spec: dict[str, Any]) -> None:
    variant = spec.get("variant", "generic")
    if variant == "right":
        # A is the top vertex, B is the right-angle corner, C bottom-right.
        pts = [(46.0, 48.0), (46.0, 204.0), (220.0, 204.0)]
        right_vertex = 1
    elif variant == "equilateral":
        pts = [(128.0, 42.0), (35.0, 203.0), (221.0, 203.0)]
        right_vertex = None
    elif variant == "isosceles":
        pts = [(128.0, 34.0), (42.0, 206.0), (214.0, 206.0)]
        right_vertex = None
    else:
        pts = [(126.0, 36.0), (33.0, 204.0), (221.0, 204.0)]
        right_vertex = None

    names = "ABC" if spec.get("vertices") else ""
    sk.polygon(pts, dots=False)
    sk.polygon_labels(
        pts,
        names,
        show_dots=bool(spec.get("vertices")),
        sides=bool(spec.get("sides")),
        angles=bool(spec.get("angles")),
        right_vertex=right_vertex if variant == "right" else None,
    )


def _regular_polygon(
    n: int, radius: float, cx: float = 128.0, cy: float = 129.0, rotation: float = -math.pi / 2
) -> list[tuple[float, float]]:
    pts = []
    for i in range(n):
        ang = rotation + 2 * math.pi * i / n
        pts.append((cx + math.cos(ang) * radius, cy + math.sin(ang) * radius))
    return pts


def render_guide(spec: dict[str, Any]) -> Image.Image:
    """Render a clean 256x256 structural sketch for the given guide spec."""
    shape = str(spec.get("shape") or "triangle")
    fill, stroke = _normalize_palette(str(spec.get("color") or "blue"))
    sk = _Sketch(fill, stroke)
    names = "ABCDEFGH" if spec.get("vertices") else ""
    show_dots = bool(spec.get("vertices"))

    if shape == "triangle":
        _draw_triangle(sk, spec)
    elif shape == "square":
        pts = [(52.0, 52.0), (204.0, 52.0), (204.0, 204.0), (52.0, 204.0)]
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:4], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "rectangle":
        pts = [(28.0, 62.0), (228.0, 62.0), (228.0, 194.0), (28.0, 194.0)]
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:4], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "parallelogram":
        pts = [(66.0, 60.0), (222.0, 60.0), (190.0, 196.0), (34.0, 196.0)]
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:4], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "trapezoid":
        pts = [(76.0, 58.0), (180.0, 58.0), (228.0, 198.0), (28.0, 198.0)]
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:4], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "rhombus":
        pts = [(128.0, 28.0), (220.0, 128.0), (128.0, 228.0), (36.0, 128.0)]
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:4], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "pentagon":
        pts = _regular_polygon(5, 88.0, cy=131.0)
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:5], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape == "hexagon":
        pts = _regular_polygon(6, 92.0, cy=128.0)
        sk.polygon(pts)
        sk.polygon_labels(pts, names[:6], show_dots=show_dots, angles=bool(spec.get("angles")))
    elif shape in ("circle", "ellipse"):
        cx, cy = 128.0, 128.0
        if shape == "circle":
            rx = ry = 88.0
        else:
            rx, ry = 104.0, 64.0
        sk.ellipse((cx - rx, cy - ry, cx + rx, cy + ry))
        want_center = bool(spec.get("center") or spec.get("vertices") or spec.get("labels"))
        if want_center:
            sk.dot((cx, cy), 4.6)
            if spec.get("vertices") or spec.get("labels"):
                sk.text((cx + 11.0, cy + 14.0), "O", label=True)
        if spec.get("diameter"):
            sk.line((cx - rx, cy), (cx + rx, cy), width=3.8)
            sk.dot((cx - rx, cy), 3.4)
            sk.dot((cx + rx, cy), 3.4)
            sk.text((cx, cy - 14.0), "d", label=True)
        elif spec.get("radius"):
            sk.line((cx, cy), (cx + rx, cy), width=3.8)
            sk.dot((cx + rx, cy), 3.4)
            sk.text((cx + rx * 0.5, cy - 13.0), "r", label=True)
    else:
        # Unknown spec should never happen through detect_guide; fall back to
        # a clean triangle so the job still produces something sensible.
        _draw_triangle(sk, spec)

    return sk.image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def guide_to_tensor(spec: dict[str, Any]) -> torch.Tensor:
    """Render the guide and return a (1, 3, 256, 256) float32 tensor in [-1, 1]."""
    image = render_guide(spec)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (tensor * 2.0 - 1.0).unsqueeze(0)
