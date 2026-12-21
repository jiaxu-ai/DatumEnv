"""Canonical 9-class Oriented Bounding Box (`obb9`) taxonomy, homography projection, and minimum-area OBB fit.

Provides exact vector-to-PNG coordinate projection and perspective/homography
polygon transformation for 2D engineering drawings across GB/T, ISO, and ASME
orthographic standards without heuristic OCR or post-hoc contour guessing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

# Canonical 0-based 9-class industrial engineering drawing OBB taxonomy.
OBB9_CLASSES: tuple[str, ...] = (
    "dimension",
    "thread",
    "gdt",
    "datum",
    "roughness",
    "arrowhead",
    "balloon",
    "section_tag",
    "handwritten_revision",
)

OBB9_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(OBB9_CLASSES)}

Homography3x3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

IDENTITY_HOMOGRAPHY: Homography3x3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def homography_matmul(h1: Homography3x3, h2: Homography3x3) -> Homography3x3:
    """Multiply two 3x3 homogeneous transformation matrices `h1 @ h2`."""
    return (
        (
            h1[0][0] * h2[0][0] + h1[0][1] * h2[1][0] + h1[0][2] * h2[2][0],
            h1[0][0] * h2[0][1] + h1[0][1] * h2[1][1] + h1[0][2] * h2[2][1],
            h1[0][0] * h2[0][2] + h1[0][1] * h2[1][2] + h1[0][2] * h2[2][2],
        ),
        (
            h1[1][0] * h2[0][0] + h1[1][1] * h2[1][0] + h1[1][2] * h2[2][0],
            h1[1][0] * h2[0][1] + h1[1][1] * h2[1][1] + h1[1][2] * h2[2][1],
            h1[1][0] * h2[0][2] + h1[1][1] * h2[1][2] + h1[1][2] * h2[2][2],
        ),
        (
            h1[2][0] * h2[0][0] + h1[2][1] * h2[1][0] + h1[2][2] * h2[2][0],
            h1[2][0] * h2[0][1] + h1[2][1] * h2[1][1] + h1[2][2] * h2[2][1],
            h1[2][0] * h2[0][2] + h1[2][1] * h2[1][2] + h1[2][2] * h2[2][2],
        ),
    )


def invert_homography(h: Homography3x3) -> Homography3x3:
    """Compute exact 3x3 inverse homography normalized so `H_inv[2][2] == 1.0`."""
    (a, b, c), (d, e, f), (g, k, m) = h
    c00 = e * m - f * k
    c01 = -(d * m - f * g)
    c02 = d * k - e * g
    c10 = -(b * m - c * k)
    c11 = a * m - c * g
    c12 = -(a * k - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d
    det = a * c00 + b * c01 + c * c02
    if abs(det) < 1e-12:
        raise ValueError(f"Singular homography matrix (det={det})")
    s = c22 / det
    norm = c22 if abs(s) > 1e-12 else det
    return (
        (c00 / norm, c10 / norm, c20 / norm),
        (c01 / norm, c11 / norm, c21 / norm),
        (c02 / norm, c12 / norm, c22 / norm),
    )


def apply_homography_pt(h: Homography3x3, x: float, y: float) -> tuple[float, float]:
    """Project 2D point `(x, y)` through 3x3 homography `h`."""
    denom = h[2][0] * x + h[2][1] * y + h[2][2]
    if abs(denom) < 1e-9 or not math.isfinite(denom):
        raise ValueError(f"Point ({x}, {y}) maps to infinity under homography")
    px = (h[0][0] * x + h[0][1] * y + h[0][2]) / denom
    py = (h[1][0] * x + h[1][1] * y + h[1][2]) / denom
    if not (math.isfinite(px) and math.isfinite(py)):
        raise ValueError(f"Non-finite projected point ({px}, {py})")
    return (px, py)


def measure_svg_text(text: str, font_size: float) -> tuple[float, float]:
    """Return deterministic `(width, height)` in SVG viewport units for `text`."""
    if not text:
        return (4.0, font_size * 1.2)
    try:
        from PIL import ImageFont

        px_size = max(8, int(round(font_size * 2.0)))
        font = ImageFont.load_default(size=px_size)
        left, top, right, bottom = font.getbbox(text)
        w = max(4.0, (right - left) / 2.0 + 3.6)
        h = max(font_size * 1.15, (bottom - top) / 2.0 + 3.0)
        return (round(w, 3), round(h, 3))
    except Exception:
        char_units = sum(0.98 if ord(ch) > 127 else 0.62 for ch in text)
        return (round(max(4.0, char_units * font_size + 3.6), 3), round(font_size * 1.25, 3))


def obb_corners_raw(
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Compute unrounded clockwise 4-corner polygon in image coords `(x right, y down)`."""
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"OBB width and height must be positive, got w={w}, h={h}")
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    hw, hh = w / 2.0, h / 2.0
    pts: list[tuple[float, float]] = []
    for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
        px = cx + lx * c - ly * s
        py = cy + lx * s + ly * c
        pts.append((px, py))
    return pts


def obb_corners(
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_deg: float = 0.0,
    *,
    precision: int = 5,
) -> list[list[float]]:
    """Compute clockwise 4-corner polygon `[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` in image coords `(x right, y down)`."""
    return [[round(px, precision), round(py, precision)] for px, py in obb_corners_raw(cx, cy, w, h, angle_deg)]


def normalize_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees into `[-180.0, 180.0)`."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 0.0 if abs(wrapped) < 1e-9 else wrapped


def convex_hull_2d(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Compute 2D convex hull in clockwise image-coordinate winding (positive signed area for x-right, y-down)."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 2:
        return pts

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _polygon_area(poly: Sequence[Sequence[float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        acc += x1 * y2 - x2 * y1
    return abs(0.5 * acc)


def polygon_iou_convex(poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]]) -> float:
    """Exact intersection-over-union between two convex 2D polygons via Sutherland-Hodgman clipping."""
    hull_a = convex_hull_2d(poly_a)
    hull_b = convex_hull_2d(poly_b)
    if len(hull_a) < 3 or len(hull_b) < 3:
        return 0.0

    def _inside(pt: tuple[float, float], e1: tuple[float, float], e2: tuple[float, float]) -> bool:
        return (e2[0] - e1[0]) * (pt[1] - e1[1]) - (e2[1] - e1[1]) * (pt[0] - e1[0]) >= -1e-10

    def _intersect(
        s: tuple[float, float],
        e: tuple[float, float],
        c1: tuple[float, float],
        c2: tuple[float, float],
    ) -> tuple[float, float]:
        dcx, dcy = c1[0] - c2[0], c1[1] - c2[1]
        dpx, dpy = s[0] - e[0], s[1] - e[1]
        n1 = c1[0] * c2[1] - c1[1] * c2[0]
        n2 = s[0] * e[1] - s[1] * e[0]
        denom = dcx * dpy - dcy * dpx
        if abs(denom) < 1e-12:
            return e
        return ((n1 * dpx - n2 * dcx) / denom, (n1 * dpy - n2 * dcy) / denom)

    output = list(hull_a)
    for i in range(len(hull_b)):
        c1 = hull_b[i]
        c2 = hull_b[(i + 1) % len(hull_b)]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if _inside(e, c1, c2):
                if not _inside(s, c1, c2):
                    output.append(_intersect(s, e, c1, c2))
                output.append(e)
            elif _inside(s, c1, c2):
                output.append(_intersect(s, e, c1, c2))
            s = e

    inter_area = _polygon_area(output)
    union_area = _polygon_area(hull_a) + _polygon_area(hull_b) - inter_area
    if union_area <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, inter_area / union_area))


def min_area_obb(
    points: Sequence[Sequence[float]],
    *,
    reference_edge: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float, list[tuple[float, float]]]:
    """Compute exact minimum-area oriented bounding rectangle `(cx, cy, w, h, angle_deg, raw_corners)` via rotating calipers.

    When `reference_edge` is provided, selects the equivalent 90-degree basis rotation whose width axis
    aligns closest with `reference_edge`, preserving semantic text/callout orientation and corner ordering.
    """
    hull = convex_hull_2d(points)
    if len(hull) < 3:
        raise ValueError("Cannot fit minimum-area OBB to fewer than 3 non-collinear points")

    best_area = float("inf")
    best_params: tuple[float, float, float, float, float] | None = None

    n = len(hull)
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        edge_len = math.hypot(dx, dy)
        if edge_len <= 1e-12:
            continue
        ux, uy = dx / edge_len, dy / edge_len
        vx, vy = -uy, ux

        us = [px * ux + py * uy for px, py in hull]
        vs = [px * vx + py * vy for px, py in hull]
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        w = max(1e-6, u_max - u_min)
        h = max(1e-6, v_max - v_min)
        area = w * h
        if area < best_area - 1e-9:
            best_area = area
            u_mid = 0.5 * (u_min + u_max)
            v_mid = 0.5 * (v_min + v_max)
            cx = u_mid * ux + v_mid * vx
            cy = u_mid * uy + v_mid * vy
            ang = math.degrees(math.atan2(uy, ux))
            best_params = (cx, cy, w, h, ang)

    assert best_params is not None
    cx, cy, base_w, base_h, base_ang = best_params

    candidates: list[tuple[float, float, float]] = [
        (base_w, base_h, normalize_angle_deg(base_ang)),
        (base_h, base_w, normalize_angle_deg(base_ang + 90.0)),
        (base_w, base_h, normalize_angle_deg(base_ang + 180.0)),
        (base_h, base_w, normalize_angle_deg(base_ang - 90.0)),
    ]

    if reference_edge is not None and math.hypot(reference_edge[0], reference_edge[1]) > 1e-9:
        rx, ry = reference_edge
        w_sel, h_sel, ang_sel = max(
            candidates,
            key=lambda item: math.cos(math.radians(item[2])) * rx + math.sin(math.radians(item[2])) * ry,
        )
    else:
        # Canonicalize long axis as width with angle in [-90, 90)
        in_half = [item for item in candidates if -90.0 <= item[2] < 90.0]
        w_sel, h_sel, ang_sel = max(in_half, key=lambda item: (round(item[0] - item[1], 9), -abs(item[2])))

    raw_corners = obb_corners_raw(cx, cy, w_sel, h_sel, ang_sel)
    return (cx, cy, w_sel, h_sel, ang_sel, raw_corners)


def _clamp_obb_inside_bounds(
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_deg: float,
    *,
    png_width: int,
    png_height: int,
    margin_px: float,
) -> tuple[float, float, float, float, bool]:
    """Ensure all 4 corners of `(cx, cy, w, h, angle_deg)` lie strictly inside `[margin_px, W-margin_px] x [margin_px, H-margin_px]`."""
    corners = obb_corners_raw(cx, cy, w, h, angle_deg)
    min_x = min(p[0] for p in corners)
    max_x = max(p[0] for p in corners)
    min_y = min(p[1] for p in corners)
    max_y = max(p[1] for p in corners)

    lo_x, hi_x = margin_px, float(png_width) - margin_px
    lo_y, hi_y = margin_px, float(png_height) - margin_px
    if min_x >= lo_x and max_x <= hi_x and min_y >= lo_y and max_y <= hi_y:
        return (cx, cy, w, h, False)

    # First translate if span fits inside image bounds
    span_x = max_x - min_x
    span_y = max_y - min_y
    avail_x = max(2.0, hi_x - lo_x)
    avail_y = max(2.0, hi_y - lo_y)
    shrink = min(1.0, avail_x / max(span_x, 1e-6), avail_y / max(span_y, 1e-6))
    if shrink < 1.0:
        w = max(1.0, w * shrink * 0.999)
        h = max(1.0, h * shrink * 0.999)
        corners = obb_corners_raw(cx, cy, w, h, angle_deg)
        min_x = min(p[0] for p in corners)
        max_x = max(p[0] for p in corners)
        min_y = min(p[1] for p in corners)
        max_y = max(p[1] for p in corners)

    if min_x < lo_x:
        cx += lo_x - min_x
    elif max_x > hi_x:
        cx -= max_x - hi_x
    if min_y < lo_y:
        cy += lo_y - min_y
    elif max_y > hi_y:
        cy -= max_y - hi_y
    return (cx, cy, w, h, True)


def _clip_polygon_to_rect(
    poly: Sequence[ tuple[float, float] ],
    lo_x: float,
    lo_y: float,
    hi_x: float,
    hi_y: float,
) -> list[tuple[float, float]]:
    """Clip a convex 2D polygon against axis-aligned rectangle `[lo_x, hi_x] x [lo_y, hi_y]`."""
    pts = list(poly)

    def _clip_edge(
        inp: list[tuple[float, float]],
        inside_fn: Any,
        intersect_fn: Any,
    ) -> list[tuple[float, float]]:
        if not inp:
            return []
        out: list[tuple[float, float]] = []
        s = inp[-1]
        for e in inp:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        return out

    pts = _clip_edge(
        pts,
        lambda p: p[0] >= lo_x,
        lambda s, e: (lo_x, s[1] + (e[1] - s[1]) * (lo_x - s[0]) / (e[0] - s[0])),
    )
    pts = _clip_edge(
        pts,
        lambda p: p[0] <= hi_x,
        lambda s, e: (hi_x, s[1] + (e[1] - s[1]) * (hi_x - s[0]) / (e[0] - s[0])),
    )
    pts = _clip_edge(
        pts,
        lambda p: p[1] >= lo_y,
        lambda s, e: (s[0] + (e[0] - s[0]) * (lo_y - s[1]) / (e[1] - s[1]), lo_y),
    )
    pts = _clip_edge(
        pts,
        lambda p: p[1] <= hi_y,
        lambda s, e: (s[0] + (e[0] - s[0]) * (hi_y - s[1]) / (e[1] - s[1]), hi_y),
    )
    return pts


def transform_obb_through_homography(
    corners_px: Sequence[Sequence[float]],
    homography: Homography3x3,
    *,
    png_width: int,
    png_height: int,
    clamp_bounds: bool = True,
    margin_px: float = 0.25,
) -> dict[str, Any]:
    """Transform 4 OBB corners through `homography` and recompute canonical minimum-area oriented rectangle + 8-coord polygon."""
    if len(corners_px) != 4:
        raise ValueError(f"Expected 4 OBB corners, got {len(corners_px)}")
    if png_width < 16 or png_height < 16:
        raise ValueError(f"Invalid PNG dimensions ({png_width}, {png_height})")

    warped_raw = [apply_homography_pt(homography, float(pt[0]), float(pt[1])) for pt in corners_px]
    ref_edge = (warped_raw[1][0] - warped_raw[0][0], warped_raw[1][1] - warped_raw[0][1])
    clamped = False
    fit_pts: Sequence[tuple[float, float]] = warped_raw

    if clamp_bounds:
        lo_x, hi_x = margin_px, float(png_width) - margin_px
        lo_y, hi_y = margin_px, float(png_height) - margin_px
        if any(not (lo_x <= wx <= hi_x and lo_y <= wy <= hi_y) for wx, wy in warped_raw):
            clamped = True
            clipped = _clip_polygon_to_rect(warped_raw, lo_x, lo_y, hi_x, hi_y)
            if len(convex_hull_2d(clipped)) >= 3 and _polygon_area(clipped) >= 1.0:
                fit_pts = clipped

    cx, cy, w, h, angle_deg, _ = min_area_obb(fit_pts, reference_edge=ref_edge)
    if clamp_bounds:
        cx, cy, w, h, box_clamped = _clamp_obb_inside_bounds(
            cx,
            cy,
            w,
            h,
            angle_deg,
            png_width=png_width,
            png_height=png_height,
            margin_px=margin_px,
        )
        clamped = clamped or box_clamped

    rect_corners = obb_corners(cx, cy, w, h, angle_deg, precision=5)
    angle_rad = math.radians(angle_deg)
    norm_corners = [
        [round(pt[0] / png_width, 8), round(pt[1] / png_height, 8)]
        for pt in rect_corners
    ]
    return {
        "corners_px": rect_corners,
        "corners_norm": norm_corners,
        "warped_quad_px": [[round(p[0], 5), round(p[1], 5)] for p in warped_raw],
        "clamped": clamped,
        "rbox": {
            "cx": round(cx, 5),
            "cy": round(cy, 5),
            "w": round(w, 5),
            "h": round(h, 5),
            "angle_deg": round(angle_deg, 5),
            "angle_rad": round(angle_rad, 6),
        },
    }


@dataclass(frozen=True)
class Obb9Annotation:
    """Exact vector-space or pixel-space oriented bounding box annotation."""

    class_id: int
    class_name: str
    cx: float
    cy: float
    w: float
    h: float
    angle_deg: float = 0.0
    text: str = ""
    view: str = "sheet"

    def __post_init__(self) -> None:
        if not (0 <= self.class_id < len(OBB9_CLASSES)):
            raise ValueError(f"Invalid OBB9 class_id: {self.class_id}")
        if OBB9_CLASSES[self.class_id] != self.class_name:
            raise ValueError(
                f"OBB9 class mismatch: id {self.class_id} expects {OBB9_CLASSES[self.class_id]!r}, got {self.class_name!r}"
            )
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(f"Non-positive OBB9 dimensions for {self.class_name}: ({self.w}, {self.h})")

    @classmethod
    def create(
        cls,
        class_name: str,
        cx: float,
        cy: float,
        w: float,
        h: float,
        angle_deg: float = 0.0,
        *,
        text: str = "",
        view: str = "sheet",
    ) -> Obb9Annotation:
        if class_name not in OBB9_CLASS_TO_ID:
            raise ValueError(f"Unknown OBB9 class {class_name!r}; expected one of {OBB9_CLASSES}")
        return cls(
            class_id=OBB9_CLASS_TO_ID[class_name],
            class_name=class_name,
            cx=float(cx),
            cy=float(cy),
            w=float(w),
            h=float(h),
            angle_deg=normalize_angle_deg(float(angle_deg)),
            text=str(text),
            view=str(view),
        )

    @property
    def corners(self) -> list[list[float]]:
        return obb_corners(self.cx, self.cy, self.w, self.h, self.angle_deg)

    @property
    def angle_rad(self) -> float:
        return math.radians(self.angle_deg)

    def to_svg_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "w": round(self.w, 4),
            "h": round(self.h, 4),
            "angle_deg": round(self.angle_deg, 4),
            "corners": self.corners,
            "text": self.text,
            "view": self.view,
        }


def project_obb_annotations_to_png(
    annotations: list[Obb9Annotation],
    *,
    svg_width: float = 1040.0,
    svg_height: float = 680.0,
    png_width: int,
    png_height: int,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
    pil_rotate_deg: float = 0.0,
    homography: Homography3x3 | None = None,
) -> list[dict[str, Any]]:
    """Map SVG viewport OBBs through scale, padding, rotation, and optional 3x3 perspective homography into PNG space.

    Note: `PIL.Image.rotate(pil_rotate_deg)` rotates counter-clockwise around `(png_width/2, png_height/2)`,
    which in image coordinates `(x right, y down)` corresponds to a clockwise angle delta of `-pil_rotate_deg`.
    """
    eff_w = png_width - 2.0 * pad_x
    eff_h = png_height - 2.0 * pad_y
    sx = eff_w / max(svg_width, 1.0)
    sy = eff_h / max(svg_height, 1.0)

    rot_cw_deg = -float(pil_rotate_deg)
    rot_rad = math.radians(rot_cw_deg)
    rc, rs = math.cos(rot_rad), math.sin(rot_rad)
    img_cx, img_cy = png_width / 2.0, png_height / 2.0

    # Compose SVG -> pre-warp PNG affine homography + optional post-raster homography in full float64 precision
    h_scale_pad: Homography3x3 = (
        (sx, 0.0, pad_x),
        (0.0, sy, pad_y),
        (0.0, 0.0, 1.0),
    )
    h_rot: Homography3x3 = (
        (rc, -rs, img_cx - rc * img_cx + rs * img_cy),
        (rs, rc, img_cy - rs * img_cx - rc * img_cy),
        (0.0, 0.0, 1.0),
    )
    h_total = homography_matmul(h_rot, h_scale_pad)
    if homography is not None:
        h_total = homography_matmul(homography, h_total)

    projected: list[dict[str, Any]] = []
    for ann in annotations:
        svg_corners_raw = obb_corners_raw(ann.cx, ann.cy, ann.w, ann.h, ann.angle_deg)
        mapped = transform_obb_through_homography(
            svg_corners_raw,
            h_total,
            png_width=png_width,
            png_height=png_height,
            clamp_bounds=True,
            margin_px=0.25,
        )
        norm_corners = mapped["corners_norm"]
        yolo_line = (
            f"{ann.class_id} "
            + " ".join(f"{coord:.8f}" for pt in norm_corners for coord in pt)
        )
        projected.append(
            {
                "class_id": ann.class_id,
                "class_name": ann.class_name,
                "text": ann.text,
                "view": ann.view,
                "corners_px": mapped["corners_px"],
                "corners_norm": norm_corners,
                "warped_quad_px": mapped["warped_quad_px"],
                "clamped": mapped["clamped"],
                "rbox": mapped["rbox"],
                "yolo_obb": yolo_line,
            }
        )
    return projected
