"""Canonical 9-class Oriented Bounding Box (`obb9`) taxonomy and affine geometry.

Provides exact vector-to-PNG coordinate projection for 2D engineering drawings
across GB/T, ISO, and ASME orthographic standards without heuristic OCR or
post-hoc contour guessing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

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


def obb_corners(cx: float, cy: float, w: float, h: float, angle_deg: float = 0.0) -> list[list[float]]:
    """Compute clockwise 4-corner polygon `[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` in image coords `(x right, y down)`."""
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"OBB width and height must be positive, got w={w}, h={h}")
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    hw, hh = w / 2.0, h / 2.0
    pts: list[list[float]] = []
    for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
        px = cx + lx * c - ly * s
        py = cy + lx * s + ly * c
        pts.append([round(px, 4), round(py, 4)])
    return pts


def normalize_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees into `[-180.0, 180.0)`."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 0.0 if abs(wrapped) < 1e-9 else wrapped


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
) -> list[dict[str, Any]]:
    """Map SVG viewport OBBs through uniform scale, padding, and `PIL.Image.rotate` skew into PNG pixel space.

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

    projected: list[dict[str, Any]] = []
    for ann in annotations:
        if abs(sx - sy) <= 1e-6:
            scale = 0.5 * (sx + sy)
            px_cx0 = pad_x + ann.cx * scale
            px_cy0 = pad_y + ann.cy * scale
            dx, dy = px_cx0 - img_cx, px_cy0 - img_cy
            px_cx = img_cx + dx * rc - dy * rs
            px_cy = img_cy + dx * rs + dy * rc
            px_w = ann.w * scale
            px_h = ann.h * scale
            px_angle_deg = normalize_angle_deg(ann.angle_deg + rot_cw_deg)
            px_corners = obb_corners(px_cx, px_cy, px_w, px_h, px_angle_deg)
        else:
            # Anisotropic fallback: map all 4 corners and fit exact orthogonal rectangle along transformed axes
            raw_pts: list[tuple[float, float]] = []
            for vx, vy in ann.corners:
                x0 = pad_x + vx * sx
                y0 = pad_y + vy * sy
                dx, dy = x0 - img_cx, y0 - img_cy
                rx = img_cx + dx * rc - dy * rs
                ry = img_cy + dx * rs + dy * rc
                raw_pts.append((rx, ry))
            px_cx = sum(p[0] for p in raw_pts) / 4.0
            px_cy = sum(p[1] for p in raw_pts) / 4.0
            e0x, e0y = raw_pts[1][0] - raw_pts[0][0], raw_pts[1][1] - raw_pts[0][1]
            e1x, e1y = raw_pts[2][0] - raw_pts[1][0], raw_pts[2][1] - raw_pts[1][1]
            px_w = max(1.0, math.hypot(e0x, e0y))
            px_h = max(1.0, math.hypot(e1x, e1y))
            px_angle_deg = normalize_angle_deg(math.degrees(math.atan2(e0y, e0x)))
            px_corners = obb_corners(px_cx, px_cy, px_w, px_h, px_angle_deg)

        px_angle_rad = math.radians(px_angle_deg)
        norm_corners = [
            [round(pt[0] / png_width, 8), round(pt[1] / png_height, 8)]
            for pt in px_corners
        ]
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
                "corners_px": px_corners,
                "corners_norm": norm_corners,
                "rbox": {
                    "cx": round(px_cx, 4),
                    "cy": round(px_cy, 4),
                    "w": round(px_w, 4),
                    "h": round(px_h, 4),
                    "angle_deg": round(px_angle_deg, 4),
                    "angle_rad": round(px_angle_rad, 6),
                },
                "yolo_obb": yolo_line,
            }
        )
    return projected
