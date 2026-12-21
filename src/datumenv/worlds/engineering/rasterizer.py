"""Optional `[vision]` high-DPI PNG rasterizer and coordinate-exact shop-floor degradation pipeline.

Uses `cairosvg` when native Cairo is present, and falls back seamlessly to a
deterministic affine-aware Pillow technical drawing rasterizer so PNG export and
sub-pixel OBB vector-to-PNG homography projection work on every machine with zero
system C-library failures.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
import random
import re
from typing import Any
import xml.etree.ElementTree as ET

from datumenv.worlds.engineering.obb9 import (
    Homography3x3,
    IDENTITY_HOMOGRAPHY,
    Obb9Annotation,
    homography_matmul,
    invert_homography,
    project_obb_annotations_to_png,
)
from datumenv.worlds.engineering.spec import DimensionCallout, PartSpec

Affine2D = tuple[float, float, float, float, float, float]  # (a, b, tx, c, d, ty)

CAPTURE_PRESETS: tuple[str, ...] = (
    "clean",
    "office_scan",
    "shop_floor_photo",
)


def _seed_int(tag: str, seed: int | str) -> int:
    digest = hashlib.sha256(f"{tag}::{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _mat_mul(m1: Affine2D, m2: Affine2D) -> Affine2D:
    a1, b1, tx1, c1, d1, ty1 = m1
    a2, b2, tx2, c2, d2, ty2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        a1 * tx2 + b1 * ty2 + tx1,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        c1 * tx2 + d1 * ty2 + ty1,
    )


def _apply_pt(m: Affine2D, x: float, y: float) -> tuple[float, float]:
    a, b, tx, c, d, ty = m
    return (a * x + b * y + tx, c * x + d * y + ty)


def _parse_svg_transform(attr: str | None) -> Affine2D:
    if not attr:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    cur: Affine2D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    for kind, raw_args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", attr):
        nums = [float(tok) for tok in re.split(r"[\s,]+", raw_args.strip()) if tok]
        k = kind.lower()
        if k == "translate" and nums:
            tx = nums[0]
            ty = nums[1] if len(nums) > 1 else 0.0
            step: Affine2D = (1.0, 0.0, tx, 0.0, 1.0, ty)
        elif k == "scale" and nums:
            sx = nums[0]
            sy = nums[1] if len(nums) > 1 else sx
            step = (sx, 0.0, 0.0, 0.0, sy, 0.0)
        elif k == "rotate" and nums:
            rad = math.radians(nums[0])
            ca, sa = math.cos(rad), math.sin(rad)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                step = _mat_mul(
                    (1.0, 0.0, cx, 0.0, 1.0, cy),
                    _mat_mul((ca, -sa, 0.0, sa, ca, 0.0), (1.0, 0.0, -cx, 0.0, 1.0, -cy)),
                )
            else:
                step = (ca, -sa, 0.0, sa, ca, 0.0)
        else:
            continue
        cur = _mat_mul(cur, step)
    return cur


def _extract_bg_color(style_attr: str | None) -> str:
    if style_attr:
        m = re.search(r"background\s*:\s*([^;\"']+)", style_attr)
        if m:
            col = m.group(1).strip()
            if col:
                return col
    return "#FFFFFF"


def _draw_dashed_line(
    draw: Any,
    p1: tuple[float, float],
    p2: tuple[float, float],
    dasharray: str,
    *,
    fill: str,
    width: int,
    scale: float,
) -> None:
    try:
        segs = [max(1.0, float(t) * scale) for t in re.split(r"[\s,]+", dasharray.strip()) if t]
    except ValueError:
        segs = []
    if not segs:
        draw.line([p1, p2], fill=fill, width=width)
        return
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    total = math.hypot(dx, dy)
    if total <= 1e-3:
        return
    ux, uy = dx / total, dy / total
    pos = 0.0
    idx = 0
    while pos < total:
        seg_len = segs[idx % len(segs)]
        end = min(total, pos + seg_len)
        if idx % 2 == 0:
            draw.line(
                [(p1[0] + pos * ux, p1[1] + pos * uy), (p1[0] + end * ux, p1[1] + end * uy)],
                fill=fill,
                width=width,
            )
        pos = end
        idx += 1


def _fill_hatch45(img: Any, pts: list[tuple[float, float]], hatch_color: str, step_px: float) -> None:
    from PIL import Image, ImageDraw

    if len(pts) < 3:
        return
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(math.floor(min(xs))) - 1)
    y0 = max(0, int(math.floor(min(ys))) - 1)
    x1 = min(img.width, int(math.ceil(max(xs))) + 1)
    y1 = min(img.height, int(math.ceil(max(ys))) + 1)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 1 or bh <= 1:
        return
    mask = Image.new("L", (bw, bh), 0)
    mdraw = ImageDraw.Draw(mask)
    local_pts = [(px - x0, py - y0) for px, py in pts]
    mdraw.polygon(local_pts, fill=255)

    hatch_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hatch_layer)
    spacing = max(5, int(round(step_px)))
    span = bw + bh
    for offset in range(-bh, span + spacing, spacing):
        hdraw.line([(offset, 0), (offset - bh, bh)], fill=hatch_color, width=1)
    cropped = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    cropped.paste(hatch_layer, (0, 0), mask)
    img.paste(cropped, (x0, y0), cropped)


def _render_svg_pillow(svg_text: str, *, scale: float, pad_px: int = 0) -> tuple[Any, float, float]:
    """Deterministic affine-aware Pillow SVG renderer returning `(RGB_Image, svg_vw, svg_vh)`."""
    from PIL import Image, ImageDraw, ImageFont

    root = ET.fromstring(svg_text.encode("utf-8"))
    vb = (root.attrib.get("viewBox") or f"0 0 {root.attrib.get('width', 1040)} {root.attrib.get('height', 680)}").split()
    vw = float(vb[2]) if len(vb) == 4 else 1040.0
    vh = float(vb[3]) if len(vb) == 4 else 680.0
    inner_w = int(round(vw * scale))
    inner_h = int(round(vh * scale))
    w = inner_w + 2 * pad_px
    h = inner_h + 2 * pad_px
    sx = inner_w / max(vw, 1.0)
    sy = inner_h / max(vh, 1.0)
    s_uni = min(sx, sy)

    bg_color = _extract_bg_color(root.attrib.get("style"))
    img = Image.new("RGBA", (w, h), bg_color)
    draw = ImageDraw.Draw(img)

    hatch_color = "#9CA3AF"
    for el in root.iter():
        if el.tag.split("}")[-1] == "pattern" and el.attrib.get("id") == "hatch45":
            for child in el:
                if child.attrib.get("stroke"):
                    hatch_color = child.attrib["stroke"]

    def _num(val: str | None, default: float = 0.0) -> float:
        if not val:
            return default
        try:
            return float(val.replace("px", "").strip())
        except ValueError:
            return default

    def _col(val: str | None, default: str | None = None) -> str | None:
        if not val or val == "none":
            return None
        return val

    base_mat: Affine2D = (sx, 0.0, float(pad_px), 0.0, sy, float(pad_px))

    def _walk(node: ET.Element, parent_mat: Affine2D) -> None:
        tag = node.tag.split("}")[-1]
        if tag == "defs":
            return
        mat = _mat_mul(parent_mat, _parse_svg_transform(node.attrib.get("transform")))
        stroke = _col(node.attrib.get("stroke"), None)
        raw_fill = node.attrib.get("fill")
        is_hatch = bool(raw_fill and raw_fill.startswith("url(#hatch45)"))
        fill = None if is_hatch else _col(raw_fill, "#111827" if tag == "text" else None)
        sw = max(1, int(round(_num(node.attrib.get("stroke-width"), 1.2) * s_uni)))

        if tag == "rect":
            rx0 = _num(node.attrib.get("x"))
            ry0 = _num(node.attrib.get("y"))
            rw = _num(node.attrib.get("width"))
            rh = _num(node.attrib.get("height"))
            pts = [
                _apply_pt(mat, rx0, ry0),
                _apply_pt(mat, rx0 + rw, ry0),
                _apply_pt(mat, rx0 + rw, ry0 + rh),
                _apply_pt(mat, rx0, ry0 + rh),
            ]
            if fill:
                draw.polygon(pts, fill=fill)
            if is_hatch:
                _fill_hatch45(img, pts, hatch_color, 7.5 * s_uni)
            if stroke:
                draw.line([*pts, pts[0]], fill=stroke, width=sw)
        elif tag == "circle":
            cx, cy = _apply_pt(mat, _num(node.attrib.get("cx")), _num(node.attrib.get("cy")))
            r = _num(node.attrib.get("r")) * math.hypot(mat[0], mat[3])
            if fill or stroke:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=stroke, width=sw)
        elif tag == "line":
            p1 = _apply_pt(mat, _num(node.attrib.get("x1")), _num(node.attrib.get("y1")))
            p2 = _apply_pt(mat, _num(node.attrib.get("x2")), _num(node.attrib.get("y2")))
            if stroke:
                dash = node.attrib.get("stroke-dasharray")
                if dash:
                    _draw_dashed_line(draw, p1, p2, dash, fill=stroke, width=sw, scale=s_uni)
                else:
                    draw.line([p1, p2], fill=stroke, width=sw)
        elif tag == "polygon":
            pts = []
            for tok in (node.attrib.get("points") or "").split():
                if "," in tok:
                    px_s, py_s = tok.split(",", 1)
                    pts.append(_apply_pt(mat, _num(px_s), _num(py_s)))
            if len(pts) >= 3:
                if fill:
                    draw.polygon(pts, fill=fill)
                if is_hatch:
                    _fill_hatch45(img, pts, hatch_color, 7.5 * s_uni)
                if stroke:
                    draw.line([*pts, pts[0]], fill=stroke, width=sw)
        elif tag == "polyline":
            pts = []
            for tok in (node.attrib.get("points") or "").split():
                if "," in tok:
                    px_s, py_s = tok.split(",", 1)
                    pts.append(_apply_pt(mat, _num(px_s), _num(py_s)))
            if len(pts) >= 2 and stroke:
                draw.line(pts, fill=stroke, width=sw)
        elif tag == "text":
            txt = "".join(node.itertext()).strip()
            if txt:
                fsize_svg = _num(node.attrib.get("font-size"), 10.5)
                loc_scale = math.hypot(mat[0], mat[3])
                px_font_size = max(8, int(round(fsize_svg * loc_scale)))
                font = ImageFont.load_default(size=px_font_size)
                anchor = (node.attrib.get("text-anchor") or "start").strip()
                tx_svg = _num(node.attrib.get("x"))
                ty_svg = _num(node.attrib.get("y"))
                ax, ay = _apply_pt(mat, tx_svg, ty_svg)
                ang_deg = math.degrees(math.atan2(mat[3], mat[0]))

                safe_txt = "".join(ch if ord(ch) <= 255 else "?" for ch in txt)
                if "?" in safe_txt and any(ord(ch) > 0x4E00 for ch in txt):
                    ascii_part = "".join(ch for ch in txt if ord(ch) <= 255).strip(" /:")
                    safe_txt = ascii_part if len(ascii_part) >= 3 else "NOTE"
                bbox = font.getbbox(safe_txt)
                gw = max(2, bbox[2] - bbox[0] + 4)
                gh = max(2, bbox[3] - bbox[1] + 4)
                patch = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
                pdraw = ImageDraw.Draw(patch)
                pdraw.text((2 - bbox[0], 2 - bbox[1]), safe_txt, fill=fill or "#111827", font=font)

                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                if anchor == "middle":
                    dx_loc = 0.0
                elif anchor == "end":
                    dx_loc = -0.5 * text_w
                else:
                    dx_loc = 0.5 * text_w
                dy_loc = -0.36 * text_h

                rad = math.radians(ang_deg)
                ca, sa = math.cos(rad), math.sin(rad)
                pcx = ax + dx_loc * ca - dy_loc * sa
                pcy = ay + dx_loc * sa + dy_loc * ca

                if abs(ang_deg) > 1e-3:
                    patch = patch.rotate(-ang_deg, expand=True, resample=Image.Resampling.BICUBIC)
                px_left = int(round(pcx - patch.width / 2.0))
                py_top = int(round(pcy - patch.height / 2.0))
                img.paste(patch, (px_left, py_top), patch)

        for child in node:
            _walk(child, mat)

    _walk(root, base_mat)
    return img.convert("RGB"), vw, vh


def build_capture_homography(
    width: int,
    height: int,
    *,
    capture_preset: str = "clean",
    seed: int = 0,
) -> Homography3x3:
    """Construct a deterministic forward 3x3 capture homography `H` (`src_px -> dst_px`)."""
    if capture_preset not in CAPTURE_PRESETS:
        raise ValueError(f"Unknown capture_preset {capture_preset!r}; expected one of {CAPTURE_PRESETS}")
    if capture_preset == "clean":
        return IDENTITY_HOMOGRAPHY

    rng = random.Random(_seed_int(f"homography::{capture_preset}", seed))
    cx, cy = width / 2.0, height / 2.0

    if capture_preset == "office_scan":
        theta_deg = rng.uniform(-1.35, 1.35)
        sx = rng.uniform(0.970, 0.986)
        sy = sx * rng.uniform(0.996, 1.004)
        tx = rng.uniform(-3.5, 3.5)
        ty = rng.uniform(-2.5, 2.5)
        persp_x = rng.uniform(-1.0e-5, 1.0e-5)
        persp_y = rng.uniform(-1.0e-5, 1.0e-5)
    else:
        # shop_floor_photo: handheld camera perspective + tilt while keeping full sheet inside frame
        sign = -1.0 if rng.random() < 0.5 else 1.0
        theta_deg = sign * rng.uniform(0.85, 3.35)
        sx = rng.uniform(0.928, 0.954)
        sy = sx * rng.uniform(0.985, 1.015)
        tx = rng.uniform(-7.0, 7.0)
        ty = rng.uniform(-5.5, 5.5)
        persp_x = rng.uniform(-3.0e-5, 3.0e-5)
        persp_y = rng.uniform(-3.0e-5, 3.0e-5)

    rad = math.radians(theta_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    t_neg: Homography3x3 = ((1.0, 0.0, -cx), (0.0, 1.0, -cy), (0.0, 0.0, 1.0))
    s_mat: Homography3x3 = ((sx, 0.0, 0.0), (0.0, sy, 0.0), (0.0, 0.0, 1.0))
    r_mat: Homography3x3 = ((ca, -sa, 0.0), (sa, ca, 0.0), (0.0, 0.0, 1.0))
    p_mat: Homography3x3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (persp_x, persp_y, 1.0))
    t_pos: Homography3x3 = ((1.0, 0.0, cx + tx), (0.0, 1.0, cy + ty), (0.0, 0.0, 1.0))

    h = homography_matmul(s_mat, t_neg)
    h = homography_matmul(r_mat, h)
    h = homography_matmul(p_mat, h)
    h = homography_matmul(t_pos, h)
    return h


def warp_image_with_homography(
    img: Any,
    homography: Homography3x3,
    *,
    fillcolor: tuple[int, int, int] = (238, 236, 231),
) -> Any:
    """Warp `img` through forward 3x3 `homography` using Pillow's exact inverse `PERSPECTIVE` transform."""
    from PIL import Image

    if homography == IDENTITY_HOMOGRAPHY:
        return img
    h_inv = invert_homography(homography)
    coeffs = (
        h_inv[0][0],
        h_inv[0][1],
        h_inv[0][2],
        h_inv[1][0],
        h_inv[1][1],
        h_inv[1][2],
        h_inv[2][0],
        h_inv[2][1],
    )
    return img.transform(
        img.size,
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=fillcolor,
    )


def _apply_paper_crease_and_smudge(img: Any, *, seed: int) -> Any:
    """Render deterministic paper fold creases and faint shop-floor coolant/oil smudges on the paper plane."""
    from PIL import Image, ImageDraw, ImageFilter

    iw, ih = img.size
    rng = random.Random(_seed_int("paper-artifacts", seed))
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # 1-2 realistic paper fold creases (paired shadow + highlight ridge)
    n_creases = rng.choice([1, 2])
    for i in range(n_creases):
        if i % 2 == 0:
            x0 = int(iw * rng.uniform(0.28, 0.72))
            x1 = x0 + rng.randint(-38, 38)
            p_start, p_end = (x0, 0), (x1, ih)
            offset = (2, 0)
        else:
            y0 = int(ih * rng.uniform(0.30, 0.70))
            y1 = y0 + rng.randint(-28, 28)
            p_start, p_end = (0, y0), (iw, y1)
            offset = (0, 2)
        odraw.line([p_start, p_end], fill=(125, 120, 112, 34), width=2)
        odraw.line(
            [(p_start[0] + offset[0], p_start[1] + offset[1]), (p_end[0] + offset[0], p_end[1] + offset[1])],
            fill=(255, 255, 252, 46),
            width=2,
        )

    # 2-3 soft translucent shop-floor oil/handling smudges
    for _ in range(rng.randint(2, 3)):
        scx = rng.randint(int(iw * 0.12), int(iw * 0.88))
        scy = rng.randint(int(ih * 0.12), int(ih * 0.88))
        rx = rng.randint(26, 72)
        ry = rng.randint(20, 56)
        alpha = rng.randint(16, 28)
        odraw.ellipse(
            [scx - rx, scy - ry, scx + rx, scy + ry],
            fill=(136, 128, 114, alpha),
        )

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=3.2))
    return Image.alpha_composite(base, overlay).convert("RGB")


def _apply_optical_and_sensor_degradation(
    img: Any,
    *,
    capture_preset: str,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Apply deterministic uneven illumination, radial vignette, sensor speckle noise, defocus blur, and JPEG round-trip."""
    import numpy as np
    from PIL import Image, ImageFilter

    rng = random.Random(_seed_int(f"optics::{capture_preset}", seed))
    np_rng = np.random.default_rng(_seed_int(f"sensor::{capture_preset}", seed))
    arr = np.asarray(img, dtype=np.float32)
    ih, iw = arr.shape[:2]

    ys = np.linspace(-1.0, 1.0, ih, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, iw, dtype=np.float32)[None, :]

    if capture_preset == "office_scan":
        # Subtle linear scanner bar gradient + warm paper tint + light CIS blur + archival JPEG
        gx = rng.uniform(-0.035, 0.035)
        gy = rng.uniform(-0.030, 0.030)
        illum = np.clip(0.985 + gx * xs + gy * ys, 0.92, 1.03)[..., None]
        tint = np.array([1.0, 0.996, 0.986], dtype=np.float32)[None, None, :]
        arr = arr * illum * tint
        noise = np_rng.normal(0.0, 2.2, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0)
        out = Image.fromarray(arr.astype(np.uint8), mode="RGB")

        px = out.load()
        for _ in range(420):
            sx, sy = rng.randrange(iw), rng.randrange(ih)
            v = rng.randint(65, 165)
            px[sx, sy] = (v, v, v)

        blur_r = round(rng.uniform(0.30, 0.48), 3)
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))
        jpeg_q = rng.randint(84, 91)
    else:
        # shop_floor_photo: overhead workshop gradient + radial lens vignette + sensor grain + defocus + camera JPEG
        gx = rng.uniform(-0.075, 0.075)
        gy = rng.uniform(-0.065, 0.065)
        spot_x = rng.uniform(-0.30, 0.30)
        spot_y = rng.uniform(-0.25, 0.25)
        rad_sq = (xs - spot_x) ** 2 + (ys - spot_y) ** 2
        vignette_k = rng.uniform(0.055, 0.095)
        illum = np.clip(0.975 + gx * xs + gy * ys - vignette_k * rad_sq, 0.84, 1.03)[..., None]

        temp_shift = rng.uniform(-0.018, 0.018)
        tint = np.array([1.0 + temp_shift, 0.995, 0.985 - temp_shift], dtype=np.float32)[None, None, :]
        arr = arr * illum * tint

        noise_sigma = rng.uniform(3.4, 5.4)
        noise = np_rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0)
        out = Image.fromarray(arr.astype(np.uint8), mode="RGB")

        px = out.load()
        for _ in range(950):
            sx, sy = rng.randrange(iw), rng.randrange(ih)
            v = rng.randint(50, 160)
            px[sx, sy] = (v, max(0, v - 3), max(0, v - 6))

        blur_r = round(rng.uniform(0.45, 0.72), 3)
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))
        jpeg_q = rng.randint(68, 79)

    jbuf = io.BytesIO()
    out.save(jbuf, format="JPEG", quality=jpeg_q, subsampling=2)
    jbuf.seek(0)
    recompressed = Image.open(jbuf).convert("RGB")
    recompressed.load()
    return recompressed, {"blur_radius": blur_r, "jpeg_quality": jpeg_q}


def _apply_scan_degradation(img: Any, *, scan_noise: str, seed: int) -> tuple[Any, float]:
    """Apply deterministic legacy scan rotation/blur/specks and return `(degraded_img, pil_rotate_deg)`."""
    from PIL import Image, ImageEnhance, ImageFilter

    if scan_noise == "none":
        return img, 0.0
    rng = random.Random(seed)
    skew = {"low": 0.6, "medium": 1.4, "high": 2.4}.get(scan_noise, 1.0)
    angle = rng.uniform(-skew, skew)
    out = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(248, 248, 246))
    if scan_noise in ("medium", "high"):
        out = out.filter(ImageFilter.GaussianBlur(radius=0.5 if scan_noise == "medium" else 0.9))
        out = ImageEnhance.Contrast(out).enhance(0.88 if scan_noise == "medium" else 0.78)
    px = out.load()
    n_specks = {"low": 300, "medium": 1200, "high": 3200}.get(scan_noise, 600)
    iw, ih = out.size
    for _ in range(n_specks):
        x, y = rng.randrange(iw), rng.randrange(ih)
        v = rng.randint(40, 150)
        px[x, y] = (v, v, v)
    return out, angle


def apply_capture_degradation(
    img: Any,
    *,
    capture_preset: str = "clean",
    scan_noise: str = "none",
    seed: int = 0,
) -> tuple[Any, float, Homography3x3, dict[str, Any]]:
    """Apply physical capture preset (`clean`, `office_scan`, `shop_floor_photo`) and return exact geometry metadata.

    Returns `(degraded_img, pil_rotate_deg, homography, degradation_meta)`.
    """
    if capture_preset not in CAPTURE_PRESETS:
        raise ValueError(f"Unknown capture_preset {capture_preset!r}; expected one of {CAPTURE_PRESETS}")

    if capture_preset == "clean":
        out, pil_rotate_deg = _apply_scan_degradation(img, scan_noise=scan_noise, seed=seed)
        return (
            out,
            pil_rotate_deg,
            IDENTITY_HOMOGRAPHY,
            {"capture_preset": "clean", "scan_noise": scan_noise, "pil_rotate_deg": round(pil_rotate_deg, 5)},
        )

    work = img
    if capture_preset == "shop_floor_photo":
        work = _apply_paper_crease_and_smudge(work, seed=seed)

    homography = build_capture_homography(work.width, work.height, capture_preset=capture_preset, seed=seed)
    bg_fill = (244, 243, 239) if capture_preset == "office_scan" else (218, 214, 206)
    warped = warp_image_with_homography(work, homography, fillcolor=bg_fill)
    degraded, opt_meta = _apply_optical_and_sensor_degradation(
        warped,
        capture_preset=capture_preset,
        seed=seed,
    )
    if scan_noise != "none":
        degraded, pil_rot = _apply_scan_degradation(degraded, scan_noise=scan_noise, seed=seed)
    else:
        pil_rot = 0.0
    return (
        degraded,
        pil_rot,
        homography,
        {
            "capture_preset": capture_preset,
            "scan_noise": scan_noise,
            "pil_rotate_deg": round(pil_rot, 5),
            **opt_meta,
        },
    )


def rasterize_drawing_png_with_obb(
    svg_text: str,
    obb_annotations: list[Obb9Annotation],
    *,
    output_path: Path | None = None,
    scan_noise: str = "none",
    capture_preset: str = "clean",
    homography: Homography3x3 | None = None,
    seed: int = 0,
    scale: float = 1.5,
    pad_px: int = 0,
) -> tuple[bytes, int, int, list[dict[str, Any]]]:
    """Rasterize SVG to PNG and map SVG OBBs through exact scale, padding, capture homography, and rotation."""
    from PIL import Image

    vw, vh = 1040.0, 680.0
    img: Image.Image | None = None
    try:
        import cairosvg  # type: ignore

        png_bytes = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), scale=scale)
        inner = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        if pad_px > 0:
            bg = _extract_bg_color(svg_text[:400])
            padded = Image.new("RGB", (inner.width + 2 * pad_px, inner.height + 2 * pad_px), bg)
            padded.paste(inner, (pad_px, pad_px))
            img = padded
        else:
            img = inner
    except Exception:
        img, vw, vh = _render_svg_pillow(svg_text, scale=scale, pad_px=pad_px)

    assert img is not None
    if homography is not None:
        warped = warp_image_with_homography(img, homography, fillcolor=(244, 243, 239))
        if capture_preset != "clean":
            img, _ = _apply_optical_and_sensor_degradation(warped, capture_preset=capture_preset, seed=seed)
        else:
            img = warped
        img, pil_rotate_deg = _apply_scan_degradation(img, scan_noise=scan_noise, seed=seed)
        active_h = homography
    else:
        img, pil_rotate_deg, active_h, _ = apply_capture_degradation(
            img,
            capture_preset=capture_preset,
            scan_noise=scan_noise,
            seed=seed,
        )

    iw, ih = img.size
    if abs(pil_rotate_deg) > 1e-12 and active_h != IDENTITY_HOMOGRAPHY:
        # `pil_rotate_deg` happened AFTER `active_h`, so fold post-homography rotation into `active_h`
        rot_cw = math.radians(-float(pil_rotate_deg))
        rc, rs = math.cos(rot_cw), math.sin(rot_cw)
        icx, icy = iw / 2.0, ih / 2.0
        h_post_rot: Homography3x3 = (
            (rc, -rs, icx - rc * icx + rs * icy),
            (rs, rc, icy - rs * icx - rc * icy),
            (0.0, 0.0, 1.0),
        )
        composed_h = homography_matmul(h_post_rot, active_h)
        rot_for_proj = 0.0
    else:
        composed_h = active_h
        rot_for_proj = pil_rotate_deg

    projected = project_obb_annotations_to_png(
        obb_annotations,
        svg_width=vw,
        svg_height=vh,
        png_width=iw,
        png_height=ih,
        pad_x=float(pad_px),
        pad_y=float(pad_px),
        pil_rotate_deg=rot_for_proj,
        homography=None if composed_h == IDENTITY_HOMOGRAPHY else composed_h,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(raw_bytes)
    return raw_bytes, iw, ih, projected


def rasterize_drawing_png(
    svg_text: str,
    *,
    spec: PartSpec | None = None,
    visible_dimensions: list[DimensionCallout] | None = None,
    visible_notes: list[str] | None = None,
    output_path: Path | None = None,
    scan_noise: str = "none",  # "none" | "low" | "medium" | "high"
    capture_preset: str = "clean",
    seed: int = 0,
    scale: float = 1.5,
) -> bytes:
    """Render SVG to PNG bytes with optional deterministic scan/shop-floor capture degradation."""
    from PIL import Image, ImageDraw

    img: Image.Image | None = None
    try:
        import cairosvg  # type: ignore

        png_bytes = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), scale=scale)
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except Exception:
        try:
            img, _, _ = _render_svg_pillow(svg_text, scale=scale, pad_px=0)
        except Exception:
            w, h = int(1040 * scale), int(680 * scale)
            img = Image.new("RGB", (w, h), "#FFFFFF")
            draw = ImageDraw.Draw(img)
            draw.rectangle([20, 20, w - 20, h - 20], outline="#111827", width=3)
            draw.rectangle([28, 28, w - 28, h - 28], outline="#111827", width=1)
            if spec is not None:
                draw.text((48, 44), f"PART: {spec.part_id} ({spec.part_family}) | {spec.revision.revision}", fill="#111827")
                y = int(h * 0.60)
                for d in visible_dimensions or []:
                    draw.text((int(w * 0.54), y), f"[{d.balloon_id}] {d.view}: {d.display_text}", fill="#1D4ED8")
                    y += 22
                for idx, n in enumerate(visible_notes or [], start=1):
                    draw.text((int(w * 0.54), y), f"NOTE {idx}: {n}", fill="#374151")
                    y += 20

    assert img is not None
    img, _, _, _ = apply_capture_degradation(
        img,
        capture_preset=capture_preset,
        scan_noise=scan_noise,
        seed=seed,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(raw_bytes)
    return raw_bytes
