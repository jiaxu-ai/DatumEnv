"""Pure-Python standards-compliant 2D engineering drawing SVG renderer.

Supports:
- First-angle (GB/T, ISO) and Third-angle (ASME) orthographic view layouts + projection icon
- Line hierarchy: thick continuous outline, thin dimension/witness, dashed hidden, dash-dot centerline
- 45-degree section hatching, Datum A/B/C triangles, GD&T frames, inspection balloons (B01..B08)
- Bilingual (`zh` / `en`) title block displaying standard, HB 5800 / GB/T 1804 / ISO 2768 general tol, unit, revision
"""
from __future__ import annotations

import html
import math
import random
from typing import Any

from datumenv.worlds.engineering.obb9 import (
    Obb9Annotation,
    measure_svg_text,
    normalize_angle_deg,
)
from datumenv.worlds.engineering.spec import DimensionCallout, PartSpec


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _balloon(x: float, y: float, label: str, color: str) -> str:
    return (
        f'<g class="balloon">'
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="#FFFFFF" stroke="{color}" stroke-width="1.3"/>'
        f'<text x="{x:.1f}" y="{y + 3.5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="{color}">{_esc(label)}</text>'
        f"</g>"
    )


def _datum_tag(x: float, y: float, label: str, color: str) -> str:
    return (
        f'<g class="datum">'
        f'<polygon points="{x-6:.1f},{y:.1f} {x+6:.1f},{y:.1f} {x:.1f},{y-9:.1f}" fill="{color}"/>'
        f'<line x1="{x:.1f}" y1="{y-9:.1f}" x2="{x:.1f}" y2="{y-22:.1f}" stroke="{color}" stroke-width="1.2"/>'
        f'<rect x="{x-9:.1f}" y="{y-40:.1f}" width="18" height="18" fill="#FFFFFF" stroke="{color}" stroke-width="1.3"/>'
        f'<text x="{x:.1f}" y="{y-27.5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{color}">{_esc(label)}</text>'
        f"</g>"
    )


def _dim_h(x1: float, x2: float, y: float, text: str, color: str, balloon_id: str | None = None) -> str:
    mid = (x1 + x2) / 2.0
    parts = [
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="0.95"/>',
        f'<polygon points="{x1:.1f},{y:.1f} {x1+6:.1f},{y-2.5:.1f} {x1+6:.1f},{y+2.5:.1f}" fill="{color}"/>',
        f'<polygon points="{x2:.1f},{y:.1f} {x2-6:.1f},{y-2.5:.1f} {x2-6:.1f},{y+2.5:.1f}" fill="{color}"/>',
        f'<text x="{mid:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{color}">{_esc(text)}</text>',
    ]
    if balloon_id:
        parts.append(_balloon(mid + max(32.0, len(text) * 3.2), y - 10.0, balloon_id, color))
    return "".join(parts)


def _dim_v(x: float, y1: float, y2: float, text: str, color: str, balloon_id: str | None = None) -> str:
    mid = (y1 + y2) / 2.0
    parts = [
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="0.95"/>',
        f'<polygon points="{x:.1f},{y1:.1f} {x-2.5:.1f},{y1+6:.1f} {x+2.5:.1f},{y1+6:.1f}" fill="{color}"/>',
        f'<polygon points="{x:.1f},{y2:.1f} {x-2.5:.1f},{y2-6:.1f} {x+2.5:.1f},{y2-6:.1f}" fill="{color}"/>',
        f'<text x="{x-6:.1f}" y="{mid+3:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="{color}">{_esc(text)}</text>',
    ]
    if balloon_id:
        parts.append(_balloon(x + 18.0, mid, balloon_id, color))
    return "".join(parts)


def _view_boxes(projection: str) -> dict[str, tuple[float, float, float, float]]:
    """Return (cx, cy, w, h) centers for front, top, and side/section views."""
    if projection == "third_angle":
        # ASME third-angle: Top above Front, Side to right of Front
        return {
            "top": (280.0, 175.0, 340.0, 210.0),
            "front": (280.0, 440.0, 340.0, 210.0),
            "side": (720.0, 440.0, 300.0, 210.0),
        }
    # GB/T & ISO first-angle: Front above Top, Left-Side to right of Front
    return {
        "front": (280.0, 175.0, 340.0, 210.0),
        "top": (280.0, 440.0, 340.0, 210.0),
        "side": (720.0, 175.0, 300.0, 210.0),
    }


def _render_plate_views(spec: PartSpec, dims: dict[str, DimensionCallout], boxes: dict, pal: dict[str, str]) -> str:
    p = spec.params
    L, W, T = p["length"], p["width"], p["thickness"]
    px, py = p["pitch_x"], p["pitch_y"]
    hd, cbd = p["hole_d"], p["cbore_d"]
    sw, sl = p["slot_w"], p["slot_l"]

    scale = min(230.0 / L, 130.0 / W)
    out_c, dim_c, ctr_c, hid_c = pal["outline_color"], pal["dim_color"], pal["center_color"], pal["hidden_color"]
    elems: list[str] = []

    # Top view
    tcx, tcy, _, _ = boxes["top"]
    rw, rh = L * scale, W * scale
    x0, y0 = tcx - rw / 2, tcy - rh / 2
    elems.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    # Centerlines
    elems.append(f'<line x1="{x0-12:.1f}" y1="{tcy:.1f}" x2="{x0+rw+12:.1f}" y2="{tcy:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    elems.append(f'<line x1="{tcx:.1f}" y1="{y0-12:.1f}" x2="{tcx:.1f}" y2="{y0+rh+12:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    # Center slot
    sl_px, sw_px = sl * scale, sw * scale
    elems.append(f'<rect x="{tcx - sl_px/2:.1f}" y="{tcy - sw_px/2:.1f}" width="{sl_px:.1f}" height="{sw_px:.1f}" rx="{sw_px/2:.1f}" ry="{sw_px/2:.1f}" fill="none" stroke="{out_c}" stroke-width="1.6"/>')
    # 4 counterbore holes
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            hx = tcx + sx * px * scale
            hy = tcy + sy * py * scale
            elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(2.5, hd * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.5"/>')
            elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(4.5, cbd * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.1"/>')
            elems.append(f'<line x1="{hx-8:.1f}" y1="{hy:.1f}" x2="{hx+8:.1f}" y2="{hy:.1f}" stroke="{ctr_c}" stroke-width="0.7"/>')
            elems.append(f'<line x1="{hx:.1f}" y1="{hy-8:.1f}" x2="{hx:.1f}" y2="{hy+8:.1f}" stroke="{ctr_c}" stroke-width="0.7"/>')

    # Dimensions on Top view
    if "D02" in dims:
        elems.append(_dim_v(x0 - 24, y0, y0 + rh, dims["D02"].display_text, dim_c, dims["D02"].balloon_id))
    if "D04" in dims:
        elems.append(_dim_h(tcx - px * scale / 2, tcx + px * scale / 2, y0 - 18, dims["D04"].display_text, dim_c, dims["D04"].balloon_id))
    if "D05" in dims:
        elems.append(_dim_v(x0 + rw + 68, tcy - py * scale / 2, tcy + py * scale / 2, dims["D05"].display_text, dim_c, dims["D05"].balloon_id))
    if "D06" in dims:
        elems.append(f'<text x="{x0:.1f}" y="{y0 + rh + 24:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D06"].balloon_id}] {_esc(dims["D06"].display_text)} {_esc(dims["D06"].gdt_frame)}</text>')
    if "D07" in dims:
        elems.append(f'<text x="{x0:.1f}" y="{y0 + rh + 40:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D07"].balloon_id}] {_esc(dims["D07"].display_text)} {_esc(dims["D07"].gdt_frame)}</text>')

    # Front view
    fcx, fcy, _, _ = boxes["front"]
    ft_px = max(24.0, T * scale * 1.4)
    fx0, fy0 = fcx - rw / 2, fcy - ft_px / 2
    elems.append(f'<rect x="{fx0:.1f}" y="{fy0:.1f}" width="{rw:.1f}" height="{ft_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    # Hidden lines for holes + slot
    for sx in (-0.5, 0.5):
        hx = fcx + sx * px * scale
        elems.append(f'<line x1="{hx - hd*scale/2:.1f}" y1="{fy0:.1f}" x2="{hx - hd*scale/2:.1f}" y2="{fy0+ft_px:.1f}" stroke="{hid_c}" stroke-width="1.0" stroke-dasharray="4,3"/>')
        elems.append(f'<line x1="{hx + hd*scale/2:.1f}" y1="{fy0:.1f}" x2="{hx + hd*scale/2:.1f}" y2="{fy0+ft_px:.1f}" stroke="{hid_c}" stroke-width="1.0" stroke-dasharray="4,3"/>')
    elems.append(_datum_tag(fcx - rw / 4, fy0 + ft_px + 42, "A", out_c))
    if "D01" in dims:
        elems.append(_dim_h(fx0, fx0 + rw, fy0 - 18, dims["D01"].display_text, dim_c, dims["D01"].balloon_id))

    # Side view
    scx, scy, _, _ = boxes["side"]
    sw_v = W * scale
    sx0, sy0 = scx - sw_v / 2, scy - ft_px / 2
    elems.append(f'<rect x="{sx0:.1f}" y="{sy0:.1f}" width="{sw_v:.1f}" height="{ft_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    if "D03" in dims:
        elems.append(_dim_v(sx0 - 18, sy0, sy0 + ft_px, dims["D03"].display_text, dim_c, dims["D03"].balloon_id))
    return "".join(elems)


def _render_flange_views(spec: PartSpec, dims: dict[str, DimensionCallout], boxes: dict, pal: dict[str, str]) -> str:
    p = spec.params
    bd, boss_d, bore_d, pcd = p["base_d"], p["boss_d"], p["bore_d"], p["pcd"]
    bh, th = p["base_h"], p["total_h"]
    nb = int(p["n_bolts"])
    bolt_d = p["bolt_d"]

    scale = min(170.0 / bd, 150.0 / max(bd, th * 2.5))
    out_c, dim_c, ctr_c, hatch_c = pal["outline_color"], pal["dim_color"], pal["center_color"], pal["hatch_color"]
    elems: list[str] = []

    # Front circular view
    fcx, fcy, _, _ = boxes["front"]
    r_base, r_boss, r_bore, r_pcd = bd * scale / 2, boss_d * scale / 2, bore_d * scale / 2, pcd * scale / 2
    elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{r_base:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{r_boss:.1f}" fill="none" stroke="{out_c}" stroke-width="1.7"/>')
    elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{r_bore:.1f}" fill="none" stroke="{out_c}" stroke-width="1.7"/>')
    elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{r_pcd:.1f}" fill="none" stroke="{ctr_c}" stroke-width="0.9" stroke-dasharray="9,3,2,3"/>')
    elems.append(f'<line x1="{fcx-r_base-14:.1f}" y1="{fcy:.1f}" x2="{fcx+r_base+14:.1f}" y2="{fcy:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    elems.append(f'<line x1="{fcx:.1f}" y1="{fcy-r_base-14:.1f}" x2="{fcx:.1f}" y2="{fcy+r_base+14:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    for i in range(nb):
        ang = 2.0 * math.pi * i / nb + math.pi / 4.0
        hx = fcx + r_pcd * math.cos(ang)
        hy = fcy + r_pcd * math.sin(ang)
        elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(3.0, bolt_d * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')

    if "D01" in dims:
        elems.append(_dim_h(fcx - r_base, fcx + r_base, fcy - r_base - 18, dims["D01"].display_text, dim_c, dims["D01"].balloon_id))
    if "D04" in dims:
        elems.append(f'<text x="{fcx + r_base + 14:.1f}" y="{fcy - 22:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D04"].balloon_id}] {_esc(dims["D04"].display_text)} {_esc(dims["D04"].gdt_frame)}</text>')
    if "D06" in dims:
        elems.append(f'<text x="{fcx + r_base + 14:.1f}" y="{fcy + 2:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D06"].balloon_id}] {_esc(dims["D06"].display_text)}</text>')
    if "D07" in dims:
        elems.append(f'<text x="{fcx + r_base + 14:.1f}" y="{fcy + 24:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D07"].balloon_id}] {_esc(dims["D07"].display_text)} {_esc(dims["D07"].gdt_frame)}</text>')

    # Full Section A-A in Side view slot
    scx, scy, _, _ = boxes["side"]
    h_scale = min(130.0 / th, scale * 1.6)
    bh_px, th_px = bh * h_scale, th * h_scale
    y_bot = scy + th_px / 2
    y_top = y_bot - th_px
    y_step = y_bot - bh_px

    # Left & right hatched cross-sections around center bore
    for sign in (-1, 1):
        x_in = scx + sign * r_bore
        x_boss = scx + sign * r_boss
        x_out = scx + sign * r_base
        pts = f"{x_in:.1f},{y_bot:.1f} {x_out:.1f},{y_bot:.1f} {x_out:.1f},{y_step:.1f} {x_boss:.1f},{y_step:.1f} {x_boss:.1f},{y_top:.1f} {x_in:.1f},{y_top:.1f}"
        elems.append(f'<polygon points="{pts}" fill="url(#hatch45)" stroke="{out_c}" stroke-width="1.9"/>')
    elems.append(f'<line x1="{scx:.1f}" y1="{y_top-14:.1f}" x2="{scx:.1f}" y2="{y_bot+14:.1f}" stroke="{ctr_c}" stroke-width="0.9" stroke-dasharray="10,3,2,3"/>')
    elems.append(_datum_tag(scx - r_base * 0.6, y_bot + 42, "A", out_c))
    elems.append(_datum_tag(scx, y_top - 4, "B", out_c))
    elems.append(f'<text x="{scx:.1f}" y="{y_top - 26:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{out_c}">SECTION A-A</text>')

    if "D02" in dims:
        elems.append(_dim_v(scx + r_base + 54, y_step, y_bot, dims["D02"].display_text, dim_c, dims["D02"].balloon_id))
    if "D03" in dims:
        elems.append(_dim_v(scx - r_base - 18, y_top, y_bot, dims["D03"].display_text, dim_c, dims["D03"].balloon_id))
    if "D05" in dims:
        elems.append(_dim_h(scx - r_bore, scx + r_bore, y_bot + 18, dims["D05"].display_text, dim_c, dims["D05"].balloon_id))
    return "".join(elems)


def _render_bracket_views(spec: PartSpec, dims: dict[str, DimensionCallout], boxes: dict, pal: dict[str, str]) -> str:
    p = spec.params
    bl, bw, uh, wt = p["base_l"], p["base_w"], p["upright_h"], p["wall_t"]
    scale = min(210.0 / bl, 130.0 / uh, 120.0 / bw)
    out_c, dim_c, ctr_c = pal["outline_color"], pal["dim_color"], pal["center_color"]
    elems: list[str] = []

    # Front L-profile + gusset rib
    fcx, fcy, _, _ = boxes["front"]
    l_px, h_px, t_px = bl * scale, uh * scale, wt * scale
    x0, y_bot = fcx - l_px / 2, fcy + h_px / 2
    y_top = y_bot - h_px
    pts = f"{x0:.1f},{y_bot:.1f} {x0+l_px:.1f},{y_bot:.1f} {x0+l_px:.1f},{y_bot-t_px:.1f} {x0+t_px:.1f},{y_bot-t_px:.1f} {x0+t_px:.1f},{y_top:.1f} {x0:.1f},{y_top:.1f}"
    elems.append(f'<polygon points="{pts}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    # Gusset rib diagonal
    elems.append(f'<line x1="{x0+t_px:.1f}" y1="{y_top+10:.1f}" x2="{x0+l_px-10:.1f}" y2="{y_bot-t_px:.1f}" stroke="{out_c}" stroke-width="1.6"/>')
    elems.append(_datum_tag(x0 + l_px * 0.65, y_bot + 42, "A", out_c))
    if "D01" in dims:
        elems.append(_dim_h(x0, x0 + l_px, y_bot + 18, dims["D01"].display_text, dim_c, dims["D01"].balloon_id))
    if "D03" in dims:
        elems.append(_dim_v(x0 - 18, y_top, y_bot, dims["D03"].display_text, dim_c, dims["D03"].balloon_id))
    if "D04" in dims:
        elems.append(f'<text x="{x0 + t_px + 8:.1f}" y="{y_top + 14:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D04"].balloon_id}] {_esc(dims["D04"].display_text)}</text>')
    if "D06" in dims:
        elems.append(f'<text x="{x0 + t_px + 22:.1f}" y="{y_bot - t_px - 10:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D06"].balloon_id}] {_esc(dims["D06"].display_text)}</text>')

    # Top view
    tcx, tcy, _, _ = boxes["top"]
    w_px = bw * scale
    tx0, ty0 = tcx - l_px / 2, tcy - w_px / 2
    elems.append(f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{l_px:.1f}" height="{w_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(f'<line x1="{tx0+t_px:.1f}" y1="{ty0:.1f}" x2="{tx0+t_px:.1f}" y2="{ty0+w_px:.1f}" stroke="{out_c}" stroke-width="1.5"/>')
    # Rib strip
    rt_px = max(6.0, p["rib_t"] * scale)
    elems.append(f'<rect x="{tx0+t_px:.1f}" y="{tcy-rt_px/2:.1f}" width="{l_px-t_px-10:.1f}" height="{rt_px:.1f}" fill="none" stroke="{out_c}" stroke-width="1.3"/>')
    for sy in (-0.28, 0.28):
        elems.append(f'<circle cx="{tx0+l_px*0.68:.1f}" cy="{tcy+sy*w_px:.1f}" r="{max(3.5, p["base_hole_d"]*scale/2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')
    if "D02" in dims:
        elems.append(_dim_v(tx0 - 18, ty0, ty0 + w_px, dims["D02"].display_text, dim_c, dims["D02"].balloon_id))
    if "D05" in dims:
        elems.append(f'<text x="{tx0:.1f}" y="{ty0 + w_px + 20:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D05"].balloon_id}] {_esc(dims["D05"].display_text)}</text>')
    if "D07" in dims:
        elems.append(f'<text x="{tx0:.1f}" y="{ty0 + w_px + 36:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D07"].balloon_id}] {_esc(dims["D07"].display_text)}</text>')

    # Side view (YZ upright face)
    scx, scy, _, _ = boxes["side"]
    sx0, sy0 = scx - w_px / 2, scy - h_px / 2
    elems.append(f'<rect x="{sx0:.1f}" y="{sy0:.1f}" width="{w_px:.1f}" height="{h_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    for sx in (-0.28, 0.28):
        elems.append(f'<circle cx="{scx+sx*w_px:.1f}" cy="{sy0+h_px*0.38:.1f}" r="{max(3.5, p["side_hole_d"]*scale/2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')
    elems.append(f'<line x1="{scx:.1f}" y1="{sy0-10:.1f}" x2="{scx:.1f}" y2="{sy0+h_px+10:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    if "D08" in dims:
        elems.append(f'<text x="{sx0:.1f}" y="{sy0 + h_px + 22:.1f}" font-size="10" font-weight="600" fill="{dim_c}">[{dims["D08"].balloon_id}] {_esc(dims["D08"].display_text)} {_esc(dims["D08"].gdt_frame)}</text>')
    return "".join(elems)


def render_drawing_svg(
    spec: PartSpec,
    visible_dimensions: list[DimensionCallout],
    visible_notes: list[str],
    palette: dict[str, str],
    *,
    language: str = "zh",
) -> str:
    """Render a complete, deterministic, multi-view 2D engineering drawing SVG."""
    W_SVG, H_SVG = 1040, 680
    rev = spec.revision
    boxes = _view_boxes(rev.projection)
    dim_map = {d.dim_id: d for d in visible_dimensions}

    if spec.part_family == "mounting_plate":
        views_svg = _render_plate_views(spec, dim_map, boxes, palette)
    elif spec.part_family == "bossed_flange":
        views_svg = _render_flange_views(spec, dim_map, boxes, palette)
    else:
        views_svg = _render_bracket_views(spec, dim_map, boxes, palette)

    # Technical notes block (bottom-right above title block)
    notes_header = "技术要求 / GENERAL NOTES:" if language == "zh" else "GENERAL NOTES:"
    note_lines = [f'<text x="580" y="385" font-size="11" font-weight="700" fill="{palette["outline_color"]}">{_esc(notes_header)}</text>']
    for i, note in enumerate(visible_notes, start=1):
        note_lines.append(
            f'<text x="580" y="{403 + (i - 1) * 16}" font-size="10" fill="{palette["outline_color"]}">{i}. {_esc(note)}</text>'
        )

    # Dimension summary table in SVG (compact, deterministic, matches visible_dimensions)
    proj_lbl = (
        ("第一角投影 (1st Angle)" if rev.projection == "first_angle" else "第三角投影 (3rd Angle)")
        if language == "zh"
        else ("1ST ANGLE PROJ" if rev.projection == "first_angle" else "3RD ANGLE PROJ")
    )
    std_lbl = f"{rev.standard.upper()} | {rev.general_tol_standard.upper()} | UNIT: {rev.unit}"
    title_block = (
        f'<g class="title-block">'
        f'<rect x="570" y="530" width="450" height="130" fill="#FFFFFF" stroke="{palette["outline_color"]}" stroke-width="1.8"/>'
        f'<line x1="570" y1="564" x2="1020" y2="564" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="570" y1="598" x2="1020" y2="598" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="570" y1="630" x2="1020" y2="630" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="795" y1="564" x2="795" y2="660" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<text x="582" y="552" font-size="13" font-weight="700" fill="{palette["outline_color"]}">PART: {_esc(spec.part_id)} ({_esc(spec.part_family)})</text>'
        f'<text x="1008" y="552" text-anchor="end" font-size="12" font-weight="700" fill="{palette["dim_color"]}">{_esc(rev.revision)}</text>'
        f'<text x="582" y="585" font-size="10.5" fill="{palette["outline_color"]}">MAT: {_esc(rev.material)}</text>'
        f'<text x="807" y="585" font-size="10.5" fill="{palette["outline_color"]}">{_esc(proj_lbl)}</text>'
        f'<text x="582" y="618" font-size="10" fill="{palette["outline_color"]}">STD: {_esc(std_lbl)}</text>'
        f'<text x="807" y="618" font-size="10" fill="{palette["outline_color"]}">SCALE 1:1 · SYNTHETIC</text>'
        f'<text x="582" y="649" font-size="9.5" fill="#6B7280">DatumEnv Synthetic Drawing — Evaluation &amp; Training Only</text>'
        f"</g>"
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_SVG}" height="{H_SVG}" viewBox="0 0 {W_SVG} {H_SVG}" '
        f'style="font-family:{_esc(palette["font_family"])};background:{_esc(palette["bg"])}">'
        f'<defs>'
        f'<pattern id="hatch45" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="{palette["hatch_color"]}" stroke-width="1.0"/>'
        f'</pattern>'
        f'</defs>'
        f'<rect x="14" y="14" width="{W_SVG-28}" height="{H_SVG-28}" fill="none" stroke="{palette["outline_color"]}" stroke-width="2.2"/>'
        f'<rect x="20" y="20" width="{W_SVG-40}" height="{H_SVG-40}" fill="none" stroke="{palette["outline_color"]}" stroke-width="0.9"/>'
        f'{views_svg}'
        f'{"".join(note_lines)}'
        f'{title_block}'
        f'</svg>'
    )


def _clean_obb_text(text: str) -> str:
    """Normalize non-Latin-1 technical glyphs to crisp vector-safe engineering text."""
    out = (
        str(text)
        .replace("⌴", "CB ")
        .replace("↧", " DP ")
        .replace("⌖", "")
        .replace("⊥", "")
        .replace("◎", "")
        .replace("∥", "")
    )
    return " ".join(out.split())


def _obb_arrow(
    tip_x: float,
    tip_y: float,
    angle_deg: float,
    color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "sheet",
    length: float = 9.2,
    width: float = 5.0,
) -> str:
    """Render an oriented filled arrowhead whose tip touches `(tip_x, tip_y)` pointing along `angle_deg`."""
    ang = normalize_angle_deg(angle_deg)
    rad = math.radians(ang)
    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux
    bx, by = tip_x - length * ux, tip_y - length * uy
    p1x, p1y = bx + (width / 2.0) * nx, by + (width / 2.0) * ny
    p2x, p2y = bx - (width / 2.0) * nx, by - (width / 2.0) * ny
    cx, cy = tip_x - 0.5 * length * ux, tip_y - 0.5 * length * uy
    collector.append(
        Obb9Annotation.create(
            "arrowhead",
            cx,
            cy,
            length + 1.6,
            width + 1.6,
            ang,
            text="",
            view=view,
        )
    )
    return (
        f'<polygon class="obb-arrowhead" '
        f'points="{tip_x:.2f},{tip_y:.2f} {p1x:.2f},{p1y:.2f} {p2x:.2f},{p2y:.2f}" '
        f'fill="{color}"/>'
    )


def _obb_text_stamp(
    class_name: str,
    cx: float,
    cy: float,
    text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    font_size: float = 10.5,
    angle_deg: float = 0.0,
    view: str = "sheet",
    boxed: bool = False,
) -> str:
    """Render centered, optionally rotated text with background halo and record exact OBB."""
    clean = _clean_obb_text(text)
    tw, th = measure_svg_text(clean, font_size)
    if boxed:
        tw += 4.0
        th += 3.0
    ang = normalize_angle_deg(angle_deg)
    collector.append(
        Obb9Annotation.create(
            class_name,
            cx,
            cy,
            tw,
            th,
            ang,
            text=clean,
            view=view,
        )
    )
    stroke_attr = f' stroke="{color}" stroke-width="1.0"' if boxed else ""
    transform = f' transform="rotate({ang:.2f} {cx:.2f} {cy:.2f})"' if abs(ang) > 1e-6 else ""
    return (
        f'<g class="obb-{_esc(class_name)}"{transform}>'
        f'<rect x="{cx - tw / 2.0:.2f}" y="{cy - th / 2.0:.2f}" width="{tw:.2f}" height="{th:.2f}" '
        f'fill="{bg_color}"{stroke_attr}/>'
        f'<text x="{cx:.2f}" y="{cy + font_size * 0.34:.2f}" text-anchor="middle" '
        f'font-size="{font_size:.1f}" font-weight="600" fill="{color}">{_esc(clean)}</text>'
        f"</g>"
    )


def _obb_balloon(
    cx: float,
    cy: float,
    label: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "sheet",
    r: float = 10.5,
) -> str:
    """Render a circled inspection balloon (`B01..B08`) and record its OBB."""
    collector.append(
        Obb9Annotation.create(
            "balloon",
            cx,
            cy,
            2.0 * r + 2.2,
            2.0 * r + 2.2,
            0.0,
            text=label,
            view=view,
        )
    )
    return (
        f'<g class="obb-balloon">'
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{bg_color}" stroke="{color}" stroke-width="1.35"/>'
        f'<text x="{cx:.2f}" y="{cy + 3.3:.2f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{color}">{_esc(label)}</text>'
        f"</g>"
    )


def _obb_dim_h(
    x1: float,
    x2: float,
    y_line: float,
    y_ref: float,
    text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    balloon_id: str | None = None,
    view: str = "front",
    text_above: bool = True,
) -> str:
    """Render horizontal linear dimension with witness lines, two oriented arrowheads, text, and optional balloon."""
    xa, xb = (x1, x2) if x1 <= x2 else (x2, x1)
    span = xb - xa
    ext_sign = -1.0 if y_line < y_ref else 1.0
    parts = [
        f'<line x1="{xa:.2f}" y1="{y_ref:.2f}" x2="{xa:.2f}" y2="{y_line + ext_sign * 5.0:.2f}" stroke="{color}" stroke-width="0.8"/>',
        f'<line x1="{xb:.2f}" y1="{y_ref:.2f}" x2="{xb:.2f}" y2="{y_line + ext_sign * 5.0:.2f}" stroke="{color}" stroke-width="0.8"/>',
        f'<line x1="{xa:.2f}" y1="{y_line:.2f}" x2="{xb:.2f}" y2="{y_line:.2f}" stroke="{color}" stroke-width="0.95"/>',
    ]
    if span >= 28.0:
        parts.append(_obb_arrow(xa, y_line, 180.0, color, collector, view=view))
        parts.append(_obb_arrow(xb, y_line, 0.0, color, collector, view=view))
    else:
        parts.append(f'<line x1="{xa - 15.0:.2f}" y1="{y_line:.2f}" x2="{xa:.2f}" y2="{y_line:.2f}" stroke="{color}" stroke-width="0.95"/>')
        parts.append(f'<line x1="{xb:.2f}" y1="{y_line:.2f}" x2="{xb + 15.0:.2f}" y2="{y_line:.2f}" stroke="{color}" stroke-width="0.95"/>')
        parts.append(_obb_arrow(xa, y_line, 0.0, color, collector, view=view))
        parts.append(_obb_arrow(xb, y_line, 180.0, color, collector, view=view))

    clean = _clean_obb_text(text)
    if clean.upper().startswith("(RA ") or clean.upper().startswith("RA "):
        clean = "3.2 REF"
    tw, th = measure_svg_text(clean, 10.2)
    tcx = 0.5 * (xa + xb)
    tcy = (y_line - 5.2 - 0.5 * th) if text_above else (y_line + 5.2 + 0.5 * th)
    parts.append(_obb_text_stamp("dimension", tcx, tcy, clean, color, bg_color, collector, font_size=10.2, angle_deg=0.0, view=view))
    if balloon_id:
        bcx = tcx + 0.5 * tw + 15.5
        bcy = (y_line - 16.5) if text_above else (y_line + 16.5)
        parts.append(_obb_balloon(bcx, bcy, balloon_id, color, bg_color, collector, view=view))
    return "".join(parts)


def _obb_dim_v(
    x_line: float,
    y1: float,
    y2: float,
    x_ref: float,
    text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    balloon_id: str | None = None,
    view: str = "top",
    text_left: bool = True,
) -> str:
    """Render vertical linear dimension (`-90°` rotated text) with two arrowheads and optional balloon."""
    ya, yb = (y1, y2) if y1 <= y2 else (y2, y1)
    span = yb - ya
    ext_sign = -1.0 if x_line < x_ref else 1.0
    parts = [
        f'<line x1="{x_ref:.2f}" y1="{ya:.2f}" x2="{x_line + ext_sign * 5.0:.2f}" y2="{ya:.2f}" stroke="{color}" stroke-width="0.8"/>',
        f'<line x1="{x_ref:.2f}" y1="{yb:.2f}" x2="{x_line + ext_sign * 5.0:.2f}" y2="{yb:.2f}" stroke="{color}" stroke-width="0.8"/>',
        f'<line x1="{x_line:.2f}" y1="{ya:.2f}" x2="{x_line:.2f}" y2="{yb:.2f}" stroke="{color}" stroke-width="0.95"/>',
    ]
    if span >= 28.0:
        parts.append(_obb_arrow(x_line, ya, -90.0, color, collector, view=view))
        parts.append(_obb_arrow(x_line, yb, 90.0, color, collector, view=view))
    else:
        parts.append(f'<line x1="{x_line:.2f}" y1="{ya - 15.0:.2f}" x2="{x_line:.2f}" y2="{ya:.2f}" stroke="{color}" stroke-width="0.95"/>')
        parts.append(f'<line x1="{x_line:.2f}" y1="{yb:.2f}" x2="{x_line:.2f}" y2="{yb + 15.0:.2f}" stroke="{color}" stroke-width="0.95"/>')
        parts.append(_obb_arrow(x_line, ya, 90.0, color, collector, view=view))
        parts.append(_obb_arrow(x_line, yb, -90.0, color, collector, view=view))

    clean = _clean_obb_text(text)
    if clean.upper().startswith("(RA ") or clean.upper().startswith("RA "):
        clean = "3.2 REF"
    tw, th = measure_svg_text(clean, 10.2)
    tcy = 0.5 * (ya + yb)
    tcx = (x_line - 5.2 - 0.5 * th) if text_left else (x_line + 5.2 + 0.5 * th)
    parts.append(_obb_text_stamp("dimension", tcx, tcy, clean, color, bg_color, collector, font_size=10.2, angle_deg=-90.0, view=view))
    if balloon_id:
        bcx = (x_line - 17.5) if text_left else (x_line + 17.5)
        bcy = tcy - 0.5 * tw - 15.5
        parts.append(_obb_balloon(bcx, bcy, balloon_id, color, bg_color, collector, view=view))
    return "".join(parts)


def _obb_tilted_leader_dim(
    tip_x: float,
    tip_y: float,
    outward_angle_deg: float,
    leader_len: float,
    text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "front",
) -> str:
    """Render an angled radial/diametric/chamfer leader dimension with tilted text OBB and oriented arrowhead."""
    clean = _clean_obb_text(text)
    tw, _ = measure_svg_text(clean, 9.8)
    rad = math.radians(outward_angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    dist = max(leader_len, 16.0 + 0.5 * tw)
    tcx = tip_x + dist * ux
    tcy = tip_y + dist * uy
    text_angle = outward_angle_deg if ux >= 0.0 else normalize_angle_deg(outward_angle_deg + 180.0)
    arrow_angle = normalize_angle_deg(outward_angle_deg + 180.0)
    return "".join(
        [
            f'<line x1="{tip_x:.2f}" y1="{tip_y:.2f}" x2="{tcx:.2f}" y2="{tcy:.2f}" stroke="{color}" stroke-width="0.9"/>',
            _obb_arrow(tip_x, tip_y, arrow_angle, color, collector, view=view),
            _obb_text_stamp("dimension", tcx, tcy, clean, color, bg_color, collector, font_size=9.8, angle_deg=text_angle, view=view),
        ]
    )


def _obb_thread_callout(
    tip_x: float,
    tip_y: float,
    shelf_cx: float,
    shelf_cy: float,
    thread_text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "top",
) -> str:
    """Render a tapped-hole / thread specification callout (`M6x1.0`, `M8-6H`, `UNC`) with leader arrow."""
    tw, th = measure_svg_text(thread_text, 10.0)
    w_box = tw + 4.0
    h_box = th + 2.0
    knee_x = shelf_cx - 0.5 * w_box - 4.0 if shelf_cx >= tip_x else shelf_cx + 0.5 * w_box + 4.0
    knee_y = shelf_cy
    arrow_ang = math.degrees(math.atan2(tip_y - knee_y, tip_x - knee_x))
    parts = [
        f'<line x1="{tip_x:.2f}" y1="{tip_y:.2f}" x2="{knee_x:.2f}" y2="{knee_y:.2f}" stroke="{color}" stroke-width="0.9"/>',
        _obb_arrow(tip_x, tip_y, arrow_ang, color, collector, view=view),
        _obb_text_stamp("thread", shelf_cx, shelf_cy, thread_text, color, bg_color, collector, font_size=10.0, angle_deg=0.0, view=view),
    ]
    return "".join(parts)


def _obb_gdt_frame(
    cx: float,
    cy: float,
    symbol_kind: str,  # "position" | "perpendicularity" | "concentricity" | "parallelism"
    tol_text: str,
    datums: list[str],
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    leader_tip: tuple[float, float] | None = None,
    angle_deg: float = 0.0,
    view: str = "front",
) -> str:
    """Render a standards-compliant compartmentalized Feature Control Frame (`gdt`) with pure vector symbol."""
    cell1_w = 20.0
    tol_w, _ = measure_svg_text(tol_text, 9.8)
    cell2_w = max(36.0, tol_w + 8.0)
    datum_w = 18.0
    total_w = cell1_w + cell2_w + datum_w * len(datums)
    total_h = 20.0
    ang = normalize_angle_deg(angle_deg)

    parts: list[str] = []
    if leader_tip is not None:
        tx, ty = leader_tip
        anchor_y = cy - 0.5 * total_h if ty <= cy else cy + 0.5 * total_h
        parts.append(f'<line x1="{tx:.2f}" y1="{ty:.2f}" x2="{cx:.2f}" y2="{anchor_y:.2f}" stroke="{color}" stroke-width="0.9"/>')
        arr_ang = math.degrees(math.atan2(ty - anchor_y, tx - cx))
        parts.append(_obb_arrow(tx, ty, arr_ang, color, collector, view=view))

    sym_map = {
        "position": "POS",
        "perpendicularity": "PERP",
        "concentricity": "CONC",
        "parallelism": "PAR",
    }
    label_str = "|".join([sym_map.get(symbol_kind, "POS"), tol_text, *datums])
    collector.append(
        Obb9Annotation.create(
            "gdt",
            cx,
            cy,
            total_w + 2.4,
            total_h + 2.4,
            ang,
            text=label_str,
            view=view,
        )
    )

    x0 = cx - 0.5 * total_w
    y0 = cy - 0.5 * total_h
    scx = x0 + 0.5 * cell1_w
    scy = cy
    sym_svg: list[str] = []
    if symbol_kind == "perpendicularity":
        sym_svg.append(f'<line x1="{scx - 6.0:.2f}" y1="{scy + 5.2:.2f}" x2="{scx + 6.0:.2f}" y2="{scy + 5.2:.2f}" stroke="{color}" stroke-width="1.35"/>')
        sym_svg.append(f'<line x1="{scx:.2f}" y1="{scy - 5.5:.2f}" x2="{scx:.2f}" y2="{scy + 5.2:.2f}" stroke="{color}" stroke-width="1.35"/>')
    elif symbol_kind == "concentricity":
        sym_svg.append(f'<circle cx="{scx:.2f}" cy="{scy:.2f}" r="5.5" fill="none" stroke="{color}" stroke-width="1.2"/>')
        sym_svg.append(f'<circle cx="{scx:.2f}" cy="{scy:.2f}" r="2.5" fill="none" stroke="{color}" stroke-width="1.2"/>')
    elif symbol_kind == "parallelism":
        sym_svg.append(f'<line x1="{scx - 4.5:.2f}" y1="{scy + 5.2:.2f}" x2="{scx - 0.5:.2f}" y2="{scy - 5.2:.2f}" stroke="{color}" stroke-width="1.3"/>')
        sym_svg.append(f'<line x1="{scx + 0.5:.2f}" y1="{scy + 5.2:.2f}" x2="{scx + 4.5:.2f}" y2="{scy - 5.2:.2f}" stroke="{color}" stroke-width="1.3"/>')
    else:
        sym_svg.append(f'<circle cx="{scx:.2f}" cy="{scy:.2f}" r="4.8" fill="none" stroke="{color}" stroke-width="1.2"/>')
        sym_svg.append(f'<line x1="{scx - 7.0:.2f}" y1="{scy:.2f}" x2="{scx + 7.0:.2f}" y2="{scy:.2f}" stroke="{color}" stroke-width="1.1"/>')
        sym_svg.append(f'<line x1="{scx:.2f}" y1="{scy - 7.0:.2f}" x2="{scx:.2f}" y2="{scy + 7.0:.2f}" stroke="{color}" stroke-width="1.1"/>')

    cells = [
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{total_w:.2f}" height="{total_h:.2f}" fill="{bg_color}" stroke="{color}" stroke-width="1.3"/>',
        *sym_svg,
        f'<line x1="{x0 + cell1_w:.2f}" y1="{y0:.2f}" x2="{x0 + cell1_w:.2f}" y2="{y0 + total_h:.2f}" stroke="{color}" stroke-width="1.1"/>',
        f'<text x="{x0 + cell1_w + 0.5 * cell2_w:.2f}" y="{cy + 3.4:.2f}" text-anchor="middle" font-size="9.8" font-weight="600" fill="{color}">{_esc(tol_text)}</text>',
    ]
    cur_x = x0 + cell1_w + cell2_w
    for d_lbl in datums:
        cells.append(f'<line x1="{cur_x:.2f}" y1="{y0:.2f}" x2="{cur_x:.2f}" y2="{y0 + total_h:.2f}" stroke="{color}" stroke-width="1.1"/>')
        cells.append(
            f'<text x="{cur_x + 0.5 * datum_w:.2f}" y="{cy + 3.5:.2f}" text-anchor="middle" font-size="10.0" font-weight="700" fill="{color}">{_esc(d_lbl)}</text>'
        )
        cur_x += datum_w

    transform = f' transform="rotate({ang:.2f} {cx:.2f} {cy:.2f})"' if abs(ang) > 1e-6 else ""
    parts.append(f'<g class="obb-gdt"{transform}>{"".join(cells)}</g>')
    return "".join(parts)


def _obb_datum_symbol(
    attach_x: float,
    attach_y: float,
    label: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    orientation: str = "bottom",  # "bottom" | "top" | "right" | "left"
    view: str = "front",
) -> str:
    """Render a complete datum feature symbol (triangle + stem + boxed letter) as one unified OBB."""
    # Local frame at angle 0 ("bottom"): attachment edge at y = -19, box bottom at y = +19 (total h=38, w=20)
    rot_map = {"bottom": 0.0, "left": 90.0, "top": 180.0, "right": -90.0}
    rot_deg = rot_map.get(orientation, 0.0)
    rad = math.radians(rot_deg)
    # Offset from attachment point (0, -19) to center (0, 0) in local frame is (0, +19)
    cx = attach_x - 19.0 * math.sin(rad)
    cy = attach_y + 19.0 * math.cos(rad)
    obb_ang = 0.0 if orientation in ("bottom", "top") else 90.0
    collector.append(
        Obb9Annotation.create(
            "datum",
            cx,
            cy,
            21.0,
            40.0,
            obb_ang,
            text=label,
            view=view,
        )
    )
    # Triangle + stem rotated around (cx, cy), while letter stays upright at box center!
    box_local_y = 10.0
    bcx = cx - box_local_y * math.sin(rad)
    bcy = cy + box_local_y * math.cos(rad)
    return (
        f'<g class="obb-datum">'
        f'<g transform="rotate({rot_deg:.2f} {cx:.2f} {cy:.2f})">'
        f'<polygon points="{cx - 6.0:.2f},{cy - 19.0:.2f} {cx + 6.0:.2f},{cy - 19.0:.2f} {cx:.2f},{cy - 10.0:.2f}" fill="{color}"/>'
        f'<line x1="{cx:.2f}" y1="{cy - 10.0:.2f}" x2="{cx:.2f}" y2="{cy + 1.0:.2f}" stroke="{color}" stroke-width="1.25"/>'
        f'<rect x="{cx - 9.0:.2f}" y="{cy + 1.0:.2f}" width="18.0" height="18.0" fill="{bg_color}" stroke="{color}" stroke-width="1.35"/>'
        f"</g>"
        f'<text x="{bcx:.2f}" y="{bcy + 3.8:.2f}" text-anchor="middle" font-size="11.0" font-weight="700" fill="{color}">{_esc(label)}</text>'
        f"</g>"
    )


def _obb_roughness_symbol(
    cx: float,
    cy: float,
    ra_text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    angle_deg: float = 0.0,
    view: str = "front",
) -> str:
    """Render an ISO 1302 / GB/T 131 surface roughness checkmark symbol (`Ra 0.8`..`Ra 3.2`) at `angle_deg`."""
    w_box, h_box = 56.0, 22.0
    ang = normalize_angle_deg(angle_deg)
    collector.append(
        Obb9Annotation.create(
            "roughness",
            cx,
            cy,
            w_box,
            h_box,
            ang,
            text=ra_text,
            view=view,
        )
    )
    x0 = cx - 0.5 * w_box
    y0 = cy - 0.5 * h_box
    transform = f' transform="rotate({ang:.2f} {cx:.2f} {cy:.2f})"' if abs(ang) > 1e-6 else ""
    return (
        f'<g class="obb-roughness"{transform}>'
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w_box:.2f}" height="{h_box:.2f}" fill="{bg_color}"/>'
        f'<polyline points="{x0 + 3.0:.2f},{y0 + 13.0:.2f} {x0 + 8.5:.2f},{y0 + 20.0:.2f} {x0 + 17.5:.2f},{y0 + 5.5:.2f} {x0 + 53.0:.2f},{y0 + 5.5:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="1.25"/>'
        f'<line x1="{x0 + 4.2:.2f}" y1="{y0 + 13.0:.2f}" x2="{x0 + 13.2:.2f}" y2="{y0 + 13.0:.2f}" stroke="{color}" stroke-width="1.2"/>'
        f'<text x="{x0 + 35.5:.2f}" y="{y0 + 15.8:.2f}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{color}">{_esc(ra_text)}</text>'
        f"</g>"
    )


def _obb_handwritten_revision(
    cx: float,
    cy: float,
    old_val: str,
    new_val: str,
    rng: random.Random,
    bg_color: str,
    collector: list[Obb9Annotation],
) -> str:
    """Render a shopfloor / ECO handwritten redline revision target (struck value + pen-stroke replacement)."""
    ink = rng.choice(["#B91C1C", "#1E40AF"])
    ang = round(rng.uniform(-7.5, 7.5), 2)
    w_box, h_box = 84.0, 28.0
    collector.append(
        Obb9Annotation.create(
            "handwritten_revision",
            cx,
            cy,
            w_box,
            h_box,
            ang,
            text=new_val,
            view="sheet",
        )
    )
    x0 = cx - 0.5 * w_box
    y0 = cy - 0.5 * h_box
    j1 = rng.uniform(-1.2, 1.2)
    j2 = rng.uniform(-1.2, 1.2)
    # Multi-segment freehand cloud/underline + delta + struck printed value + handwritten value
    return (
        f'<g class="obb-handwritten-revision" transform="rotate({ang:.2f} {cx:.2f} {cy:.2f})">'
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w_box:.2f}" height="{h_box:.2f}" fill="{bg_color}"/>'
        f'<text x="{x0 + 18.0:.2f}" y="{cy + 4.0:.2f}" text-anchor="middle" font-size="10.0" font-weight="600" fill="#374151">{_esc(old_val)}</text>'
        f'<line x1="{x0 + 4.0:.2f}" y1="{y0 + 21.0 + j1:.2f}" x2="{x0 + 33.0:.2f}" y2="{y0 + 7.0 + j2:.2f}" stroke="{ink}" stroke-width="1.8"/>'
        f'<line x1="{x0 + 5.0:.2f}" y1="{y0 + 23.5 + j2:.2f}" x2="{x0 + 34.0:.2f}" y2="{y0 + 9.5 + j1:.2f}" stroke="{ink}" stroke-width="1.3"/>'
        f'<polygon points="{x0 + 38.0:.2f},{y0 + 20.0:.2f} {x0 + 46.0:.2f},{y0 + 20.0:.2f} {x0 + 42.0:.2f},{y0 + 12.0:.2f}" fill="none" stroke="{ink}" stroke-width="1.4"/>'
        f'<text x="{x0 + 64.0:.2f}" y="{cy + 3.5:.2f}" text-anchor="middle" font-size="11.2" font-weight="700" fill="{ink}">{_esc(new_val)}</text>'
        f'<polyline points="{x0 + 47.0:.2f},{y0 + 22.5:.2f} {x0 + 58.0:.2f},{y0 + 21.2 + j1:.2f} {x0 + 71.0:.2f},{y0 + 22.8 + j2:.2f} {x0 + 80.0:.2f},{y0 + 21.4:.2f}" '
        f'fill="none" stroke="{ink}" stroke-width="1.5"/>'
        f"</g>"
    )


def _obb_dogleg_fanout_callout(
    tips: list[tuple[float, float]],
    elbow: tuple[float, float],
    shelf_cx: float,
    shelf_cy: float,
    class_name: str,
    callout_text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "top",
) -> str:
    """Render a multi-leader `arrowhead` fan-out + dogleg折线 callout targeting multiple holes in a pattern."""
    clean = _clean_obb_text(callout_text)
    tw, _ = measure_svg_text(clean, 10.0)
    w_box = tw + 4.0
    ex, ey = elbow
    knee_x = shelf_cx - 0.5 * w_box - 5.0 if shelf_cx >= ex else shelf_cx + 0.5 * w_box + 5.0
    shelf_edge_x = shelf_cx - 0.5 * w_box if shelf_cx >= ex else shelf_cx + 0.5 * w_box

    parts: list[str] = [
        f'<polyline points="{ex:.2f},{ey:.2f} {knee_x:.2f},{shelf_cy:.2f} {shelf_edge_x:.2f},{shelf_cy:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="0.95"/>'
    ]
    for tx, ty in tips:
        arr_ang = math.degrees(math.atan2(ty - ey, tx - ex))
        parts.append(
            f'<line x1="{tx:.2f}" y1="{ty:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="{color}" stroke-width="0.9"/>'
        )
        parts.append(_obb_arrow(tx, ty, arr_ang, color, collector, view=view))
    parts.append(
        _obb_text_stamp(
            class_name,
            shelf_cx,
            shelf_cy,
            clean,
            color,
            bg_color,
            collector,
            font_size=10.0,
            angle_deg=0.0,
            view=view,
        )
    )
    return "".join(parts)


def _obb_stacked_gdt_datum_roughness(
    cx: float,
    cy: float,
    symbol_kind: str,
    tol_text: str,
    datums: list[str],
    attached_datum_label: str,
    ra_text: str,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    leader_tip: tuple[float, float] | None = None,
    view: str = "top",
) -> str:
    """Render a tightly stacked Feature Control Frame (`gdt`) + attached `datum` symbol + shelf `roughness` symbol."""
    parts = [
        _obb_gdt_frame(
            cx,
            cy,
            symbol_kind,
            tol_text,
            datums,
            color,
            bg_color,
            collector,
            leader_tip=leader_tip,
            view=view,
        ),
        f'<line x1="{cx - 22.0:.2f}" y1="{cy + 10.0:.2f}" x2="{cx - 22.0:.2f}" y2="{cy + 13.5:.2f}" stroke="{color}" stroke-width="1.2"/>',
        _obb_datum_symbol(
            cx - 22.0,
            cy + 13.5,
            attached_datum_label,
            color,
            bg_color,
            collector,
            orientation="bottom",
            view=view,
        ),
        f'<line x1="{cx - 8.0:.2f}" y1="{cy + 34.0:.2f}" x2="{cx + 48.0:.2f}" y2="{cy + 34.0:.2f}" stroke="{color}" stroke-width="0.95"/>',
        _obb_roughness_symbol(
            cx + 22.0,
            cy + 25.0,
            ra_text,
            color,
            bg_color,
            collector,
            angle_deg=0.0,
            view=view,
        ),
    ]
    return "".join(parts)


def _obb_section_cutting_tag(
    tag_cx: float,
    tag_cy: float,
    label: str,
    arrow_tip: tuple[float, float],
    arrow_dir_deg: float,
    color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
    *,
    view: str = "front",
) -> str:
    """Render a cutting-plane L-bar with directional projection `arrowhead` and alphabetic/numeric `section_tag`."""
    ax, ay = arrow_tip
    rad = math.radians(arrow_dir_deg)
    bx = ax - 14.0 * math.cos(rad)
    by = ay - 14.0 * math.sin(rad)
    return "".join(
        [
            f'<line x1="{bx:.2f}" y1="{by:.2f}" x2="{ax:.2f}" y2="{ay:.2f}" stroke="{color}" stroke-width="1.4"/>',
            f'<line x1="{bx - 5.0 * math.sin(rad):.2f}" y1="{by + 5.0 * math.cos(rad):.2f}" '
            f'x2="{bx + 5.0 * math.sin(rad):.2f}" y2="{by - 5.0 * math.cos(rad):.2f}" stroke="{color}" stroke-width="2.2"/>',
            _obb_arrow(ax, ay, arrow_dir_deg, color, collector, view=view),
            _obb_text_stamp(
                "section_tag",
                tag_cx,
                tag_cy,
                label,
                color,
                bg_color,
                collector,
                font_size=10.0,
                view=view,
                boxed=True,
            ),
        ]
    )


def _obb_crossed_nominal_with_revision(
    nominal_cx: float,
    nominal_cy: float,
    old_val: str,
    new_val: str,
    tol_delta: str,
    rng: random.Random,
    dim_color: str,
    bg_color: str,
    collector: list[Obb9Annotation],
) -> str:
    """Render a crossed-out printed `dimension` nominal paired with an adjacent tilted `handwritten_revision` delta/tolerance."""
    ink = rng.choice(["#B91C1C", "#1E40AF"])
    ang = round(rng.uniform(-6.2, 6.2), 2)

    printed_clean = _clean_obb_text(old_val)
    pw, ph = measure_svg_text(printed_clean, 10.0)
    pw_box = pw + 3.0
    ph_box = ph + 2.0
    collector.append(
        Obb9Annotation.create(
            "dimension",
            nominal_cx,
            nominal_cy,
            pw_box,
            ph_box,
            0.0,
            text=printed_clean,
            view="sheet",
        )
    )
    px0 = nominal_cx - 0.5 * pw_box
    py0 = nominal_cy - 0.5 * ph_box
    s_jit = rng.uniform(-0.8, 0.8)
    printed_struck_svg = (
        f'<g class="obb-dimension-crossed">'
        f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{pw_box:.2f}" height="{ph_box:.2f}" fill="{bg_color}"/>'
        f'<text x="{nominal_cx:.2f}" y="{nominal_cy + 3.4:.2f}" text-anchor="middle" '
        f'font-size="10.0" font-weight="600" fill="{dim_color}">{_esc(printed_clean)}</text>'
        f'<line x1="{px0 + 2.5:.2f}" y1="{py0 + ph_box - 2.5 + s_jit:.2f}" '
        f'x2="{px0 + pw_box - 2.5:.2f}" y2="{py0 + 2.5 - s_jit:.2f}" stroke="{ink}" stroke-width="1.7"/>'
        f'<line x1="{px0 + 3.5:.2f}" y1="{nominal_cy + 1.2:.2f}" '
        f'x2="{px0 + pw_box - 3.5:.2f}" y2="{nominal_cy - 1.2:.2f}" stroke="{ink}" stroke-width="1.2"/>'
        f"</g>"
    )

    rev_text = f"{new_val} {tol_delta}".strip()
    rw_text, _ = measure_svg_text(rev_text, 10.2)
    w_box = max(88.0, rw_text + 22.0)
    h_box = 27.0
    rev_cx = nominal_cx + 0.5 * pw_box + 9.5 + 0.5 * w_box
    rev_cy = nominal_cy - 1.5
    collector.append(
        Obb9Annotation.create(
            "handwritten_revision",
            rev_cx,
            rev_cy,
            w_box,
            h_box,
            ang,
            text=rev_text,
            view="sheet",
        )
    )
    x0 = rev_cx - 0.5 * w_box
    y0 = rev_cy - 0.5 * h_box
    j1 = rng.uniform(-1.1, 1.1)
    j2 = rng.uniform(-1.1, 1.1)
    rev_svg = (
        f'<line x1="{nominal_cx + 0.5 * pw_box + 1.5:.2f}" y1="{nominal_cy:.2f}" '
        f'x2="{x0 - 2.0:.2f}" y2="{rev_cy:.2f}" stroke="{ink}" stroke-width="1.15" stroke-dasharray="3,2"/>'
        f'<g class="obb-handwritten-revision" transform="rotate({ang:.2f} {rev_cx:.2f} {rev_cy:.2f})">'
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w_box:.2f}" height="{h_box:.2f}" fill="{bg_color}"/>'
        f'<polygon points="{x0 + 4.0:.2f},{y0 + 19.5:.2f} {x0 + 12.5:.2f},{y0 + 19.5:.2f} {x0 + 8.25:.2f},{y0 + 10.5:.2f}" '
        f'fill="none" stroke="{ink}" stroke-width="1.4"/>'
        f'<text x="{x0 + 15.5 + 0.5 * (w_box - 19.0):.2f}" y="{rev_cy + 3.4:.2f}" text-anchor="middle" '
        f'font-size="10.2" font-weight="700" fill="{ink}">{_esc(rev_text)}</text>'
        f'<polyline points="{x0 + 5.0:.2f},{y0 + 22.8:.2f} {x0 + 0.36 * w_box:.2f},{y0 + 21.6 + j1:.2f} '
        f'{x0 + 0.72 * w_box:.2f},{y0 + 23.0 + j2:.2f} {x0 + w_box - 4.0:.2f},{y0 + 21.5:.2f}" '
        f'fill="none" stroke="{ink}" stroke-width="1.45"/>'
        f"</g>"
    )
    return printed_struck_svg + rev_svg


def _obb_view_boxes(projection: str) -> dict[str, tuple[float, float, float, float]]:
    if projection == "third_angle":
        return {
            "top": (265.0, 175.0, 320.0, 190.0),
            "front": (265.0, 445.0, 320.0, 190.0),
            "side": (745.0, 380.0, 280.0, 190.0),
        }
    return {
        "front": (265.0, 175.0, 320.0, 190.0),
        "top": (265.0, 445.0, 320.0, 190.0),
        "side": (745.0, 175.0, 280.0, 190.0),
    }


def _render_plate_views_obb(
    spec: PartSpec,
    dims: dict[str, DimensionCallout],
    boxes: dict[str, tuple[float, float, float, float]],
    pal: dict[str, str],
    collector: list[Obb9Annotation],
) -> str:
    p = spec.params
    L, W, T = p["length"], p["width"], p["thickness"]
    px, py = p["pitch_x"], p["pitch_y"]
    hd, cbd = p["hole_d"], p["cbore_d"]
    sw, sl = p["slot_w"], p["slot_l"]

    scale = min(185.0 / L, 102.0 / W)
    out_c, dim_c, ctr_c, hid_c, bg_c = (
        pal["outline_color"],
        pal["dim_color"],
        pal["center_color"],
        pal["hidden_color"],
        pal["bg"],
    )
    elems: list[str] = []

    # Top view
    tcx, tcy, _, _ = boxes["top"]
    rw, rh = L * scale, W * scale
    x0, y0 = tcx - rw / 2.0, tcy - rh / 2.0
    elems.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(f'<line x1="{x0 - 10:.1f}" y1="{tcy:.1f}" x2="{x0 + rw + 10:.1f}" y2="{tcy:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    elems.append(f'<line x1="{tcx:.1f}" y1="{y0 - 10:.1f}" x2="{tcx:.1f}" y2="{y0 + rh + 10:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    sl_px, sw_px = sl * scale, sw * scale
    elems.append(f'<rect x="{tcx - sl_px / 2:.1f}" y="{tcy - sw_px / 2:.1f}" width="{sl_px:.1f}" height="{sw_px:.1f}" rx="{sw_px / 2:.1f}" ry="{sw_px / 2:.1f}" fill="none" stroke="{out_c}" stroke-width="1.6"/>')
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            hx = tcx + sx * px * scale
            hy = tcy + sy * py * scale
            elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(2.5, hd * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.5"/>')
            elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(4.5, cbd * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.1"/>')

    if "D02" in dims:
        elems.append(_obb_dim_v(x0 - 26.0, y0, y0 + rh, x0, dims["D02"].display_text, dim_c, bg_c, collector, balloon_id=dims["D02"].balloon_id, view="top", text_left=True))
    if "D04" in dims:
        elems.append(_obb_dim_h(tcx - px * scale / 2.0, tcx + px * scale / 2.0, y0 - 20.0, y0, dims["D04"].display_text, dim_c, bg_c, collector, balloon_id=dims["D04"].balloon_id, view="top", text_above=True))
    if "D05" in dims:
        elems.append(_obb_dim_v(x0 + rw + 26.0, tcy - py * scale / 2.0, tcy + py * scale / 2.0, x0 + rw, dims["D05"].display_text, dim_c, bg_c, collector, balloon_id=dims["D05"].balloon_id, view="top", text_left=False))

    # Multi-leader dogleg折线 thread callout fanning out to two mounting holes in the pattern
    is_imperial = spec.revision.standard == "asme" or spec.revision.unit == "inch"
    th_label = "4x1/4-20 UNC-2B" if is_imperial else f"4xM{max(5, int(round(hd)))}x1.0-6H"
    hx_bl = tcx - 0.5 * px * scale
    hx_br = tcx + 0.5 * px * scale
    hy_bot = tcy + 0.5 * py * scale
    r_outer = max(4.5, cbd * scale / 2.0)
    elems.append(
        _obb_dogleg_fanout_callout(
            [(hx_bl, hy_bot + r_outer), (hx_br, hy_bot + r_outer)],
            (hx_br + 14.0, y0 + rh + 12.0),
            x0 + rw + 92.0,
            y0 + rh + 24.0,
            "thread",
            th_label,
            dim_c,
            bg_c,
            collector,
            view="top",
        )
    )

    # Stacked GD&T + Datum C + Roughness cluster below center slot
    elems.append(
        _obb_stacked_gdt_datum_roughness(
            tcx - 16.0,
            y0 + rh + 28.0,
            "position",
            "Ø0.05",
            ["A", "B"],
            "C",
            "Ra 1.6",
            dim_c,
            bg_c,
            collector,
            leader_tip=(tcx - 16.0, y0 + rh),
            view="top",
        )
    )
    # Alphabetic cutting-plane tag G-G with projection arrow
    elems.append(
        _obb_section_cutting_tag(
            x0 - 34.0,
            y0 + rh + 28.0,
            "G-G",
            (x0 - 10.0, y0 + rh + 10.0),
            0.0,
            out_c,
            bg_c,
            collector,
            view="top",
        )
    )

    # Front view
    fcx, fcy, _, _ = boxes["front"]
    ft_px = max(28.0, T * scale * 1.5)
    fx0, fy0 = fcx - rw / 2.0, fcy - ft_px / 2.0
    elems.append(f'<rect x="{fx0:.1f}" y="{fy0:.1f}" width="{rw:.1f}" height="{ft_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    for sx in (-0.5, 0.5):
        hx = fcx + sx * px * scale
        elems.append(f'<line x1="{hx - hd * scale / 2:.1f}" y1="{fy0:.1f}" x2="{hx - hd * scale / 2:.1f}" y2="{fy0 + ft_px:.1f}" stroke="{hid_c}" stroke-width="1.0" stroke-dasharray="4,3"/>')
        elems.append(f'<line x1="{hx + hd * scale / 2:.1f}" y1="{fy0:.1f}" x2="{hx + hd * scale / 2:.1f}" y2="{fy0 + ft_px:.1f}" stroke="{hid_c}" stroke-width="1.0" stroke-dasharray="4,3"/>')

    if "D01" in dims:
        elems.append(_obb_dim_h(fx0, fx0 + rw, fy0 - 22.0, fy0, dims["D01"].display_text, dim_c, bg_c, collector, balloon_id=dims["D01"].balloon_id, view="front", text_above=True))
    chamfer_txt = dims["D08"].display_text if "D08" in dims else "(C1.0 TYP)"
    elems.append(_obb_tilted_leader_dim(fx0 + rw, fy0 + 5.0, 26.0, 44.0, chamfer_txt, dim_c, bg_c, collector, view="front"))
    elems.append(_obb_datum_symbol(fcx - 38.0, fy0 + ft_px, "A", out_c, bg_c, collector, orientation="bottom", view="front"))
    elems.append(_obb_roughness_symbol(fcx + 38.0, fy0 + ft_px + 14.0, "Ra 3.2", out_c, bg_c, collector, angle_deg=0.0, view="front"))
    # Numeric cutting-plane tag 15-15 on front left
    elems.append(
        _obb_section_cutting_tag(
            fx0 - 44.0,
            fcy,
            "15-15",
            (fx0 - 10.0, fcy),
            0.0,
            out_c,
            bg_c,
            collector,
            view="front",
        )
    )

    # Side Section G-G / 15-15 view
    scx, scy, _, _ = boxes["side"]
    sw_v = W * scale
    sx0, sy0 = scx - sw_v / 2.0, scy - ft_px / 2.0
    elems.append(f'<rect x="{sx0:.1f}" y="{sy0:.1f}" width="{sw_v:.1f}" height="{ft_px:.1f}" fill="url(#hatch45)" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(_obb_text_stamp("section_tag", scx, sy0 - 34.0, "SECTION G-G", out_c, bg_c, collector, font_size=10.8, view="side"))
    elems.append(_obb_text_stamp("section_tag", scx, sy0 + ft_px + 26.0, "SECTION 15-15", out_c, bg_c, collector, font_size=10.0, view="side", boxed=True))
    if "D03" in dims:
        elems.append(_obb_dim_v(sx0 - 26.0, sy0, sy0 + ft_px, sx0, dims["D03"].display_text, dim_c, bg_c, collector, balloon_id=dims["D03"].balloon_id, view="side", text_left=True))
    elems.append(_obb_datum_symbol(sx0 + sw_v, scy, "B", out_c, bg_c, collector, orientation="right", view="side"))
    elems.append(_obb_roughness_symbol(sx0 + sw_v + 62.0, scy, "Ra 1.6", out_c, bg_c, collector, angle_deg=-90.0, view="side"))
    return "".join(elems)


def _render_flange_views_obb(
    spec: PartSpec,
    dims: dict[str, DimensionCallout],
    boxes: dict[str, tuple[float, float, float, float]],
    pal: dict[str, str],
    collector: list[Obb9Annotation],
) -> str:
    p = spec.params
    bd, boss_d, bore_d, pcd = p["base_d"], p["boss_d"], p["bore_d"], p["pcd"]
    bh, th = p["base_h"], p["total_h"]
    nb = int(p["n_bolts"])
    bolt_d = p["bolt_d"]

    scale = min(144.0 / bd, 130.0 / max(bd, th * 2.4))
    out_c, dim_c, ctr_c, bg_c = pal["outline_color"], pal["dim_color"], pal["center_color"], pal["bg"]
    elems: list[str] = []

    # Front circular view
    fcx, fcy, _, _ = boxes["front"]
    r_base, r_boss, r_bore, r_pcd = bd * scale / 2.0, boss_d * scale / 2.0, bore_d * scale / 2.0, pcd * scale / 2.0
    for rad_c, sw_c in ((r_base, 2.0), (r_boss, 1.7), (r_bore, 1.7)):
        elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{rad_c:.1f}" fill="none" stroke="{out_c}" stroke-width="{sw_c}"/>')
    elems.append(f'<circle cx="{fcx:.1f}" cy="{fcy:.1f}" r="{r_pcd:.1f}" fill="none" stroke="{ctr_c}" stroke-width="0.9" stroke-dasharray="9,3,2,3"/>')
    elems.append(f'<line x1="{fcx - r_base - 12:.1f}" y1="{fcy:.1f}" x2="{fcx + r_base + 12:.1f}" y2="{fcy:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    elems.append(f'<line x1="{fcx:.1f}" y1="{fcy - r_base - 12:.1f}" x2="{fcx:.1f}" y2="{fcy + r_base + 12:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    hole_pts: list[tuple[float, float]] = []
    for i in range(nb):
        ang = 2.0 * math.pi * i / nb + math.pi / 4.0
        hx = fcx + r_pcd * math.cos(ang)
        hy = fcy + r_pcd * math.sin(ang)
        hole_pts.append((hx, hy))
        elems.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{max(3.0, bolt_d * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')

    if "D01" in dims:
        elems.append(_obb_dim_h(fcx - r_base, fcx + r_base, fcy - r_base - 20.0, fcy - r_base, dims["D01"].display_text, dim_c, bg_c, collector, balloon_id=dims["D01"].balloon_id, view="front", text_above=True))
    pcd_txt = dims["D06"].display_text if "D06" in dims else f"PCD Ø{pcd:.1f}"
    elems.append(
        _obb_tilted_leader_dim(
            fcx + r_pcd * math.cos(math.radians(28.0)),
            fcy + r_pcd * math.sin(math.radians(28.0)),
            28.0,
            max(58.0, r_base - r_pcd + 46.0),
            pcd_txt,
            dim_c,
            bg_c,
            collector,
            view="front",
        )
    )
    is_imperial = spec.revision.standard == "asme" or spec.revision.unit == "inch"
    th_label = f"{nb}x1/4-20 UNC-2B" if is_imperial else f"{nb}xM{max(5, int(round(bolt_d)))}-6H EQS"
    # Multi-leader dogleg折线 callout fanning out to two left-side PCD bolt holes
    left_holes = sorted(hole_pts, key=lambda pt: pt[0])[:2]
    elems.append(
        _obb_dogleg_fanout_callout(
            left_holes,
            (fcx - r_base - 14.0, fcy + 12.0),
            fcx - r_base - 64.0,
            fcy + r_base + 18.0,
            "thread",
            th_label,
            dim_c,
            bg_c,
            collector,
            view="front",
        )
    )
    # Numeric cutting-plane tag 15-15 + Alphabetic detail section tag G-G
    elems.append(
        _obb_section_cutting_tag(
            fcx + 18.0,
            fcy + r_base + 24.0,
            "15-15",
            (fcx + 18.0, fcy + r_base + 4.0),
            -90.0,
            out_c,
            bg_c,
            collector,
            view="front",
        )
    )
    elems.append(_obb_text_stamp("section_tag", fcx + r_base + 34.0, fcy - r_base + 4.0, "G-G", out_c, bg_c, collector, font_size=10.0, view="front", boxed=True))

    # Auxiliary Boss & Bore Seating View (`SECTION G-G`) in third orthographic slot (`boxes["top"]`)
    acx, acy, _, _ = boxes["top"]
    elems.append(f'<circle cx="{acx:.1f}" cy="{acy:.1f}" r="{r_boss:.1f}" fill="none" stroke="{out_c}" stroke-width="1.9"/>')
    elems.append(f'<circle cx="{acx:.1f}" cy="{acy:.1f}" r="{r_bore:.1f}" fill="none" stroke="{out_c}" stroke-width="1.7"/>')
    elems.append(_obb_text_stamp("section_tag", acx, acy - r_boss - 34.0, "SECTION G-G (2:1)", out_c, bg_c, collector, font_size=10.2, view="top"))
    if "D04" in dims:
        elems.append(_obb_dim_h(acx - r_boss, acx + r_boss, acy + r_boss + 20.0, acy + r_boss, dims["D04"].display_text, dim_c, bg_c, collector, balloon_id=dims["D04"].balloon_id, view="top", text_above=False))
    # Stacked GD&T + Datum C + Roughness cluster beside auxiliary seating view
    elems.append(
        _obb_stacked_gdt_datum_roughness(
            acx + r_boss + 76.0,
            acy - 22.0,
            "concentricity",
            "Ø0.03",
            ["A", "B"],
            "C",
            "Ra 0.8",
            dim_c,
            bg_c,
            collector,
            leader_tip=(acx + r_boss, acy - 14.0),
            view="top",
        )
    )
    elems.append(_obb_roughness_symbol(acx - r_boss - 42.0, acy, "Ra 0.8", out_c, bg_c, collector, angle_deg=-90.0, view="top"))

    # Full Section 15-15 in Side view slot
    scx, scy, _, _ = boxes["side"]
    h_scale = min(106.0 / th, scale * 1.55)
    bh_px, th_px = bh * h_scale, th * h_scale
    y_bot = scy + th_px / 2.0
    y_top = y_bot - th_px
    y_step = y_bot - bh_px
    for sign in (-1, 1):
        x_in = scx + sign * r_bore
        x_boss = scx + sign * r_boss
        x_out = scx + sign * r_base
        pts = f"{x_in:.1f},{y_bot:.1f} {x_out:.1f},{y_bot:.1f} {x_out:.1f},{y_step:.1f} {x_boss:.1f},{y_step:.1f} {x_boss:.1f},{y_top:.1f} {x_in:.1f},{y_top:.1f}"
        elems.append(f'<polygon points="{pts}" fill="url(#hatch45)" stroke="{out_c}" stroke-width="1.9"/>')
    elems.append(f'<line x1="{scx:.1f}" y1="{y_top - 10:.1f}" x2="{scx:.1f}" y2="{y_bot + 10:.1f}" stroke="{ctr_c}" stroke-width="0.9" stroke-dasharray="10,3,2,3"/>')
    elems.append(_obb_text_stamp("section_tag", scx, y_top - 34.0, "SECTION 15-15", out_c, bg_c, collector, font_size=10.8, view="side"))

    if "D02" in dims:
        elems.append(_obb_dim_v(scx + r_base + 26.0, y_step, y_bot, scx + r_base, dims["D02"].display_text, dim_c, bg_c, collector, balloon_id=dims["D02"].balloon_id, view="side", text_left=False))
    if "D03" in dims:
        elems.append(_obb_dim_v(scx - r_base - 26.0, y_top, y_bot, scx - r_base, dims["D03"].display_text, dim_c, bg_c, collector, balloon_id=dims["D03"].balloon_id, view="side", text_left=True))
    bore_txt = f"Ø{bore_d:.1f}{spec.mating_context.get('bore_fit', 'H7')}"
    b_id = dims["D05"].balloon_id if "D05" in dims else None
    elems.append(_obb_dim_h(scx - r_bore, scx + r_bore, y_bot + 20.0, y_bot, bore_txt, dim_c, bg_c, collector, balloon_id=b_id, view="side", text_above=False))
    elems.append(_obb_datum_symbol(scx - r_base + 2.0, y_bot, "A", out_c, bg_c, collector, orientation="bottom", view="side"))
    elems.append(_obb_datum_symbol(scx + r_boss, y_top + 12.0, "B", out_c, bg_c, collector, orientation="right", view="side"))
    elems.append(_obb_roughness_symbol(scx + r_base + 84.0, y_bot + 24.0, "Ra 1.6", out_c, bg_c, collector, angle_deg=0.0, view="side"))
    return "".join(elems)


def _render_bracket_views_obb(
    spec: PartSpec,
    dims: dict[str, DimensionCallout],
    boxes: dict[str, tuple[float, float, float, float]],
    pal: dict[str, str],
    collector: list[Obb9Annotation],
) -> str:
    p = spec.params
    bl, bw, uh, wt = p["base_l"], p["base_w"], p["upright_h"], p["wall_t"]
    scale = min(175.0 / bl, 108.0 / uh, 102.0 / bw)
    out_c, dim_c, ctr_c, bg_c = pal["outline_color"], pal["dim_color"], pal["center_color"], pal["bg"]
    elems: list[str] = []

    # Front L-profile + gusset rib
    fcx, fcy, _, _ = boxes["front"]
    l_px, h_px, t_px = bl * scale, uh * scale, wt * scale
    x0, y_bot = fcx - l_px / 2.0, fcy + h_px / 2.0
    y_top = y_bot - h_px
    pts = f"{x0:.1f},{y_bot:.1f} {x0 + l_px:.1f},{y_bot:.1f} {x0 + l_px:.1f},{y_bot - t_px:.1f} {x0 + t_px:.1f},{y_bot - t_px:.1f} {x0 + t_px:.1f},{y_top:.1f} {x0:.1f},{y_top:.1f}"
    elems.append(f'<polygon points="{pts}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(f'<line x1="{x0 + t_px:.1f}" y1="{y_top + 10:.1f}" x2="{x0 + l_px - 10:.1f}" y2="{y_bot - t_px:.1f}" stroke="{out_c}" stroke-width="1.6"/>')

    if "D01" in dims:
        elems.append(_obb_dim_h(x0, x0 + l_px, y_bot + 20.0, y_bot, dims["D01"].display_text, dim_c, bg_c, collector, balloon_id=dims["D01"].balloon_id, view="front", text_above=False))
    if "D03" in dims:
        elems.append(_obb_dim_v(x0 - 26.0, y_top, y_bot, x0, dims["D03"].display_text, dim_c, bg_c, collector, balloon_id=dims["D03"].balloon_id, view="front", text_left=True))
    fillet_txt = dims["D06"].display_text if "D06" in dims else f"R{p['fillet_r']:.1f}"
    elems.append(
        _obb_tilted_leader_dim(
            x0 + t_px + 0.46 * (l_px - t_px),
            y_top + 0.48 * h_px,
            -30.0,
            48.0,
            fillet_txt,
            dim_c,
            bg_c,
            collector,
            view="front",
        )
    )
    elems.append(_obb_datum_symbol(x0 + 0.5 * t_px, y_top, "B", out_c, bg_c, collector, orientation="top", view="front"))
    elems.append(_obb_roughness_symbol(x0 + l_px + 42.0, y_bot - 8.0, "Ra 3.2", out_c, bg_c, collector, angle_deg=0.0, view="front"))
    # Numeric cutting-plane tag 15-15 across gusset rib
    elems.append(
        _obb_section_cutting_tag(
            x0 + l_px + 46.0,
            y_top - 16.0,
            "15-15",
            (x0 + l_px + 10.0, y_top - 16.0),
            180.0,
            out_c,
            bg_c,
            collector,
            view="front",
        )
    )

    # Top view
    tcx, tcy, _, _ = boxes["top"]
    w_px = bw * scale
    tx0, ty0 = tcx - l_px / 2.0, tcy - w_px / 2.0
    elems.append(f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{l_px:.1f}" height="{w_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    elems.append(f'<line x1="{tx0 + t_px:.1f}" y1="{ty0:.1f}" x2="{tx0 + t_px:.1f}" y2="{ty0 + w_px:.1f}" stroke="{out_c}" stroke-width="1.5"/>')
    rt_px = max(6.0, p["rib_t"] * scale)
    elems.append(f'<rect x="{tx0 + t_px:.1f}" y="{tcy - rt_px / 2:.1f}" width="{l_px - t_px - 10:.1f}" height="{rt_px:.1f}" fill="none" stroke="{out_c}" stroke-width="1.3"/>')
    hole_r = max(3.5, p["base_hole_d"] * scale / 2.0)
    hole_x = tx0 + l_px * 0.68
    hole_y1 = tcy - 0.28 * w_px
    hole_y2 = tcy + 0.28 * w_px
    for hy in (hole_y1, hole_y2):
        elems.append(f'<circle cx="{hole_x:.1f}" cy="{hy:.1f}" r="{hole_r:.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')

    if "D02" in dims:
        elems.append(_obb_dim_v(tx0 - 26.0, ty0, ty0 + w_px, tx0, dims["D02"].display_text, dim_c, bg_c, collector, balloon_id=dims["D02"].balloon_id, view="top", text_left=True))
    is_imperial = spec.revision.standard == "asme" or spec.revision.unit == "inch"
    th_label = "2x1/4-20 UNC-2B" if is_imperial else f"2xM{max(5, int(round(p['base_hole_d'])))}x1.0-6H"
    # Multi-leader dogleg折线 thread callout fanning out to both mounting holes
    elems.append(
        _obb_dogleg_fanout_callout(
            [(hole_x + hole_r, hole_y1), (hole_x + hole_r, hole_y2)],
            (tx0 + l_px + 18.0, tcy - 4.0),
            tx0 + l_px + 84.0,
            ty0 - 12.0,
            "thread",
            th_label,
            dim_c,
            bg_c,
            collector,
            view="top",
        )
    )
    # Stacked GD&T + Datum C + Roughness cluster below base edge
    elems.append(
        _obb_stacked_gdt_datum_roughness(
            tcx + 24.0,
            ty0 + w_px + 26.0,
            "position",
            "Ø0.08",
            ["A", "B", "C"],
            "C",
            "Ra 1.6",
            dim_c,
            bg_c,
            collector,
            leader_tip=(tcx + 24.0, ty0 + w_px),
            view="top",
        )
    )
    # Alphabetic cutting-plane tag G-G
    elems.append(
        _obb_section_cutting_tag(
            tx0 - 34.0,
            ty0 + w_px + 26.0,
            "G-G",
            (tx0 - 10.0, ty0 + w_px + 8.0),
            0.0,
            out_c,
            bg_c,
            collector,
            view="top",
        )
    )

    # Side view (YZ upright face / Section G-G & 15-15)
    scx, scy, _, _ = boxes["side"]
    sx0, sy0 = scx - w_px / 2.0, scy - h_px / 2.0
    elems.append(f'<rect x="{sx0:.1f}" y="{sy0:.1f}" width="{w_px:.1f}" height="{h_px:.1f}" fill="none" stroke="{out_c}" stroke-width="2.0"/>')
    for sx in (-0.28, 0.28):
        elems.append(f'<circle cx="{scx + sx * w_px:.1f}" cy="{sy0 + h_px * 0.38:.1f}" r="{max(3.5, p["side_hole_d"] * scale / 2):.1f}" fill="none" stroke="{out_c}" stroke-width="1.4"/>')
    elems.append(f'<line x1="{scx:.1f}" y1="{sy0 - 10:.1f}" x2="{scx:.1f}" y2="{sy0 + h_px + 10:.1f}" stroke="{ctr_c}" stroke-width="0.8" stroke-dasharray="10,3,2,3"/>')
    elems.append(_obb_text_stamp("section_tag", scx, sy0 - 32.0, "SECTION G-G", out_c, bg_c, collector, font_size=10.8, view="side"))
    elems.append(_obb_text_stamp("section_tag", scx, sy0 + h_px + 66.0, "SECTION 15-15", out_c, bg_c, collector, font_size=10.0, view="side", boxed=True))

    side_txt = f"2xØ{p['side_hole_d']:.1f}"
    b_side = dims["D08"].balloon_id if "D08" in dims else None
    elems.append(_obb_dim_h(scx - 0.28 * w_px, scx + 0.28 * w_px, sy0 + h_px + 20.0, sy0 + h_px, side_txt, dim_c, bg_c, collector, balloon_id=b_side, view="side", text_above=False))
    elems.append(_obb_datum_symbol(sx0 + w_px, scy, "A", out_c, bg_c, collector, orientation="right", view="side"))
    elems.append(_obb_roughness_symbol(sx0 - 26.0, scy, "Ra 1.6", out_c, bg_c, collector, angle_deg=-90.0, view="side"))
    return "".join(elems)


def render_drawing_svg_with_obb(
    spec: PartSpec,
    visible_dimensions: list[DimensionCallout],
    visible_notes: list[str],
    palette: dict[str, str],
    *,
    language: str = "zh",
    include_revisions: bool = False,
    seed: int = 0,
) -> tuple[str, list[Obb9Annotation]]:
    """Render a standards-compliant 2D engineering drawing SVG together with exact 9-class OBB vector truth.

    Does NOT alter `render_drawing_svg(...)`, preserving 100% backward compatibility on existing benchmarks.
    """
    W_SVG, H_SVG = 1040, 680
    rev = spec.revision
    boxes = _obb_view_boxes(rev.projection)
    dim_map = {d.dim_id: d for d in visible_dimensions}
    collector: list[Obb9Annotation] = []

    if spec.part_family == "mounting_plate":
        views_svg = _render_plate_views_obb(spec, dim_map, boxes, palette, collector)
    elif spec.part_family == "bossed_flange":
        views_svg = _render_flange_views_obb(spec, dim_map, boxes, palette, collector)
    else:
        views_svg = _render_bracket_views_obb(spec, dim_map, boxes, palette, collector)

    notes_y0 = 64 if rev.projection == "third_angle" else 385
    notes_header = "技术要求 / GENERAL NOTES:" if language == "zh" else "GENERAL NOTES:"
    note_lines = [
        f'<text x="580" y="{notes_y0}" font-size="11" font-weight="700" fill="{palette["outline_color"]}">{_esc(notes_header)}</text>'
    ]
    for i, note in enumerate(visible_notes, start=1):
        note_lines.append(
            f'<text x="580" y="{notes_y0 + 18 + (i - 1) * 16}" font-size="10" fill="{palette["outline_color"]}">{i}. {_esc(note)}</text>'
        )

    revision_svg = ""
    if include_revisions:
        rng = random.Random(f"{spec.part_id}::{rev.revision}::{seed}")
        primary_nom = visible_dimensions[0].nominal if visible_dimensions else 80.0
        old_s = f"{primary_nom:.1f} +-0.10"
        delta = rng.choice([-1.5, -0.5, 0.5, 1.5, 2.0])
        new_s = f"{max(2.0, primary_nom + delta):.1f}"
        tol_delta = rng.choice(["+0.05/-0.02", "+-0.03", "H7"])
        revision_svg = _obb_crossed_nominal_with_revision(
            418.0,
            614.0,
            old_s,
            new_s,
            tol_delta,
            rng,
            palette["dim_color"],
            palette["bg"],
            collector,
        )

    proj_lbl = (
        ("第一角投影 (1st Angle)" if rev.projection == "first_angle" else "第三角投影 (3rd Angle)")
        if language == "zh"
        else ("1ST ANGLE PROJ" if rev.projection == "first_angle" else "3RD ANGLE PROJ")
    )
    std_lbl = f"{rev.standard.upper()} | {rev.general_tol_standard.upper()} | UNIT: {rev.unit}"
    title_block = (
        f'<g class="title-block">'
        f'<rect x="570" y="530" width="450" height="130" fill="#FFFFFF" stroke="{palette["outline_color"]}" stroke-width="1.8"/>'
        f'<line x1="570" y1="564" x2="1020" y2="564" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="570" y1="598" x2="1020" y2="598" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="570" y1="630" x2="1020" y2="630" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<line x1="795" y1="564" x2="795" y2="660" stroke="{palette["outline_color"]}" stroke-width="1.0"/>'
        f'<text x="582" y="552" font-size="13" font-weight="700" fill="{palette["outline_color"]}">PART: {_esc(spec.part_id)} ({_esc(spec.part_family)})</text>'
        f'<text x="1008" y="552" text-anchor="end" font-size="12" font-weight="700" fill="{palette["dim_color"]}">{_esc(rev.revision)}</text>'
        f'<text x="582" y="585" font-size="10.5" fill="{palette["outline_color"]}">MAT: {_esc(rev.material)}</text>'
        f'<text x="807" y="585" font-size="10.5" fill="{palette["outline_color"]}">{_esc(proj_lbl)}</text>'
        f'<text x="582" y="618" font-size="10" fill="{palette["outline_color"]}">STD: {_esc(std_lbl)}</text>'
        f'<text x="807" y="618" font-size="10" fill="{palette["outline_color"]}">SCALE 1:1 · SYNTHETIC</text>'
        f'<text x="582" y="649" font-size="9.5" fill="#6B7280">DatumEnv Synthetic Drawing — Evaluation &amp; Training Only</text>'
        f"</g>"
    )

    svg_doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_SVG}" height="{H_SVG}" viewBox="0 0 {W_SVG} {H_SVG}" '
        f'style="font-family:{_esc(palette["font_family"])};background:{_esc(palette["bg"])}">'
        f"<defs>"
        f'<pattern id="hatch45" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="{palette["hatch_color"]}" stroke-width="1.0"/>'
        f"</pattern>"
        f"</defs>"
        f'<rect x="14" y="14" width="{W_SVG - 28}" height="{H_SVG - 28}" fill="none" stroke="{palette["outline_color"]}" stroke-width="2.2"/>'
        f'<rect x="20" y="20" width="{W_SVG - 40}" height="{H_SVG - 40}" fill="none" stroke="{palette["outline_color"]}" stroke-width="0.9"/>'
        f"{views_svg}"
        f'{"".join(note_lines)}'
        f"{revision_svg}"
        f"{title_block}"
        f"</svg>"
    )
    return svg_doc, collector
