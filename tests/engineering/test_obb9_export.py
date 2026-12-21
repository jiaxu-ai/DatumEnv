"""Tests for native pixel-exact 9-class OBB (`datumenv.obb9_export.v1`) vector-to-PNG export."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from datumenv.app.pipeline import audit_batch, build_batch
from datumenv.cli import main as cli_main
from datumenv.contracts.pack import PackRegistry
from datumenv.synth.exporter import export_synthetic_dataset
from datumenv.worlds.engineering.artifacts import load_drawing_styles
from datumenv.worlds.engineering.families import FAMILIES
from datumenv.worlds.engineering.obb9 import (
    Homography3x3,
    OBB9_CLASSES,
    Obb9Annotation,
    apply_homography_pt,
    homography_matmul,
    invert_homography,
    obb_corners,
    obb_corners_raw,
    polygon_iou_convex,
    project_obb_annotations_to_png,
    transform_obb_through_homography,
)
from datumenv.worlds.engineering.rasterizer import (
    CAPTURE_PRESETS,
    build_capture_homography,
    rasterize_drawing_png_with_obb,
)
from datumenv.worlds.engineering.svg_drawing import (
    render_drawing_svg,
    render_drawing_svg_with_obb,
)
from datumenv_core import CANARY_STRING


def _polygon_area_signed(pts: list[list[float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _polygons_disjoint_sat(poly_a: list[list[float]], poly_b: list[list[float]], tol: float = 0.5) -> bool:
    """Separating Axis Theorem check confirming two convex quads do not overlap beyond `tol` px."""
    for poly in (poly_a, poly_b):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            nx, ny = -(y2 - y1), (x2 - x1)
            norm = math.hypot(nx, ny)
            if norm <= 1e-9:
                continue
            nx /= norm
            ny /= norm
            proj_a = [px * nx + py * ny for px, py in poly_a]
            proj_b = [px * nx + py * ny for px, py in poly_b]
            if max(proj_a) <= min(proj_b) + tol or max(proj_b) <= min(proj_a) + tol:
                return True
    return False


def _count_ink_pixels_in_obb(gray_arr: np.ndarray, corners_px: list[list[float]], threshold: int = 215) -> int:
    h, w = gray_arr.shape
    xs = [p[0] for p in corners_px]
    ys = [p[1] for p in corners_px]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(w, int(math.ceil(max(xs))) + 1)
    y1 = min(h, int(math.ceil(max(ys))) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0
    mask_img = Image.new("L", (x1 - x0, y1 - y0), 0)
    mdraw = ImageDraw.Draw(mask_img)
    mdraw.polygon([(px - x0, py - y0) for px, py in corners_px], fill=1)
    mask = np.asarray(mask_img, dtype=bool)
    crop = gray_arr[y0:y1, x0:x1]
    return int(np.count_nonzero(mask & (crop < threshold)))


def test_zero_regression_on_existing_a1_a2_a3_benchmark_digests(tmp_path: Path) -> None:
    """Guarantee existing A1/A2/A3 payload, seed, judge, and structured export digests are 100% unchanged."""
    expected = {
        "a1_precheck": {
            "judge_sha": "341a66bfdc63dfa1",
            "sa9": "dc38ca00f0eca194",
            "payloads_sha256": "2be6938a76ae753e768fad7fb46720ea4a114a5d01b17270d620cb153572aeb0",
        },
        "a2_revdiff_dfm": {
            "judge_sha": "4fdb3497ea869043",
            "sa9": "b2115d2ac687d8f5",
            "payloads_sha256": "78b56a7de364598cc9f3f647bd3223124d261e92eacff00f95c3db4cb78ae4d4",
        },
        "a3_cad_process": {
            "judge_sha": "2ceea94e914686ab",
            "sa9": "b2490ae077159dd0",
            "payloads_sha256": "afe363a35c77d0f2513d28ad12579b0bc8af1cf8c4648037d43f3c3558d2e9f7",
        },
    }
    pr = PackRegistry()
    for pack, gold in expected.items():
        bdir = tmp_path / pack
        meta = build_batch(bdir, pack_name=pack, n=12, seed=20261209, language="zh")
        assert meta["seed_sha256"] == "b42c7ac2fcf94013c1799243015df7925577950772df9fc41b3e477b5ce9c474"
        assert pr.judge_sha(pack) == gold["judge_sha"]
        aud = audit_batch(bdir, run_surface_gbm=False)
        assert aud["passed"] is True
        assert aud["gates"]["SA-9_repro"]["payloads_sha16"] == gold["sa9"]
        actual_p_sha = hashlib.sha256((bdir / "payloads.jsonl").read_bytes()).hexdigest()
        assert actual_p_sha == gold["payloads_sha256"]

    # Also verify A1 structured_full.jsonl matches historical lock digest byte-for-byte
    sdir = tmp_path / "a1_synth_legacy"
    export_synthetic_dataset(tmp_path / "a1_precheck", sdir)
    s_sha = hashlib.sha256((sdir / "structured_full.jsonl").read_bytes()).hexdigest()
    assert s_sha == "66206cf92655e46f5e8e861638ef0017619416011c5768e3c457adafdd786dc3"


def test_obb9_taxonomy_and_clean_vs_revision_modes_across_all_families() -> None:
    assert OBB9_CLASSES == (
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
    palette = dict(load_drawing_styles()["styles"]["nx_classic"])

    for idx, (fam, builder) in enumerate(FAMILIES.items()):
        for proj in ("first_angle", "third_angle"):
            std = "asme" if proj == "third_angle" else "gb_t"
            spec = builder(
                random.Random(300 + idx),
                part_id=f"SYN-{fam[:3].upper()}-{idx}",
                standard=std,  # type: ignore[arg-type]
                projection=proj,  # type: ignore[arg-type]
            )
            legacy_svg = render_drawing_svg(spec, spec.dimensions, ["Deburr all sharp edges"], palette, language="en")
            clean_svg, clean_anns = render_drawing_svg_with_obb(
                spec,
                spec.dimensions,
                ["Deburr all sharp edges"],
                palette,
                language="en",
                include_revisions=False,
                seed=idx,
            )
            rev_svg, rev_anns = render_drawing_svg_with_obb(
                spec,
                spec.dimensions,
                ["Deburr all sharp edges"],
                palette,
                language="en",
                include_revisions=True,
                seed=idx,
            )
            assert legacy_svg.startswith("<svg") and clean_svg.startswith("<svg") and rev_svg.startswith("<svg")

            clean_classes = {a.class_name for a in clean_anns}
            assert clean_classes == set(OBB9_CLASSES[:8])
            assert "handwritten_revision" not in clean_classes

            rev_classes = {a.class_name for a in rev_anns}
            assert rev_classes == set(OBB9_CLASSES)

            # Rasterize with scan noise and check pixel bounds, rectangle geometry, non-overlap, and real ink!
            import io

            png_bytes, iw, ih, boxes = rasterize_drawing_png_with_obb(
                rev_svg,
                rev_anns,
                scan_noise="medium",
                seed=500 + idx,
            )
            gray = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"))
            assert gray.shape == (ih, iw)

            for i, b in enumerate(boxes):
                pts = b["corners_px"]
                assert len(pts) == 4
                for px, py in pts:
                    assert 0.0 < px < iw and 0.0 < py < ih, f"Out-of-bounds {fam}/{proj} {b}"
                area = _polygon_area_signed(pts)
                assert area > 20.0, f"Degenerate area {area} on {b}"
                e0 = np.array(pts[1]) - np.array(pts[0])
                e1 = np.array(pts[2]) - np.array(pts[1])
                e2 = np.array(pts[3]) - np.array(pts[2])
                assert np.allclose(e0, -e2, atol=1e-2)
                assert abs(float(e0 @ e1)) <= 1e-2 * float(np.linalg.norm(e0) * np.linalg.norm(e1))

                ink = _count_ink_pixels_in_obb(gray, pts)
                assert ink >= 10, f"Insufficient ink ({ink} px) inside {fam}/{proj} {b['class_name']} {b}"

                for other in boxes[i + 1 :]:
                    assert _polygons_disjoint_sat(pts, other["corners_px"]), (
                        f"Overlapping OBBs on {fam}/{proj}: {b['class_name']}({b['text']}) vs "
                        f"{other['class_name']}({other['text']})"
                    )


def test_cli_export_synth_obb9_multi_family_end_to_end(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch_a1"
    synth_dir = tmp_path / "synth_obb9"
    assert cli_main(["build", "--pack", "a1_precheck", "--n", "12", "--seed", "20261220", "--out", str(batch_dir)]) == 0
    assert cli_main(["audit", "--no-gbm", str(batch_dir)]) == 0
    assert (
        cli_main(
            [
                "export-synth",
                str(batch_dir),
                "--out",
                str(synth_dir),
                "--export-obb9",
                "--scan-noise",
                "low",
            ]
        )
        == 0
    )

    obb_manifest_path = synth_dir / "obb9_manifest.json"
    ann_path = synth_dir / "obb9_annotations.jsonl"
    assert obb_manifest_path.is_file()
    assert ann_path.is_file()

    obb_manifest = json.loads(obb_manifest_path.read_text(encoding="utf-8"))
    assert obb_manifest["schema"] == "datumenv.obb9_export.v1"
    assert obb_manifest["_canary"] == CANARY_STRING
    assert obb_manifest["canary"] == CANARY_STRING
    assert tuple(obb_manifest["classes"]) == OBB9_CLASSES
    assert obb_manifest["n_cases"] == 12
    assert obb_manifest["n_images"] == 12
    assert obb_manifest["annotations_sha256"] == hashlib.sha256(ann_path.read_bytes()).hexdigest()
    assert obb_manifest["structured_sha256"] == hashlib.sha256((synth_dir / "structured_full.jsonl").read_bytes()).hexdigest()

    for cls_name in OBB9_CLASSES:
        assert obb_manifest["class_counts"][cls_name] >= 12, f"Expected positive count for {cls_name}"

    rows = [json.loads(line) for line in ann_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 12
    families_seen = set()
    for row in rows:
        assert row["_canary"] == CANARY_STRING
        families_seen.add(row["family"])
        img_file = synth_dir / row["image_path"]
        lbl_file = synth_dir / row["label_path"]
        assert img_file.is_file() and lbl_file.is_file()
        assert hashlib.sha256(img_file.read_bytes()).hexdigest() == row["image_sha256"]

        with Image.open(img_file) as im:
            assert im.size == (row["width"], row["height"])
            gray = np.asarray(im.convert("L"))

        yolo_lines = lbl_file.read_text(encoding="ascii").splitlines()
        assert len(yolo_lines) == len(row["boxes"])
        for line, box in zip(yolo_lines, row["boxes"], strict=True):
            parts = line.split()
            assert len(parts) == 9
            cid = int(parts[0])
            assert cid == box["class_id"]
            assert OBB9_CLASSES[cid] == box["class_name"]
            coords = [float(v) for v in parts[1:]]
            assert all(0.0 < v < 1.0 for v in coords)
            assert _count_ink_pixels_in_obb(gray, box["corners_px"]) >= 10
        for idx_a, box_a in enumerate(row["boxes"]):
            for box_b in row["boxes"][idx_a + 1 :]:
                assert polygon_iou_convex(box_a["corners_px"], box_b["corners_px"]) == 0.0

    assert families_seen == {"mounting_plate", "bossed_flange", "ribbed_bracket"}


def test_a2_dual_revision_and_no_handwritten_flag(tmp_path: Path) -> None:
    """Verify Pack A2 exports Rev A (clean) + Rev B (redlined), and --no-handwritten-revisions suppresses redlines."""
    batch_a2 = tmp_path / "batch_a2"
    synth_rev = tmp_path / "synth_a2_rev"
    synth_clean = tmp_path / "synth_a2_clean"
    assert cli_main(["build", "--pack", "a2_revdiff_dfm", "--n", "6", "--seed", "20261220", "--lang", "en", "--out", str(batch_a2)]) == 0
    assert cli_main(["audit", "--no-gbm", str(batch_a2)]) == 0

    assert cli_main(["export-synth", str(batch_a2), "--out", str(synth_rev), "--export-obb9"]) == 0
    m_rev = json.loads((synth_rev / "obb9_manifest.json").read_text(encoding="utf-8"))
    assert m_rev["n_cases"] == 6
    assert m_rev["n_images"] == 12  # Rev A + Rev B per case
    assert m_rev["class_counts"]["handwritten_revision"] == 6  # Only Rev B sheets carry ECO redlines

    assert (
        cli_main(
            [
                "export-synth",
                str(batch_a2),
                "--out",
                str(synth_clean),
                "--export-obb9",
                "--no-handwritten-revisions",
            ]
        )
        == 0
    )
    m_clean = json.loads((synth_clean / "obb9_manifest.json").read_text(encoding="utf-8"))
    assert m_clean["n_images"] == 12
    assert m_clean["include_handwritten_revisions"] is False
    assert m_clean["class_counts"]["handwritten_revision"] == 0
    for cls_name in OBB9_CLASSES[:8]:
        assert m_clean["class_counts"][cls_name] > 0


def test_homography_obb_corner_invariance_subpixel_and_bounds_clamping() -> None:
    """Verify affine/perspective homography OBB corner projection accuracy (< 1e-3 px) and canonical rbox parity."""
    iw, ih = 1560, 1020

    # 1. Exact similarity homography (scale + rotation + translation): warped corners are an exact rectangle
    theta = math.radians(17.35)
    s = 0.94
    c, sn = math.cos(theta) * s, math.sin(theta) * s
    cx0, cy0 = iw / 2.0, ih / 2.0
    h_sim: Homography3x3 = (
        (c, -sn, cx0 - c * cx0 + sn * cy0 + 11.25),
        (sn, c, cy0 - sn * cx0 - c * cy0 - 6.75),
        (0.0, 0.0, 1.0),
    )
    h_inv = invert_homography(h_sim)
    ident = homography_matmul(h_sim, h_inv)
    for r in range(3):
        for col in range(3):
            target = 1.0 if r == col else 0.0
            assert abs(ident[r][col] - target) < 1e-11

    sample_anns = [
        Obb9Annotation.create("dimension", 320.0, 210.0, 68.0, 16.0, 0.0, text="80.0 +-0.05"),
        Obb9Annotation.create("dimension", 180.0, 420.0, 62.0, 15.0, -90.0, text="60.0"),
        Obb9Annotation.create("arrowhead", 410.0, 315.0, 10.8, 6.6, -132.5, text=""),
        Obb9Annotation.create("handwritten_revision", 495.0, 610.0, 92.0, 27.0, -5.8, text="81.5 +0.05/-0.02"),
    ]
    projected_sim = project_obb_annotations_to_png(
        sample_anns,
        svg_width=1040.0,
        svg_height=680.0,
        png_width=iw,
        png_height=ih,
        homography=h_sim,
    )
    scale_svg = 1.5
    for ann, box in zip(sample_anns, projected_sim, strict=True):
        expected_pts = [
            apply_homography_pt(h_sim, vx * scale_svg, vy * scale_svg)
            for vx, vy in obb_corners_raw(ann.cx, ann.cy, ann.w, ann.h, ann.angle_deg)
        ]
        for (px, py), (ex, ey) in zip(box["corners_px"], expected_pts, strict=True):
            err = math.hypot(px - ex, py - ey)
            assert err < 1e-3, f"Corner projection error {err} >= 1e-3 px for {ann}"
        assert polygon_iou_convex(box["corners_px"], expected_pts) > 0.99999

        rb = box["rbox"]
        reconstructed = obb_corners(rb["cx"], rb["cy"], rb["w"], rb["h"], math.degrees(rb["angle_rad"]))
        for (px, py), (rx, ry) in zip(box["corners_px"], reconstructed, strict=True):
            assert math.hypot(px - rx, py - ry) < 1e-3

    # 2. Perspective homography (`shop_floor_photo`): verify exact quad projection (< 1e-3 px) and min-area OBB fit
    h_persp = build_capture_homography(iw, ih, capture_preset="shop_floor_photo", seed=20261221)
    projected_persp = project_obb_annotations_to_png(
        sample_anns,
        svg_width=1040.0,
        svg_height=680.0,
        png_width=iw,
        png_height=ih,
        homography=h_persp,
    )
    for ann, box in zip(sample_anns, projected_persp, strict=True):
        expected_quad = [
            apply_homography_pt(h_persp, vx * scale_svg, vy * scale_svg)
            for vx, vy in obb_corners_raw(ann.cx, ann.cy, ann.w, ann.h, ann.angle_deg)
        ]
        for (wx, wy), (ex, ey) in zip(box["warped_quad_px"], expected_quad, strict=True):
            assert math.hypot(wx - ex, wy - ey) < 1e-3
        assert polygon_iou_convex(box["corners_px"], expected_quad) > 0.97
        rb = box["rbox"]
        reconstructed = obb_corners(rb["cx"], rb["cy"], rb["w"], rb["h"], math.degrees(rb["angle_rad"]))
        for (px, py), (rx, ry) in zip(box["corners_px"], reconstructed, strict=True):
            assert math.hypot(px - rx, py - ry) < 1e-3

    # 3. Extreme shift clamping keeps all 4 OBB corners strictly inside image bounds
    h_shift: Homography3x3 = ((1.0, 0.0, -350.0), (0.0, 1.0, -240.0), (0.0, 0.0, 1.0))
    clamped_box = transform_obb_through_homography(
        [[10.0, 10.0], [90.0, 10.0], [90.0, 40.0], [10.0, 40.0]],
        h_shift,
        png_width=iw,
        png_height=ih,
        clamp_bounds=True,
    )
    assert clamped_box["clamped"] is True
    for px, py in clamped_box["corners_px"]:
        assert 0.0 < px < iw and 0.0 < py < ih


def test_shop_floor_capture_presets_determinism_and_hard_case_callouts(tmp_path: Path) -> None:
    """Verify capture presets (`clean`, `office_scan`, `shop_floor_photo`, `mixed`), hard cases, and seed determinism."""
    palette = dict(load_drawing_styles()["styles"]["nx_classic"])
    for idx, (fam, builder) in enumerate(FAMILIES.items()):
        spec = builder(random.Random(700 + idx), part_id=f"SYN-HC-{idx}", standard="gb_t", projection="first_angle")
        svg_doc, anns = render_drawing_svg_with_obb(
            spec,
            spec.dimensions,
            ["Break all sharp edges 0.2 max"],
            palette,
            language="zh",
            include_revisions=True,
            seed=90 + idx,
        )

        # Hard-case verification:
        # 1) Both alphabetic (G-G) and numeric (15-15) section_tag pairs
        sec_texts = {a.text for a in anns if a.class_name == "section_tag"}
        assert any("G-G" in t for t in sec_texts), f"Missing alphabetic G-G section_tag on {fam}: {sec_texts}"
        assert any("15-15" in t for t in sec_texts), f"Missing numeric 15-15 section_tag on {fam}: {sec_texts}"

        # 2) Multi-leader dogleg折线 `<polyline>` + non-axis-aligned fan-out arrowheads
        assert 'class="obb-dimension-crossed"' in svg_doc
        assert "<polyline" in svg_doc
        tilted_arrows = [
            a for a in anns if a.class_name == "arrowhead" and (abs(a.angle_deg) % 90.0) > 5.0
        ]
        assert len(tilted_arrows) >= 3, f"Expected multi-leader tilted fan-out arrowheads on {fam}"

        # 3) Crossed-out printed nominal adjacent to handwritten_revision delta/tolerance
        rev_ann = next(a for a in anns if a.class_name == "handwritten_revision")
        assert any(tok in rev_ann.text for tok in ("+0.05/-0.02", "+-0.03", "H7"))
        adj_dims = [
            a for a in anns if a.class_name == "dimension" and math.hypot(a.cx - rev_ann.cx, a.cy - rev_ann.cy) < 120.0
        ]
        assert len(adj_dims) >= 1

        # 4) Stacked GD&T + Datum + Roughness cluster within compact 55-unit radius
        gdt_anns = [a for a in anns if a.class_name == "gdt"]
        datum_anns = [a for a in anns if a.class_name == "datum"]
        rough_anns = [a for a in anns if a.class_name == "roughness"]
        assert any(
            any(math.hypot(g.cx - d.cx, g.cy - d.cy) < 48.0 for d in datum_anns)
            and any(math.hypot(g.cx - r.cx, g.cy - r.cy) < 48.0 for r in rough_anns)
            for g in gdt_anns
        ), f"Expected stacked gdt+datum+roughness cluster on {fam}"

        # 5) Rasterize across all physical capture presets and verify ink inside warped OBBs + seed determinism
        import io

        preset_hashes: dict[str, str] = {}
        for preset in CAPTURE_PRESETS:
            b1, iw, ih, boxes1 = rasterize_drawing_png_with_obb(
                svg_doc,
                anns,
                capture_preset=preset,
                seed=1234 + idx,
            )
            b2, _, _, boxes2 = rasterize_drawing_png_with_obb(
                svg_doc,
                anns,
                capture_preset=preset,
                seed=1234 + idx,
            )
            assert b1 == b2 and boxes1 == boxes2, f"Non-deterministic output for preset={preset}"
            preset_hashes[preset] = hashlib.sha256(b1).hexdigest()

            gray = np.asarray(Image.open(io.BytesIO(b1)).convert("L"))
            for box in boxes1:
                assert box["clamped"] is False
                assert _count_ink_pixels_in_obb(gray, box["corners_px"], threshold=195) >= 8

        assert len(set(preset_hashes.values())) == len(CAPTURE_PRESETS)

    # CLI mixed capture preset end-to-end check
    batch_dir = tmp_path / "batch_mixed"
    out_dir = tmp_path / "synth_mixed"
    assert cli_main(["build", "--pack", "a1_precheck", "--n", "10", "--seed", "20261221", "--out", str(batch_dir)]) == 0
    assert cli_main(["audit", "--no-gbm", str(batch_dir)]) == 0
    assert (
        cli_main(
            [
                "export-synth",
                str(batch_dir),
                "--out",
                str(out_dir),
                "--export-obb9",
                "--capture-preset",
                "mixed",
            ]
        )
        == 0
    )
    manifest = json.loads((out_dir / "obb9_manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_preset"] == "mixed"
    assert manifest["capture_preset_counts"] == {
        "clean": 2,
        "office_scan": 4,
        "shop_floor_photo": 4,
    }


