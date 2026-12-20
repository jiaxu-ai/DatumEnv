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
from datumenv.worlds.engineering.obb9 import OBB9_CLASSES
from datumenv.worlds.engineering.rasterizer import rasterize_drawing_png_with_obb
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

