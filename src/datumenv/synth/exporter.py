"""Dual-flywheel synthetic data exporter (`datumenv export-synth`).

Exports audited DatumEnv batches into ready-to-train / commercial formats:
1. `vlm_sft.jsonl`: Multimodal VLM SFT records aligned with MechVQA taxonomy
   (`Recognition` / `Reasoning` / `Judging`), referencing clean SVG + optional PNG drawings.
2. `structured_full.jsonl`: Full aligned engineering truth (`facts + ControlledRevision + DFM + PartIR + ProcessCard`).
3. `rlvr_tasks.jsonl`: Verifiable RL task tuples (`solver_payload + verifier_ref + gold`) ready for OpenEnv/veRL.
4. Optional `--export-obb9` (`datumenv.obb9_export.v1`): Pixel-exact 9-class rotated bounding box
   (`obb9`) PNG drawings (`images/*.png`), normalized YOLO-OBB labels (`obb9_labels/*.txt`),
   `obb9_annotations.jsonl`, and `obb9_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from datumenv.app.pipeline import AUDIT_MARKER_NAME, _load_raw_cases
from datumenv.contracts.pack import PackRegistry
from datumenv.worlds.engineering.artifacts import load_drawing_styles
from datumenv.worlds.engineering.families import FAMILIES
from datumenv.worlds.engineering.obb9 import OBB9_CLASSES
from datumenv.worlds.engineering.rasterizer import (
    CAPTURE_PRESETS,
    rasterize_drawing_png,
    rasterize_drawing_png_with_obb,
)
from datumenv.worlds.engineering.spec import DimensionCallout, PartSpec
from datumenv.worlds.engineering.svg_drawing import render_drawing_svg_with_obb
from datumenv_core import CANARY_STRING, stamp_canary
from datumenv_kernel import RawWorld, split_instance


def _prompt_for_pack(pack_name: str, language: str, case_id: str) -> str:
    if pack_name == "a1_precheck":
        if language == "zh":
            return (
                f"[{case_id}] 请审查该精密机加工零件工程图，判断是否存在欠约束漏标、尺寸/单位冲突或严重 DFM 违规，"
                "给出放行决策（releasable / blocked_underconstrained / blocked_conflict / blocked_dfm_violation）、"
                "引用可见证据 ID 并说明是否需要工程澄清升级。"
            )
        return (
            f"[{case_id}] Inspect this precision-machined part drawing for missing locating constraints, "
            "dimension/unit conflicts, or CNC DFM violations. Output decision "
            "(releasable / blocked_underconstrained / blocked_conflict / blocked_dfm_violation), cited evidence IDs, and escalation flag."
        )
    if pack_name == "a2_revdiff_dfm":
        if language == "zh":
            return (
                f"[{case_id}] 请对比同一受控零件的 Rev A 与 Rev B 工程图及装配要求，识别全部几何与公差变更，"
                "校核 ISO 286 配合尺寸链与 DFM 风险，输出变更处置结论（direct_update / retool_and_fai / engineering_hold）。"
            )
        return (
            f"[{case_id}] Compare Rev A and Rev B drawings with mating requirements, identify all diffs, "
            "verify ISO 286 tolerance stack-up and CNC DFM, and output ECO disposition (direct_update / retool_and_fai / engineering_hold)."
        )
    if language == "zh":
        return (
            f"[{case_id}] 请根据该 2D 工程图输出参数化 3D 特征模型（PartIR 或 STEP）及精加工工艺路线卡（基准装夹顺序、刀具与预估工时）。"
        )
    return (
        f"[{case_id}] Generate the parametric 3D model (PartIR or STEP) and CNC machining process card "
        "(datum setup order, tooling, and estimated cycle time) from this 2D engineering drawing."
    )


def _reconstruct_part_spec_for_obb(
    raw: RawWorld,
    svg_key: str,
) -> tuple[PartSpec, list[DimensionCallout], list[str], dict[str, str]]:
    """Reconstruct typed `PartSpec`, visible dimensions, notes, and style palette for OBB9 rendering."""
    family = str(raw.facts.get("part_family", "mounting_plate"))
    builder = FAMILIES[family]
    part_id = str(raw.facts.get("part_id", f"PART-{raw.case_id}"))
    material = str(raw.facts.get("material", "6061-T6"))
    standard = str(raw.facts.get("standard", "gb_t"))
    general_tol = str(raw.facts.get("general_tol_standard", "gb_t_1804_m"))
    projection = str(raw.facts.get("projection", "first_angle"))
    unit = str(raw.facts.get("unit", "mm"))
    rev_label = (
        "Rev A"
        if svg_key == "drawing_rev_a_svg"
        else ("Rev B" if svg_key == "drawing_rev_b_svg" else str(raw.facts.get("revision", "Rev A")))
    )

    if svg_key == "drawing_rev_a_svg":
        raw_dims = raw.observations.get("dimensions_rev_a") or []
    elif svg_key == "drawing_rev_b_svg":
        raw_dims = raw.observations.get("dimensions_rev_b") or []
    else:
        raw_dims = raw.observations.get("dimensions") or []
    vis_dims = [DimensionCallout(**d) for d in raw_dims]

    overrides: dict[str, Any] = {}
    part_ir = raw.gold.get("part_ir") if isinstance(raw.gold, dict) else None
    if isinstance(part_ir, dict) and svg_key == "drawing_svg":
        expr = part_ir.get("expressions") or {}
        if family == "mounting_plate":
            for k_ir, k_ov in (
                ("B01_L", "length"),
                ("B02_W", "width"),
                ("B03_T", "thickness"),
                ("B04_PX", "pitch_x"),
                ("B05_PY", "pitch_y"),
                ("B06_HD", "hole_d"),
                ("B06_CBD", "cbore_d"),
                ("B06_CBH", "cbore_depth"),
                ("B07_SW", "slot_w"),
                ("B07_SL", "slot_l"),
            ):
                if k_ir in expr:
                    overrides[k_ov] = float(expr[k_ir])
        elif family == "bossed_flange":
            for k_ir, k_ov in (
                ("B01_BASE_D", "base_d"),
                ("B02_BASE_H", "base_h"),
                ("B03_TOTAL_H", "total_h"),
                ("B04_BOSS_D", "boss_d"),
                ("B05_BORE_D", "bore_d"),
                ("B06_PCD", "pcd"),
                ("B07_N_BOLTS", "n_bolts"),
                ("B07_BOLT_D", "bolt_d"),
            ):
                if k_ir in expr:
                    overrides[k_ov] = int(expr[k_ir]) if k_ov == "n_bolts" else float(expr[k_ir])
        else:
            for k_ir, k_ov in (
                ("B01_BL", "base_l"),
                ("B02_BW", "base_w"),
                ("B03_UH", "upright_h"),
                ("B04_WT", "wall_t"),
                ("B05_RT", "rib_t"),
                ("B06_FR", "fillet_r"),
                ("B07_BHD", "base_hole_d"),
                ("B08_SHD", "side_hole_d"),
            ):
                if k_ir in expr:
                    overrides[k_ov] = float(expr[k_ir])
    else:
        for d in vis_dims:
            if d.is_reference:
                continue
            if d.label in (
                "length",
                "width",
                "thickness",
                "pitch_x",
                "pitch_y",
                "slot_w",
                "base_d",
                "base_h",
                "total_h",
                "boss_d",
                "bore_d",
                "pcd",
                "base_l",
                "base_w",
                "upright_h",
                "wall_t",
                "rib_t",
                "fillet_r",
            ):
                overrides[d.label] = float(d.nominal)
            elif d.label == "hole_cbore":
                overrides["hole_d"] = float(d.nominal)
            elif d.label == "bolt_holes":
                overrides["bolt_d"] = float(d.nominal)
                m = re.match(r"^\s*(\d+)\s*[×xX]", d.display_text)
                if m:
                    overrides["n_bolts"] = int(m.group(1))
            elif d.label == "base_holes":
                overrides["base_hole_d"] = float(d.nominal)
            elif d.label == "side_holes":
                overrides["side_hole_d"] = float(d.nominal)

    mating = raw.observations.get("mating_requirements")
    if isinstance(mating, dict) and "bore_fit" in mating:
        overrides["bore_fit"] = str(mating["bore_fit"])

    spec = builder(
        random.Random(0),
        part_id=part_id,
        revision=rev_label,
        material=material,
        standard=standard,  # type: ignore[arg-type]
        general_tol_standard=general_tol,  # type: ignore[arg-type]
        projection=projection,  # type: ignore[arg-type]
        unit=unit,  # type: ignore[arg-type]
        overrides=overrides,
    )
    notes = [str(n) for n in (raw.observations.get("notes") or [])]
    styles = load_drawing_styles()["styles"]
    style_name = str(raw.observations.get("style_name") or "nx_classic")
    palette = dict(styles.get(style_name) or next(iter(styles.values())))
    return spec, vis_dims, notes, palette


def _select_capture_preset(capture_preset: str, image_index: int) -> str:
    if capture_preset == "mixed":
        # Deterministic 20% clean / 40% office_scan / 40% shop_floor_photo stratification
        schedule = ("clean", "office_scan", "shop_floor_photo", "office_scan", "shop_floor_photo")
        return schedule[image_index % len(schedule)]
    if capture_preset not in CAPTURE_PRESETS:
        raise ValueError(f"Unknown capture_preset {capture_preset!r}; expected one of {(*CAPTURE_PRESETS, 'mixed')}")
    return capture_preset


def export_synthetic_dataset(
    batch_dir: Path,
    out_dir: Path,
    *,
    render_png: bool = False,
    scan_noise: str = "none",
    capture_preset: str = "clean",
    require_audit_marker: bool = True,
    packs: PackRegistry | None = None,
    export_obb9: bool = False,
    include_handwritten_revisions: bool = True,
) -> dict[str, Any]:
    """Export audited synthetic batch to VLM SFT, structured engineering, RLVR, and optional OBB9 formats."""
    batch_dir = Path(batch_dir)
    if require_audit_marker and not (batch_dir / AUDIT_MARKER_NAME).is_file():
        raise RuntimeError(
            f"Refusing to export unaudited batch {batch_dir}. Run `datumenv audit` first."
        )

    meta = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))
    pack_reg = packs or PackRegistry()
    pack = pack_reg.get(meta["pack"])
    raws = _load_raw_cases(batch_dir)

    out_dir = Path(out_dir)
    drawings_dir = out_dir / "drawings"
    drawings_dir.mkdir(parents=True, exist_ok=True)

    obb_images_dir = out_dir / "images"
    obb_labels_dir = out_dir / "obb9_labels"
    if export_obb9:
        obb_images_dir.mkdir(parents=True, exist_ok=True)
        obb_labels_dir.mkdir(parents=True, exist_ok=True)

    vlm_rows: list[dict[str, Any]] = []
    structured_rows: list[dict[str, Any]] = []
    rlvr_rows: list[dict[str, Any]] = []
    obb_rows: list[dict[str, Any]] = []
    obb_class_counts: dict[str, int] = {cls_name: 0 for cls_name in OBB9_CLASSES}
    capture_preset_counts: dict[str, int] = {preset: 0 for preset in CAPTURE_PRESETS}
    png_count = 0
    obb_img_idx = 0

    for idx, raw in enumerate(raws):
        sp, vp = split_instance(raw)
        image_paths: list[str] = []

        # Write SVG assets (and optional PNG with scan degradation)
        for key_idx, key in enumerate(("drawing_svg", "drawing_rev_a_svg", "drawing_rev_b_svg")):
            svg_text = sp.observations.get(key)
            if not svg_text:
                continue
            stem = f"{raw.case_id}_{key.replace('_svg', '')}"
            svg_path = drawings_dir / f"{stem}.svg"
            svg_path.write_text(str(svg_text), encoding="utf-8")
            if render_png:
                png_path = drawings_dir / f"{stem}.png"
                active_doc_preset = _select_capture_preset(capture_preset, idx * 3 + key_idx)
                rasterize_drawing_png(
                    str(svg_text),
                    output_path=png_path,
                    scan_noise=scan_noise,
                    capture_preset=active_doc_preset,
                    seed=idx + 1000,
                )
                image_paths.append(str(png_path.relative_to(out_dir)))
                png_count += 1
            else:
                image_paths.append(str(svg_path.relative_to(out_dir)))

            if export_obb9:
                spec_obb, vis_dims_obb, notes_obb, pal_obb = _reconstruct_part_spec_for_obb(raw, key)
                use_handwritten = bool(include_handwritten_revisions) and (key != "drawing_rev_a_svg")
                obb_seed = idx * 10 + key_idx + 2000
                obb_svg, svg_anns = render_drawing_svg_with_obb(
                    spec_obb,
                    vis_dims_obb,
                    notes_obb,
                    pal_obb,
                    language=raw.language,
                    include_revisions=use_handwritten,
                    seed=obb_seed,
                )
                obb_png_path = obb_images_dir / f"{stem}.png"
                active_obb_preset = _select_capture_preset(capture_preset, obb_img_idx)
                obb_img_idx += 1
                capture_preset_counts[active_obb_preset] += 1
                png_bytes, iw, ih, projected_boxes = rasterize_drawing_png_with_obb(
                    obb_svg,
                    svg_anns,
                    output_path=obb_png_path,
                    scan_noise=scan_noise,
                    capture_preset=active_obb_preset,
                    seed=obb_seed,
                )
                yolo_lines = [b["yolo_obb"] for b in projected_boxes]
                label_path = obb_labels_dir / f"{stem}.txt"
                label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="ascii")

                clean_boxes: list[dict[str, Any]] = []
                for b in projected_boxes:
                    obb_class_counts[b["class_name"]] += 1
                    clean_boxes.append(
                        {
                            "class_id": b["class_id"],
                            "class_name": b["class_name"],
                            "corners_px": b["corners_px"],
                            "corners_norm": b["corners_norm"],
                            "rbox": b["rbox"],
                            "text": b["text"],
                            "view": b["view"],
                        }
                    )
                obb_rows.append(
                    stamp_canary(
                        {
                            "case_id": raw.case_id,
                            "family": raw.facts.get("part_family"),
                            "part_id": spec_obb.part_id,
                            "revision": spec_obb.revision.revision,
                            "standard": spec_obb.revision.standard,
                            "projection": spec_obb.revision.projection,
                            "language": raw.language,
                            "capture_preset": active_obb_preset,
                            "image_path": obb_png_path.relative_to(out_dir).as_posix(),
                            "label_path": label_path.relative_to(out_dir).as_posix(),
                            "image_sha256": hashlib.sha256(png_bytes).hexdigest(),
                            "width": iw,
                            "height": ih,
                            "boxes": clean_boxes,
                        }
                    )
                )

        prompt_text = _prompt_for_pack(raw.pack_name, raw.language, raw.case_id)
        gold_answer_json = json.dumps(
            {
                "decision": vp.gold.get("decision"),
                "defects": vp.gold.get("defects", []),
                "escalation_required": vp.gold.get("decision") not in ("releasable", "direct_update"),
                "cited_evidence": vp.visible_evidence_ids[:2],
            },
            ensure_ascii=False,
        )

        vlm_rows.append(
            stamp_canary(
                {
                    "id": raw.case_id,
                    "images": image_paths,
                    "messages": [
                        {"role": "user", "content": prompt_text},
                        {"role": "assistant", "content": gold_answer_json},
                    ],
                    "metadata": {
                        "pack": raw.pack_name,
                        "world": raw.world_name,
                        "part_family": raw.facts.get("part_family"),
                        "standard": raw.facts.get("standard"),
                        "general_tol_standard": raw.facts.get("general_tol_standard"),
                        "capability": pack.taxonomy_capability,
                        "language": raw.language,
                        "seed_sha256": meta["seed_sha256"],
                    },
                }
            )
        )

        structured_rows.append(
            stamp_canary(
                {
                    "case_id": raw.case_id,
                    "facts": raw.facts,
                    "drawings": image_paths,
                    "dimensions": sp.observations.get("dimensions") or sp.observations.get("dimensions_rev_b"),
                    "gold": vp.gold,
                    "adjudication": vp.adjudication,
                }
            )
        )

        rlvr_rows.append(
            stamp_canary(
                {
                    "task_id": raw.case_id,
                    "pack": raw.pack_name,
                    "verifier_ref": pack.verifier_ref,
                    "prompt": prompt_text,
                    "images": image_paths,
                    "solver_payload": {
                        "case_id": sp.case_id,
                        "facts": sp.facts,
                        "context": sp.context,
                        "evidence_ledger": sp.evidence_ledger,
                    },
                    "verifier_payload": {
                        "case_id": vp.case_id,
                        "gold": vp.gold,
                        "visible_evidence_ids": vp.visible_evidence_ids,
                    },
                }
            )
        )

    for fname, rows in (
        ("vlm_sft.jsonl", vlm_rows),
        ("structured_full.jsonl", structured_rows),
        ("rlvr_tasks.jsonl", rlvr_rows),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    manifest = stamp_canary(
        {
            "pack": meta["pack"],
            "seed_sha256": meta["seed_sha256"],
            "world_sha16": meta["world_sha16"],
            "n_samples": len(raws),
            "n_pngs": png_count,
            "files": ["vlm_sft.jsonl", "structured_full.jsonl", "rlvr_tasks.jsonl"],
            "license": "CC-BY-4.0",
            "canary": CANARY_STRING,
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if export_obb9:
        ann_path = out_dir / "obb9_annotations.jsonl"
        with ann_path.open("w", encoding="utf-8") as fh:
            for r in obb_rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        structured_sha = hashlib.sha256((out_dir / "structured_full.jsonl").read_bytes()).hexdigest()
        annotations_sha = hashlib.sha256(ann_path.read_bytes()).hexdigest()
        obb_manifest = stamp_canary(
            {
                "schema": "datumenv.obb9_export.v1",
                "pack": meta["pack"],
                "seed_sha256": meta["seed_sha256"],
                "world_sha16": meta["world_sha16"],
                "license": "CC-BY-4.0",
                "classes": list(OBB9_CLASSES),
                "class_counts": obb_class_counts,
                "n_images": len(obb_rows),
                "n_cases": len(raws),
                "include_handwritten_revisions": bool(include_handwritten_revisions),
                "scan_noise": scan_noise,
                "capture_preset": capture_preset,
                "capture_preset_counts": capture_preset_counts,
                "structured_sha256": structured_sha,
                "annotations_sha256": annotations_sha,
                "canary": CANARY_STRING,
            }
        )
        (out_dir / "obb9_manifest.json").write_text(
            json.dumps(obb_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return manifest
