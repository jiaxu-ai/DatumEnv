"""DatumEnv CLI entrypoint (`build / verify / audit / run / report / restamp / export-synth / export-adapters / case-to-job / serve`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datumenv import __version__
from datumenv.app.pipeline import (
    _load_raw_cases,
    audit_batch,
    build_batch,
    report_batch,
    restamp_batch,
    run_offline_batch,
    verify_batch,
)
from datumenv.contracts.overlay import load_config
from datumenv.contracts.pack import PackRegistry
from datumenv.contracts.world import WorldRegistry
from datumenv.runtime.openai_runner import run_models_batch
from datumenv.serve.adapters import export_harbor_tasks, to_verifiers_records
from datumenv.serve.mcp_server import run_stdio
from datumenv.serve.session import ToolSession
from datumenv.synth.case_to_job import dump_job_yaml, extract_abstract_case_spec
from datumenv.synth.exporter import export_synthetic_dataset
from datumenv_kernel import split_instance


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="datumenv",
        description="DatumEnv: Precision-manufacturing synthetic data & verifiable agent environment",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print DatumEnv version")

    p_info = sub.add_parser("info", help="Show registered worlds, packs, and loaded config summary")
    p_info.add_argument("--overlay", type=Path, default=None, help="Optional local config overlay YAML")

    p_build = sub.add_parser("build", help="Generate synthetic parts/cases into an isolated batch directory")
    p_build.add_argument("--job", type=Path, default=None, help="Job YAML file")
    p_build.add_argument("--pack", type=str, default=None, help="Built-in pack name (a1_precheck, a2_revdiff_dfm, a3_cad_process)")
    p_build.add_argument("--n", type=int, default=24, help="Number of cases to generate")
    p_build.add_argument("--seed", type=str, default="20261209", help="Deterministic generation seed")
    p_build.add_argument("--lang", type=str, default="zh", choices=["zh", "en"], help="Prompt/drawing language")
    p_build.add_argument("--out", type=Path, required=True, help="Output batch directory")

    p_verify = sub.add_parser("verify", help="Run per-item leakage probe and gold re-derivation checks")
    p_verify.add_argument("batch", type=Path, help="Batch directory")

    p_audit = sub.add_parser("audit", help="Run SA-0..SA-9 anti-shortcut & reproducibility audit")
    p_audit.add_argument("batch", type=Path, help="Batch directory")
    p_audit.add_argument("--no-gbm", action="store_true", help="Skip SA-6 scikit-learn GBM check")

    p_run = sub.add_parser("run", help="Run offline reference solvers or live OpenAI-compatible models")
    p_run.add_argument("batch", type=Path, help="Batch directory")
    p_run.add_argument("--offline", action="store_true", help="Run zero-cost offline reference solvers")
    p_run.add_argument("--isolated", action="store_true", help="Grade offline runs in Layer 4 isolated subprocesses")
    p_run.add_argument("--models", type=str, default="", help="Comma-separated model names from config.yaml")
    p_run.add_argument("--geometry", type=str, default="single", choices=["single", "gated", "multi"])
    p_run.add_argument("--limit", type=int, default=None, help="Limit items for quick endpoint smoke test (exits 6 if partial)")
    p_run.add_argument("--budget-usd", type=float, default=None, help="Mandatory hard USD ceiling for paid model runs")
    p_run.add_argument("--budget-ledger", type=Path, default=None, help="Mandatory persistent budget ledger JSON path")
    p_run.add_argument("--overlay", type=Path, default=None, help="Optional local config overlay YAML")
    p_run.add_argument("--env-file", type=Path, default=None, help="Optional local .env file path")
    p_run.add_argument("--skip-audit-marker", action="store_true", help="Allow running without .audit_passed marker")

    p_restamp = sub.add_parser("restamp", help="Recompute scores from persisted raw responses without re-running models")
    p_restamp.add_argument("batch", type=Path, help="Batch directory")

    p_report = sub.add_parser("report", help="Enforce publish gate and write report.json")
    p_report.add_argument("batch", type=Path, help="Batch directory")

    p_export = sub.add_parser("export-synth", help="Export audited synthetic dataset (VLM SFT, structured, RLVR, OBB9)")
    p_export.add_argument("batch", type=Path, help="Batch directory")
    p_export.add_argument("--out", type=Path, required=True, help="Synthetic export output directory")
    p_export.add_argument("--png", action="store_true", help="Also rasterize high-DPI PNG drawings")
    p_export.add_argument("--export-obb9", action="store_true", help="Also export pixel-exact 9-class OBB PNGs, YOLO-OBB labels, and obb9_manifest.json")
    p_export.add_argument("--no-handwritten-revisions", action="store_true", help="Omit handwritten revision redline overlays during --export-obb9")
    p_export.add_argument("--scan-noise", type=str, default="none", choices=["none", "low", "medium", "high"])
    p_export.add_argument(
        "--capture-preset",
        type=str,
        default="clean",
        choices=["clean", "office_scan", "shop_floor_photo", "mixed"],
        help="Physical capture realism preset with exact homography OBB projection",
    )
    p_export.add_argument("--skip-audit-marker", action="store_true")

    p_adapt = sub.add_parser("export-adapters", help="Export batch for Prime Intellect verifiers or Harbor")
    p_adapt.add_argument("batch", type=Path, help="Batch directory")
    p_adapt.add_argument("--format", required=True, choices=["verifiers", "harbor"])
    p_adapt.add_argument("--out", type=Path, required=True, help="Output file (verifiers) or directory (harbor)")

    p_c2j = sub.add_parser("case-to-job", help="Local IP-free converter from plain-text review note to abstract job.yaml")
    p_c2j.add_argument("--text", type=str, required=True, help="Plain-text engineering defect note")
    p_c2j.add_argument("--case-id", type=str, default="SYN-0001")
    p_c2j.add_argument("--lang", type=str, default="zh", choices=["zh", "en"])
    p_c2j.add_argument("--out", type=Path, default=None, help="Optional YAML output file")

    p_serve = sub.add_parser("serve", help="Serve one DatumEnv case over MCP stdio")
    serve_sub = p_serve.add_subparsers(dest="serve_kind", required=True)
    p_mcp = serve_sub.add_parser("mcp", help="Run MCP stdio tool server for one case")
    p_mcp.add_argument("--batch", type=Path, required=True, help="Batch directory")
    p_mcp.add_argument("--case", type=str, required=True, help="Case ID to serve")
    p_mcp.add_argument("--budget", type=int, default=12, help="Tool-call budget")

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"datumenv {__version__}")
        return 0

    if args.command == "info":
        cfg = load_config(overlay_path=args.overlay)
        worlds = WorldRegistry()
        packs = PackRegistry()
        print(
            json.dumps(
                {
                    "version": __version__,
                    "defaults": cfg.get("defaults", {}),
                    "worlds": worlds.list_names(),
                    "packs": packs.list_names(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "build":
        res = build_batch(
            args.out,
            job_path=args.job,
            pack_name=args.pack,
            n=args.n,
            seed=args.seed,
            language=args.lang,
        )
        print(
            f"[datumenv] build: {res['emitted_cases']}/{res['planned_cases']} case(s) emitted "
            f"(rejected {len(res['rejected_cases'])}) -> {args.out}"
        )
        return 0

    if args.command == "verify":
        res = verify_batch(args.batch)
        print(
            f"[datumenv] verify: {res['n_items']} item(s) · failed {res['n_failed']} · leaked {res['n_leaked']}"
        )
        return 0 if res["passed"] else 1

    if args.command == "audit":
        res = audit_batch(args.batch, run_surface_gbm=not args.no_gbm)
        status = "PASSED" if res["passed"] else "FAILED"
        print(f"[datumenv] audit ({res['pack']}): {status} ({res['n_items']} items)")
        for gname, ginfo in res["gates"].items():
            mark = "OK" if ginfo["passed"] else "RED"
            print(f"  [{mark}] {gname}")
        return 0 if res["passed"] else 1

    if args.command == "run":
        if args.offline:
            res = run_offline_batch(
                args.batch,
                isolated=args.isolated,
                require_audit_marker=not args.skip_audit_marker,
            )
            print(f"[datumenv] run (--offline): {res['n_responses']} response(s) across {res['solvers']}")
            return 0
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]
        if not model_list:
            print("[datumenv] Specify `--offline` or `--models m1,m2`.", flush=True)
            return 2
        if args.budget_usd is None or args.budget_ledger is None:
            print("[datumenv] Paid/live runs require BOTH `--budget-usd` and `--budget-ledger`.", flush=True)
            return 2
        res = run_models_batch(
            args.batch,
            models=model_list,
            budget_usd=args.budget_usd,
            budget_ledger_path=args.budget_ledger,
            geometry=args.geometry,
            limit=args.limit,
            overlay_path=args.overlay,
            env_file=args.env_file,
            require_audit_marker=not args.skip_audit_marker,
        )
        print(
            f"[datumenv] run ({res['geometry']}): {res['completed_cells']} cell(s) · "
            f"spent=${res['spent_usd']:.4f}"
        )
        return 6 if res["incomplete_limit"] else 0

    if args.command == "restamp":
        res = restamp_batch(args.batch)
        print(f"[datumenv] restamp: {res['restamped_rows']} row(s) updated to {res['judging_sha16']}")
        return 0

    if args.command == "report":
        res = report_batch(args.batch)
        print(f"[datumenv] report ({res['pack']} · judging={res['judging_sha16']}):")
        for row in res["leaderboard"]:
            print(
                f"  {row['solver']:24s} score={row['mean_score']:.3f} "
                f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] gate_mult={row['hard_gate_mult']:.3f}"
            )
        return 0

    if args.command == "export-synth":
        res = export_synthetic_dataset(
            args.batch,
            args.out,
            render_png=args.png,
            scan_noise=args.scan_noise,
            capture_preset=args.capture_preset,
            require_audit_marker=not args.skip_audit_marker,
            export_obb9=args.export_obb9,
            include_handwritten_revisions=not args.no_handwritten_revisions,
        )
        obb_note = ""
        if args.export_obb9 and (args.out / "obb9_manifest.json").is_file():
            obb_meta = json.loads((args.out / "obb9_manifest.json").read_text(encoding="utf-8"))
            obb_note = f" + {obb_meta['n_images']} OBB9 PNGs"
        print(f"[datumenv] export-synth: {res['n_samples']} samples ({res['n_pngs']} PNGs{obb_note}) -> {args.out}")
        return 0

    if args.command == "export-adapters":
        meta = json.loads((args.batch / "batch.json").read_text(encoding="utf-8"))
        pack = PackRegistry().get(meta["pack"])
        raws = _load_raw_cases(args.batch)
        if args.format == "verifiers":
            recs = to_verifiers_records(raws, pack)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[datumenv] export-adapters (verifiers): {len(recs)} records -> {args.out}")
        else:
            dirs = export_harbor_tasks(raws, args.out)
            print(f"[datumenv] export-adapters (harbor): {len(dirs)} task dirs -> {args.out}")
        return 0

    if args.command == "case-to-job":
        job = extract_abstract_case_spec(args.text, case_id=args.case_id, language=args.lang)
        txt = dump_job_yaml(job)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt, encoding="utf-8")
            print(f"[datumenv] case-to-job -> {args.out}")
        else:
            print(txt)
        return 0

    if args.command == "serve" and args.serve_kind == "mcp":
        raws = {r.case_id: r for r in _load_raw_cases(args.batch)}
        if args.case not in raws:
            print(f"[datumenv] Unknown case {args.case!r}; available: {sorted(raws)[:10]}")
            return 1
        sp, _ = split_instance(raws[args.case])
        session = ToolSession(sp, budget=args.budget)
        run_stdio(session)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
