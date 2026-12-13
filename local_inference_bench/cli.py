"""Unified CLI for Local Inference Bench: `run`, `verify-tasks`, `score`, `report`, `validate-pack`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .client import run_benchmark
from .pack_validator import validate_pack_file
from .quality import run_task_sanity_gate
from .report import render_markdown_report
from .scorer import score_files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="local-inference-bench", description="Neutral, Portable, Self-Describing Inference Local Inference Bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-pack", help="Validate workload pack JSON against locked schema v2 (structure only)")
    p_val.add_argument("pack", type=Path)

    p_run = sub.add_parser("run", help="Run benchmark scenarios against a --base-url or --recipe")
    p_run.add_argument("--pack", type=Path, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--profile", default="quick")
    p_run.add_argument("--scenarios", default=None)
    p_run.add_argument("--repeats", type=int, default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--recipe", type=Path, default=None)
    p_run.add_argument("--model-id", default=None)
    p_run.add_argument("--model-dir", type=Path, default=None)
    p_run.add_argument("--device-probe", type=Path, default=None)
    p_run.add_argument("--port", type=int, default=8896)
    p_run.add_argument("--output-buffer", type=int, default=8)
    p_run.add_argument("--pause-scale", type=float, default=1.0)
    p_run.add_argument("--run-supplement", action="store_true")
    p_run.add_argument("--allow-fallback-tokenizer", action="store_true")

    p_ver = sub.add_parser("verify-tasks", help="Run 100-item deterministic sanity gate at concurrency=1")
    p_ver.add_argument("--pack", type=Path, required=True)
    p_ver.add_argument("--out", type=Path, required=True)
    p_ver.add_argument("--base-url", default=None)
    p_ver.add_argument("--recipe", type=Path, default=None)
    p_ver.add_argument("--model-id", default=None)
    p_ver.add_argument("--port", type=int, default=8897)
    p_ver.add_argument("--max-tasks", type=int, default=None)

    p_sc = sub.add_parser("score", help="Score raw run receipt (+ optional offline reference & task verify) into scorecard")
    p_sc.add_argument("--run", type=Path, required=True)
    p_sc.add_argument("--reference", type=Path, default=None)
    p_sc.add_argument("--task-verify", type=Path, default=None)
    p_sc.add_argument("--ref-task-verify", type=Path, default=None)
    p_sc.add_argument("--out", type=Path, required=True)

    p_rep = sub.add_parser("report", help="Render Markdown comparison report from 1+ scorecard JSONs")
    p_rep.add_argument("scorecards", type=Path, nargs="+")
    p_rep.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)

    if args.cmd == "validate-pack":
        errs = validate_pack_file(args.pack)
        if errs:
            print(f"INVALID pack {args.pack}:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            sys.exit(1)
        print(f"VALID pack: {args.pack}")
    elif args.cmd == "run":
        sc_list = [s.strip() for s in args.scenarios.split(",") if s.strip()] if args.scenarios else None
        res = run_benchmark(
            pack_path=args.pack,
            out_path=args.out,
            profile=args.profile,
            scenarios=sc_list,
            repeats=args.repeats,
            base_url=args.base_url,
            recipe_path=args.recipe,
            model_id=args.model_id,
            model_dir=args.model_dir,
            device_probe_path=args.device_probe,
            port=args.port,
            output_buffer=args.output_buffer,
            allow_fallback_tokenizer=args.allow_fallback_tokenizer,
            pause_scale=args.pause_scale,
            run_supplement=args.run_supplement,
        )
        print(f"Wrote run receipt: {args.out} (repeats={len(res['repeats'])}, git={res['git']['git_sha'][:12]})")
    elif args.cmd == "verify-tasks":
        ver = run_task_sanity_gate(
            pack_path=args.pack,
            out_path=args.out,
            base_url=args.base_url,
            recipe_path=args.recipe,
            model_id=args.model_id,
            port=args.port,
            max_tasks=args.max_tasks,
        )
        print(f"Wrote task verify receipt: {args.out} (passed={ver['task_set']['passed']}/{ver['task_set']['total']})")
    elif args.cmd == "score":
        card = score_files(
            args.run,
            reference_path=args.reference,
            task_verify_path=args.task_verify,
            reference_verify_path=args.ref_task_verify,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        q = card["quality"]
        print(f"Wrote scorecard: {args.out} (class={q['quality_class']}, pos={q.get('positions_compared')}, non_nt={q.get('non_near_tie_flips')})")
    elif args.cmd == "report":
        cards = [json.loads(p.read_text(encoding="utf-8")) for p in args.scorecards]
        md = render_markdown_report(cards)
        if args.out:
            args.out.write_text(md, encoding="utf-8")
            print(f"Wrote report: {args.out}")
        else:
            print(md)


if __name__ == "__main__":
    main()
