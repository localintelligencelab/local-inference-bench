#!/usr/bin/env python3
"""Sanitize a raw scorecard JSON by stripping local filesystem paths for public PR submission."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_LOCAL_PATH_RE = re.compile(r"/Users/[^/\s\"']+/[^\s\"']*|/home/[^/\s\"']+/[^\s\"']*")


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("run_file", "reference_file", "task_verify_file", "probe_path", "log_path", "repo_root", "_recipe_path", "model_dir"):
                continue
            if k == "git_sha":
                out[k] = "unknown"
            else:
                out[k] = _sanitize_obj(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj]
    if isinstance(obj, str):
        if _LOCAL_PATH_RE.search(obj):
            m = re.search(r"models--([^/\\]+)--([^/\\]+)", obj)
            if m:
                return f"{m.group(1)}/{m.group(2)}"
            return "<local-path-redacted>"
        return obj
    return obj


def sanitize_scorecard(
    raw: dict[str, Any],
    *,
    hardware_id: str,
    hardware_name: str,
    model_slug: str,
    model_display: str,
    engine_family: str,
    engine_label: str | None = None,
    hf_repo: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    clean = _sanitize_obj(raw)
    clean["public_meta"] = {
        "hardware_id": hardware_id,
        "hardware_name": hardware_name,
        "model_slug": model_slug,
        "model_display": model_display,
        "engine_family": engine_family,
        "engine_label": engine_label or clean.get("engine", {}).get("engine_name", "unknown"),
        "hf_repo": hf_repo,
        "notes": notes,
        "provenance": "reported",
    }
    if engine_label and isinstance(clean.get("engine"), dict):
        clean["engine"]["engine_name"] = engine_label
    return clean


def main() -> None:
    ap = argparse.ArgumentParser(description="Strip local filesystem paths from a scorecard JSON before PR submission")
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hardware-id", required=True)
    ap.add_argument("--hardware-name", required=True)
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--model-display", required=True)
    ap.add_argument("--engine-family", required=True)
    ap.add_argument("--engine-label", default=None)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--notes", default=None)
    args = ap.parse_args()

    raw = json.loads(args.inp.read_text(encoding="utf-8"))
    clean = sanitize_scorecard(
        raw,
        hardware_id=args.hardware_id,
        hardware_name=args.hardware_name,
        model_slug=args.model_slug,
        model_display=args.model_display,
        engine_family=args.engine_family,
        engine_label=args.engine_label,
        hf_repo=args.hf_repo,
        notes=args.notes,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    print(f"Sanitized scorecard -> {args.out}")


if __name__ == "__main__":
    main()
