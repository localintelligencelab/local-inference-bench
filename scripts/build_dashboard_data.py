#!/usr/bin/env python3
"""Compile all sanitized scorecards under results/ into docs/data.json for the static dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _med(agg: dict[str, Any] | None) -> float | None:
    if not isinstance(agg, dict):
        return None
    v = agg.get("median")
    return float(v) if v is not None else None


def _rng(agg: dict[str, Any] | None) -> list[float] | None:
    if not isinstance(agg, dict) or agg.get("min") is None or agg.get("max") is None:
        return None
    return [round(float(agg["min"]), 2), round(float(agg["max"]), 2)]


def _raw_spread_pct(agg: dict[str, Any] | None) -> float | None:
    if not isinstance(agg, dict):
        return None
    if agg.get("spread_pct") is not None:
        return float(agg["spread_pct"])
    med = _med(agg)
    mn = agg.get("min")
    mx = agg.get("max")
    if med is not None and med > 0 and mn is not None and mx is not None:
        return (float(mx) - float(mn)) / med * 100.0
    return None


def _recipe_for_row(model_slug: str, engine_family: str) -> str | None:
    if model_slug == "qwen3.6-35b-a3b":
        if engine_family == "splash":
            return "recipes/splash_qwen36_dflash2.json"
        if engine_family == "omlx":
            return "recipes/qwen36_omlx.json"
        if engine_family == "mlx_lm":
            return "recipes/qwen36_mlx_lm.json"
    if engine_family == "splash":
        if model_slug == "inkling-2-mini":
            return "recipes/splash_inkling2_dflash2.json"
        return "recipes/splash.json"
    mapping = {
        "omlx": "recipes/omlx.json",
        "mlx_lm": "recipes/mlx_lm.json",
        "uzu": "recipes/uzu.json",
        "llama_cpp": "recipes/llama_cpp_unsloth.json",
        "mlx_serve": "recipes/mlx_serve.json",
        "ollama": "recipes/ollama.json",
        "vllm": "recipes/vllm.json",
    }
    return mapping.get(engine_family)


def extract_row(sc: dict[str, Any], rel_path: str) -> dict[str, Any]:
    pm = sc.get("public_meta") or {}
    eng = sc.get("engine") or {}
    qual = sc.get("quality") or {}
    pack = sc.get("pack") or {}
    fl = sc.get("five_line_summary") or {}
    ch = fl.get("3_chat") or {}
    doc = fl.get("4_document") or {}
    ag = fl.get("1_agent_session") or fl.get("5_agent_session") or {}
    lc = (fl.get("5_load_curve") or {}).get("chat") or {}
    dp = sc.get("device_probe") or {}

    lim1 = ch.get("single_stream_limit_diagnostic") or {}
    b4 = lc.get("b4") or {}
    b8 = lc.get("b8") or {}
    b4_diag = b4.get("bw_ceiling_diagnostic") or {}
    d32 = doc.get("32k") or {}
    d8 = doc.get("8k") or {}

    load_curve: list[dict[str, Any]] = []
    for b_key, b_num in (("b1", 1), ("b2", 2), ("b4", 4), ("b8", 8)):
        cell = lc.get(b_key)
        if not isinstance(cell, dict):
            continue
        chip = _med(cell.get("tok_s_per_chip"))
        usr = _med(cell.get("e2e_user_tok_s"))
        dec_usr = _med(cell.get("decode_user_tok_s"))
        ttft = _med(cell.get("ttft_ms") or cell.get("ttft_p50_ms"))
        if chip is None or usr is None:
            continue
        load_curve.append(
            {
                "b": b_num,
                "chip_tok_s": round(chip, 1),
                "user_tok_s": round(usr, 1),
                "decode_user_tok_s": round(dec_usr, 1) if dec_usr is not None else None,
                "ttft_p50_ms": round(ttft, 1) if ttft is not None else None,
                "status": cell.get("status", "ok"),
            }
        )

    # Apply the 5.0% spread gate strictly on unrounded values (and scorecard spread_flagged).
    b1_agg = ch.get("decode_user_tok_s") or ch.get("e2e_user_tok_s") or {}
    b1_tok_s = _med(b1_agg)
    b1_rng = _rng(b1_agg)
    b1_raw_spread = _raw_spread_pct(b1_agg)
    b1_spread = round(b1_raw_spread, 2) if b1_raw_spread is not None else None
    b1_flagged = bool(b1_agg.get("spread_flagged") or (b1_raw_spread is not None and b1_raw_spread > 5.0))

    lc_b1 = lc.get("b1") or {}
    lc_b1_agg = lc_b1.get("tok_s_per_chip") or {}
    lc_b1_tok_s = _med(lc_b1_agg)
    lc_b1_rng = _rng(lc_b1_agg)
    lc_b1_raw_spread = _raw_spread_pct(lc_b1_agg)
    lc_b1_spread = round(lc_b1_raw_spread, 2) if lc_b1_raw_spread is not None else None
    lc_b1_flagged = bool(lc_b1_agg.get("spread_flagged") or (lc_b1_raw_spread is not None and lc_b1_raw_spread > 5.0))

    n_rep = int(b1_agg.get("n_repeats") or sc.get("n_repeats") or 1)

    raw_peak_mem = eng.get("peak_phys_footprint_gb_max")
    if raw_peak_mem is None:
        raw_peak_mem = _med((fl.get("memory") or {}).get("peak_phys_footprint_gb"))
    # Values <= 0.05 GB indicate an external server process whose child tree wasn't tracked in smoke runs.
    peak_mem_gb = round(float(raw_peak_mem), 1) if (raw_peak_mem is not None and float(raw_peak_mem) >= 0.1) else None
    any_swapped = bool(eng.get("any_swapped") or (fl.get("memory") or {}).get("any_swapped"))
    max_swap_mb = eng.get("max_swap_delta_mb")

    cold_start_med = _med(eng.get("cold_startup_s"))
    cold_startup_s = round(cold_start_med, 1) if cold_start_med is not None else None

    p99_stall = _med(ch.get("inter_chunk_stall_p99_ms") or ch.get("p99_stall_ms"))
    ttft_ms = _med(ch.get("ttft_ms") or ch.get("ttft_p50_ms"))
    d32_s = _med(d32.get("ttft_s") or d32.get("ttft_p50_s"))
    d32_eff = (d32.get("prefill_compute_estimate") or {}).get("implied_efficiency_pct")
    if d32_eff is None:
        d32_eff = (d32.get("prefill_compute_diagnostic") or {}).get("prefill_silicon_share_pct")
    d8_s = _med(d8.get("ttft_s") or d8.get("ttft_p50_s"))
    ag_agg = ag.get("active_inference_wall_s") or {}
    ag_s = _med(ag_agg)
    ag_rng = _rng(ag_agg)
    ag_raw_spread = _raw_spread_pct(ag_agg)
    ag_spread = round(ag_raw_spread, 2) if ag_raw_spread is not None else None
    ag_flagged = bool(ag_agg.get("spread_flagged") or (ag_raw_spread is not None and ag_raw_spread > 5.0))
    ag_headroom_pct = _med(ag.get("headroom_pct"))
    ag_x_ideal = (
        round(float(ag_headroom_pct) / 100.0, 2)
        if ag_headroom_pct is not None
        else (
            round(float((ag.get("hardware_ideal_diagnostic") or {}).get("x_ideal_floor")), 2)
            if (ag.get("hardware_ideal_diagnostic") or {}).get("x_ideal_floor") is not None
            else None
        )
    )

    quality_class = "Separate weights" if eng.get("weights_note") else str(qual.get("quality_class", "Unverified"))
    quality_qualified = bool(not eng.get("weights_note") and quality_class in ("Exact", "Near-exact"))
    pos_comp = qual.get("positions_compared")
    nnt_flips = qual.get("non_near_tie_flips")
    raw_flip_rate = qual.get("non_near_tie_flip_rate")
    if raw_flip_rate is not None:
        flip_rate_pct = round(float(raw_flip_rate) * 100.0, 2)
    elif pos_comp and int(pos_comp) > 0 and nnt_flips is not None:
        flip_rate_pct = round(float(nnt_flips) / float(pos_comp) * 100.0, 2)
    else:
        flip_rate_pct = None

    per_cond_compact: dict[str, dict[str, int]] | None = None
    if isinstance(qual.get("per_condition"), dict):
        per_cond_compact = {}
        for ck, cv in qual["per_condition"].items():
            if isinstance(cv, dict):
                per_cond_compact[str(ck)] = {
                    "requests": int(cv.get("requests", 0)),
                    "positions": int(cv.get("positions", 0)),
                    "non_near_tie_flips": int(cv.get("non_near_tie_flips", 0)),
                }

    model_slug = str(pm.get("model_slug", "unknown"))
    engine_family = str(pm.get("engine_family", "other"))
    pack_sha = str(pack.get("pack_sha256") or "")

    return {
        "id": f"{pm.get('hardware_id','hw')}__{model_slug}__{eng.get('recipe_id','eng')}",
        "result_file": rel_path,
        "reproduce_recipe": _recipe_for_row(model_slug, engine_family),
        "hardware_id": pm.get("hardware_id", "unknown"),
        "hardware_name": pm.get("hardware_name", dp.get("device_name", "Unknown")),
        "dram_bw_gbs": dp.get("dram_read_bw_gbs"),
        "q4_tflops": dp.get("q4_prefill_tflops"),
        "model_slug": model_slug,
        "model_display": pm.get("model_display", eng.get("model_id", "Unknown")),
        "hf_repo": pm.get("hf_repo"),
        "engine_family": engine_family,
        "engine_label": pm.get("engine_label", eng.get("engine_name", "Unknown")),
        "drafter": eng.get("drafter"),
        "extra_memory_gb": eng.get("extra_memory_gb"),
        "cold_startup_s": cold_startup_s,
        "track": eng.get("track", "default"),
        "smoke_only": bool(sc.get("smoke_only")),
        "n_repeats": n_rep,
        "provenance": pm.get("provenance", "measured"),
        "pack_sha256_prefix": pack_sha[:12] if pack_sha else None,
        "scenarios_selected": list(pack.get("scenarios_selected") or []),
        "notes": pm.get("notes"),
        "weights_note": eng.get("weights_note"),
        "quality_class": quality_class,
        "quality_qualified": quality_qualified,
        "task_accuracy": qual.get("task_accuracy"),
        "requests_compared": qual.get("requests_compared"),
        "positions_compared": pos_comp,
        "non_near_tie_flips": nnt_flips,
        "non_near_tie_flip_rate_pct": flip_rate_pct,
        "quality_per_condition": per_cond_compact,
        "b1_tok_s": round(b1_tok_s, 1) if b1_tok_s is not None else None,
        "b1_range": b1_rng,
        "b1_spread_pct": b1_spread,
        "b1_spread_flagged": b1_flagged,
        "lc_b1_tok_s": round(lc_b1_tok_s, 1) if lc_b1_tok_s is not None else None,
        "lc_b1_range": lc_b1_rng,
        "lc_b1_spread_pct": lc_b1_spread,
        "lc_b1_spread_flagged": lc_b1_flagged,
        "b1_x_floor": round(float(lim1["x_1tok_floor"]), 2) if lim1.get("x_1tok_floor") is not None else None,
        "stream_buffered": bool(lim1.get("stream_buffered")),
        "tok_per_chunk": round(float(_med(ch.get("median_tokens_per_chunk"))), 1) if _med(ch.get("median_tokens_per_chunk")) is not None else None,
        "p99_stall_ms": round(float(p99_stall), 1) if p99_stall is not None else None,
        "ttft_ms": round(float(ttft_ms), 1) if ttft_ms is not None else None,
        "b4_chip_tok_s": round(float(_med(b4.get("tok_s_per_chip"))), 1) if _med(b4.get("tok_s_per_chip")) is not None else None,
        "b4_user_tok_s": round(float(_med(b4.get("e2e_user_tok_s"))), 1) if _med(b4.get("e2e_user_tok_s")) is not None else None,
        "b4_x_floor": round(float(b4_diag["x_1tok_floor"]), 2) if b4_diag.get("x_1tok_floor") is not None else None,
        "b8_chip_tok_s": round(float(_med(b8.get("tok_s_per_chip"))), 1) if _med(b8.get("tok_s_per_chip")) is not None else None,
        "b8_user_tok_s": round(float(_med(b8.get("e2e_user_tok_s"))), 1) if _med(b8.get("e2e_user_tok_s")) is not None else None,
        "doc32k_s": round(float(d32_s), 2) if d32_s is not None else None,
        "doc32k_silicon_pct": round(float(d32_eff), 0) if d32_eff is not None else None,
        "doc8k_s": round(float(d8_s), 2) if d8_s is not None else None,
        "agent_s": round(float(ag_s), 1) if ag_s is not None else None,
        "agent_range": ag_rng,
        "agent_spread_pct": ag_spread,
        "agent_spread_flagged": ag_flagged,
        "agent_x_ideal": ag_x_ideal,
        "peak_mem_gb": peak_mem_gb,
        "any_swapped": any_swapped,
        "max_swap_delta_mb": round(float(max_swap_mb), 1) if max_swap_mb is not None else None,
        "load_curve": load_curve,
    }


def build() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    results_dir = REPO_ROOT / "results"
    for fp in sorted(results_dir.rglob("*.json")):
        sc = json.loads(fp.read_text(encoding="utf-8"))
        if "five_line_summary" not in sc:
            continue
        rel = fp.relative_to(REPO_ROOT).as_posix()
        rows.append(extract_row(sc, rel))
    payload = {
        "schema_version": "local_inference_bench_dashboard_2",
        "rows": rows,
    }
    out = REPO_ROOT / "docs/data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2) + "\n"
    out.write_text(serialized, encoding="utf-8")
    out_js = REPO_ROOT / "docs/data.js"
    out_js.write_text(f"window.LOCAL_INFERENCE_BENCH_DATA = {serialized};\n", encoding="utf-8")
    print(f"Built {out} & {out_js} with {len(rows)} public benchmark rows.")
    return payload


if __name__ == "__main__":
    build()
