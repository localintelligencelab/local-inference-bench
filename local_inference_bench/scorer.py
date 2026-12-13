"""Local Inference Bench Standalone Post-Hoc Scorer.

Key guarantees:
  - Quality class comes from TIMED generated outputs compared against a shipped offline
    native-BF16 / FP32-margin reference (`Exact` = 0 non-near-tie flips over >=1,000 positions;
    `<1,000` positions -> `Unverified`, NEVER `Lossy`).
  - Three-state prompt parity: `mismatch` rows are EXCLUDED from every aggregate; cells with >5%
    `unchecked` rows are flagged `unverified_work`.
  - Chip tok/s uses matched numerator/denominator (`sum(client_total_tokens) / cell_wall_s`).
  - `n=1` repeat reports `spread_pct=None` (never `0.0%` unflagged); cells below size bar are
    tagged `smoke_only`.
  - `active_inference_wall_s` is the headline agent time (pauses shown separately).
  - Single-stream decode BW limit share & prefill (matmul+attention) estimate are strictly
    diagnostic and only computed when a measured `device_probe` is present.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .physics import (
    DeviceProbe,
    ModelPhysics,
    multi_stream_decode_bound_tok_s,
    prefill_compute_estimate_s,
    single_stream_decode_bound_tok_s,
)
from .quality import score_timed_outputs_against_reference


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _aggregate_across_repeats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"median": None, "min": None, "max": None, "spread_pct": None, "spread_flagged": False, "n_repeats": 0}
    med = float(statistics.median(vals))
    if len(vals) == 1:
        return {"median": round(med, 4), "min": round(med, 4), "max": round(med, 4), "spread_pct": None, "spread_flagged": False, "n_repeats": 1}
    lo = float(min(vals))
    hi = float(max(vals))
    spread_pct = ((hi - lo) / med * 100.0) if med > 0 else 0.0
    return {
        "median": round(med, 4),
        "min": round(lo, 4),
        "max": round(hi, 4),
        "spread_pct": round(spread_pct, 2),
        "spread_flagged": spread_pct > 5.0,
        "n_repeats": len(vals),
    }


def classify_quality(
    agreement: dict[str, Any] | None,
    task_verify: dict[str, Any] | None = None,
    *,
    reference_task_accuracy: float | None = None,
    near_exact_max_flip_rate: float = 0.005,
    sanity_drop_tolerance: float = 0.06,
) -> dict[str, Any]:
    """Classify Exact / Near-exact / Lossy strictly from non-near-tie flips over >=1,000 positions."""
    tset = (task_verify or {}).get("task_set") or {}
    task_acc = tset.get("accuracy")
    task_total = int(tset.get("total", 0))

    sanity_passed: bool | None = None
    if task_acc is not None and task_total > 0:
        if reference_task_accuracy is not None:
            sanity_passed = float(task_acc) >= (float(reference_task_accuracy) - sanity_drop_tolerance)
        else:
            sanity_passed = None  # Cannot pass sanity gate without a reference!

    if not agreement or agreement.get("status") != "verified":
        reason = (agreement or {}).get("status") or "no_reference_provided"
        return {
            "quality_class": "Unverified",
            "reason": reason,
            "positions_compared": int((agreement or {}).get("positions_compared", 0)),
            "non_near_tie_flips": (agreement or {}).get("non_near_tie_flips"),
            "non_near_tie_flip_rate": (agreement or {}).get("non_near_tie_flip_rate"),
            "task_accuracy": task_acc,
            "task_total": task_total,
            "task_sanity_passed": sanity_passed,
        }

    non_nt = int(agreement["non_near_tie_flips"])
    flip_rate = float(agreement["non_near_tie_flip_rate"])
    positions = int(agreement["positions_compared"])

    if non_nt == 0:
        qclass = "Exact"
    elif flip_rate <= near_exact_max_flip_rate:
        qclass = "Near-exact"
    else:
        qclass = "Lossy"

    return {
        "quality_class": qclass,
        "positions_compared": positions,
        "requests_compared": agreement.get("requests_compared"),
        "exact_matches": agreement.get("exact_matches"),
        "near_tie_flips": agreement.get("near_tie_flips"),
        "non_near_tie_flips": non_nt,
        "non_near_tie_flip_rate": flip_rate,
        "raw_agreement_rate": agreement.get("raw_agreement_rate"),
        "near_tie_margin_nats": agreement.get("near_tie_margin_nats"),
        "per_condition": agreement.get("per_condition"),
        "task_accuracy": task_acc,
        "task_total": task_total,
        "task_sanity_passed": sanity_passed,
        "thresholds_used": {
            "min_positions": 1000,
            "exact_non_near_tie_flips": 0,
            "near_exact_max_flip_rate": near_exact_max_flip_rate,
            "task_sanity_drop_tolerance": sanity_drop_tolerance,
        },
    }


def score_cell(cell: dict[str, Any], *, require_short_decode_min: bool = False) -> dict[str, Any]:
    """Score one chat/doc/load_curve cell: excludes mismatches, checks void >5%, matches chip tok/s."""
    if cell.get("status") == "not_supported_by_recipe":
        return {"status": "not_supported_by_recipe", "recipe_max_context": cell.get("recipe_max_context")}

    reqs = cell.get("requests") or []
    n_total = len(reqs)
    n_mismatch = sum(1 for r in reqs if r.get("prompt_parity") == "mismatch" or r.get("template_differs"))
    n_unchecked = sum(1 for r in reqs if r.get("prompt_parity") == "unchecked")

    # Exclude BOTH invalid fixed-work AND prompt-mismatch requests from every aggregate!
    valid_reqs = [
        r for r in reqs
        if r.get("valid_fixed_work")
        and r.get("prompt_parity") != "mismatch"
        and not r.get("template_differs")
        and r.get("t_nth_s")
        and r.get("t_first_s") is not None
    ]
    n_valid = len(valid_reqs)
    n_invalid = n_total - n_valid
    invalid_rate = (n_invalid / n_total) if n_total > 0 else 1.0
    unchecked_rate = (n_unchecked / n_total) if n_total > 0 else 1.0
    cell_void = (n_total == 0) or (invalid_rate > 0.05)

    ttfts_ms: list[float] = []
    t_nths_s: list[float] = []
    e2e_user_rates: list[float] = []
    decode_user_rates: list[float] = []
    eff_itls_ms: list[float] = []
    burst_sizes: list[float] = []
    tokens_per_pass_list: list[float] = []
    passes_per_s_list: list[float] = []
    all_gaps_ms: list[float] = []
    prompt_tokens_list: list[int] = []
    cached_tokens_list: list[int] = []

    total_target_tokens = 0
    total_generated_tokens = 0
    buffered_reqs = 0
    for r in valid_reqs:
        target_n = int(r["target_tokens"])
        gen_n = int(r.get("client_total_tokens") or target_n)
        total_target_tokens += target_n
        total_generated_tokens += gen_n
        t_first = float(r["t_first_s"])
        t_nth = float(r["t_nth_s"])
        ttfts_ms.append(t_first * 1000.0)
        t_nths_s.append(t_nth)
        e2e_user_rates.append(target_n / max(1e-6, t_nth))
        dec_span = max(1e-6, t_nth - t_first)
        dec_rate = max(1, target_n - 1) / dec_span
        decode_user_rates.append(dec_rate)
        eff_itls_ms.append((dec_span * 1000.0) / max(1, target_n - 1))
        tpc = [int(x) for x in (r.get("tokens_per_chunk") or []) if int(x) > 0]
        med_tpc = float(statistics.median(tpc)) if tpc else 1.0
        if tpc:
            burst_sizes.append(med_tpc)
        gaps = [float(g) for g in (r.get("inter_chunk_gaps_ms") or [])]
        all_gaps_ms.extend(gaps)
        # Fixed-size multi-token HTTP chunk buffering (e.g. oMLX 16 tok/chunk) masks per-pass timing;
        # guard against reporting buffer size as speculative tokens/pass.
        if med_tpc > 1.5:
            buffered_reqs += 1
        else:
            passes = 1 + sum(1 for g in gaps if g > 2.0)
            tpp = target_n / max(1, passes)
            tokens_per_pass_list.append(tpp)
            passes_per_s_list.append(dec_rate / max(1e-6, tpp))
        pt = r.get("server_prompt_tokens") or r.get("expected_prompt_tokens")
        if isinstance(pt, int) and pt > 0:
            prompt_tokens_list.append(pt)
        ct = r.get("cached_tokens")
        if isinstance(ct, int):
            cached_tokens_list.append(ct)

    # Matched numerator & denominator: total client-generated tokens during cell_wall_s!
    cell_wall_s = float(cell.get("cell_wall_s") or 0.0)
    chip_tok_s = (total_generated_tokens / cell_wall_s) if (cell_wall_s > 0 and n_valid > 0) else 0.0

    below_min = bool(require_short_decode_min and (n_valid < 10 or total_target_tokens < 2000))

    return {
        "status": "void" if cell_void else ("smoke_only" if below_min else "ok"),
        "concurrency": int(cell.get("concurrency", 1)),
        "n_requests": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "invalid_rate": round(invalid_rate, 4),
        "cell_void": cell_void,
        "void_reason": (f"invalid_or_mismatch_rate={invalid_rate:.1%}>5%" if cell_void else None),
        "prompt_parity_mismatch_count": n_mismatch,
        "prompt_parity_unchecked_count": n_unchecked,
        "unverified_work": unchecked_rate > 0.05,
        "template_differs": n_mismatch > 0,
        "total_valid_target_tokens": total_target_tokens,
        "total_generated_tokens": total_generated_tokens,
        "cell_wall_s": round(cell_wall_s, 4),
        "tok_s_per_chip": round(chip_tok_s, 2),
        "e2e_user_tok_s_p50": round(_percentile(e2e_user_rates, 50) or 0.0, 2),
        "decode_user_tok_s_p50": round(_percentile(decode_user_rates, 50) or 0.0, 2),
        "ttft_ms_p50": round(_percentile(ttfts_ms, 50) or 0.0, 2),
        "ttft_ms_p95": round(_percentile(ttfts_ms, 95) or 0.0, 2),
        "time_to_nth_s_p50": round(_percentile(t_nths_s, 50) or 0.0, 4),
        "mean_effective_itl_ms_p50": round(_percentile(eff_itls_ms, 50) or 0.0, 3),
        "median_tokens_per_chunk": round(_percentile(burst_sizes, 50) or 0.0, 2),
        "stream_buffered": bool(n_valid > 0 and (buffered_reqs / n_valid) > 0.5),
        "tokens_per_pass_p50": round(_percentile(tokens_per_pass_list, 50), 2) if tokens_per_pass_list else None,
        "passes_per_s_p50": round(_percentile(passes_per_s_list, 50), 2) if passes_per_s_list else None,
        "inter_chunk_stall_p95_ms": round(_percentile(all_gaps_ms, 95) or 0.0, 2),
        "inter_chunk_stall_p99_ms": round(_percentile(all_gaps_ms, 99) or 0.0, 2),
        "median_prompt_tokens": int(statistics.median(prompt_tokens_list)) if prompt_tokens_list else None,
        "median_cached_tokens": int(statistics.median(cached_tokens_list)) if cached_tokens_list else None,
    }


def _score_agent_session(
    sess: dict[str, Any],
    *,
    physics: ModelPhysics | None = None,
    probe: DeviceProbe | None = None,
) -> dict[str, Any]:
    turns = sess.get("turns") or []
    n_total = len(turns)
    n_mismatch = sum(1 for t in turns if t.get("prompt_parity") == "mismatch" or t.get("template_differs"))
    n_valid = sum(1 for t in turns if t.get("valid_fixed_work") and t.get("prompt_parity") != "mismatch" and not t.get("template_differs"))
    invalid_rate = ((n_total - n_valid) / n_total) if n_total > 0 else 1.0
    comp_turns = [t for t in turns if t.get("is_compaction_turn") and t.get("t_first_s") is not None]
    non_comp_ttft = [float(t["t_first_s"]) * 1000.0 for t in turns[1:] if not t.get("is_compaction_turn") and t.get("t_first_s") is not None]
    cached_dec_rates: list[float] = []
    cached_tpp: list[float] = []
    for t in turns[1:]:
        if t.get("t_first_s") is None or not t.get("t_nth_s") or not t.get("target_tokens"):
            continue
        tn = int(t["target_tokens"])
        span = max(1e-6, float(t["t_nth_s"]) - float(t["t_first_s"]))
        cached_dec_rates.append(max(1, tn - 1) / span)
        gaps = [float(g) for g in (t.get("inter_chunk_gaps_ms") or [])]
        passes = 1 + sum(1 for g in gaps if g > 2.0)
        cached_tpp.append(tn / max(1, passes))

    # Ideal hardware time: assumes 100% prefix-cache hit on prior turns (except turn 0 & compaction)
    # + compute floor on new tokens + single-stream BW decode floor at turn context.
    ideal_wall_s = None
    if physics is not None and probe is not None and turns:
        ideal_sum = 0.0
        prev_pt = 0
        ok_all = True
        for idx, t in enumerate(turns):
            pt = t.get("server_prompt_tokens") or t.get("expected_prompt_tokens")
            ntok = int(t.get("target_tokens") or 0)
            if not isinstance(pt, int) or pt <= 0 or ntok <= 0:
                ok_all = False
                break
            cached_ideal = 0 if (idx == 0 or t.get("is_compaction_turn")) else min(prev_pt, pt - 1)
            pf = prefill_compute_estimate_s(physics, probe, prompt_tokens=pt, cached_prefix_tokens=cached_ideal)
            dec = single_stream_decode_bound_tok_s(physics, probe, context_tokens=pt)
            if pf is None:
                ok_all = False
                break
            ideal_sum += float(pf["estimated_compute_floor_s"]) + (ntok / float(dec["bw_bound_tok_s"]))
            prev_pt = pt + ntok
        if ok_all and ideal_sum > 0:
            ideal_wall_s = round(ideal_sum, 4)

    active_s = round(float(sess.get("active_inference_wall_s") or 0.0), 4)
    headroom_pct = round((ideal_wall_s / active_s) * 100.0, 2) if (ideal_wall_s and active_s > 0) else None

    return {
        "session_id": sess.get("session_id"),
        "n_turns": n_total,
        "n_valid_turns": n_valid,
        "cell_void": invalid_rate > 0.05,
        "template_differs": n_mismatch > 0,
        "total_wall_s": round(float(sess.get("total_wall_s") or 0.0), 4),
        "active_inference_wall_s": active_s,
        "ideal_hardware_wall_s": ideal_wall_s,
        "agent_headroom_pct": headroom_pct,
        "pause_total_s": round(float(sess.get("pause_total_s") or 0.0), 4),
        "cached_turn_ttft_p50_ms": round(_percentile(non_comp_ttft, 50) or 0.0, 2) if non_comp_ttft else None,
        "cached_turn_decode_tok_s_p50": round(_percentile(cached_dec_rates, 50) or 0.0, 2) if cached_dec_rates else None,
        "cached_turn_tokens_per_pass_p50": round(_percentile(cached_tpp, 50) or 0.0, 2) if cached_tpp else None,
        "compaction_turn_ttft_ms": round(float(comp_turns[0]["t_first_s"]) * 1000.0, 2) if comp_turns else None,
    }


def score_run(
    run_data: dict[str, Any],
    *,
    reference_data: dict[str, Any] | None = None,
    task_verify_data: dict[str, Any] | None = None,
    reference_task_accuracy: float | None = None,
) -> dict[str, Any]:
    """Produce full post-hoc Local Inference Bench scorecard."""
    repeats = run_data.get("repeats") or []
    if not repeats:
        raise ValueError("Run receipt contains zero repeats.")

    # Verify pack_sha256 consistency across run & task_verify if provided
    run_pack_sha = (run_data.get("pack") or {}).get("pack_sha256")
    if task_verify_data and task_verify_data.get("pack_sha256") and run_pack_sha:
        if task_verify_data["pack_sha256"] != run_pack_sha:
            raise ValueError(f"Pack SHA mismatch: run={run_pack_sha} vs task_verify={task_verify_data['pack_sha256']}")

    mp_raw = run_data.get("model_physics")
    dp_raw = run_data.get("device_probe")
    physics = None
    if isinstance(mp_raw, dict):
        d = dict(mp_raw)
        d["safetensors_files"] = tuple(d.get("safetensors_files") or ())
        d.setdefault("weight_content_hashes", {})
        physics = ModelPhysics(**d)
    probe = DeviceProbe(**dp_raw) if isinstance(dp_raw, dict) else None

    # Measured quality directly from TIMED outputs against shipped offline reference!
    agreement = score_timed_outputs_against_reference(run_data, reference_data) if reference_data else None
    quality = classify_quality(agreement, task_verify_data, reference_task_accuracy=reference_task_accuracy)

    chat_cells: list[dict[str, Any]] = []
    doc_by_depth: dict[str, list[dict[str, Any]]] = {}
    agent_runs: list[dict[str, Any]] = []
    swarm_by_b: dict[str, list[dict[str, Any]]] = {}
    lc_chat_by_b: dict[str, list[dict[str, Any]]] = {}
    lc_doc_by_b: dict[str, list[dict[str, Any]]] = {}
    peak_mem_vals: list[float] = []
    any_swapped = False
    max_swap_delta_mb = 0.0
    startup_vals: list[float] = []

    for rep in repeats:
        sc = rep.get("scenarios") or {}
        mem = rep.get("memory") or {}
        pm = mem.get("peak_phys_footprint_gb") if mem.get("peak_phys_footprint_gb") is not None else mem.get("peak_rss_gb")
        if pm is not None and float(pm) > 0:
            peak_mem_vals.append(float(pm))
        if mem.get("swapped"):
            any_swapped = True
        if mem.get("swap_delta_mb") is not None:
            max_swap_delta_mb = max(max_swap_delta_mb, float(mem["swap_delta_mb"]))
        cs = rep.get("cold_start") or {}
        if cs.get("server_startup_s") is not None:
            startup_vals.append(float(cs["server_startup_s"]))

        if "chat" in sc:
            chat_cells.append(score_cell(sc["chat"], require_short_decode_min=True))
        if "document" in sc:
            for depth, cell in (sc["document"] or {}).items():
                doc_by_depth.setdefault(depth, []).append(score_cell(cell, require_short_decode_min=False))
        if "agent_session" in sc:
            ag = sc["agent_session"]
            sessions = ag.get("sessions") if isinstance(ag, dict) and "sessions" in ag else [ag]
            for s in sessions:
                agent_runs.append(_score_agent_session(s, physics=physics, probe=probe))
        if "swarm" in sc:
            for bkey, sw in (sc["swarm"] or {}).items():
                s_scores = [_score_agent_session(s) for s in (sw.get("sessions") or [])]
                swarm_by_b.setdefault(bkey, []).append({
                    "concurrency": int(sw.get("concurrency", 0)),
                    "swarm_wall_s": round(float(sw.get("swarm_wall_s") or 0.0), 4),
                    "any_void": any(x["cell_void"] for x in s_scores),
                    "any_template_differs": any(x["template_differs"] for x in s_scores),
                })
        if "load_curve" in sc:
            lc = sc["load_curve"] or {}
            for bkey, cell in (lc.get("chat") or {}).items():
                lc_chat_by_b.setdefault(bkey, []).append(score_cell(cell, require_short_decode_min=True))
            for bkey, cell in (lc.get("doc_8k") or {}).items():
                lc_doc_by_b.setdefault(bkey, []).append(score_cell(cell, require_short_decode_min=False))

    chat_summary: dict[str, Any] | None = None
    if chat_cells:
        valid_c = [c for c in chat_cells if not c["cell_void"]]
        e2e_agg = _aggregate_across_repeats([c["e2e_user_tok_s_p50"] for c in valid_c])
        dec_agg = _aggregate_across_repeats([c["decode_user_tok_s_p50"] for c in valid_c])
        ttft_agg = _aggregate_across_repeats([c["ttft_ms_p50"] for c in valid_c])
        itl_agg = _aggregate_across_repeats([c["mean_effective_itl_ms_p50"] for c in valid_c])
        stall_agg = _aggregate_across_repeats([c["inter_chunk_stall_p99_ms"] for c in valid_c])
        burst_agg = _aggregate_across_repeats([c["median_tokens_per_chunk"] for c in valid_c])
        tpp_agg = _aggregate_across_repeats([c["tokens_per_pass_p50"] for c in valid_c if c.get("tokens_per_pass_p50")])
        pps_agg = _aggregate_across_repeats([c["passes_per_s_p50"] for c in valid_c if c.get("passes_per_s_p50")])

        limit_diag = None
        if physics is not None and probe is not None and dec_agg["median"] is not None:
            ctx_vals = [c["median_prompt_tokens"] for c in valid_c if c.get("median_prompt_tokens")]
            ctx_tok = int(statistics.median(ctx_vals)) if ctx_vals else 128
            bound = single_stream_decode_bound_tok_s(physics, probe, context_tokens=ctx_tok)
            share_pct = round((float(dec_agg["median"]) / bound["bw_bound_tok_s"]) * 100.0, 2)
            is_buffered = any(c.get("stream_buffered") for c in valid_c)
            if is_buffered or tpp_agg["median"] is None:
                tpp_med = None
                pps_med = None
                pass_bw_share = None
            else:
                tpp_med = float(tpp_agg["median"])
                pps_med = float(pps_agg["median"]) if pps_agg["median"] else (float(dec_agg["median"]) / max(1e-6, tpp_med))
                pass_bw_share = round((pps_med / bound["bw_bound_tok_s"]) * 100.0, 1)
            limit_diag = {
                **bound,
                "decode_limit_share_pct": share_pct,
                "x_1tok_floor": round(share_pct / 100.0, 2),
                "stream_buffered": is_buffered,
                "passes_per_s": round(pps_med, 2) if pps_med is not None else None,
                "tokens_per_pass": round(tpp_med, 2) if tpp_med is not None else None,
                "pass_bw_share_pct": pass_bw_share,
                "above_100pct_flag": "more_than_one_token_per_pass_or_measurement_error" if share_pct > 100.0 else None,
            }

        chat_summary = {
            "status": "void" if any(c["cell_void"] for c in chat_cells) else ("smoke_only" if any(c["status"] == "smoke_only" for c in chat_cells) else "ok"),
            "any_void": any(c["cell_void"] for c in chat_cells),
            "any_template_differs": any(c["template_differs"] for c in chat_cells),
            "any_unverified_work": any(c["unverified_work"] for c in chat_cells),
            "ttft_ms": ttft_agg,
            "e2e_user_tok_s": e2e_agg,
            "decode_user_tok_s": dec_agg,
            "mean_effective_itl_ms": itl_agg,
            "inter_chunk_stall_p99_ms": stall_agg,
            "median_tokens_per_chunk": burst_agg,
            "tokens_per_pass": tpp_agg,
            "passes_per_s": pps_agg,
            "single_stream_limit_diagnostic": limit_diag,
        }

    doc_summary: dict[str, Any] = {}
    for depth, cells in sorted(doc_by_depth.items()):
        if all(c.get("status") == "not_supported_by_recipe" for c in cells):
            doc_summary[depth] = {"status": "not_supported_by_recipe"}
            continue
        valid_d = [c for c in cells if not c.get("cell_void") and c.get("status") != "not_supported_by_recipe"]
        ttft_agg = _aggregate_across_repeats([c["ttft_ms_p50"] / 1000.0 for c in valid_d])
        pt_vals = [c["median_prompt_tokens"] for c in valid_d if c.get("median_prompt_tokens")]
        prefill_est = None
        if physics is not None and probe is not None and ttft_agg["median"] and pt_vals:
            est = prefill_compute_estimate_s(physics, probe, prompt_tokens=int(statistics.median(pt_vals)))
            if est:
                est["implied_efficiency_pct"] = round((est["estimated_compute_floor_s"] / max(1e-6, float(ttft_agg["median"]))) * 100.0, 2)
                prefill_est = est
        doc_summary[depth] = {
            "any_void": any(c.get("cell_void") for c in cells),
            "any_template_differs": any(c.get("template_differs") for c in cells),
            "ttft_s": ttft_agg,
            "e2e_user_tok_s": _aggregate_across_repeats([c["e2e_user_tok_s_p50"] for c in valid_d]),
            "prefill_compute_estimate": prefill_est,
        }

    agent_summary = None
    if agent_runs:
        valid_a = [a for a in agent_runs if not a["cell_void"]]
        ideal_vals = [a["ideal_hardware_wall_s"] for a in valid_a if a.get("ideal_hardware_wall_s") is not None]
        pct_vals = [a["agent_headroom_pct"] for a in valid_a if a.get("agent_headroom_pct") is not None]
        c_dec_vals = [a["cached_turn_decode_tok_s_p50"] for a in valid_a if a.get("cached_turn_decode_tok_s_p50") is not None]
        c_tpp_vals = [a["cached_turn_tokens_per_pass_p50"] for a in valid_a if a.get("cached_turn_tokens_per_pass_p50") is not None]
        agent_summary = {
            "sessions_evaluated": len(agent_runs),
            "distinct_sessions": len({a["session_id"] for a in agent_runs}),
            "any_void": any(a["cell_void"] for a in agent_runs),
            "any_template_differs": any(a["template_differs"] for a in agent_runs),
            "active_inference_wall_s": _aggregate_across_repeats([a["active_inference_wall_s"] for a in valid_a]),
            "ideal_hardware_wall_s": _aggregate_across_repeats(ideal_vals) if ideal_vals else None,
            "headroom_pct": _aggregate_across_repeats(pct_vals) if pct_vals else None,
            "cached_turn_decode_tok_s": _aggregate_across_repeats(c_dec_vals) if c_dec_vals else None,
            "cached_turn_tokens_per_pass": _aggregate_across_repeats(c_tpp_vals) if c_tpp_vals else None,
            "total_wall_s": _aggregate_across_repeats([a["total_wall_s"] for a in valid_a]),
            "pause_total_s": _aggregate_across_repeats([a["pause_total_s"] for a in valid_a]),
        }

    swarm_summary: dict[str, Any] = {}
    for bkey, runs in sorted(swarm_by_b.items()):
        valid_s = [r for r in runs if not r["any_void"]]
        swarm_summary[bkey] = {
            "any_void": any(r["any_void"] for r in runs),
            "any_template_differs": any(r["any_template_differs"] for r in runs),
            "swarm_wall_s": _aggregate_across_repeats([r["swarm_wall_s"] for r in valid_s]),
        }

    load_curve_summary: dict[str, Any] = {"chat": {}, "doc_8k": {}}
    for label, src in (("chat", lc_chat_by_b), ("doc_8k", lc_doc_by_b)):
        for bkey, cells in sorted(src.items(), key=lambda kv: int(kv[0][1:])):
            valid_lc = [c for c in cells if not c["cell_void"]]
            chip_agg = _aggregate_across_repeats([c["tok_s_per_chip"] for c in valid_lc])
            bw_diag = None
            if label == "chat" and physics is not None and probe is not None and chip_agg["median"] is not None:
                ctx_vals = [c["median_prompt_tokens"] for c in valid_lc if c.get("median_prompt_tokens")]
                ctx_tok = int(statistics.median(ctx_vals)) if ctx_vals else 128
                mb = multi_stream_decode_bound_tok_s(physics, probe, concurrency=int(bkey[1:]), context_tokens=ctx_tok)
                bw_pct = round((float(chip_agg["median"]) / mb["bw_bound_chip_tok_s"]) * 100.0, 1)
                bw_diag = {
                    **mb,
                    "bw_share_pct": bw_pct,
                    "x_1tok_floor": round(bw_pct / 100.0, 2),
                }
            load_curve_summary[label][bkey] = {
                "concurrency": int(bkey[1:]),
                "status": "void" if any(c["cell_void"] for c in cells) else ("smoke_only" if any(c["status"] == "smoke_only" for c in cells) else "ok"),
                "any_void": any(c["cell_void"] for c in cells),
                "any_template_differs": any(c["template_differs"] for c in cells),
                "any_unverified_work": any(c["unverified_work"] for c in cells),
                "tok_s_per_chip": chip_agg,
                "bw_ceiling_diagnostic": bw_diag,
                "e2e_user_tok_s": _aggregate_across_repeats([c["e2e_user_tok_s_p50"] for c in valid_lc]),
                "decode_user_tok_s": _aggregate_across_repeats([c["decode_user_tok_s_p50"] for c in valid_lc]),
                "ttft_ms": _aggregate_across_repeats([c["ttft_ms_p50"] for c in valid_lc]),
            }

    recipe = (run_data.get("target") or {}).get("recipe") or {}
    mem_budget = recipe.get("memory_budget_gb")
    peak_mem_max = max(peak_mem_vals) if peak_mem_vals else None
    smoke_only = bool((run_data.get("pack") or {}).get("smoke_only") or len(repeats) < 3)

    return {
        "schema_version": "local_inference_bench_scorecard_1",
        "smoke_only": smoke_only,
        "pack": run_data.get("pack"),
        "git": run_data.get("git"),
        "engine": {
            "recipe_id": recipe.get("recipe_id") or "ad_hoc_base_url",
            "engine_name": recipe.get("engine_name") or (run_data.get("target") or {}).get("base_url"),
            "track": recipe.get("track") or "unspecified",
            "model_id": (run_data.get("target") or {}).get("model_id"),
            "drafter": recipe.get("drafter"),
            "weights_note": recipe.get("weights_note"),
            "extra_memory_gb": recipe.get("extra_memory_gb"),
            "memory_budget_gb": mem_budget,
            "peak_phys_footprint_gb_max": round(peak_mem_max, 3) if peak_mem_max is not None else None,
            "within_memory_budget": (peak_mem_max <= float(mem_budget)) if (peak_mem_max is not None and mem_budget) else None,
            "any_swapped": any_swapped,
            "max_swap_delta_mb": round(max_swap_delta_mb, 2),
            "engine_source_sha256": run_data.get("engine_source_sha256") or {},
            "cold_startup_s": _aggregate_across_repeats(startup_vals) if startup_vals else None,
            "weight_content_hashes": (mp_raw or {}).get("weight_content_hashes"),
            "bits": (mp_raw or {}).get("bits"),
            "quant_format": (mp_raw or {}).get("quant_format"),
        },
        "quality": quality,
        "host_busy_flagged": bool(
            (run_data.get("host_before") or {}).get("busy_machine_flagged")
            or (run_data.get("host_after") or {}).get("busy_machine_flagged")
        ),
        "five_line_summary": {
            "1_agent_session": agent_summary,
            "2_swarm": swarm_summary,
            "3_chat": chat_summary,
            "4_document": doc_summary,
            "5_load_curve": load_curve_summary,
        },
    }


def score_files(
    run_path: Path | str,
    *,
    reference_path: Path | str | None = None,
    task_verify_path: Path | str | None = None,
    reference_verify_path: Path | str | None = None,
) -> dict[str, Any]:
    run_data = json.loads(Path(run_path).read_text(encoding="utf-8"))
    ref_data = json.loads(Path(reference_path).read_text(encoding="utf-8")) if reference_path else None
    ver_data = json.loads(Path(task_verify_path).read_text(encoding="utf-8")) if task_verify_path else None
    ref_acc = None
    if reference_verify_path:
        ref_ver = json.loads(Path(reference_verify_path).read_text(encoding="utf-8"))
        ref_acc = (ref_ver.get("task_set") or {}).get("accuracy")
    return score_run(run_data, reference_data=ref_data, task_verify_data=ver_data, reference_task_accuracy=ref_acc)
