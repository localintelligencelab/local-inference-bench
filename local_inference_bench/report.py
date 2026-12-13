"""Local Inference Bench Simplified Headroom Scorecard & Detail Report .

Top table: 4 intuitive hardware-headroom numbers + 1 Yes/No Output OK check you can read in 3 seconds:
  1. Output OK? (Yes — within stock noise / No — Lossy / Separate weights)
  2. 1-Stream Decode (% of DRAM BW ceiling + tok/s)
  3. 4-Stream Decode (% of 4-stream BW ceiling + tok/s/chip & tok/s/user)
  4. Prompt Reading 8K/32K (% of compute floor + TTFT s)
  5. Agent Session (% of ideal hardware time + active wall s)

Detailed tables (Load Curve, Swarm, Memory, Burst/Stall, Raw Flips) sit cleanly underneath.
"""
from __future__ import annotations

from typing import Any


def _fmt_val(agg: dict[str, Any] | None, unit: str = "", digits: int = 1, show_n1: bool = False) -> str:
    if not agg or agg.get("median") is None:
        return "not run"
    med = float(agg["median"])
    n = int(agg.get("n_repeats", 1))
    if n == 1:
        return f"{med:.{digits}f}{unit}" + (" (n=1)" if show_n1 else "")
    flag = " ⚠️>5%" if agg.get("spread_flagged") else ""
    return f"{med:.{digits}f}{unit} [{float(agg['min']):.{digits}f}–{float(agg['max']):.{digits}f}]{flag}"


def _format_output_ok(eng: dict[str, Any], qual: dict[str, Any]) -> str:
    tacc = f"{float(qual['task_accuracy'])*100:.0f}% tasks" if qual.get("task_accuracy") is not None else None
    if eng.get("weights_note"):
        return f"Separate weights ({tacc})" if tacc else "Separate weights"
    qclass = str(qual.get("quality_class", "Unverified"))
    if qclass == "Exact":
        return "**Yes** *(within stock noise)*"
    if qclass == "Near-exact":
        rate = float(qual.get("non_near_tie_flip_rate") or 0.0) * 100.0
        return f"Near-exact ({rate:.2f}% flips)"
    if qclass == "Lossy":
        return f"**No** *(Lossy{', ' + tacc if tacc else ''})*"
    return "Unverified"


def render_markdown_report(scorecards: list[dict[str, Any]]) -> str:
    any_smoke = any(sc.get("smoke_only") for sc in scorecards)
    lines: list[str] = ["# Local Inference Bench — Hardware Headroom Scorecard", ""]
    if any_smoke:
        lines.append("> **SMOKE PROFILE (`n=1`, reduced cells)** — full `3×` repeat runs required for publication.")
        lines.append("")

    has_d32 = any("32k" in ((sc.get("five_line_summary") or {}).get("4_document") or {}) for sc in scorecards)
    doc_col_name = "Prompt 32K (% Silicon)" if has_d32 else "Prompt 8K (% Silicon)"

    # Index non-drafted baseline scorecards by model_id so drafted rows cleanly decompose:
    #   x_1tok_floor = Silicon_BW_% * Spec_Gain_x (keeping hardware efficiency strictly 0-100%).
    plain_by_model: dict[str, dict[str, Any]] = {}
    for sc in scorecards:
        eng = sc.get("engine") or {}
        mid = eng.get("model_id")
        if mid and not eng.get("drafter") and not eng.get("weights_note"):
            prev = plain_by_model.get(mid)
            # Prefer tuned non-drafted baseline if multiple exist (best plain silicon efficiency).
            if prev is None or eng.get("track") == "tuned":
                plain_by_model[mid] = sc

    lines.append(
        f"| Engine | Output OK? | 1-Stream Decode (× 1-Tok Floor) | 4-Stream Decode (× 1-Tok Floor) | {doc_col_name} | Agent Session (× Ideal) | Peak Mem |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    for sc in scorecards:
        eng = sc.get("engine") or {}
        qual = sc.get("quality") or {}
        fl = sc.get("five_line_summary") or {}
        is_draft = bool(eng.get("drafter"))
        plain_sc = plain_by_model.get(eng.get("model_id") or "") if is_draft else None

        out_ok = _format_output_ok(eng, qual)

        # 1. 1-Stream Decode: stream-derived (pass_bw_share_pct % pass BW x tok/pass) — works on every engine!
        ch = fl.get("3_chat") or {}
        lim = ch.get("single_stream_limit_diagnostic")
        if ch and lim:
            x1 = float(lim.get("x_1tok_floor", lim["decode_limit_share_pct"] / 100.0))
            tok1 = _fmt_val(ch.get("decode_user_tok_s") or ch.get("e2e_user_tok_s"), " tok/s", 0)
            pass_bw = lim.get("pass_bw_share_pct")
            tpp = lim.get("tokens_per_pass")
            if pass_bw is not None and tpp is not None:
                d1_s = f"**{x1:.2f}×** ({tok1}; {float(pass_bw):.0f}% pass BW × {float(tpp):.2f} tok/pass)"
            elif lim.get("stream_buffered"):
                chunk_med = (ch.get("median_tokens_per_chunk") or {}).get("median")
                c_lbl = f"{float(chunk_med):.0f} tok/chunk" if chunk_med else "buffered"
                d1_s = f"**{x1:.2f}×** ({tok1}; buffered {c_lbl})"
            elif is_draft:
                decomp = "draft"
                if plain_sc is not None:
                    p_ch = (plain_sc.get("five_line_summary") or {}).get("3_chat") or {}
                    p_lim = p_ch.get("single_stream_limit_diagnostic")
                    p_dec = (p_ch.get("decode_user_tok_s") or {}).get("median")
                    c_dec = (ch.get("decode_user_tok_s") or {}).get("median")
                    if p_lim and p_dec and c_dec and float(p_dec) > 0:
                        sil_pct = min(100.0, float(p_lim["decode_limit_share_pct"]))
                        spec_x = float(c_dec) / float(p_dec)
                        decomp = f"{sil_pct:.0f}% BW × {spec_x:.2f}× draft"
                d1_s = f"**{x1:.2f}×** ({tok1}; {decomp})"
            else:
                sil_pct = min(100.0, float(lim["decode_limit_share_pct"]))
                d1_s = f"**{x1:.2f}×** ({tok1}, {sil_pct:.0f}% BW)"
        elif ch:
            d1_s = _fmt_val(ch.get("e2e_user_tok_s"), " tok/s", 1)
        else:
            d1_s = "not run"

        # 2. 4-Stream Decode (× 1-Tok MoE-aware BW Floor + chip / user)
        lc_chat = ((fl.get("5_load_curve") or {}).get("chat") or {})
        b4 = lc_chat.get("b4")
        if b4 and b4.get("bw_ceiling_diagnostic"):
            diag4 = b4["bw_ceiling_diagnostic"]
            x4 = float(diag4.get("x_1tok_floor", diag4["bw_share_pct"] / 100.0))
            bw_lbl = "MoE BW" if diag4.get("moe_aware") else "BW"
            rates4 = f"{_fmt_val(b4.get('tok_s_per_chip'), '', 0)} chip / {_fmt_val(b4.get('e2e_user_tok_s'), '', 0)} usr"
            if is_draft:
                decomp4 = "draft"
                if plain_sc is not None:
                    p_b4 = (((plain_sc.get("five_line_summary") or {}).get("5_load_curve") or {}).get("chat") or {}).get("b4")
                    if p_b4 and p_b4.get("bw_ceiling_diagnostic") and (p_b4.get("tok_s_per_chip") or {}).get("median") and (b4.get("tok_s_per_chip") or {}).get("median"):
                        sil4 = min(100.0, float(p_b4["bw_ceiling_diagnostic"]["bw_share_pct"]))
                        spec4 = float(b4["tok_s_per_chip"]["median"]) / float(p_b4["tok_s_per_chip"]["median"])
                        decomp4 = f"{sil4:.0f}% {bw_lbl} × {spec4:.2f}× draft"
                d4_s = f"**{x4:.2f}×** ({rates4}; {decomp4})"
            else:
                sil4 = min(100.0, float(diag4["bw_share_pct"]))
                d4_s = f"**{x4:.2f}×** ({rates4}, {sil4:.0f}% {bw_lbl})"
        elif b4:
            d4_s = f"{_fmt_val(b4.get('tok_s_per_chip'), ' chip', 0)} / {_fmt_val(b4.get('e2e_user_tok_s'), ' usr', 0)}"
        else:
            d4_s = "not run"

        # 3. Prompt Reading (strictly 0-100% compute floor + TTFT s)
        docs = fl.get("4_document") or {}
        d_node = docs.get("32k") if has_d32 else docs.get("8k")
        if d_node and d_node.get("status") == "not_supported_by_recipe":
            doc_s = "not supported"
        elif d_node and d_node.get("prefill_compute_estimate"):
            pe = d_node["prefill_compute_estimate"]
            doc_s = f"**{pe['implied_efficiency_pct']:.0f}%** ({_fmt_val(d_node.get('ttft_s'), 's', 2)})"
        elif d_node:
            doc_s = _fmt_val(d_node.get("ttft_s"), "s", 2)
        else:
            doc_s = "not run"

        # 4. Agent Session (× ideal 1-token hardware time + active wall s)
        ag = fl.get("1_agent_session") or {}
        if ag and ag.get("headroom_pct") and ag["headroom_pct"].get("median") is not None:
            ag_x = float(ag["headroom_pct"]["median"]) / 100.0
            ag_s = f"**{ag_x:.2f}×** ({_fmt_val(ag.get('active_inference_wall_s'), 's', 1)})"
        elif ag:
            ag_s = _fmt_val(ag.get("active_inference_wall_s"), "s", 1)
        else:
            ag_s = "not run"

        fp = eng.get("peak_phys_footprint_gb_max")
        swap_flag = " ⚠️SWAPPED" if eng.get("any_swapped") else ""
        mem_s = f"{fp:.1f} GB{swap_flag}" if fp is not None else f"unmeasured{swap_flag}"

        lines.append(f"| {eng.get('engine_name')} | {out_ok} | {d1_s} | {d4_s} | {doc_s} | {ag_s} | {mem_s} |")

    lines.extend([
        "",
        "*Notes: Decode `× 1-Tok Floor` = measured speed divided by the 1-token-per-pass DRAM bandwidth floor (`<1.00×` below the 1-token silicon ceiling; `>1.00×` speculative drafting broke past the 1-token DRAM wall). Silicon BW `%` is strictly bounded `0–100%` (using expected unique experts `E*(1-(1-k/E)^B)` for MoE 4-stream). Prompt `% Silicon` = Q4 prefill compute floor (`0–100%`). Agent `× Ideal` = 1-token hardware floor assuming 100% prefix-cache retention (except compaction). `Peak Mem` is macOS unified `phys_footprint`.*",
        "",
        "## Detailed Breakdown (Load Curve, Swarm & Plumbing Diagnostics)",
        "",
    ])

    for sc in scorecards:
        eng = sc.get("engine") or {}
        qual = sc.get("quality") or {}
        fl = sc.get("five_line_summary") or {}
        lc = (fl.get("5_load_curve") or {}).get("chat") or {}
        sw = fl.get("2_swarm") or {}
        ch = fl.get("3_chat") or {}

        sw_parts = [f"{k.upper()}: {_fmt_val(v.get('swarm_wall_s'), 's', 1, show_n1=True)}" for k, v in sorted(sw.items())]
        sw_line = ", ".join(sw_parts) if sw_parts else "not run"
        pos = qual.get("positions_compared", 0)
        nnt = qual.get("non_near_tie_flips")
        nt = qual.get("near_tie_flips")
        margin = qual.get("near_tie_margin_nats")
        q_detail = (
            f"{qual.get('quality_class')} (`{nnt}` non-near-tie, `{nt}` near-tie ≤ `{margin}` nats across `{pos}` timed positions)"
            if nnt is not None
            else f"{qual.get('quality_class')} (`{pos}` positions)"
        )
        burst_s = _fmt_val(ch.get("median_tokens_per_chunk"), " tok/chunk", 1) if ch else "—"
        stall_s = _fmt_val(ch.get("inter_chunk_stall_p99_ms"), " ms", 1) if ch else "—"

        lines.append(f"### {eng.get('engine_name')} (`{eng.get('recipe_id')}`, track=`{eng.get('track')}`)")
        ag_d = fl.get("1_agent_session") or {}
        ag_cached_s = ""
        if ag_d.get("cached_turn_decode_tok_s") and ag_d["cached_turn_decode_tok_s"].get("median"):
            ag_cached_s = (
                f" | **Agent Cached Turns:** {_fmt_val(ag_d.get('cached_turn_decode_tok_s'), ' tok/s', 0)} "
                f"({_fmt_val(ag_d.get('cached_turn_tokens_per_pass'), ' tok/pass', 2)})"
            )
        lines.append(f"- **Quality:** {q_detail} | **Swarm:** {sw_line} | **Chat Interactivity:** TTFT {_fmt_val(ch.get('ttft_ms'), 'ms', 0)}, {burst_s}, p99 stall {stall_s}{ag_cached_s}")
        if lc:
            lines.append("| B | Chip tok/s | × 1-Tok BW | E2E User tok/s | Decode User tok/s | TTFT p50 | Status |")
            lines.append("|---|---|---|---|---|---|---|")
            for _, node in lc.items():
                diag = node.get("bw_ceiling_diagnostic")
                bw_p = f"{float(diag.get('x_1tok_floor', diag['bw_share_pct'] / 100.0)):.2f}×" if diag else "—"
                flags = [node.get("status", "ok")]
                if node.get("any_template_differs"):
                    flags.append("TEMPLATE_MISMATCH_EXCLUDED")
                lines.append(
                    f"| {node['concurrency']} | {_fmt_val(node.get('tok_s_per_chip'), '', 1, show_n1=True)} | {bw_p} | "
                    f"{_fmt_val(node.get('e2e_user_tok_s'), '', 1)} | {_fmt_val(node.get('decode_user_tok_s'), '', 1)} | "
                    f"{_fmt_val(node.get('ttft_ms'), 'ms', 1)} | {', '.join(flags)} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
