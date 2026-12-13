"""Local Inference Bench Client — Portable, MLX-free, Transformers-free HTTP/SSE driver.

Runtime dependencies: Python stdlib + `tokenizers` (optional fallback for mock unit tests).
Key guarantees:
  - Deterministic per-cell salt (`make_cell_salt(pack_id, scenario, cell_id)`) in recipe mode
    (fresh server per repeat -> zero cache bleed + exact match with shipped offline reference).
  - `output_buffer = 8` (no mid-stream socket abort; eliminates +32 chip_tok_s distortion).
  - Three-state prompt parity: `match` | `mismatch` | `unchecked` (from pre-computed pack table).
  - Full self-describing receipts: `expanded_command`, `version_output`, HF blob content hashes,
    unique per-launch logs, unified `phys_footprint`, and schema check.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import (
    BENCH_VERSION,
    SCHEMA_VERSION,
    client_source_hashes,
    engine_source_hashes,
    get_git_info,
    inject_salt_into_messages,
    make_cell_salt,
    sha256_file,
)
from .pack_validator import validate_pack_dict
from .physics import DeviceProbe, ModelPhysics, derive_model_physics, load_device_probe
from .recipes import LaunchedServer, launch_recipe_server, load_recipe, probe_running_server
from .tokenizer_util import TokenCounter, analyze_chunk_stream, load_tokenizer, lookup_expected_prompt_tokens


def capture_host_telemetry() -> dict[str, Any]:
    info: dict[str, Any] = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os_platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "chip_brand": None,
        "memory_bytes": None,
        "power_source": None,
        "thermal_state": None,
        "load_avg_1m_5m_15m": None,
        "busy_machine_flagged": False,
    }
    try:
        la = os.getloadavg()
        info["load_avg_1m_5m_15m"] = [round(x, 2) for x in la]
        cpus = os.cpu_count() or 8
        if la[0] > max(4.0, 0.75 * cpus):
            info["busy_machine_flagged"] = True
    except Exception:
        pass
    if sys.platform == "darwin":
        for cmd, key in (
            (["sysctl", "-n", "machdep.cpu.brand_string"], "chip_brand"),
            (["sysctl", "-n", "hw.memsize"], "memory_bytes"),
        ):
            try:
                val = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=2.0).strip()
                info[key] = int(val) if key == "memory_bytes" and val.isdigit() else val
            except Exception:
                pass
        try:
            info["thermal_state"] = subprocess.check_output(["pmset", "-g", "therm"], stderr=subprocess.DEVNULL, text=True, timeout=2.0).strip()
        except Exception:
            pass
        try:
            batt = subprocess.check_output(["pmset", "-g", "batt"], stderr=subprocess.DEVNULL, text=True, timeout=2.0).strip()
            info["power_source"] = batt.splitlines()[0] if batt else None
        except Exception:
            pass
    return info


def stream_chat_completion(
    *,
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    target_tokens: int,
    output_buffer: int,
    tokenizer: TokenCounter,
    timeout_s: float = 240.0,
    request_extra: dict[str, Any] | None = None,
    include_usage: bool = True,
    count_reasoning_tokens: bool = True,
    expected_prompt_tokens: int | None = None,
    request_id: str = "",
    request_key: str = "",
    domain: str = "",
) -> dict[str, Any]:
    """Execute one streaming /v1/chat/completions request with raw chunk timestamps."""
    max_tokens = target_tokens + max(0, output_buffer)
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    if request_extra:
        for k, v in request_extra.items():
            payload[k] = v

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    chunks: list[dict[str, Any]] = []
    server_usage: dict[str, Any] = {}
    finish_reason: str | None = None
    error_msg: str | None = None
    http_status: int | None = None

    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            http_status = getattr(resp, "status", 200)
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("usage"), dict):
                    server_usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                t_rel = time.perf_counter() - t0
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(rc, str) and rc and count_reasoning_tokens:
                    chunks.append({"t_rel_s": round(t_rel, 6), "text": rc, "kind": "reasoning"})
                cc = delta.get("content")
                if isinstance(cc, str) and cc:
                    chunks.append({"t_rel_s": round(t_rel, 6), "text": cc, "kind": "content"})
    except urllib.error.HTTPError as e:
        http_status = e.code
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            err_body = str(e)
        error_msg = f"HTTP {e.code}: {err_body}"
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
    wall_s = time.perf_counter() - t0

    analysis = analyze_chunk_stream(chunks, tokenizer, target_tokens)
    full_text = "".join(c["text"] for c in chunks)
    reasoning_text = "".join(c["text"] for c in chunks if c["kind"] == "reasoning")
    content_text = "".join(c["text"] for c in chunks if c["kind"] == "content")

    server_prompt_tokens = server_usage.get("prompt_tokens")
    server_completion_tokens = server_usage.get("completion_tokens")
    cached_tokens = None
    ptd = server_usage.get("prompt_tokens_details")
    if isinstance(ptd, dict) and "cached_tokens" in ptd:
        cached_tokens = ptd["cached_tokens"]
    elif "cached_tokens" in server_usage:
        cached_tokens = server_usage["cached_tokens"]

    # Three-state prompt parity: match | mismatch | unchecked
    if expected_prompt_tokens is not None and isinstance(server_prompt_tokens, int):
        prompt_parity = "match" if server_prompt_tokens == expected_prompt_tokens else "mismatch"
    else:
        prompt_parity = "unchecked"

    valid = (error_msg is None) and bool(analysis["valid_fixed_work"])
    invalid_reason = error_msg or analysis["invalid_reason"]

    return {
        "request_id": request_id,
        "request_key": request_key,
        "domain": domain,
        "http_status": http_status,
        "error": error_msg,
        "finish_reason": finish_reason,
        "target_tokens": target_tokens,
        "max_tokens_requested": max_tokens,
        "valid_fixed_work": valid,
        "invalid_reason": invalid_reason,
        "expected_prompt_tokens": expected_prompt_tokens,
        "server_prompt_tokens": server_prompt_tokens,
        "cached_tokens": cached_tokens,
        "prompt_parity": prompt_parity,
        "template_differs": prompt_parity == "mismatch",
        "server_completion_tokens": server_completion_tokens,
        "client_total_tokens": analysis["client_total_tokens"],
        "client_reasoning_tokens": tokenizer.count(reasoning_text) if reasoning_text else 0,
        "client_content_tokens": tokenizer.count(content_text) if content_text else 0,
        "wall_s": round(wall_s, 6),
        "t_first_s": analysis["t_first_s"],
        "t_nth_s": analysis["t_nth_s"],
        "t_last_s": analysis["t_last_s"],
        "chunk_count": analysis["chunk_count"],
        "chunks_to_nth": analysis.get("chunks_to_nth", 0),
        "tokens_per_chunk": analysis["tokens_per_chunk"],
        "inter_chunk_gaps_ms": analysis["inter_chunk_gaps_ms"],
        "raw_chunks": chunks,
        "output_text": full_text,
        "client_retokenized_ids": analysis["client_retokenized_ids"],
    }


def _run_supplement_windows(
    *,
    base_url: str,
    model_id: str,
    windows: list[dict[str, Any]],
    tokenizer: TokenCounter,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Run fixed 32-token /v1/completions windows (NO echo, NO logprobs needed from candidate!)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _one(win: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": model_id,
            "prompt": win["prompt_text"],
            "max_tokens": int(win["target_tokens"]),
            "temperature": 0.0,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with opener.open(req, timeout=60.0) as r:
                body = json.loads(r.read().decode("utf-8", errors="replace"))
            txt = str(((body.get("choices") or [{}])[0]).get("text", ""))
            ids = tokenizer.encode(txt)
            return {
                "request_key": f"supplement:{win['id']}",
                "window_id": win["id"],
                "domain": win["domain"],
                "error": None,
                "wall_s": round(time.perf_counter() - t0, 4),
                "output_text": txt,
                "client_retokenized_ids": ids,
            }
        except Exception as e:
            return {
                "request_key": f"supplement:{win['id']}",
                "window_id": win["id"],
                "domain": win["domain"],
                "error": f"{type(e).__name__}: {e}",
                "wall_s": round(time.perf_counter() - t0, 4),
                "output_text": "",
                "client_retokenized_ids": [],
            }

    # Probe first window to detect chat-only engines cleanly
    first = _one(windows[0])
    if first["error"] is not None:
        return {"endpoint_supported": False, "error": first["error"], "results": [first]}
    rest: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        rest = list(ex.map(_one, windows[1:]))
    return {"endpoint_supported": True, "error": None, "results": [first] + rest}


def _run_chat_or_doc_cell(
    *,
    pack: dict[str, Any],
    scenario_key: str,
    cell_id: str,
    base_url: str,
    model_id: str,
    prompts: list[dict[str, Any]],
    concurrency: int,
    target_tokens: int,
    output_buffer: int,
    salt: str,
    tokenizer: TokenCounter,
    request_extra: dict[str, Any] | None,
    include_usage: bool,
    count_reasoning: bool,
    nothink: bool,
) -> dict[str, Any]:
    prepared: list[tuple[dict[str, Any], list[dict[str, str]], str, int | None]] = []
    for p in prompts:
        msgs = inject_salt_into_messages(p["messages"], salt)
        rkey = f"{scenario_key}:{cell_id}:{p['id']}"
        exp_pt = lookup_expected_prompt_tokens(pack, tokenizer.template_sha256, rkey, nothink=nothink)
        prepared.append((p, msgs, rkey, exp_pt))

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if concurrency <= 1:
        for p, msgs, rkey, exp_pt in prepared:
            results.append(
                stream_chat_completion(
                    base_url=base_url,
                    model_id=model_id,
                    messages=msgs,
                    target_tokens=target_tokens,
                    output_buffer=output_buffer,
                    tokenizer=tokenizer,
                    request_extra=request_extra,
                    include_usage=include_usage,
                    count_reasoning_tokens=count_reasoning,
                    expected_prompt_tokens=exp_pt,
                    request_id=str(p["id"]),
                    request_key=rkey,
                    domain=str(p.get("domain", "")),
                )
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(
                    stream_chat_completion,
                    base_url=base_url,
                    model_id=model_id,
                    messages=msgs,
                    target_tokens=target_tokens,
                    output_buffer=output_buffer,
                    tokenizer=tokenizer,
                    request_extra=request_extra,
                    include_usage=include_usage,
                    count_reasoning_tokens=count_reasoning,
                    expected_prompt_tokens=exp_pt,
                    request_id=str(p["id"]),
                    request_key=rkey,
                    domain=str(p.get("domain", "")),
                )
                for p, msgs, rkey, exp_pt in prepared
            ]
            for f in futs:
                results.append(f.result())
    cell_wall_s = time.perf_counter() - t0
    return {
        "concurrency": concurrency,
        "salt": salt,
        "target_tokens": target_tokens,
        "n_requests": len(results),
        "cell_wall_s": round(cell_wall_s, 6),
        "requests": results,
    }


def _run_scripted_agent_session(
    *,
    pack: dict[str, Any],
    scenario_key: str,
    cell_id: str,
    base_url: str,
    model_id: str,
    session: dict[str, Any],
    salt: str,
    output_buffer: int,
    tokenizer: TokenCounter,
    request_extra: dict[str, Any] | None,
    include_usage: bool,
    count_reasoning: bool,
    nothink: bool,
    pause_scale: float = 1.0,
) -> dict[str, Any]:
    system_prompt = f"{salt}\n\n{session['system_prompt']}"
    turns_out: list[dict[str, Any]] = []
    t_sess_0 = time.perf_counter()
    pause_total_s = 0.0

    for turn in session["turns"]:
        pause_s = float(turn.get("pause_before_s", 0.0)) * pause_scale
        if pause_s > 0:
            time.sleep(pause_s)
            pause_total_s += pause_s
        msgs = [{"role": "system", "content": system_prompt}] + [dict(m) for m in turn["messages"]]
        if scenario_key == "agent_session":
            rkey = f"agent_session:{session['id']}:t{turn['turn_index']}"
        else:
            rkey = f"swarm:{cell_id}:{session['id']}:t{turn['turn_index']}"
        exp_pt = lookup_expected_prompt_tokens(pack, tokenizer.template_sha256, rkey, nothink=nothink)
        r = stream_chat_completion(
            base_url=base_url,
            model_id=model_id,
            messages=msgs,
            target_tokens=int(turn["target_tokens"]),
            output_buffer=output_buffer,
            tokenizer=tokenizer,
            request_extra=request_extra,
            include_usage=include_usage,
            count_reasoning_tokens=count_reasoning,
            expected_prompt_tokens=exp_pt,
            request_id=f"{session['id']}:t{turn['turn_index']}",
            request_key=rkey,
            domain=str(turn.get("kind", "agent_turn")),
        )
        r["turn_index"] = int(turn["turn_index"])
        r["is_compaction_turn"] = bool(turn.get("is_compaction_turn", False))
        r["pause_before_s"] = round(pause_s, 4)
        turns_out.append(r)

    total_wall_s = time.perf_counter() - t_sess_0
    return {
        "session_id": session["id"],
        "n_turns": len(turns_out),
        "total_wall_s": round(total_wall_s, 6),
        "active_inference_wall_s": round(max(0.0, total_wall_s - pause_total_s), 6),
        "pause_total_s": round(pause_total_s, 4),
        "turns": turns_out,
    }


def _run_swarm_cell(
    *,
    pack: dict[str, Any],
    base_url: str,
    model_id: str,
    sessions: list[dict[str, Any]],
    concurrency: int,
    salt: str,
    output_buffer: int,
    tokenizer: TokenCounter,
    request_extra: dict[str, Any] | None,
    include_usage: bool,
    count_reasoning: bool,
    nothink: bool,
    pause_scale: float = 1.0,
) -> dict[str, Any]:
    active_sessions = sessions[:concurrency]
    cell_id = f"b{concurrency}"
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(
                _run_scripted_agent_session,
                pack=pack,
                scenario_key="swarm",
                cell_id=cell_id,
                base_url=base_url,
                model_id=model_id,
                session=sess,
                salt=salt,
                output_buffer=output_buffer,
                tokenizer=tokenizer,
                request_extra=request_extra,
                include_usage=include_usage,
                count_reasoning=count_reasoning,
                nothink=nothink,
                pause_scale=pause_scale,
            )
            for sess in active_sessions
        ]
        sess_results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    return {
        "concurrency": concurrency,
        "salt": salt,
        "n_sessions": len(sess_results),
        "swarm_wall_s": round(wall_s, 6),
        "sessions": sess_results,
    }


def run_benchmark(
    *,
    pack_path: Path | str,
    out_path: Path | str,
    profile: str = "quick",
    scenarios: list[str] | None = None,
    repeats: int | None = None,
    base_url: str | None = None,
    recipe_path: Path | str | None = None,
    model_id: str | None = None,
    model_dir: Path | str | None = None,
    device_probe_path: Path | str | None = None,
    port: int = 8896,
    output_buffer: int = 8,
    allow_fallback_tokenizer: bool = False,
    pause_scale: float = 1.0,
    run_supplement: bool = False,
) -> dict[str, Any]:
    """Run Local Inference Bench and write a versioned, self-describing raw receipt JSON."""
    if not base_url and not recipe_path:
        raise ValueError("Specify either --base-url or --recipe.")
    if base_url and recipe_path:
        raise ValueError("Specify only one of --base-url or --recipe, not both.")

    p_pack = Path(pack_path).resolve()
    pack = json.loads(p_pack.read_text(encoding="utf-8"))
    pack_sha = sha256_file(p_pack)
    pack_id = str(pack.get("pack_id", "unknown_pack"))

    recipe: dict[str, Any] | None = load_recipe(recipe_path) if recipe_path else None
    eff_model_dir = Path(model_dir).resolve() if model_dir else (Path(recipe["model_dir"]).resolve() if recipe else None)
    weights_file = recipe.get("weights_file") if recipe else None
    physics: ModelPhysics | None = None
    if eff_model_dir:
        try:
            physics = derive_model_physics(eff_model_dir, weights_file=weights_file)
        except (KeyError, ValueError):
            if recipe and recipe.get("weights_note"):
                physics = None
            else:
                raise
    probe: DeviceProbe | None = load_device_probe(device_probe_path) if device_probe_path else None
    tokenizer = load_tokenizer(eff_model_dir, allow_fallback=allow_fallback_tokenizer)

    prof_cfg = pack["profiles"][profile]
    n_repeats = repeats if repeats is not None else int(prof_cfg.get("repeats", 1 if profile == "quick" else 3))
    selected_scenarios = scenarios or list(prof_cfg["scenarios"])

    request_extra: dict[str, Any] = dict((recipe or {}).get("request_extra") or {})
    include_usage = bool((recipe or {}).get("include_usage", True))
    count_reasoning = bool((recipe or {}).get("count_reasoning_tokens", True))
    ctk = request_extra.get("chat_template_kwargs")
    nothink = bool(isinstance(ctk, dict) and ctk.get("enable_thinking") is False)
    recipe_max_ctx = int(recipe["max_context"]) if (recipe and recipe.get("max_context")) else None

    host_before = capture_host_telemetry()
    repeat_runs: list[dict[str, Any]] = []

    for r_idx in range(n_repeats):
        launched: LaunchedServer | None = None
        salt_rep = None if recipe is not None else r_idx
        try:
            if recipe is not None:
                launched = launch_recipe_server(
                    recipe,
                    port=port,
                    log_dir=Path(out_path).resolve().parent / "server_logs",
                )
                eff_url = launched.base_url
                intro = launched.server_introspection
                eff_model_id = model_id or recipe.get("served_model_name") or (
                    intro["advertised_model_ids"][0] if intro["advertised_model_ids"] else recipe["model_id"]
                )
                startup_s = launched.startup_s
                expanded_cmd = launched.expanded_command
                version_out = launched.version_output
            else:
                assert base_url is not None
                eff_url = base_url.rstrip("/")
                intro = probe_running_server(eff_url)
                eff_model_id = model_id or (intro["advertised_model_ids"][0] if intro["advertised_model_ids"] else "default")
                startup_s = None
                expanded_cmd = None
                version_out = None

            # Cold-start first request (reported separately)
            cold_salt = make_cell_salt(pack_id, "cold_start", "first", r_idx)
            cold_req = stream_chat_completion(
                base_url=eff_url,
                model_id=eff_model_id,
                messages=inject_salt_into_messages(
                    [{"role": "user", "content": "Write a 20-word summary of what an operating system scheduler does."}],
                    cold_salt,
                ),
                target_tokens=16,
                output_buffer=8,
                tokenizer=tokenizer,
                request_extra=request_extra,
                include_usage=include_usage,
                count_reasoning_tokens=count_reasoning,
                request_id=f"cold_start_r{r_idx}",
                domain="warmup",
            )
            # Untimed warm-up pass (short + medium)
            warm_salt = make_cell_salt(pack_id, "warmup", "w1", r_idx)
            _ = stream_chat_completion(
                base_url=eff_url,
                model_id=eff_model_id,
                messages=inject_salt_into_messages(
                    [{"role": "user", "content": "List five prime numbers greater than 100 and briefly explain why each is prime."}],
                    warm_salt,
                ),
                target_tokens=48,
                output_buffer=8,
                tokenizer=tokenizer,
                request_extra=request_extra,
                include_usage=include_usage,
                count_reasoning_tokens=count_reasoning,
                request_id=f"warmup_r{r_idx}",
                domain="warmup",
            )

            scen_data: dict[str, Any] = {}
            sc_root = pack["scenarios"]

            if "chat" in selected_scenarios and "chat" in sc_root:
                c_cfg = sc_root["chat"]
                limit_n = int(prof_cfg.get("chat_requests", len(c_cfg["prompts"])))
                target_n = int(prof_cfg.get("chat_target_tokens", c_cfg["target_tokens"]))
                salt = make_cell_salt(pack_id, "chat", "b1", salt_rep)
                scen_data["chat"] = _run_chat_or_doc_cell(
                    pack=pack,
                    scenario_key="chat",
                    cell_id="b1",
                    base_url=eff_url,
                    model_id=eff_model_id,
                    prompts=c_cfg["prompts"][:limit_n],
                    concurrency=1,
                    target_tokens=target_n,
                    output_buffer=output_buffer,
                    salt=salt,
                    tokenizer=tokenizer,
                    request_extra=request_extra,
                    include_usage=include_usage,
                    count_reasoning=count_reasoning,
                    nothink=nothink,
                )

            if "document" in selected_scenarios and "document" in sc_root:
                d_cfg = sc_root["document"]
                doc_cells: dict[str, Any] = {}
                depths = prof_cfg.get("document_depths", list(d_cfg["depths"].keys()))
                target_n = int(prof_cfg.get("document_target_tokens", d_cfg["target_tokens"]))
                depth_req_ctx = {"8k": 8500, "32k": 32500}
                for depth in depths:
                    if depth not in d_cfg["depths"]:
                        continue
                    if recipe_max_ctx is not None and depth_req_ctx.get(depth, 0) > recipe_max_ctx:
                        doc_cells[depth] = {"status": "not_supported_by_recipe", "recipe_max_context": recipe_max_ctx}
                        continue
                    d_prompts = d_cfg["depths"][depth]
                    limit_d = int(prof_cfg.get("document_requests_per_depth", len(d_prompts)))
                    salt = make_cell_salt(pack_id, "document", f"{depth}_b1", salt_rep)
                    doc_cells[depth] = _run_chat_or_doc_cell(
                        pack=pack,
                        scenario_key="document",
                        cell_id=f"{depth}_b1",
                        base_url=eff_url,
                        model_id=eff_model_id,
                        prompts=d_prompts[:limit_d],
                        concurrency=1,
                        target_tokens=target_n,
                        output_buffer=output_buffer,
                        salt=salt,
                        tokenizer=tokenizer,
                        request_extra=request_extra,
                        include_usage=include_usage,
                        count_reasoning=count_reasoning,
                        nothink=nothink,
                    )
                scen_data["document"] = doc_cells

            if "agent_session" in selected_scenarios and "agent_session" in sc_root:
                a_cfg = sc_root["agent_session"]
                all_sessions = a_cfg.get("sessions") or ([a_cfg["session"]] if "session" in a_cfg else [])
                by_id = {s["id"]: s for s in all_sessions}
                max_turns = int(prof_cfg.get("agent_max_turns", 12))
                by_rep = prof_cfg.get("agent_session_ids_by_repeat")
                if isinstance(by_rep, list) and by_rep:
                    sess_ids = by_rep[min(r_idx, len(by_rep) - 1)]
                else:
                    sess_ids = prof_cfg.get("agent_session_ids") or [all_sessions[0]["id"]]
                sess_outputs: list[dict[str, Any]] = []
                for sid in sess_ids:
                    if sid not in by_id:
                        continue
                    sess_copy = dict(by_id[sid])
                    turns_trimmed = list(by_id[sid]["turns"])[:max_turns]
                    if recipe_max_ctx is not None:
                        turns_trimmed = [t for t in turns_trimmed if int(t.get("approx_prompt_tokens", 0)) < recipe_max_ctx - 512]
                    sess_copy["turns"] = turns_trimmed
                    salt = make_cell_salt(pack_id, "agent_session", sid, salt_rep)
                    sess_outputs.append(
                        _run_scripted_agent_session(
                            pack=pack,
                            scenario_key="agent_session",
                            cell_id=sid,
                            base_url=eff_url,
                            model_id=eff_model_id,
                            session=sess_copy,
                            salt=salt,
                            output_buffer=output_buffer,
                            tokenizer=tokenizer,
                            request_extra=request_extra,
                            include_usage=include_usage,
                            count_reasoning=count_reasoning,
                            nothink=nothink,
                            pause_scale=pause_scale,
                        )
                    )
                scen_data["agent_session"] = {"sessions": sess_outputs}

            if "swarm" in selected_scenarios and "swarm" in sc_root:
                sw_cfg = sc_root["swarm"]
                sw_concs = prof_cfg.get("swarm_concurrencies", [2, 4, 8])
                max_turns = int(prof_cfg.get("swarm_max_turns", 6))
                sw_out: dict[str, Any] = {}
                for b in sw_concs:
                    b_int = int(b)
                    trimmed_sessions = []
                    for sess in sw_cfg["sessions"][:b_int]:
                        sc = dict(sess)
                        sc["turns"] = list(sess["turns"])[:max_turns]
                        trimmed_sessions.append(sc)
                    salt = make_cell_salt(pack_id, "swarm", f"b{b_int}", salt_rep)
                    sw_out[f"b{b_int}"] = _run_swarm_cell(
                        pack=pack,
                        base_url=eff_url,
                        model_id=eff_model_id,
                        sessions=trimmed_sessions,
                        concurrency=b_int,
                        salt=salt,
                        output_buffer=output_buffer,
                        tokenizer=tokenizer,
                        request_extra=request_extra,
                        include_usage=include_usage,
                        count_reasoning=count_reasoning,
                        nothink=nothink,
                        pause_scale=pause_scale,
                    )
                scen_data["swarm"] = sw_out

            if "load_curve" in selected_scenarios and "load_curve" in sc_root:
                lc_cfg = sc_root["load_curve"]
                lc_out: dict[str, Any] = {"chat": {}, "doc_8k": {}}
                chat_concs = prof_cfg.get("load_curve_chat_concurrencies", [1, 2, 4, 8])
                chat_reqs = int(prof_cfg.get("load_curve_chat_requests", 10))
                chat_tok = int(prof_cfg.get("load_curve_chat_target_tokens", lc_cfg["chat_target_tokens"]))
                pool_chat = sc_root["chat"]["prompts"]
                for b in chat_concs:
                    b_int = int(b)
                    n_send = max(b_int, chat_reqs)
                    prompts_b = [pool_chat[i % len(pool_chat)] for i in range(n_send)]
                    salt = make_cell_salt(pack_id, "load_curve_chat", f"b{b_int}", salt_rep)
                    lc_out["chat"][f"b{b_int}"] = _run_chat_or_doc_cell(
                        pack=pack,
                        scenario_key="load_curve_chat",
                        cell_id=f"b{b_int}",
                        base_url=eff_url,
                        model_id=eff_model_id,
                        prompts=prompts_b,
                        concurrency=b_int,
                        target_tokens=chat_tok,
                        output_buffer=output_buffer,
                        salt=salt,
                        tokenizer=tokenizer,
                        request_extra=request_extra,
                        include_usage=include_usage,
                        count_reasoning=count_reasoning,
                        nothink=nothink,
                    )
                doc_concs = prof_cfg.get("load_curve_doc8k_concurrencies", [1, 2, 4])
                doc_tok = int(prof_cfg.get("load_curve_doc8k_target_tokens", lc_cfg["doc_target_tokens"]))
                pool_doc = sc_root["document"]["depths"].get("8k", [])
                if pool_doc:
                    for b in doc_concs:
                        b_int = int(b)
                        n_send = max(b_int, int(prof_cfg.get("load_curve_doc8k_requests", max(b_int, 4))))
                        prompts_b = [pool_doc[i % len(pool_doc)] for i in range(n_send)]
                        salt = make_cell_salt(pack_id, "load_curve_doc8k", f"b{b_int}", salt_rep)
                        lc_out["doc_8k"][f"b{b_int}"] = _run_chat_or_doc_cell(
                            pack=pack,
                            scenario_key="load_curve_doc8k",
                            cell_id=f"b{b_int}",
                            base_url=eff_url,
                            model_id=eff_model_id,
                            prompts=prompts_b,
                            concurrency=b_int,
                            target_tokens=doc_tok,
                            output_buffer=output_buffer,
                            salt=salt,
                            tokenizer=tokenizer,
                            request_extra=request_extra,
                            include_usage=include_usage,
                            count_reasoning=count_reasoning,
                            nothink=nothink,
                        )
                scen_data["load_curve"] = lc_out

            supp_out = None
            if run_supplement and r_idx == 0 and pack.get("supplement_windows"):
                supp_out = _run_supplement_windows(
                    base_url=eff_url,
                    model_id=eff_model_id,
                    windows=pack["supplement_windows"],
                    tokenizer=tokenizer,
                    concurrency=4,
                )

            mem_info = launched.stop() if launched is not None else {
                "peak_phys_footprint_gb": None,
                "memory_budget_gb": None,
                "within_memory_budget": None,
            }
            launched = None

            repeat_runs.append({
                "repeat_index": r_idx,
                "expanded_command": expanded_cmd,
                "engine_version_output": version_out,
                "cold_start": {
                    "server_startup_s": startup_s,
                    "first_request_ttft_s": cold_req["t_first_s"],
                    "first_request_wall_s": cold_req["wall_s"],
                    "first_request_error": cold_req["error"],
                },
                "server_introspection": intro,
                "memory": mem_info,
                "scenarios": scen_data,
                "supplement_windows": supp_out,
            })
        finally:
            if launched is not None:
                launched.stop()

    host_after = capture_host_telemetry()
    result = {
        "schema_version": SCHEMA_VERSION,
        "bench_version": BENCH_VERSION,
        "git": get_git_info(),
        "client_source_sha256": client_source_hashes(),
        "engine_source_sha256": engine_source_hashes(recipe),
        "pack": {
            "pack_id": pack_id,
            "pack_version": pack.get("pack_version"),
            "pack_schema_version": pack.get("schema_version"),
            "tier": pack.get("tier"),
            "pack_path": str(p_pack),
            "pack_sha256": pack_sha,
            "profile": profile,
            "smoke_only": bool(prof_cfg.get("smoke_only", profile == "quick")),
            "scenarios_selected": selected_scenarios,
            "repeats_requested": n_repeats,
            "memory_budgets_gb": pack.get("memory_budgets_gb"),
        },
        "target": {
            "mode": "recipe" if recipe is not None else "base_url",
            "base_url": base_url,
            "recipe": {k: v for k, v in recipe.items() if k != "_recipe_path"} if recipe else None,
            "recipe_path": recipe.get("_recipe_path") if recipe else None,
            "model_id": model_id or (recipe["model_id"] if recipe else None),
            "model_dir": str(eff_model_dir) if eff_model_dir else None,
            "tokenizer": {
                "backend": tokenizer.name,
                "template_sha256": tokenizer.template_sha256,
                "tokenizer_file_sha256": tokenizer.tokenizer_file_sha256,
            },
            "output_buffer_tokens": output_buffer,
            "count_reasoning_tokens": count_reasoning,
        },
        "model_physics": physics.to_dict() if physics else None,
        "device_probe": probe.to_dict() if probe else None,
        "host_before": host_before,
        "host_after": host_after,
        "repeats": repeat_runs,
    }

    p_out = Path(out_path).resolve()
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
