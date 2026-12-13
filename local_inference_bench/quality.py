"""Local Inference Bench Measured Quality Gate: Timed-Output Agreement + 100-Task Sanity Gate.

Timed-output quality verification protocol:
  1. Primary output check compares the TIMED outputs themselves (every scripted request in chat,
     document, agent_session, swarm, load_curve) against a shipped offline native-BF16 stock
     reference with FP32 logit margins — up to the first mismatch per request.
     -> Tests the EXACT timed serving path (chat endpoint, drafting, cache hits, 8K/32K, B=4/8)
        with ZERO extra requests and works on EVERY engine including chat-only uzu!
  2. Optional supplement (only when a short run has < 1,000 compared timed positions): fixed
     32-token windows via plain greedy /v1/completions (NO echo, NO logprobs needed from candidate).
  3. Exact = 0 non-near-tie flips over >= 1,000 generated positions; < 1,000 positions = Unverified.
  4. 100-item deterministic Task Set runs at concurrency=1 as a sanity gate against broken engines.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from . import BENCH_VERSION, VERIFY_SCHEMA_VERSION, get_git_info, sha256_file
from .recipes import LaunchedServer, launch_recipe_server, load_recipe, probe_running_server


# ---------------------------------------------------------------------------
# 1. Deterministic Programmatic Task Grading (100-item sanity gate)
# ---------------------------------------------------------------------------

_FINAL_NUM_RE = re.compile(r"FINAL_ANSWER\s*:\s*([-+]?\d+)", re.IGNORECASE)
_BOXED_NUM_RE = re.compile(r"\\boxed\{\s*([-+]?\d+)\s*\}")
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def grade_task_output(task: dict[str, Any], output_text: str) -> dict[str, Any]:
    grader = task["grader"]
    expected = task["expected"]
    text = output_text.strip()

    if grader == "exact_final_number":
        matches = _FINAL_NUM_RE.findall(text)
        got = matches[-1] if matches else None
        if got is None:
            b = _BOXED_NUM_RE.findall(text)
            got = b[-1] if b else None
        passed = (got is not None) and (int(got) == int(expected))
        return {
            "task_id": task["id"],
            "category": task["category"],
            "passed": passed,
            "expected": str(expected),
            "got": got,
            "detail": "ok" if passed else f"expected={expected} got={got}",
        }

    if grader == "exact_json_object":
        candidate_str = text
        m = _FENCE_JSON_RE.search(text)
        if m:
            candidate_str = m.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                candidate_str = text[start : end + 1]
        try:
            obj = json.loads(candidate_str)
        except Exception as e:
            return {
                "task_id": task["id"],
                "category": task["category"],
                "passed": False,
                "expected": expected,
                "got": None,
                "detail": f"invalid_json: {e}",
            }
        if not isinstance(obj, dict):
            return {
                "task_id": task["id"],
                "category": task["category"],
                "passed": False,
                "expected": expected,
                "got": obj,
                "detail": "json_not_object",
            }
        if set(obj.keys()) != set(expected.keys()):
            return {
                "task_id": task["id"],
                "category": task["category"],
                "passed": False,
                "expected": expected,
                "got": obj,
                "detail": f"key_mismatch: got={sorted(obj.keys())}",
            }
        mismatches = [
            f"{k}: exp={exp_v!r} got={obj.get(k)!r}"
            for k, exp_v in expected.items()
            if type(obj.get(k)) is not type(exp_v) or obj.get(k) != exp_v
        ]
        passed = len(mismatches) == 0
        return {
            "task_id": task["id"],
            "category": task["category"],
            "passed": passed,
            "expected": expected,
            "got": obj,
            "detail": "ok" if passed else "; ".join(mismatches[:4]),
        }

    if grader == "line_format_constraint":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        exp_lines = int(expected["exact_lines"])
        prefix = str(expected["line_prefix"])
        min_words = int(expected["min_words_per_line"])
        forbidden = str(expected["forbidden_word"])
        errors: list[str] = []
        if len(lines) != exp_lines:
            errors.append(f"line_count={len(lines)}!=expected:{exp_lines}")
        for idx, ln in enumerate(lines):
            if not ln.startswith(prefix):
                errors.append(f"line_{idx}_missing_prefix")
            body_words = ln[len(prefix):].split() if ln.startswith(prefix) else ln.split()
            if len(body_words) < min_words:
                errors.append(f"line_{idx}_too_short:{len(body_words)}<{min_words}")
        if re.search(rf"\b{re.escape(forbidden)}\b", text, re.IGNORECASE):
            errors.append(f"contains_forbidden:{forbidden}")
        passed = len(errors) == 0
        return {
            "task_id": task["id"],
            "category": task["category"],
            "passed": passed,
            "expected": expected,
            "got": {"line_count": len(lines)},
            "detail": "ok" if passed else "; ".join(errors[:5]),
        }

    raise ValueError(f"Unknown task grader: {grader!r}")


# ---------------------------------------------------------------------------
# 2. Timed-Output Agreement Scoring against Shipped Native-BF16/FP32-Margin Reference
# ---------------------------------------------------------------------------

def _iter_run_candidate_outputs(run_data: dict[str, Any]) -> list[tuple[str, str, list[int], str]]:
    """Extract (condition, request_key, client_retokenized_ids, output_text) from repeat 0."""
    repeats = run_data.get("repeats") or []
    if not repeats:
        return []
    rep0 = repeats[0]
    sc = rep0.get("scenarios") or {}
    out: list[tuple[str, str, list[int], str]] = []

    if "chat" in sc and isinstance(sc["chat"], dict):
        for r in sc["chat"].get("requests") or []:
            if r.get("request_key") and r.get("error") is None:
                out.append(("chat_b1", str(r["request_key"]), list(r.get("client_retokenized_ids") or []), str(r.get("output_text") or "")))

    if "document" in sc and isinstance(sc["document"], dict):
        for depth, cell in sc["document"].items():
            if not isinstance(cell, dict) or cell.get("status") == "not_supported_by_recipe":
                continue
            for r in cell.get("requests") or []:
                if r.get("request_key") and r.get("error") is None:
                    out.append((f"doc_{depth}", str(r["request_key"]), list(r.get("client_retokenized_ids") or []), str(r.get("output_text") or "")))

    if "agent_session" in sc and isinstance(sc["agent_session"], dict):
        sessions = sc["agent_session"].get("sessions") or ([sc["agent_session"]] if "turns" in sc["agent_session"] else [])
        for sess in sessions:
            for t in sess.get("turns") or []:
                if t.get("request_key") and t.get("error") is None:
                    cond = "agent_cold" if t.get("turn_index") == 0 else "agent_cached_turn"
                    out.append((cond, str(t["request_key"]), list(t.get("client_retokenized_ids") or []), str(t.get("output_text") or "")))

    if "swarm" in sc and isinstance(sc["swarm"], dict):
        for bkey, sw in sc["swarm"].items():
            for sess in sw.get("sessions") or []:
                for t in sess.get("turns") or []:
                    if t.get("request_key") and t.get("error") is None:
                        out.append((f"swarm_{bkey}", str(t["request_key"]), list(t.get("client_retokenized_ids") or []), str(t.get("output_text") or "")))

    if "load_curve" in sc and isinstance(sc["load_curve"], dict):
        for label in ("chat", "doc_8k"):
            for bkey, cell in (sc["load_curve"].get(label) or {}).items():
                for r in cell.get("requests") or []:
                    if r.get("request_key") and r.get("error") is None:
                        out.append((f"load_{label}_{bkey}", str(r["request_key"]), list(r.get("client_retokenized_ids") or []), str(r.get("output_text") or "")))

    supp = rep0.get("supplement_windows")
    if isinstance(supp, dict) and supp.get("endpoint_supported"):
        for r in supp.get("results") or []:
            if r.get("request_key") and r.get("error") is None:
                out.append(("supplement_windows", str(r["request_key"]), list(r.get("client_retokenized_ids") or []), str(r.get("output_text") or "")))

    return out


def score_timed_outputs_against_reference(
    run_data: dict[str, Any],
    ref_data: dict[str, Any],
    *,
    near_tie_margin_override: float | None = None,
) -> dict[str, Any]:
    """Compare timed generated token IDs against shipped reference up to first mismatch per request.

    Counts every generated token matched up to the first mismatch, plus the mismatch position itself.
    Classifies each first mismatch as `near_tie` vs `non_near_tie` using the reference's FP32 margin.
    """
    run_pack_sha = (run_data.get("pack") or {}).get("pack_sha256")
    ref_pack_sha = ref_data.get("pack_sha256")
    if run_pack_sha and ref_pack_sha and run_pack_sha != ref_pack_sha:
        return {
            "status": "pack_sha_mismatch",
            "error": f"run pack_sha256={run_pack_sha} != ref pack_sha256={ref_pack_sha}",
            "positions_compared": 0,
        }

    margin_thresh = float(
        near_tie_margin_override
        if near_tie_margin_override is not None
        else ref_data.get("calibrated_near_tie_margin_nats", 0.05)
    )
    ref_entries: dict[str, dict[str, Any]] = ref_data.get("entries") or {}

    positions_compared = 0
    exact_matches = 0
    first_mismatches = 0
    near_tie_flips = 0
    non_near_tie_flips = 0
    requests_compared = 0
    per_condition: dict[str, dict[str, int]] = {}
    all_mismatches: list[dict[str, Any]] = []

    # Score timed outputs first; only add supplement_windows if timed positions < 1,000.
    all_items = _iter_run_candidate_outputs(run_data)
    timed_items = [it for it in all_items if it[0] != "supplement_windows"]
    supp_items = [it for it in all_items if it[0] == "supplement_windows"]

    def _score_batch(batch: list[tuple[str, str, list[int], str]]) -> None:
        nonlocal positions_compared, exact_matches, first_mismatches, near_tie_flips, non_near_tie_flips, requests_compared
        for cond, rkey, cand_ids, cand_text in batch:
            ref_entry = ref_entries.get(rkey)
            if not ref_entry or not cand_ids:
                continue
            ref_ids = [int(x) for x in (ref_entry.get("token_ids") or [])]
            ref_text = str(ref_entry.get("output_text") or "")
            ref_margins = ref_entry.get("margins") or []
            ref_top5_ids = ref_entry.get("top5_ids") or []
            ref_top5_lps = ref_entry.get("top5_logprobs") or []
            # Align when stock offline reference includes non-text special control tokens
            # (e.g. Inkling's <|message_model|>/<|content_thinking|> IDs >= 200000) that
            # OpenAI SSE servers strip from delta.content / delta.reasoning_content.
            if ref_ids and cand_ids and ref_ids[0] != int(cand_ids[0]) and ref_ids[0] >= 200000:
                keep = [i for i, tid in enumerate(ref_ids) if tid < 200000]
                ref_ids = [ref_ids[i] for i in keep]
                ref_margins = [ref_margins[i] for i in keep if i < len(ref_margins)]
                ref_top5_ids = [ref_top5_ids[i] for i in keep if i < len(ref_top5_ids)]
                ref_top5_lps = [ref_top5_lps[i] for i in keep if i < len(ref_top5_lps)]
                for tag in ("<|message_model|>", "<|content_thinking|>", "<|content_text|>"):
                    ref_text = ref_text.replace(tag, "")
            n = min(len(cand_ids), len(ref_ids))
            if n == 0:
                continue

            requests_compared += 1
            bucket = per_condition.setdefault(
                cond,
                {"requests": 0, "positions": 0, "exact_matches": 0, "near_tie_flips": 0, "non_near_tie_flips": 0},
            )
            bucket["requests"] += 1

            if ref_text and cand_text.startswith(ref_text):
                matched = len(ref_ids)
                mismatch_pos = None
            else:
                matched = 0
                mismatch_pos = None
                for k in range(n):
                    if int(cand_ids[k]) == ref_ids[k]:
                        matched += 1
                    else:
                        mismatch_pos = k
                        break

            exact_matches += matched
            bucket["exact_matches"] += matched

            if mismatch_pos is None:
                positions_compared += matched
                bucket["positions"] += matched
            else:
                positions_compared += matched + 1
                bucket["positions"] += matched + 1
                first_mismatches += 1
                ref_m = float(ref_margins[mismatch_pos]) if mismatch_pos < len(ref_margins) and ref_margins[mismatch_pos] is not None else None
                cand_tid = int(cand_ids[mismatch_pos])
                ref_tid = ref_ids[mismatch_pos]
                is_nt = False
                if ref_m is not None and ref_m <= margin_thresh:
                    if mismatch_pos < len(ref_top5_ids) and mismatch_pos < len(ref_top5_lps):
                        t5_ids = ref_top5_ids[mismatch_pos]
                        t5_lps = ref_top5_lps[mismatch_pos]
                        if cand_tid in t5_ids and t5_lps:
                            c_idx = t5_ids.index(cand_tid)
                            if (float(t5_lps[0]) - float(t5_lps[c_idx])) <= margin_thresh:
                                is_nt = True
                    else:
                        is_nt = True

                if is_nt:
                    near_tie_flips += 1
                    bucket["near_tie_flips"] += 1
                else:
                    non_near_tie_flips += 1
                    bucket["non_near_tie_flips"] += 1

                all_mismatches.append({
                    "condition": cond,
                    "request_key": rkey,
                    "first_diff_pos": mismatch_pos,
                    "ref_token_id": ref_tid,
                    "cand_token_id": cand_tid,
                    "ref_margin_nats": ref_m,
                    "is_near_tie": is_nt,
                })

    _score_batch(timed_items)
    if positions_compared < 1000 and supp_items:
        _score_batch(supp_items)

    if positions_compared < 1000:
        status = "insufficient_positions"
    else:
        status = "verified"

    non_nt_rate = (non_near_tie_flips / positions_compared) if positions_compared > 0 else None
    raw_rate = (exact_matches / positions_compared) if positions_compared > 0 else None

    return {
        "status": status,
        "reference_model_id": ref_data.get("reference_model_id"),
        "reference_engine": ref_data.get("reference_engine"),
        "reference_dtype": ref_data.get("reference_dtype"),
        "pack_sha256": ref_pack_sha,
        "near_tie_margin_nats": margin_thresh,
        "requests_compared": requests_compared,
        "positions_compared": positions_compared,
        "exact_matches": exact_matches,
        "first_mismatches": first_mismatches,
        "near_tie_flips": near_tie_flips,
        "non_near_tie_flips": non_near_tie_flips,
        "raw_agreement_rate": round(raw_rate, 6) if raw_rate is not None else None,
        "non_near_tie_flip_rate": round(non_nt_rate, 6) if non_nt_rate is not None else None,
        "per_condition": per_condition,
        "all_mismatches": all_mismatches,
    }


# ---------------------------------------------------------------------------
# 3. 100-Item Sanity Gate Runner (concurrency=1 for deterministic outputs)
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as r:
        return getattr(r, "status", 200), json.loads(r.read().decode("utf-8", errors="replace"))


def run_task_sanity_gate(
    *,
    pack_path: Path | str,
    out_path: Path | str,
    base_url: str | None = None,
    recipe_path: Path | str | None = None,
    model_id: str | None = None,
    port: int = 8897,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Run the 100-item deterministic sanity gate at concurrency=1 (no batch nondeterminism)."""
    if not base_url and not recipe_path:
        raise ValueError("Specify either --base-url or --recipe.")

    p_pack = Path(pack_path).resolve()
    pack = json.loads(p_pack.read_text(encoding="utf-8"))
    pack_sha = sha256_file(p_pack)
    recipe = load_recipe(recipe_path) if recipe_path else None
    request_extra = dict((recipe or {}).get("request_extra") or {})

    launched: LaunchedServer | None = None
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
        else:
            assert base_url is not None
            eff_url = base_url.rstrip("/")
            intro = probe_running_server(eff_url)
            eff_model_id = model_id or (intro["advertised_model_ids"][0] if intro["advertised_model_ids"] else "default")

        tasks = list(pack.get("quality_tasks") or [])
        if max_tasks is not None:
            tasks = tasks[:max_tasks]

        task_results: list[dict[str, Any]] = []
        for task in tasks:
            payload: dict[str, Any] = {
                "model": eff_model_id,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "max_tokens": int(task.get("max_tokens", 512)),
                "temperature": 0.0,
                "stream": False,
            }
            for k, v in request_extra.items():
                payload[k] = v
            t0 = time.perf_counter()
            try:
                _, resp = _post_json(f"{eff_url}/v1/chat/completions", payload, timeout_s=120.0)
                c0 = (resp.get("choices") or [{}])[0]
                txt = str((c0.get("message") or {}).get("content") or "")
                res = grade_task_output(task, txt)
                res["wall_s"] = round(time.perf_counter() - t0, 4)
                res["error"] = None
                res["output_text"] = txt
                task_results.append(res)
            except Exception as e:
                task_results.append({
                    "task_id": task["id"],
                    "category": task["category"],
                    "passed": False,
                    "expected": task["expected"],
                    "got": None,
                    "detail": f"request_error: {e}",
                    "wall_s": round(time.perf_counter() - t0, 4),
                    "error": str(e),
                    "output_text": "",
                })
    finally:
        if launched is not None:
            launched.stop()

    by_cat: dict[str, dict[str, int]] = {}
    for tr in task_results:
        cat = tr["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0})
        by_cat[cat]["total"] += 1
        if tr["passed"]:
            by_cat[cat]["passed"] += 1
    passed_total = sum(1 for tr in task_results if tr["passed"])

    out = {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "bench_version": BENCH_VERSION,
        "git": get_git_info(),
        "pack_id": pack.get("pack_id"),
        "pack_sha256": pack_sha,
        "target_model_id": eff_model_id,
        "task_concurrency": 1,
        "recipe": {k: v for k, v in recipe.items() if k != "_recipe_path"} if recipe else None,
        "server_introspection": intro,
        "task_set": {
            "total": len(task_results),
            "passed": passed_total,
            "accuracy": round(passed_total / max(1, len(task_results)), 4),
            "by_category": {
                k: {**v, "accuracy": round(v["passed"] / max(1, v["total"]), 4)}
                for k, v in sorted(by_cat.items())
            },
            "failures": [
                {"task_id": tr["task_id"], "category": tr["category"], "detail": tr["detail"]}
                for tr in task_results
                if not tr["passed"]
            ],
            "results": task_results,
        },
    }
    p_out = Path(out_path).resolve()
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
