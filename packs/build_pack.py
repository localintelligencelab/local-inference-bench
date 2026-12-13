"""Deterministic real-text development workload pack builder (schema: local_inference_bench_workload_pack_1).

Produces `packs/public_pack_v1.json` with:
  - 20 balanced Chat prompts (50% prose/editing/analysis, 20% code, 15% math, 15% JSON)
  - Cold Documents (8K & 32K): 4 distinct docs per depth mixing Python 3.12 stdlib code & real prose docs
  - 3 distinct 12-turn Scripted Agent Sessions (growing ~3.5K -> ~39K with read_file, grep_search,
    run_tests, git_diff tool results, realistic pauses, and 1 compaction turn each)
  - 8 concurrent Swarm sessions sharing identical system prompt + tool definitions
  - 40 fixed 32-token /v1/completions supplement windows (1,280 positions across diverse domains)
  - 100 deterministic sanity-gate tasks (math max_tokens=1024, non-verbatim JSON extraction,
    code trace, instruction following)
  - Pre-computed `expected_prompt_tokens` keyed by `template_sha256` for every salted request,
    allowing the runtime client to verify prompt parity using ONLY `tokenizers` (zero `transformers`).
  - Stores `seed_sha256` only (never raw seed) + PSF-2.0 copyright notice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import sysconfig
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from local_inference_bench import PACK_SCHEMA_VERSION, inject_salt_into_messages, make_cell_salt
from local_inference_bench.pack_validator import validate_pack_dict


PUBLIC_CHAT_PROMPTS: list[dict[str, Any]] = [
    {"id": "chat_01", "domain": "prose", "prompt": "Write a detailed, well-structured essay (at least 400 words) explaining why coastal cities built around river deltas face different flood-engineering trade-offs than inland valley cities. Cover sediment compaction, storm surge, levees, wetland buffers, and long-term maintenance costs."},
    {"id": "chat_02", "domain": "prose", "prompt": "Write a thorough historical analysis (at least 400 words) of how mechanical clocks changed daily work schedules, navigation, and scientific measurement between the 14th and 18th centuries. Discuss escapements, marine chronometers, and social resistance to standardized time."},
    {"id": "chat_03", "domain": "prose", "prompt": "Explain in plain, rigorous prose (at least 400 words) how sourdough fermentation differs from commercial baker's yeast fermentation. Cover wild yeasts, lactic acid bacteria, dough rheology, hydration, enzymatic breakdown of starches, and how cold retardation alters flavor."},
    {"id": "chat_04", "domain": "prose", "prompt": "Write a comprehensive guide (at least 400 words) for a museum curator planning the conservation of 19th-century oil paintings on canvas. Discuss relative humidity, light exposure, varnish yellowing, lining adhesives, and ethical criteria for reversible restoration."},
    {"id": "chat_05", "domain": "editing", "prompt": "Draft a candid, detailed post-mortem memo (at least 400 words) from a hospital operations director after an unscheduled 4-hour electronic health record outage. Include timeline milestones, paper-downtime fallback friction, pharmacy bottlenecks, communication gaps, and five concrete corrective actions."},
    {"id": "chat_06", "domain": "editing", "prompt": "Write a comprehensive onboarding handbook chapter (at least 400 words) for new technical writers joining an aerospace instrumentation team. Cover safety-critical phrasing, revision control, ambiguity elimination, diagram labeling standards, and peer-review checklists."},
    {"id": "chat_07", "domain": "analysis", "prompt": "Compare and contrast three strategies for financing rural broadband expansion: municipal fiber networks, electric cooperative buildouts, and subsidized private-carrier auctions (at least 400 words). Evaluate capital recovery, last-mile maintenance, regulatory risk, and long-term affordability."},
    {"id": "chat_08", "domain": "analysis", "prompt": "Analyze the ecological and economic trade-offs of reintroducing apex predators into managed forest watersheds (at least 400 words). Discuss trophic cascades, ungulate browsing pressure, riparian recovery, livestock conflict mitigation, and monitoring methodology."},
    {"id": "chat_09", "domain": "prose", "prompt": "Describe in vivid, concrete detail (at least 400 words) the full lifecycle of a commercial coffee bean from high-altitude cherry harvest through washed processing, hulling, green-bean shipping, drum roasting, degassing, and espresso extraction chemistry."},
    {"id": "chat_10", "domain": "analysis", "prompt": "Write a detailed comparison (at least 400 words) of rail freight electrification via overhead catenary versus battery-electric hybrid locomotives for mountainous corridors. Address regenerative braking, substation spacing, cold-weather performance, bridge clearances, and fleet transition schedules."},
    {"id": "chat_11", "domain": "coding", "prompt": "Design and implement a thread-safe LRU cache with per-entry TTL expiration in pure Python (no third-party libraries), followed by a detailed explanation of time complexity, lock contention, lazy vs eager expiration, and edge cases. Write at least 400 words including the complete implementation."},
    {"id": "chat_12", "domain": "coding", "prompt": "Explain step by step how a write-ahead log (WAL) guarantees crash atomicity and durability in an embedded key-value store, and provide a complete Python reference implementation of framed log records with CRC32 checksums, torn-write recovery, and checkpoint truncation (at least 400 words)."},
    {"id": "chat_13", "domain": "coding", "prompt": "Implement a non-recursive topological sort with deterministic lexicographical tie-breaking and explicit cycle path reporting in Python. Include full type annotations, thorough docstrings, unit test cases, and a complexity analysis covering sparse vs dense DAGs (at least 400 words)."},
    {"id": "chat_14", "domain": "coding", "prompt": "Write a complete Python implementation of an adaptive token-bucket rate limiter supporting burst capacity, per-tenant fairness, and monotonic clock safety, then analyze clock drift, burst starvation, and multi-process coordination strategies in detail (at least 400 words)."},
    {"id": "chat_15", "domain": "math", "prompt": "Prove carefully why there are infinitely many primes congruent to 3 modulo 4, explain why the same elementary proof does not directly generalize to primes congruent to 1 modulo 4 without quadratic reciprocity, and work through three concrete numerical examples (at least 400 words)."},
    {"id": "chat_16", "domain": "math", "prompt": "Derive the closed-form solution for the expected number of trials in the coupon collector's problem, compute exact numerical values for n=5 and n=10, derive the variance using indicator random variables, and explain the asymptotic n*ln(n) + gamma*n behavior (at least 400 words)."},
    {"id": "chat_17", "domain": "math", "prompt": "Derive the stability region of the explicit forward Euler method versus the implicit backward Euler and trapezoidal (Crank-Nicolson) methods for the linear test equation y' = lambda*y, explain stiff ODEs with a concrete coupled-decay example, and discuss A-stability vs L-stability (at least 400 words)."},
    {"id": "chat_18", "domain": "json", "prompt": "Produce a comprehensive, valid JSON catalog describing 8 distinct distributed-systems failure modes (e.g., split-brain, thundering herd, gray failure, clock skew, retry storm, cascading timeout, queue head-of-line blocking, stale cache stampede). For each entry include id, name, root_cause, blast_radius, detection_signals (3 items), immediate_mitigation, and long_term_architecture_fix. Make every description detailed."},
    {"id": "chat_19", "domain": "json", "prompt": "Generate a detailed valid JSON incident-response playbook with 6 phases (detection, triage, containment, eradication, recovery, post_incident). Each phase must include phase_id, owner_role, sla_minutes, entry_criteria (3 items), concrete_actions (4 detailed items), verification_checks (3 items), and escalation_triggers (2 items)."},
    {"id": "chat_20", "domain": "json", "prompt": "Create a rich valid JSON specification for a 7-stage CI/CD release pipeline for a multi-region financial ledger service. For each stage include stage_name, trigger, environment, automated_gates (4 detailed objects with metric, threshold, and failure_action), rollback_procedure, and audit_artifacts."},
]

AGENT_SYSTEM_PROMPT = """You are a senior systems engineer acting as an autonomous coding agent.
You have access to the following repository tools:

1. `read_file(path: str, start_line: int, end_line: int) -> str`
   Reads an exact inclusive line range from a workspace file.
2. `grep_search(pattern: str, path: str, max_results: int = 50) -> list[dict]`
   Runs a regex search over source files and returns path, line number, and snippet.
3. `apply_patch(path: str, old_text: str, new_text: str) -> dict`
   Applies an exact string replacement patch to a file and returns unified diff stats.
4. `run_tests(selector: str, timeout_s: int = 120) -> dict`
   Runs the targeted pytest/unittest suite and returns exit code, counts, and failure tracebacks.
5. `git_diff(path: str | None = None) -> str`
   Returns the current unstaged unified diff.

Operating rules:
- Always cite exact function names, line numbers, and invariants observed in tool output.
- Explain root causes, edge cases, and test coverage before proposing a patch.
- Provide thorough, concrete engineering reasoning (at least 200 words per turn) covering diagnosis, affected call sites, risks, and the exact next tool invocation."""


def _load_builder_tokenizer(model_dir: Path):
    """Builder-time tokenizer (uses transformers for chat template pre-computation)."""
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    tcfg = model_dir / "tokenizer_config.json"
    tpl_sha = None
    if tcfg.is_file():
        tpl = json.loads(tcfg.read_text(encoding="utf-8")).get("chat_template")
        if isinstance(tpl, str) and tpl:
            tpl_sha = hashlib.sha256(tpl.encode("utf-8")).hexdigest()
    if tpl_sha is None and getattr(tok, "chat_template", None):
        tpl_sha = hashlib.sha256(str(tok.chat_template).encode("utf-8")).hexdigest()
    return tok, tpl_sha


def _tok_count(tok: Any, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def _chat_prompt_count(tok: Any, messages: list[dict[str, str]], ctk: dict[str, Any] | None = None) -> int | None:
    if not getattr(tok, "chat_template", None):
        return None
    try:
        res = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **(ctk or {}))
        if hasattr(res, "get") and "input_ids" in res:
            res = res["input_ids"]
        return len(res)
    except Exception:
        return None


def _slice_to_tokens(text: str, tok: Any, target_tokens: int, offset_chars: int = 0) -> tuple[str, int]:
    sub = text[offset_chars:]
    if not sub:
        return "", 0
    if _tok_count(tok, sub) <= target_tokens:
        return sub, _tok_count(tok, sub)
    lo, hi = 1, len(sub)
    best_end = hi
    while lo <= hi:
        mid = (lo + hi) // 2
        if _tok_count(tok, sub[:mid]) <= target_tokens:
            best_end = mid
            lo = mid + 1
        else:
            hi = mid - 1
    nl = sub.rfind("\n", 0, best_end)
    if nl > int(best_end * 0.85):
        best_end = nl + 1
    sliced = sub[:best_end]
    return sliced, _tok_count(tok, sliced)


def _extract_prose_docstrings(files: list[Path]) -> str:
    """Extract real natural-language docstrings/documentation blocks from Python stdlib modules (PSF-2.0)."""
    blocks: list[str] = []
    pat = re.compile(r'"""(.*?)"""', re.DOTALL)
    for fp in files:
        raw = fp.read_text(encoding="utf-8", errors="replace")
        found = [m.group(1).strip() for m in pat.finditer(raw) if len(m.group(1).strip()) >= 220]
        if found:
            blocks.append(f"## Documentation Excerpts from Python 3.12 `{fp.name}` (PSF-2.0)\n\n" + "\n\n".join(found))
    return "\n\n".join(blocks)


def _concat_distinct_stdlib_to_tokens(files: list[Path], tok: Any, target_tokens: int) -> tuple[str, int, list[dict[str, Any]]]:
    parts: list[str] = []
    sources: list[dict[str, Any]] = []
    used = 0
    for fp in files:
        if used >= target_tokens - 120:
            break
        raw = fp.read_text(encoding="utf-8", errors="replace")
        hdr = f"\n# === FILE: python3.12/{fp.name} (PSF-2.0 License) ===\n"
        chunk, tc = _slice_to_tokens(hdr + raw, tok, target_tokens - used)
        parts.append(chunk)
        used += tc
        sources.append({"file": f"python3.12/{fp.name}", "license": "PSF-2.0", "approx_tokens": tc})
    combined = "".join(parts)
    return combined, _tok_count(tok, combined), sources


def _make_grep_output(fp: Path, raw: str) -> str:
    hits = []
    for idx, line in enumerate(raw.splitlines(), 1):
        if re.search(r"\b(def |class |raise |except |finally:)", line):
            hits.append(f"{fp.name}:{idx}: {line.rstrip()}")
        if len(hits) >= 28:
            break
    return "Tool result `grep_search('def |class |raise |except ', '" + fp.name + "')`:\n" + "\n".join(hits)


def _make_test_output(module_name: str, turn_idx: int) -> str:
    return (
        f"Tool result `run_tests('tests/test_{module_name}.py')` (exit_code=1, elapsed=1.42s):\n"
        f"FAILED tests/test_{module_name}.py::TestEdgeCases::test_boundary_turn_{turn_idx} - "
        f"AssertionError: expected clean state rollback after partial stream failure, got stale buffer offset.\n"
        f"14 passed, 1 failed in 1.42s.\n"
        f"Traceback: {module_name}.py -> helper cleanup skipped when outer context exited with ValueError."
    )


def _make_diff_output(fp: Path, raw: str) -> str:
    lines = raw.splitlines()[:45]
    diff_lines = [f"--- a/{fp.name}", f"+++ b/{fp.name}", "@@ -1,18 +1,22 @@"]
    for ln in lines[:18]:
        diff_lines.append(" " + ln)
    diff_lines.append("+# Proposed guard: preserve invariant before mutating shared state")
    diff_lines.append("+if not isinstance(self._state, dict):")
    diff_lines.append("+    raise RuntimeError('corrupted internal state')")
    return "Tool result `git_diff('" + fp.name + "')`:\n```diff\n" + "\n".join(diff_lines) + "\n```"


def _build_scripted_agent_session(
    *,
    session_id: str,
    task_title: str,
    files: list[Path],
    tok: Any,
    n_turns: int,
    turn_token_budgets: list[int],
    compaction_turn: int | None,
    target_out_tokens: int = 96,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sources: list[dict[str, Any]] = []
    file_cursors = [(fp, fp.read_text(encoding="utf-8", errors="replace"), 0) for fp in files]
    cursor_idx = 0

    def next_slice(budget_tok: int) -> tuple[Path, str, str]:
        nonlocal cursor_idx
        while cursor_idx < len(file_cursors):
            fp, txt, off = file_cursors[cursor_idx]
            if off >= len(txt) - 200:
                cursor_idx += 1
                continue
            chunk, tc = _slice_to_tokens(txt, tok, budget_tok, offset_chars=off)
            if tc < 80:
                cursor_idx += 1
                continue
            file_cursors[cursor_idx] = (fp, txt, off + len(chunk))
            sources.append({"file": f"python3.12/{fp.name}", "license": "PSF-2.0", "approx_tokens": tc})
            return fp, txt, chunk
        raise RuntimeError(f"Out of distinct stdlib text for {session_id}")

    history: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []

    for t in range(n_turns):
        budget = turn_token_budgets[t] if t < len(turn_token_budgets) else turn_token_budgets[-1]
        is_compact = (compaction_turn is not None and t == compaction_turn)

        if is_compact:
            fp, _, code_slice = next_slice(budget)
            fname = fp.name
            user_msg = (
                f"[CONTEXT COMPACTION SUMMARY after turns 0..{t-1} for task '{task_title}']\n"
                f"Audited error paths, grep call-sites, test tracebacks, and state invariants in prior turns. "
                f"Now inspect `{fname}`:\n```python\n{code_slice}\n```\n\n"
                f"Analyze this section in detail (at least 220 words): identify failure modes, resource-cleanup "
                f"invariants, and the next concrete test or patch."
            )
            history = [{"role": "user", "content": user_msg}]
            kind = "compaction"
        elif t == 2:
            fp, raw, _ = next_slice(400)
            fname = fp.name
            user_msg = (
                f"{_make_grep_output(fp, raw)}\n\n"
                f"{_make_test_output(fp.stem, t)}\n\n"
                f"Connect these grep matches and failing test output to the earlier audit (at least 220 words): "
                f"explain the likely root cause and which implementation block to read next."
            )
            history.append({"role": "user", "content": user_msg})
            kind = "grep_and_test"
        elif t == 6:
            fp, raw, code_slice = next_slice(budget)
            fname = fp.name
            user_msg = (
                f"{_make_diff_output(fp, raw)}\n\n"
                f"Additional context `read_file('{fname}')`:\n```python\n{code_slice}\n```\n\n"
                f"Review this proposed diff against the full implementation slice (at least 220 words): check "
                f"backward compatibility, edge cases, and regression test coverage."
            )
            history.append({"role": "user", "content": user_msg})
            kind = "diff_review"
        else:
            fp, _, code_slice = next_slice(budget)
            fname = fp.name
            if t == 0:
                user_msg = (
                    f"Task: {task_title}\n\nInitial tool output `read_file('{fname}')`:\n```python\n{code_slice}\n```\n\n"
                    f"Perform a thorough engineering audit of this code (at least 220 words): summarize its public "
                    f"contract, internal state invariants, subtle edge cases, and specify the next symbol to inspect."
                )
            else:
                user_msg = (
                    f"Tool result (turn {t}) `read_file('{fname}')`:\n```python\n{code_slice}\n```\n\n"
                    f"Continue auditing '{task_title}' (at least 220 words): connect this slice to prior findings, "
                    f"identify subtle bugs or resource leaks, and specify the exact regression test to write next."
                )
            history.append({"role": "user", "content": user_msg})
            kind = "read_file"

        turns.append({
            "turn_index": t,
            "kind": kind,
            "is_compaction_turn": is_compact,
            "pause_before_s": 0.0 if t == 0 else 0.35,
            "target_tokens": target_out_tokens,
            "approx_prompt_tokens": sum(_tok_count(tok, m["content"]) for m in history) + _tok_count(tok, AGENT_SYSTEM_PROMPT),
            "messages": [dict(m) for m in history],
        })

        scripted_assistant = (
            f"Turn {t} engineering audit of `{fname}`:\n"
            f"1. Control flow and public contract: I traced the primary entry points, helper methods, and "
            f"state transitions in this section. Callers rely on strict preconditions for input types, "
            f"encoding boundaries, and buffer lifetimes, and expect exception hierarchies to remain stable.\n"
            f"2. State invariants and failure modes: Partial mutation during error handling is a key hazard "
            f"whenever multi-step parsing, stream positioning, or descriptor cleanup runs without a finally "
            f"guard. Empty inputs, non-ASCII sequences, and re-entrant calls need isolated regression tests.\n"
            f"3. Verification plan: Next, inspect downstream callers and teardown paths to verify cleanup invariants."
        )
        history.append({"role": "assistant", "content": scripted_assistant})

    return {
        "id": session_id,
        "task_title": task_title,
        "system_prompt": AGENT_SYSTEM_PROMPT,
        "turns": turns,
    }, sources


def _build_100_quality_tasks(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    # 35 math tasks (max_tokens=1024 so Qwen3 never truncates mid-derivation)
    for i in range(35):
        kind = i % 5
        if kind == 0:
            a, b, c = rng.randint(17, 94), rng.randint(13, 89), rng.randint(100, 999)
            ans = a * b + c
            prompt = f"Compute the exact integer value of ({a} * {b}) + {c}. Keep steps concise and end with `FINAL_ANSWER: <integer>`."
        elif kind == 1:
            a, b, m = rng.randint(25, 199), rng.randint(19, 149), rng.choice([7, 11, 13, 17, 19, 23, 29])
            ans = (a * b) % m
            prompt = f"Compute the exact remainder when {a} * {b} is divided by {m}. Keep steps concise and end with `FINAL_ANSWER: <integer>`."
        elif kind == 2:
            x, p, q = rng.randint(-25, 45), rng.randint(3, 19), rng.randint(-40, 40)
            r = p * x + q
            ans = x
            prompt = f"Solve for the integer x: {p}x + ({q}) = {r}. Keep steps concise and end with `FINAL_ANSWER: <integer>`."
        elif kind == 3:
            a, d, n = rng.randint(2, 20), rng.randint(2, 9), rng.randint(8, 25)
            ans = n * (2 * a + (n - 1) * d) // 2
            prompt = f"Find the exact sum of the first {n} terms of the arithmetic sequence starting at {a} with common difference {d}. Keep steps concise and end with `FINAL_ANSWER: <integer>`."
        else:
            g = rng.randint(4, 29)
            u = rng.choice([3, 5, 7, 11, 13, 17])
            v = rng.choice([4, 9, 16, 25])
            a, b = g * u, g * v
            ans = math.gcd(a, b)
            prompt = f"Compute gcd({a}, {b}). Keep steps concise and end with `FINAL_ANSWER: <integer>`."
        tasks.append({
            "id": f"task_math_{i+1:02d}",
            "category": "math",
            "grader": "exact_final_number",
            "prompt": prompt,
            "expected": str(ans),
            "max_tokens": 1024,
        })

    # 35 non-verbatim JSON extraction tasks (requires reading prose + computing derived integer fields!)
    cities = ["Seattle", "Austin", "Boston", "Denver", "Chicago", "Portland", "Atlanta", "Miami", "Phoenix", "Detroit"]
    teams = ["SRE", "DBA", "Frontend", "Security", "MLOps", "Kernel", "Storage", "Network"]
    for i in range(35):
        svc = f"svc-{rng.choice(['auth','billing','search','ingest','ledger','cache','notify'])}-{rng.randint(10,99)}"
        city = cities[(i + rng.randint(0, 9)) % len(cities)]
        team = teams[(i + rng.randint(0, 7)) % len(teams)]
        ok_reqs = rng.randint(40, 120)
        err_reqs = rng.randint(2, 18)
        total_reqs = ok_reqs + err_reqs
        high_err = err_reqs >= 10
        sev = "critical" if high_err else "warning"
        note = (
            f"Incident report {1000+i}: During the morning window in {city}, the {team} group paged on {svc}. "
            f"The probe recorded {ok_reqs} successful calls and {err_reqs} failed calls."
        )
        expected_obj = {
            "service": svc,
            "city": city,
            "team": team,
            "total_calls": total_reqs,
            "failed_calls": err_reqs,
            "severity": sev,
        }
        prompt = (
            "Read the incident note and output ONLY a single valid JSON object with EXACT keys: "
            "`service` (string), `city` (string), `team` (string), `total_calls` (integer = successful + failed), "
            "`failed_calls` (integer), and `severity` (string: \"critical\" if failed_calls >= 10 else \"warning\").\n\n"
            f"Note: {note}"
        )
        tasks.append({
            "id": f"task_json_{i+1:02d}",
            "category": "json_extraction",
            "grader": "exact_json_object",
            "prompt": prompt,
            "expected": expected_obj,
            "max_tokens": 256,
        })

    # 15 code-trace + 15 instruction-following tasks
    for i in range(15):
        nums = [rng.randint(1, 12) for _ in range(5)]
        thresh, mult = rng.randint(4, 9), rng.randint(2, 4)
        acc = sum(x * mult if x >= thresh else -x for x in nums)
        code = (
            f"nums = {nums}\nacc = 0\nfor x in nums:\n    if x >= {thresh}:\n        acc += x * {mult}\n"
            f"    else:\n        acc -= x\nprint(acc)"
        )
        tasks.append({
            "id": f"task_code_{i+1:02d}",
            "category": "code_trace",
            "grader": "exact_final_number",
            "prompt": f"Trace the Python code concisely and give the printed integer. End with `FINAL_ANSWER: <integer>`.\n```python\n{code}\n```",
            "expected": str(acc),
            "max_tokens": 512,
        })

    topics = [
        "mountain weather", "solar panels", "glass blowing", "bicycle gears", "tidal pools",
        "lighthouse lenses", "ceramic kilns", "bridge cables", "beekeeping", "glacier cores",
        "compass needles", "violin strings", "rain gauges", "windmill blades", "chalk cliffs",
    ]
    for idx in range(15):
        n_lines = 3 + (idx % 4)
        prefix = f"ITEM-{idx+1}"
        forbidden = ["the", "and", "very", "just", "really"][idx % 5]
        tasks.append({
            "id": f"task_inst_{idx+1:02d}",
            "category": "instruction_following",
            "grader": "line_format_constraint",
            "prompt": (
                f"Write EXACTLY {n_lines} non-empty lines about {topics[idx]}. "
                f"Every line MUST start with `{prefix}: ` and contain at least 4 words. "
                f"Do NOT use the word `{forbidden}` anywhere (case-insensitive). Output ONLY those {n_lines} lines."
            ),
            "expected": {
                "exact_lines": n_lines,
                "line_prefix": f"{prefix}: ",
                "min_words_per_line": 4,
                "forbidden_word": forbidden,
            },
            "max_tokens": 256,
        })

    assert len(tasks) == 100
    return tasks


def _build_supplement_windows(files: list[Path], tok: Any) -> list[dict[str, Any]]:
    """40 fixed 32-token /v1/completions windows (>=1,280 positions) across code, prose, JSON, math."""
    windows: list[dict[str, Any]] = []
    # 20 distinct code slices (~160 tokens of prefix each)
    for i, fp in enumerate(files[:20]):
        raw = fp.read_text(encoding="utf-8", errors="replace")
        off = min(max(0, len(raw) // 3), max(0, len(raw) - 2500))
        nl = raw.find("\n", off)
        if nl != -1:
            off = nl + 1
        pfx, _ = _slice_to_tokens(raw, tok, 160, offset_chars=off)
        windows.append({
            "id": f"win_code_{i+1:02d}",
            "domain": "code",
            "prompt_text": pfx,
            "target_tokens": 32,
        })
    # 20 diverse prose/math/JSON/agent prefixes
    seeds = [
        ("prose", "Coastal estuaries act as dynamic mixing zones where freshwater river discharge meets tidal saltwater inflow. Because riverine sediment settles whenever current velocity drops,"),
        ("prose", "Mechanical timekeeping transformed early modern navigation by turning longitude determination into a problem of precision metallurgy and thermal compensation. On land, pendulum clocks"),
        ("prose", "In distributed storage engines, tail latency at the 99th percentile frequently dominates user-perceived responsiveness even when median latency looks healthy. When a single client request"),
        ("prose", "Sourdough fermentation relies on a symbiotic culture of wild yeasts and lactic acid bacteria. As flour hydrates, endogenous amylase enzymes break damaged starch granules into"),
        ("prose", "Museum conservators planning the long-term preservation of nineteenth-century oil paintings must balance visibility against photochemical degradation. Relative humidity fluctuations cause"),
        ("prose", "Electrifying heavy rail freight across mountainous grades poses distinct engineering trade-offs compared with flat commuter lines. Overhead catenary wires deliver continuous power"),
        ("prose", "Reintroducing apex predators into managed forest watersheds initiates trophic cascades that extend far beyond direct prey populations. When ungulate herds alter their foraging"),
        ("prose", "Municipal fiber deployments, rural electric cooperatives, and subsidized private-carrier auctions represent three distinct institutional models for closing the last-mile broadband gap."),
        ("prose", "During a four-hour electronic health record outage, clinical teams fall back to paper order sets, manual medication reconciliation, and telephone lab verification. The sharpest bottleneck"),
        ("prose", "Coffee processing begins within hours of cherry harvest to prevent uncontrolled fermentation. In the washed method, mechanical depulpers strip the outer skin before mucilage breaks down"),
        ("math", "Theorem: There are infinitely many primes congruent to 3 modulo 4. Proof: Suppose for contradiction that p_1, p_2, ..., p_k is a complete list of all such primes other than 3. Consider N ="),
        ("math", "In the coupon collector's problem with n distinct coupon types, let T_i be the number of draws needed to obtain the i-th new type after i-1 distinct types have been seen. Then T_i follows"),
        ("math", "For the scalar test equation y'(t) = lambda * y(t) with Re(lambda) < 0, the explicit forward Euler discretization y_{n+1} = (1 + h*lambda) y_n is absolutely stable if and only if"),
        ("math", "Let A be a real symmetric n-by-n matrix with eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n. By the Rayleigh-Ritz variational principle, the largest eigenvalue satisfies"),
        ("math", "Consider a random walk on the integers starting at 0 that moves +1 with probability p and -1 with probability 1-p. Define the hitting probability h(k) of reaching N before 0:"),
        ("json", '{"service":"ledger-writer","region":"us-west-2","replicas":3,"consistency":"quorum","checkpoint_interval_s":30,"alerts":[{"id":"wal_lag_high","threshold_ms":250,'),
        ("json", '{"pipeline":"release-v4","stages":[{"name":"unit_tests","timeout_s":180,"required":true},{"name":"integration_smoke","timeout_s":600,"gates":[{"metric":"p99_ms",'),
        ("json", '{"playbook":"ehr-downtime","phases":[{"phase":"triage","sla_minutes":10,"owner":"incident_commander","actions":["open bridge","notify pharmacy","activate paper orders"'),
        ("agent", "Tool result `run_tests('tests/test_cache.py')` returned exit code 1: AssertionError in test_eviction_preserves_pinned_entries. Expected cache size 4 after inserting 6 keys with 2 pinned"),
        ("agent", "Tool result `git_diff('scheduler.py')`: removed redundant full-vocab lm_head matmul on non-final prefill chunks. Next verification step: confirm 0-ULP equivalence on greedy decode and"),
    ]
    for i, (dom, txt) in enumerate(seeds):
        windows.append({
            "id": f"win_{dom}_{i+1:02d}",
            "domain": dom,
            "prompt_text": txt,
            "target_tokens": 32,
        })
    assert len(windows) == 40
    return windows


def _precompute_expected_prompt_tokens(pack: dict[str, Any], model_dirs: list[Path]) -> dict[str, dict[str, int]]:
    """Pre-compute exact prompt token counts per template_sha256 for every salted request in the pack."""
    out: dict[str, dict[str, int]] = {}
    pack_id = str(pack["pack_id"])
    sc = pack["scenarios"]

    for mdir in model_dirs:
        if not mdir.is_dir():
            continue
        tok, tpl_sha = _load_builder_tokenizer(mdir)
        if not tpl_sha:
            continue
        # Check whether model needs enable_thinking=False (Qwen3.5/3.6)
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        mtype = str(cfg.get("model_type", ""))
        ctk = {"enable_thinking": False} if "qwen3_5" in mtype else None
        key_id = f"{tpl_sha}:nothink" if ctk else tpl_sha
        counts: dict[str, int] = {}

        # 1. chat (b1) & load_curve_chat (b1, b2, b4, b8)
        for cell_sc, cell_id in (
            ("chat", "b1"),
            ("load_curve_chat", "b1"),
            ("load_curve_chat", "b2"),
            ("load_curve_chat", "b4"),
            ("load_curve_chat", "b8"),
        ):
            salt = make_cell_salt(pack_id, cell_sc, cell_id)
            for p in sc["chat"]["prompts"]:
                msgs = inject_salt_into_messages(p["messages"], salt)
                pt = _chat_prompt_count(tok, msgs, ctk)
                if pt is not None:
                    counts[f"{cell_sc}:{cell_id}:{p['id']}"] = pt

        # 2. document (8k, 32k) & load_curve_doc8k (b1, b2, b4)
        for depth in ("8k", "32k"):
            salt = make_cell_salt(pack_id, "document", f"{depth}_b1")
            for d in sc["document"]["depths"][depth]:
                msgs = inject_salt_into_messages(d["messages"], salt)
                pt = _chat_prompt_count(tok, msgs, ctk)
                if pt is not None:
                    counts[f"document:{depth}_b1:{d['id']}"] = pt
        for b in (1, 2, 4):
            salt = make_cell_salt(pack_id, "load_curve_doc8k", f"b{b}")
            for d in sc["document"]["depths"]["8k"]:
                msgs = inject_salt_into_messages(d["messages"], salt)
                pt = _chat_prompt_count(tok, msgs, ctk)
                if pt is not None:
                    counts[f"load_curve_doc8k:b{b}:{d['id']}"] = pt

        # 3. agent_session (3 sessions)
        for sess in sc["agent_session"]["sessions"]:
            salt = make_cell_salt(pack_id, "agent_session", sess["id"])
            sys_p = f"{salt}\n\n{sess['system_prompt']}"
            for turn in sess["turns"]:
                msgs = [{"role": "system", "content": sys_p}] + [dict(m) for m in turn["messages"]]
                pt = _chat_prompt_count(tok, msgs, ctk)
                if pt is not None:
                    counts[f"agent_session:{sess['id']}:t{turn['turn_index']}"] = pt

        # 4. swarm (b2, b4, b8)
        for b in (2, 4, 8):
            salt = make_cell_salt(pack_id, "swarm", f"b{b}")
            for sess in sc["swarm"]["sessions"][:b]:
                sys_p = f"{salt}\n\n{sess['system_prompt']}"
                for turn in sess["turns"]:
                    msgs = [{"role": "system", "content": sys_p}] + [dict(m) for m in turn["messages"]]
                    pt = _chat_prompt_count(tok, msgs, ctk)
                    if pt is not None:
                        counts[f"swarm:b{b}:{sess['id']}:t{turn['turn_index']}"] = pt

        out[key_id] = counts
    return out


def build_public_pack(
    *,
    seed_str: str,
    out_path: Path,
    sizing_model_dir: Path,
    precompute_model_dirs: list[Path],
) -> dict[str, Any]:
    tok, _ = _load_builder_tokenizer(sizing_model_dir)
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    all_py = sorted(
        [p for p in stdlib.glob("*.py") if p.stat().st_size >= 25_000 and not p.name.startswith("_")],
        key=lambda p: (-p.stat().st_size, p.name),
    )
    # Dev pack uses only the even-indexed stdlib files; unseen pack is authored independently by Speed.
    pool = [p for idx, p in enumerate(all_py) if idx % 2 == 0]
    prose_corpus = _extract_prose_docstrings(pool)

    chat_prompts = [
        {"id": p["id"], "domain": p["domain"], "license": "CC0-1.0", "messages": [{"role": "user", "content": p["prompt"]}]}
        for p in PUBLIC_CHAT_PROMPTS
    ]

    # Documents: 4 distinct 8K (2 code + 2 real prose documentation) & 4 distinct 32K (2 code + 2 real prose+code)
    doc_questions = [
        "Explain the top-level architecture, primary contracts, error-handling strategy, and three subtle edge cases in this document. Provide at least 220 words of concrete technical analysis.",
        "Identify all state-mutation invariants, cleanup paths, and potential concurrency or backward-compatibility hazards in this document. Write at least 220 words with exact references.",
        "Summarize the public interface design, input-validation boundaries, and subtle serialization or parsing pitfalls described in this document. Write at least 220 words.",
        "Audit this document for operational failure modes, performance bottlenecks on large inputs, and critical regression tests to add. Write at least 220 words.",
    ]
    doc_8k: list[dict[str, Any]] = []
    doc_32k: list[dict[str, Any]] = []

    for i in range(4):
        if i % 2 == 0:
            rot = pool[i * 2:] + pool[:i * 2]
            txt, tc, srcs = _concat_distinct_stdlib_to_tokens(rot, tok, 7900)
            kind = "code"
        else:
            off = (i // 2) * 35000
            txt, tc = _slice_to_tokens(prose_corpus, tok, 7900, offset_chars=off)
            srcs = [{"file": "python3.12_stdlib_docstrings", "license": "PSF-2.0", "approx_tokens": tc}]
            kind = "prose_docs"
        doc_8k.append({
            "id": f"doc_8k_{i+1:02d}",
            "domain": f"document_8k_{kind}",
            "approx_prompt_tokens": tc,
            "sources": srcs,
            "messages": [{"role": "user", "content": f"Read the following technical document carefully:\n\n{txt}\n\nQuestion: {doc_questions[i]}"}],
        })

    for i in range(4):
        if i % 2 == 0:
            rot = pool[(i * 3 + 1) % len(pool):] + pool[:(i * 3 + 1) % len(pool)]
            txt, tc, srcs = _concat_distinct_stdlib_to_tokens(rot, tok, 31500)
            kind = "code"
        else:
            off = (i // 2) * 60000
            p_chunk, p_tc = _slice_to_tokens(prose_corpus, tok, 18000, offset_chars=off)
            rot = pool[(i * 4 + 2) % len(pool):] + pool[:(i * 4 + 2) % len(pool)]
            c_chunk, c_tc, c_srcs = _concat_distinct_stdlib_to_tokens(rot, tok, 31500 - p_tc)
            txt = p_chunk + "\n\n" + c_chunk
            tc = _tok_count(tok, txt)
            srcs = [{"file": "python3.12_stdlib_docstrings", "license": "PSF-2.0", "approx_tokens": p_tc}] + c_srcs
            kind = "mixed_prose_code"
        doc_32k.append({
            "id": f"doc_32k_{i+1:02d}",
            "domain": f"document_32k_{kind}",
            "approx_prompt_tokens": tc,
            "sources": srcs,
            "messages": [{"role": "user", "content": f"Read the following long technical document carefully:\n\n{txt}\n\nQuestion: {doc_questions[i]}"}],
        })

    # 3 distinct 12-turn Scripted Agent Sessions peaking ~38-40K with varied tool outputs + compaction
    agent_sessions: list[dict[str, Any]] = []
    agent_titles = [
        "Audit serialization & stream-framing invariants across core stdlib modules",
        "Audit CLI argument parsing, introspection, and error propagation invariants",
        "Audit archive handling, filesystem traversal, and cleanup safety invariants",
    ]
    budgets_40k = [3600, 3800, 1200, 4600, 5200, 5800, 5400, 5600, 3600, 4200, 4600, 5000]
    for s_idx in range(3):
        rot = pool[s_idx * 5:] + pool[:s_idx * 5]
        sess, _ = _build_scripted_agent_session(
            session_id=f"agent_main_{s_idx+1:02d}",
            task_title=agent_titles[s_idx],
            files=rot[:10],
            tok=tok,
            n_turns=12,
            turn_token_budgets=budgets_40k,
            compaction_turn=8,
            target_out_tokens=96,
        )
        agent_sessions.append(sess)

    # 8 concurrent Swarm sessions sharing identical system prompt + tool definitions
    swarm_sessions: list[dict[str, Any]] = []
    for s_idx in range(8):
        rot = pool[s_idx % len(pool):] + pool[:s_idx % len(pool)]
        sess, _ = _build_scripted_agent_session(
            session_id=f"swarm_agent_{s_idx+1:02d}",
            task_title=f"Sub-agent #{s_idx+1}: audit {rot[0].name} and dependent helpers",
            files=rot[:6],
            tok=tok,
            n_turns=6,
            turn_token_budgets=[2200, 2000, 800, 2200, 2400, 2400],
            compaction_turn=None,
            target_out_tokens=96,
        )
        swarm_sessions.append(sess)

    seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16)
    seed_sha = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()

    pack: dict[str, Any] = {
        "schema_version": PACK_SCHEMA_VERSION,
        "pack_id": "public_pack_v1",
        "pack_version": "2.0.0",
        "tier": "development",
        "seed_sha256": seed_sha,
        "licenses": [
            {
                "name": "PSF-2.0",
                "scope": "Python 3.12 standard library source & docstring excerpts",
                "notice": "Copyright (c) 2001-2026 Python Software Foundation; All Rights Reserved. Used under PSF License Version 2.",
            },
            {
                "name": "CC0-1.0",
                "scope": "Original benchmark prompts, scripted agent tool traces, and deterministic tasks",
                "notice": "Public domain dedication (CC0 1.0 Universal).",
            },
        ],
        "memory_budgets_gb": {
            "4b_class": 14.0,
            "35b_moe_class": 36.0,
            "inkling2_mini_class": 36.0,
        },
        "profiles": {
            "quick": {
                "description": "SMOKE ONLY — fast developer iteration (1 repeat; not for publication).",
                "smoke_only": True,
                "repeats": 1,
                "scenarios": ["chat", "document", "agent_session", "swarm", "load_curve"],
                "chat_requests": 4,
                "chat_target_tokens": 128,
                "document_depths": ["8k"],
                "document_requests_per_depth": 2,
                "document_target_tokens": 96,
                "agent_session_ids": ["agent_main_01"],
                "agent_max_turns": 4,
                "swarm_concurrencies": [2],
                "swarm_max_turns": 2,
                "load_curve_chat_concurrencies": [1, 2, 4],
                "load_curve_chat_requests": 4,
                "load_curve_chat_target_tokens": 128,
                "load_curve_doc8k_concurrencies": [1, 2],
                "load_curve_doc8k_requests": 2,
                "load_curve_doc8k_target_tokens": 96,
            },
            "full": {
                "description": "Publishable profile: >=10 reqs & >=2,000 tok on short decode cells, 3 distinct agent sessions (session 0 repeated 3x for noise), 4 distinct docs/depth x 3 repeats.",
                "smoke_only": False,
                "repeats": 3,
                "scenarios": ["chat", "document", "agent_session", "swarm", "load_curve"],
                "chat_requests": 10,
                "chat_target_tokens": 256,
                "document_depths": ["8k", "32k"],
                "document_requests_per_depth": 4,
                "document_target_tokens": 128,
                "agent_session_ids_by_repeat": [
                    ["agent_main_01", "agent_main_02", "agent_main_03"],
                    ["agent_main_01"],
                    ["agent_main_01"],
                ],
                "agent_max_turns": 12,
                "swarm_concurrencies": [2, 4, 8],
                "swarm_max_turns": 6,
                "load_curve_chat_concurrencies": [1, 2, 4, 8],
                "load_curve_chat_requests": 10,
                "load_curve_chat_target_tokens": 256,
                "load_curve_doc8k_concurrencies": [1, 2, 4],
                "load_curve_doc8k_requests": 4,
                "load_curve_doc8k_target_tokens": 128,
            },
        },
        "scenarios": {
            "chat": {"target_tokens": 256, "prompts": chat_prompts},
            "document": {"target_tokens": 128, "depths": {"8k": doc_8k, "32k": doc_32k}},
            "agent_session": {"sessions": agent_sessions},
            "swarm": {"sessions": swarm_sessions},
            "load_curve": {"chat_target_tokens": 256, "doc_target_tokens": 128},
        },
        "supplement_windows": _build_supplement_windows(pool, tok),
        "quality_tasks": _build_100_quality_tasks(seed_int),
    }

    pack["expected_prompt_tokens"] = _precompute_expected_prompt_tokens(pack, precompute_model_dirs)

    errs = validate_pack_dict(pack)
    if errs:
        raise RuntimeError("Generated pack failed validation:\n" + "\n".join(errs))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(pack, indent=2) + "\n"
    out_path.write_text(raw_json, encoding="utf-8")
    sha = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    max_ag_pt = max(t["approx_prompt_tokens"] for s in agent_sessions for t in s["turns"])
    print(
        f"Built {out_path.name} (schema={PACK_SCHEMA_VERSION}, sha256={sha[:16]}..., "
        f"size={len(raw_json)/1e6:.2f} MB, chat={len(chat_prompts)}, doc8k={len(doc_8k)}, "
        f"doc32k={len(doc_32k)}, agent_sessions={len(agent_sessions)} max_turn_tok={max_ag_pt}, "
        f"swarm={len(swarm_sessions)}, supplement_windows={len(pack['supplement_windows'])}, "
        f"tasks={len(pack['quality_tasks'])}, precomputed_templates={len(pack['expected_prompt_tokens'])})"
    )
    return pack


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", default="local-inference-bench-dev-v2-20261205")
    ap.add_argument("--sizing-model-dir", type=Path, required=True)
    ap.add_argument("--precompute-model-dir", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "packs/public_pack_v1.json")
    args = ap.parse_args()
    dirs = [args.sizing_model_dir] + [d for d in args.precompute_model_dir if d != args.sizing_model_dir]
    build_public_pack(
        seed_str=args.seed,
        out_path=args.out,
        sizing_model_dir=args.sizing_model_dir,
        precompute_model_dirs=dirs,
    )


if __name__ == "__main__":
    main()
