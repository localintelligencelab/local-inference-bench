"""Standalone structure-only validator for Local Inference Bench Workload Packs (v2 locked).

Pure stdlib workload pack validator for reproducible benchmark submissions.
Pure Python stdlib — zero third-party dependencies.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

LOCKED_PACK_SCHEMA_VERSION = "local_inference_bench_workload_pack_1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def validate_pack_dict(pack: Any) -> list[str]:
    """Return a list of structural errors (empty list == VALID)."""
    errs: list[str] = []
    if not isinstance(pack, dict):
        return ["Top-level JSON must be an object."]

    if pack.get("schema_version") != LOCKED_PACK_SCHEMA_VERSION:
        errs.append(f"schema_version must be {LOCKED_PACK_SCHEMA_VERSION!r}, got {pack.get('schema_version')!r}")

    if "seed" in pack:
        errs.append("Raw `seed` must NOT be stored in the pack; store `seed_sha256` only.")

    sha = pack.get("seed_sha256")
    if not isinstance(sha, str) or not _HEX64.match(sha):
        errs.append("seed_sha256 must be a 64-char lowercase hex SHA-256 digest.")

    if pack.get("tier") not in ("development", "unseen"):
        errs.append(f"tier must be 'development' or 'unseen', got {pack.get('tier')!r}")

    if not isinstance(pack.get("pack_id"), str) or len(pack["pack_id"]) < 3:
        errs.append("pack_id must be a non-empty string (len >= 3).")

    lics = pack.get("licenses")
    if not isinstance(lics, list) or not lics:
        errs.append("licenses must be a non-empty list.")
    else:
        for i, lic in enumerate(lics):
            if not isinstance(lic, dict) or not lic.get("name") or not lic.get("scope"):
                errs.append(f"licenses[{i}] must have `name` and `scope`.")

    budgets = pack.get("memory_budgets_gb")
    if not isinstance(budgets, dict) or not budgets:
        errs.append("memory_budgets_gb must be a non-empty dict of positive floats.")

    profs = pack.get("profiles")
    if not isinstance(profs, dict) or "quick" not in profs or "full" not in profs:
        errs.append("profiles must contain both `quick` and `full`.")
    else:
        full = profs["full"]
        if not isinstance(full, dict) or int(full.get("repeats", 0)) < 3:
            errs.append("profiles.full.repeats must be >= 3.")
        if int(full.get("chat_requests", 0)) < 10:
            errs.append("profiles.full.chat_requests must be >= 10.")
        if int(full.get("chat_requests", 0)) * int(full.get("chat_target_tokens", 0)) < 2000:
            errs.append("profiles.full chat must produce >= 2,000 output tokens per cell.")

    sc = pack.get("scenarios")
    if not isinstance(sc, dict):
        errs.append("scenarios must be an object.")
        return errs

    # 1. chat
    chat = sc.get("chat")
    if not isinstance(chat, dict) or not isinstance(chat.get("prompts"), list) or len(chat["prompts"]) < 10:
        errs.append("scenarios.chat.prompts must contain >= 10 prompts.")
    else:
        seen_ids: set[str] = set()
        for i, p in enumerate(chat["prompts"]):
            if not isinstance(p, dict) or not p.get("id") or not isinstance(p.get("messages"), list) or not p["messages"]:
                errs.append(f"scenarios.chat.prompts[{i}] must have `id` and non-empty `messages`.")
            elif p["id"] in seen_ids:
                errs.append(f"Duplicate chat prompt id: {p['id']}")
            else:
                seen_ids.add(p["id"])

    # 2. document
    doc = sc.get("document")
    if not isinstance(doc, dict) or not isinstance(doc.get("depths"), dict):
        errs.append("scenarios.document.depths must be an object.")
    else:
        for depth in ("8k", "32k"):
            arr = doc["depths"].get(depth)
            if not isinstance(arr, list) or len(arr) < 3:
                errs.append(f"scenarios.document.depths.{depth} must contain >= 3 distinct documents.")
            else:
                for i, d in enumerate(arr):
                    if not isinstance(d, dict) or not d.get("id") or not isinstance(d.get("messages"), list):
                        errs.append(f"scenarios.document.depths.{depth}[{i}] invalid.")

    # 3. agent_session (3 distinct sessions)
    ag = sc.get("agent_session")
    if not isinstance(ag, dict) or not isinstance(ag.get("sessions"), list) or len(ag["sessions"]) < 3:
        errs.append("scenarios.agent_session.sessions must contain >= 3 distinct scripted sessions.")
    else:
        for s_i, sess in enumerate(ag["sessions"]):
            if not isinstance(sess, dict) or not sess.get("id") or not isinstance(sess.get("system_prompt"), str):
                errs.append(f"agent_session.sessions[{s_i}] missing id or system_prompt.")
                continue
            turns = sess.get("turns")
            if not isinstance(turns, list) or len(turns) < 8:
                errs.append(f"agent_session.sessions[{s_i}].turns must have >= 8 turns.")
            else:
                if not any(t.get("is_compaction_turn") for t in turns):
                    errs.append(f"agent_session.sessions[{s_i}] must include at least one compaction turn.")

    # 4. swarm
    sw = sc.get("swarm")
    if not isinstance(sw, dict) or not isinstance(sw.get("sessions"), list) or len(sw["sessions"]) < 8:
        errs.append("scenarios.swarm.sessions must contain >= 8 scripted agent sessions.")

    # 5. load_curve
    lc = sc.get("load_curve")
    if not isinstance(lc, dict) or "chat_target_tokens" not in lc or "doc_target_tokens" not in lc:
        errs.append("scenarios.load_curve must declare chat_target_tokens and doc_target_tokens.")

    # 6. supplement_windows
    wins = pack.get("supplement_windows")
    if not isinstance(wins, list) or len(wins) < 32:
        errs.append("supplement_windows must contain >= 32 fixed 32-token windows (>=1,024 positions).")
    else:
        for i, w in enumerate(wins):
            if not isinstance(w, dict) or not w.get("id") or not isinstance(w.get("prompt_text"), str) or int(w.get("target_tokens", 0)) < 16:
                errs.append(f"supplement_windows[{i}] invalid.")

    # 7. quality_tasks
    tasks = pack.get("quality_tasks")
    if not isinstance(tasks, list) or len(tasks) < 50:
        errs.append("quality_tasks must contain >= 50 deterministic tasks (100 recommended).")
    else:
        valid_graders = {"exact_final_number", "exact_json_object", "line_format_constraint"}
        for i, t in enumerate(tasks):
            if not isinstance(t, dict) or t.get("grader") not in valid_graders:
                errs.append(f"quality_tasks[{i}] has invalid grader {t.get('grader') if isinstance(t, dict) else None!r}.")

    return errs


def validate_pack_file(path: Path | str) -> list[str]:
    p = Path(path).resolve()
    if not p.is_file():
        return [f"Pack file not found: {p}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"Failed to parse JSON: {e}"]
    return validate_pack_dict(data)
