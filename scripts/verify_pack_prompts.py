#!/usr/bin/env python3
"""Verify packs/public_pack_v1.json integrity and audit every result file's pack_sha256."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

KNOWN_PRE_RELEASE_PACKS = {
    "6a76e6f3109d": "pre-release v0.1 (identical content_sha 1d3325a1e2a7 + 7 templates; pre-release headers & 2-tok salt prefix)",
    "16be99cf68aa": "pre-release v0.1 (identical content_sha 1d3325a1e2a7 + 5 templates before adding 2 Qwen4 templates; pre-release salt prefix)",
    "21404d135efb": "pre-release smoke-only (same 20 chat prompts pre-interleaving + 3 templates; pre-release salt prefix)",
}


def canonical_content_sha(pack: dict) -> tuple[str, str]:
    """Return (ordered_content_sha256, set_invariant_content_sha256) of all workload prompts/tasks."""
    ordered = {
        "scenarios": pack.get("scenarios"),
        "supplement_windows": pack.get("supplement_windows"),
        "quality_tasks": pack.get("quality_tasks"),
    }
    ordered_sha = hashlib.sha256(
        json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # Order-invariant hash (sorts chat prompts by id) to prove identical prompt set across pre-interleaving packs
    norm = json.loads(json.dumps(ordered))
    chat_prompts = (norm.get("scenarios") or {}).get("chat", {}).get("prompts")
    if isinstance(chat_prompts, list):
        norm["scenarios"]["chat"]["prompts"] = sorted(chat_prompts, key=lambda x: str(x.get("id", "")))
    set_sha = hashlib.sha256(
        json.dumps(norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return ordered_sha, set_sha


def main() -> None:
    pack_path = REPO_ROOT / "packs/public_pack_v1.json"
    raw = pack_path.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    pack = json.loads(raw)
    ordered_sha, set_sha = canonical_content_sha(pack)

    print(f"Published pack: {pack_path.relative_to(REPO_ROOT)}")
    print(f"  file_sha256          : {file_sha}")
    print(f"  ordered_content_sha  : {ordered_sha}")
    print(f"  prompt_set_sha256    : {set_sha}")
    print(f"  templates_registered : {len(pack.get('expected_prompt_tokens') or {})}")
    print()

    unknown = []
    rows = sorted((REPO_ROOT / "results").rglob("*.json"))
    for fp in rows:
        d = json.loads(fp.read_text(encoding="utf-8"))
        sha = str((d.get("pack") or {}).get("pack_sha256") or d.get("pack_sha256") or "")
        pref = sha[:12]
        if sha == file_sha:
            status = "exact match (public_pack_v1.json)"
        elif pref in KNOWN_PRE_RELEASE_PACKS:
            status = KNOWN_PRE_RELEASE_PACKS[pref]
        else:
            status = f"UNKNOWN pack_sha256={sha!r}"
            unknown.append(fp.relative_to(REPO_ROOT).as_posix())
        print(f"  {fp.relative_to(REPO_ROOT).as_posix():55s} | {pref:12s} | {status}")

    print(f"\nAudited {len(rows)} result files ({len(unknown)} unknown hashes).")
    if unknown:
        sys.exit(1)


if __name__ == "__main__":
    main()
