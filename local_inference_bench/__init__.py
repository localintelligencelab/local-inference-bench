"""Local Inference Bench — Neutral, Portable, Self-Describing Inference Benchmark Suite.

Strictly decoupled into three layers:
  1. Client (lightweight HTTP/SSE driver + recipe runner + unified memory telemetry; zero MLX)
  2. Workload Pack (locked schema `local_inference_bench_workload_pack_1`, SHA-256 hashed, license-recorded)
  3. Scorer (post-hoc timed-output agreement against shipped native-BF16/FP32-margin reference,
             5-line summary, burst-aware interactivity, diagnostics)
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

BENCH_VERSION = "3.1.0"
SCHEMA_VERSION = "local_inference_bench_run_result_1"
VERIFY_SCHEMA_VERSION = "local_inference_bench_verify_result_1"
PACK_SCHEMA_VERSION = "local_inference_bench_workload_pack_1"
REF_SCHEMA_VERSION = "local_inference_bench_reference_1"

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_cell_salt(pack_id: str, scenario: str, cell_id: str, repeat_idx: int | None = None) -> str:
    """Deterministic per-cell cache-busting salt.

    - In recipe mode (fresh server per repeat, repeat_idx=None): identical across repeats so
      timed outputs match the shipped offline reference with zero cross-cell cache bleed.
    - In --base-url mode without restart (repeat_idx >= 1): includes repeat suffix so later
      repeats cannot hit earlier repeats' cache (repeat 0 still matches the reference).
    """
    key = f"{pack_id}:{scenario}:{cell_id}" if (repeat_idx is None or repeat_idx == 0) else f"{pack_id}:{scenario}:{cell_id}:r{repeat_idx}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    rep_tag = "" if (repeat_idx is None or repeat_idx == 0) else f" repeat={repeat_idx}"
    return f"[lib-salt scenario={scenario} cell={cell_id}{rep_tag} id={digest}]"


def inject_salt_into_messages(messages: list[dict[str, str]], salt: str) -> list[dict[str, str]]:
    """Prepend salt cleanly at the top of the system prompt (creating one if absent)."""
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{salt}\n\n{out[0]['content']}"
    else:
        out.insert(0, {"role": "system", "content": salt})
    return out


def get_git_info(repo_dir: Path | None = None) -> dict[str, object]:
    """Return real git commit SHA and dirty status."""
    root = repo_dir or REPO_ROOT
    sha = "unknown"
    dirty = None
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty, "repo_root": str(root)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def client_source_hashes() -> dict[str, str]:
    pkg_dir = Path(__file__).resolve().parent
    return {p.name: sha256_file(p) for p in sorted(pkg_dir.glob("*.py"))}


def engine_source_hashes(recipe: dict[str, Any] | None) -> dict[str, str]:
    """Hash local engine Python source files referenced by a recipe for airtight provenance."""
    if not isinstance(recipe, dict):
        return {}
    explicit = recipe.get("engine_source_paths")
    candidates: list[Path] = []
    if isinstance(explicit, list) and explicit:
        for raw in explicit:
            p = Path(str(raw)).expanduser()
            if p.is_file():
                candidates.append(p)
            elif p.is_dir():
                candidates.extend(
                    f for f in sorted(p.glob("*.py")) if not f.name.startswith("test_")
                )
    else:
        cmd = recipe.get("command") or []
        seen_dirs: set[Path] = set()
        for arg in cmd:
            if not isinstance(arg, str) or not arg.endswith(".py"):
                continue
            p = Path(arg).expanduser()
            if not p.is_file():
                continue
            s_parts = set(p.parts)
            if "site-packages" in s_parts or ".venv" in s_parts or "venv" in s_parts:
                continue
            parent = p.resolve().parent
            if parent not in seen_dirs:
                seen_dirs.add(parent)
                candidates.extend(
                    f for f in sorted(parent.glob("*.py")) if not f.name.startswith("test_")
                )
    out: dict[str, str] = {}
    for fp in sorted({c.resolve() for c in candidates}):
        key = f"{fp.parent.name}/{fp.name}"
        try:
            out[key] = sha256_file(fp)
        except OSError:
            continue
    return out
