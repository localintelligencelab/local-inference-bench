"""Engine Recipe schema, PID-scoped launcher, live server introspection, and peak RSS sampler.

Every engine — mlx_lm.server, oMLX, Splash, llama-server, mlx-serve, uzu, Ollama — enters the
benchmark through the exact same recipe format. Zero hardcoded engine logic in the client.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO


REQUIRED_RECIPE_KEYS = {
    "recipe_id",
    "engine_name",
    "track",
    "model_id",
    "model_dir",
    "memory_budget_gb",
    "command",
}


_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_str(s: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        name = m.group(1)
        default = m.group(2) if m.group(2) is not None else ""
        return os.environ.get(name, default)

    return os.path.expanduser(_ENV_VAR_RE.sub(_repl, s))


def load_recipe(path: Path | str) -> dict[str, Any]:
    p = Path(path).resolve()
    data = json.loads(p.read_text(encoding="utf-8"))
    missing = REQUIRED_RECIPE_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Recipe {p} missing required keys: {sorted(missing)}")
    if data["track"] not in ("default", "tuned"):
        raise ValueError(f"Recipe {p} track must be 'default' or 'tuned', got {data['track']!r}")
    if not isinstance(data["command"], list) or not data["command"]:
        raise ValueError(f"Recipe {p} command must be a non-empty list of strings")
    for field in ("model_dir", "model_id", "served_model_name"):
        if isinstance(data.get(field), str):
            data[field] = _expand_env_str(data[field])
    data["command"] = [_expand_env_str(str(x)) for x in data["command"]]
    if isinstance(data.get("version_command"), list):
        data["version_command"] = [_expand_env_str(str(x)) for x in data["version_command"]]
    if isinstance(data.get("env"), dict):
        data["env"] = {str(k): _expand_env_str(str(v)) for k, v in data["env"].items()}
    data["_recipe_path"] = str(p)
    return data


def _expand_tokens(items: list[str], mapping: dict[str, str]) -> list[str]:
    out: list[str] = []
    for item in items:
        s = str(item)
        for k, v in mapping.items():
            s = s.replace("{" + k + "}", v)
        out.append(s)
    return out


class _RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib") if sys.platform == "darwin" else None


def _read_macos_swap_used_mb() -> float | None:
    """Read macOS vm.swapusage 'used = X.XXM' in MB (zero-cost sysctl for swap void check)."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], stderr=subprocess.DEVNULL, text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([KMG])", out)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return val * 1024.0
        if unit == "K":
            return val / 1024.0
        return val
    except Exception:
        return None


def _collect_matching_pids(root_pid: int, match_token: str | None = None) -> set[int]:
    """Find root_pid, all descendants, same-pgid members, and any sandboxed child matching run_dir."""
    pids: set[int] = {root_pid} if root_pid > 0 else set()
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,pgid=,command="],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return pids
    children: dict[int, list[int]] = {}
    root_pgid: int | None = None
    pgid_map: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        cmd = parts[3] if len(parts) > 3 else ""
        children.setdefault(ppid, []).append(pid)
        pgid_map.setdefault(pgid, []).append(pid)
        if pid == root_pid:
            root_pgid = pgid
        if match_token and match_token in cmd and pid != os.getpid():
            pids.add(pid)
    if root_pgid is not None:
        pids.update(pgid_map.get(root_pgid, ()))
    stack = list(pids)
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in pids:
                pids.add(ch)
                stack.append(ch)
    return pids


def _darwin_tree_footprint_bytes(root_pid: int, match_token: str | None = None) -> int:
    """Measure Apple Silicon unified phys_footprint (CPU + Metal GPU) for root_pid, descendants, and sandboxed children."""
    if _LIBSYSTEM is None:
        return 0
    seen: set[int] = set()
    stack = list(_collect_matching_pids(root_pid, match_token))
    total_bytes = 0
    while stack:
        pid = stack.pop()
        if pid in seen or pid <= 0:
            continue
        seen.add(pid)
        info = _RUsageInfoV4()
        rc = _LIBSYSTEM.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(4), ctypes.byref(info))
        if rc == 0:
            total_bytes += max(int(info.ri_phys_footprint), int(info.ri_lifetime_max_phys_footprint))
        # Enumerate direct children without spawning `ps`
        try:
            buf = (ctypes.c_int * 64)()
            nbytes = _LIBSYSTEM.proc_listchildpids(ctypes.c_int(pid), ctypes.byref(buf), ctypes.sizeof(buf))
            if nbytes > 0:
                count = nbytes // ctypes.sizeof(ctypes.c_int)
                for i in range(count):
                    cpid = int(buf[i])
                    if cpid > 0 and cpid not in seen:
                        stack.append(cpid)
        except Exception:
            pass
    return total_bytes


def _sample_process_tree_rss_bytes(root_pid: int, match_token: str | None = None) -> int:
    """Return total unified footprint (macOS) or RSS (Linux) in bytes for root_pid and descendants."""
    if sys.platform == "darwin":
        fp = _darwin_tree_footprint_bytes(root_pid, match_token)
        if fp > 0:
            return fp
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,rss="],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return 0
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, kb = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        rss_kb[pid] = kb
    total_kb = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return total_kb * 1024


class PeakRSSMonitor:
    """Background daemon polling process-tree RSS/phys_footprint (including descendant processes)."""

    def __init__(self, pid: int, interval_s: float = 0.5, match_token: str | None = None) -> None:
        self._pid = pid
        self._match_token = match_token
        self._interval_s = interval_s
        self._stop = threading.Event()
        self.peak_bytes = 0
        self.samples = 0
        self.swap_start_mb = _read_macos_swap_used_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.peak_bytes = max(self.peak_bytes, _sample_process_tree_rss_bytes(self._pid, self._match_token))
        self.samples += 1
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            cur = _sample_process_tree_rss_bytes(self._pid, self._match_token)
            if cur > self.peak_bytes:
                self.peak_bytes = cur
            self.samples += 1

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        cur = _sample_process_tree_rss_bytes(self._pid, self._match_token)
        if cur > self.peak_bytes:
            self.peak_bytes = cur
        return round(self.peak_bytes / (1024**3), 4) if self.peak_bytes > 0 else None


def probe_running_server(base_url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Read back actual runtime settings/version/models from a running OpenAI-compatible server."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    info: dict[str, Any] = {
        "base_url": base_url,
        "models_response": None,
        "advertised_model_ids": [],
        "health_response": None,
        "props_response": None,
    }
    for ep, key in (("/v1/models", "models_response"), ("/health", "health_response"), ("/props", "props_response")):
        try:
            with opener.open(f"{base_url.rstrip('/')}{ep}", timeout=timeout_s) as r:
                raw = r.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(raw)
                except Exception:
                    parsed = {"raw": raw[:512]}
                info[key] = parsed
                if key == "models_response" and isinstance(parsed, dict):
                    items = parsed.get("data") or []
                    info["advertised_model_ids"] = [
                        str(it["id"]) for it in items if isinstance(it, dict) and it.get("id")
                    ]
        except Exception:
            pass
    return info


@dataclass
class LaunchedServer:
    recipe: dict[str, Any]
    base_url: str
    port: int
    proc: subprocess.Popen[bytes]
    rss_monitor: PeakRSSMonitor
    tmp_dir: tempfile.TemporaryDirectory[str]
    log_path: Path
    log_file: IO[bytes]
    expanded_command: list[str]
    startup_s: float
    server_introspection: dict[str, Any]
    version_output: str | None

    def stop(self) -> dict[str, Any]:
        peak_gb = self.rss_monitor.stop()
        swap_end_mb = _read_macos_swap_used_mb()
        swap_start_mb = self.rss_monitor.swap_start_mb
        swap_delta_mb = round(max(0.0, swap_end_mb - swap_start_mb), 2) if (swap_end_mb is not None and swap_start_mb is not None) else None
        swapped = bool(swap_delta_mb is not None and swap_delta_mb > 64.0)
        run_dir_token = self.tmp_dir.name
        # PID-group scoped termination only (never kills unrelated listeners).
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                self.proc.kill()
            self.proc.wait(timeout=5)
        # Ensure any detached child processes referencing this run_dir have fully exited
        # before returning so subsequent repeats start on an idle machine.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            strays = _collect_matching_pids(0, run_dir_token)
            if not strays:
                break
            if time.monotonic() + 15.0 > deadline:
                for spid in strays:
                    try:
                        os.kill(spid, signal.SIGKILL)
                    except Exception:
                        pass
            time.sleep(0.5)
        try:
            self.log_file.close()
        except Exception:
            pass
        self.tmp_dir.cleanup()
        budget = float(self.recipe.get("memory_budget_gb", 0.0))
        return {
            "peak_phys_footprint_gb": peak_gb,
            "memory_budget_gb": budget if budget > 0 else None,
            "within_memory_budget": (peak_gb <= budget) if (peak_gb is not None and budget > 0) else None,
            "swap_delta_mb": swap_delta_mb,
            "swapped": swapped,
            "rss_samples": self.rss_monitor.samples,
            "log_path": str(self.log_path),
        }


def launch_recipe_server(
    recipe: dict[str, Any],
    *,
    port: int,
    startup_timeout_s: float = 240.0,
    log_dir: Path | None = None,
) -> LaunchedServer:
    """Launch an engine from its recipe in an isolated process group and wait until ready."""
    run_base = None
    if log_dir is not None:
        run_base = Path(log_dir).resolve().parent / "run_dirs"
        run_base.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(
        prefix=f"libench-{recipe['recipe_id']}-",
        dir=str(run_base) if run_base is not None else None,
        ignore_cleanup_errors=True,
    )
    run_dir = Path(tmp.name)
    mapping = {
        "port": str(port),
        "host": "127.0.0.1",
        "model_dir": str(recipe["model_dir"]),
        "model_id": str(recipe["model_id"]),
        "run_dir": str(run_dir),
        "ssd_cache_dir": str(run_dir / "ssd_cache"),
    }
    (run_dir / "ssd_cache").mkdir(parents=True, exist_ok=True)
    cmd = _expand_tokens(recipe["command"], mapping)

    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    env.setdefault("no_proxy", "127.0.0.1,localhost")
    for k, v in (recipe.get("env") or {}).items():
        env[str(k)] = _expand_tokens([str(v)], mapping)[0]

    # Optional version probe command declared by recipe
    version_out = None
    vcmd = recipe.get("version_command")
    if isinstance(vcmd, list) and vcmd:
        try:
            version_out = subprocess.check_output(
                _expand_tokens(vcmd, mapping),
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10.0,
                env=env,
            ).strip()[:500]
        except Exception:
            version_out = None

    ldir = log_dir or run_dir
    ldir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log_path = ldir / f"{recipe['recipe_id']}_p{port}_{ts_tag}_{os.getpid()}.log"
    log_f = open(log_path, "wb")

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    rss_mon = PeakRSSMonitor(proc.pid, match_token=str(run_dir))
    rss_mon.start()

    base_url = f"http://127.0.0.1:{port}"
    ready_ep = str(recipe.get("ready_endpoint", "/v1/models"))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = t0 + startup_timeout_s
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(
                    f"Recipe {recipe['recipe_id']} exited early (rc={proc.returncode}). Log tail:\n{tail}"
                )
            try:
                with opener.open(f"{base_url}{ready_ep}", timeout=2.0) as r:
                    if r.status == 200:
                        body = r.read().decode("utf-8", errors="replace")
                        if recipe.get("check_health_pid") and ready_ep == "/health":
                            try:
                                h = json.loads(body)
                                if "pid" in h and h["pid"] != proc.pid:
                                    time.sleep(0.25)
                                    continue
                            except Exception:
                                pass
                        startup_s = round(time.monotonic() - t0, 4)
                        intro = probe_running_server(base_url)
                        return LaunchedServer(
                            recipe=recipe,
                            base_url=base_url,
                            port=port,
                            proc=proc,
                            rss_monitor=rss_mon,
                            tmp_dir=tmp,
                            log_path=log_path,
                            log_file=log_f,
                            expanded_command=cmd,
                            startup_s=startup_s,
                            server_introspection=intro,
                            version_output=version_out,
                        )
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"Recipe {recipe['recipe_id']} did not become ready at {base_url}{ready_ep} in {startup_timeout_s}s")
    except Exception:
        rss_mon.stop()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=5)
        log_f.close()
        tmp.cleanup()
        raise
