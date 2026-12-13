"""Client stream & end-to-end mock HTTP server tests.

Covers core streaming and fairness failure modes:
  - multi-token burst SSE chunks (speculative decoding bursts)
  - missing server usage object
  - early stops (< target_tokens) invalidating requests and voiding cells (>5%)
  - prompt-token count mismatch setting `template_differs`
  - unique salt per cell & repeat
  - HTTP 500 server error capture
  - zero MLX imports anywhere in local_inference_bench/
"""
from __future__ import annotations

import ast
import http.server
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from local_inference_bench import REPO_ROOT
from local_inference_bench.client import make_cell_salt, run_benchmark, stream_chat_completion
from local_inference_bench.scorer import score_run
from local_inference_bench.tokenizer_util import WhitespaceRegexTokenizer


class _MockState:
    def __init__(self) -> None:
        self.mode = "burst"
        self.seen_salts: list[str] = []
        self.prompt_tokens_override: int | None = None


def _start_mock_server(state: _MockState) -> tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-model"}]})
            elif self.path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/completions":
                prompt = str(body.get("prompt", ""))
                words = prompt.split()
                if body.get("echo"):
                    top_lps = [None] + [{w: -0.05, "alt": -0.5} for w in words[1:]]
                    self._send_json(200, {"choices": [{"text": prompt, "logprobs": {"tokens": words, "top_logprobs": top_lps}}]})
                else:
                    self._send_json(200, {"choices": [{"text": "next", "logprobs": {"top_logprobs": [{"next": -0.1, "other": -0.9}]}}]})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "unknown"})
                return

            msgs = body.get("messages") or []
            if msgs and msgs[0].get("role") == "system":
                state.seen_salts.append(msgs[0]["content"].splitlines()[0])

            if state.mode == "http_500":
                self._send_json(500, {"error": "simulated backend failure"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if state.mode == "burst":
                # Emit 4 tokens per burst chunk, 10 bursts = 40 tokens, with small pauses
                for b in range(10):
                    chunk = {
                        "choices": [{"delta": {"content": f" tok{b}a tok{b}b tok{b}c tok{b}d"}, "finish_reason": None}]
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                usage = {"prompt_tokens": state.prompt_tokens_override or 42, "completion_tokens": 40}
                end_ev = {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": usage}
                self.wfile.write(f"data: {json.dumps(end_ev)}\n\n".encode("utf-8"))
            elif state.mode == "missing_usage":
                for i in range(25):
                    chunk = {"choices": [{"delta": {"content": f" word{i}"}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                # Deliberately omit usage field completely
                self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n')
            elif state.mode == "early_stop":
                # Only emit 5 tokens when target is 20 -> invalid!
                chunk = {"choices": [{"delta": {"content": "short early stop only"}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


class ClientStreamsTest(unittest.TestCase):
    def test_zero_mlx_imports_in_local_inference_bench_package(self):
        pkg = REPO_ROOT / "local_inference_bench"
        for py_file in pkg.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("mlx"), f"{py_file.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("mlx"), f"{py_file.name} imports from {node.module}")

    def test_burst_stream_missing_usage_early_stop_template_differs_and_errors(self):
        tok = WhitespaceRegexTokenizer()
        st = _MockState()
        srv, url = _start_mock_server(st)
        try:
            # 1. Burst stream with 4 tokens per SSE event + template_differs check
            st.mode = "burst"
            st.prompt_tokens_override = 99
            r = stream_chat_completion(
                base_url=url,
                model_id="mock-model",
                messages=[{"role": "user", "content": "hi"}],
                target_tokens=20,
                output_buffer=16,
                tokenizer=tok,
                expected_prompt_tokens=42,
                request_id="burst_1",
            )
            self.assertTrue(r["valid_fixed_work"])
            self.assertEqual(r["client_total_tokens"], 40)
            self.assertTrue(r["template_differs"])
            self.assertEqual(r["chunks_to_nth"], 5)  # 5 bursts * 4 tokens = 20 tokens!
            self.assertEqual(r["tokens_per_chunk"], [4, 4, 4, 4, 4])
            self.assertIsNotNone(r["t_nth_s"])

            # 2. Missing server usage object -> client still counts 25 tokens cleanly
            st.mode = "missing_usage"
            r2 = stream_chat_completion(
                base_url=url,
                model_id="mock-model",
                messages=[{"role": "user", "content": "hi"}],
                target_tokens=20,
                output_buffer=8,
                tokenizer=tok,
                request_id="no_usage_1",
            )
            self.assertTrue(r2["valid_fixed_work"])
            self.assertIsNone(r2["server_completion_tokens"])
            self.assertEqual(r2["client_total_tokens"], 25)

            # 3. Early stop -> marked invalid_fixed_work=False
            st.mode = "early_stop"
            r3 = stream_chat_completion(
                base_url=url,
                model_id="mock-model",
                messages=[{"role": "user", "content": "hi"}],
                target_tokens=20,
                output_buffer=8,
                tokenizer=tok,
                request_id="early_1",
            )
            self.assertFalse(r3["valid_fixed_work"])
            self.assertIn("early_stop", r3["invalid_reason"])

            # 4. HTTP 500 -> recorded cleanly in error field
            st.mode = "http_500"
            r4 = stream_chat_completion(
                base_url=url,
                model_id="mock-model",
                messages=[{"role": "user", "content": "hi"}],
                target_tokens=20,
                output_buffer=8,
                tokenizer=tok,
                request_id="err_1",
            )
            self.assertFalse(r4["valid_fixed_work"])
            self.assertEqual(r4["http_status"], 500)
            self.assertIn("HTTP 500", r4["error"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_end_to_end_run_and_unique_salts_across_cells_and_repeats(self):
        st = _MockState()
        st.mode = "burst"
        srv, url = _start_mock_server(st)
        try:
            with TemporaryDirectory() as td:
                pack_p = Path(td) / "mini_pack.json"
                mini_pack = {
                    "schema_version": "local_inference_bench_workload_pack_1",
                    "pack_id": "mini_test",
                    "pack_version": "1.0.0",
                    "tier": "development",
                    "profiles": {
                        "quick": {
                            "repeats": 2,
                            "scenarios": ["chat", "agent_session", "load_curve"],
                            "chat_requests": 2,
                            "chat_target_tokens": 20,
                            "agent_max_turns": 2,
                            "load_curve_chat_concurrencies": [1, 2],
                            "load_curve_chat_requests": 2,
                            "load_curve_chat_target_tokens": 20,
                        }
                    },
                    "scenarios": {
                        "chat": {
                            "target_tokens": 20,
                            "prompts": [
                                {"id": "c1", "domain": "prose", "messages": [{"role": "user", "content": "q1"}]},
                                {"id": "c2", "domain": "code", "messages": [{"role": "user", "content": "q2"}]},
                            ],
                        },
                        "agent_session": {
                            "sessions": [{
                                "id": "ag1",
                                "system_prompt": "You are an agent.",
                                "turns": [
                                    {"turn_index": 0, "kind": "agent_turn", "is_compaction_turn": False, "pause_before_s": 0.0, "target_tokens": 20, "messages": [{"role": "user", "content": "t0"}]},
                                    {"turn_index": 1, "kind": "compaction", "is_compaction_turn": True, "pause_before_s": 0.0, "target_tokens": 20, "messages": [{"role": "user", "content": "t1"}]},
                                ],
                            }]
                        },
                        "load_curve": {"chat_target_tokens": 20, "doc_target_tokens": 20},
                        "document": {"target_tokens": 20, "depths": {}},
                    },
                }
                pack_p.write_text(json.dumps(mini_pack))
                out_p = Path(td) / "run.json"
                res = run_benchmark(
                    pack_path=pack_p,
                    out_path=out_p,
                    profile="quick",
                    base_url=url,
                    allow_fallback_tokenizer=True,
                    pause_scale=0.0,
                )
                self.assertEqual(len(res["repeats"]), 2)
                # Verify unique salt between repeat 0 and repeat 1 for chat & load_curve cells
                s_chat_0 = res["repeats"][0]["scenarios"]["chat"]["salt"]
                s_chat_1 = res["repeats"][1]["scenarios"]["chat"]["salt"]
                s_lc_b1 = res["repeats"][0]["scenarios"]["load_curve"]["chat"]["b1"]["salt"]
                s_lc_b2 = res["repeats"][0]["scenarios"]["load_curve"]["chat"]["b2"]["salt"]
                self.assertEqual(len({s_chat_0, s_chat_1, s_lc_b1, s_lc_b2}), 4)

                # Score without device_probe -> limit diagnostic MUST be None (zero silent defaults!)
                card = score_run(res)
                self.assertEqual(card["quality"]["quality_class"], "Unverified")
                ch = card["five_line_summary"]["3_chat"]
                self.assertIsNone(ch["single_stream_limit_diagnostic"])
                self.assertEqual(ch["median_tokens_per_chunk"]["median"], 4.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_salt_helper_uniqueness(self):
        a = make_cell_salt("pack1", "chat", "b1", 0)
        b = make_cell_salt("pack1", "chat", "b1", 1)
        c = make_cell_salt("pack1", "chat", "b2", 0)
        self.assertEqual(len({a, b, c}), 3)


if __name__ == "__main__":
    unittest.main()
