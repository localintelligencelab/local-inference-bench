"""Tests for Local Inference Bench timed-output quality scoring, mismatch exclusion, n=1 spread, and reports."""
from __future__ import annotations

import unittest

from local_inference_bench.quality import grade_task_output, score_timed_outputs_against_reference
from local_inference_bench.report import render_markdown_report
from local_inference_bench.scorer import classify_quality, score_cell, score_run


class ScorerAndQualityV31Test(unittest.TestCase):
    def test_task_graders_exact_number_json_and_format(self):
        t_math = {"id": "m1", "category": "math", "grader": "exact_final_number", "expected": "42"}
        self.assertTrue(grade_task_output(t_math, "Step 1... FINAL_ANSWER: 42")["passed"])
        self.assertFalse(grade_task_output(t_math, "FINAL_ANSWER: 43")["passed"])

        t_json = {
            "id": "j1",
            "category": "json_extraction",
            "grader": "exact_json_object",
            "expected": {"service": "svc-1", "total_calls": 50, "severity": "warning"},
        }
        self.assertTrue(grade_task_output(t_json, '{"service":"svc-1","total_calls":50,"severity":"warning"}')["passed"])
        self.assertFalse(grade_task_output(t_json, '{"service":"svc-1","total_calls":"50","severity":"warning"}')["passed"])

        t_fmt = {
            "id": "f1",
            "category": "instruction_following",
            "grader": "line_format_constraint",
            "expected": {"exact_lines": 2, "line_prefix": "ITEM-1: ", "min_words_per_line": 4, "forbidden_word": "the"},
        }
        self.assertTrue(grade_task_output(t_fmt, "ITEM-1: Solar panels convert sunlight cleanly.\nITEM-1: Glass roofs resist hail storms.")["passed"])
        self.assertFalse(grade_task_output(t_fmt, "ITEM-1: The solar panels convert sunlight.\nITEM-1: Glass roofs resist hail storms.")["passed"])

    def test_self_comparison_is_exact_and_under_1000_is_unverified(self):
        # 10 requests * 120 tokens = 1,200 generated positions
        ref_entries = {
            f"chat:b1:c{i}": {
                "token_ids": list(range(100, 220)),
                "margins": [0.02 if k == 5 else 0.5 for k in range(120)],
                "top5_ids": [[100 + k, 999] for k in range(120)],
                "top5_logprobs": [[-0.5, -0.52 if k == 5 else -1.0] for k in range(120)],
                "output_text": f"exact_output_{i}",
            }
            for i in range(10)
        }
        ref_data = {
            "pack_sha256": "a" * 64,
            "calibrated_near_tie_margin_nats": 0.05,
            "entries": ref_entries,
        }

        def make_run(ids_fn, text_fn, n_reqs=10):
            return {
                "pack": {"pack_sha256": "a" * 64},
                "repeats": [{
                    "scenarios": {
                        "chat": {
                            "requests": [
                                {"request_key": f"chat:b1:c{i}", "error": None, "client_retokenized_ids": ids_fn(i), "output_text": text_fn(i)}
                                for i in range(n_reqs)
                            ]
                        }
                    }
                }],
            }

        # 1. Exact self-comparison -> Exact (0 non-near-tie flips over 1,200 positions!)
        run_self = make_run(lambda i: list(range(100, 220)), lambda i: f"exact_output_{i}")
        ag_self = score_timed_outputs_against_reference(run_self, ref_data)
        q_self = classify_quality(ag_self)
        self.assertEqual(q_self["quality_class"], "Exact")
        self.assertEqual(q_self["non_near_tie_flips"], 0)
        self.assertEqual(q_self["positions_compared"], 1200)

        # 2. Near-tie-only flip at pos 5 (margin 0.02 <= 0.05) -> STILL Exact!
        run_nt = make_run(lambda i: [999 if (i == 0 and k == 5) else 100 + k for k in range(120)], lambda i: "diff" if i == 0 else f"exact_output_{i}")
        ag_nt = score_timed_outputs_against_reference(run_nt, ref_data)
        q_nt = classify_quality(ag_nt)
        self.assertEqual(q_nt["quality_class"], "Exact")
        self.assertEqual(q_nt["near_tie_flips"], 1)
        self.assertEqual(q_nt["non_near_tie_flips"], 0)

        # 3. Non-near-tie flip at pos 50 (margin 0.5) on 1 of 10 reqs -> Near-exact (1/1131 = 0.00088 <= 0.005)
        run_near = make_run(lambda i: [888 if (i == 0 and k == 50) else 100 + k for k in range(120)], lambda i: "diff" if i == 0 else f"exact_output_{i}")
        ag_near = score_timed_outputs_against_reference(run_near, ref_data)
        q_near = classify_quality(ag_near)
        self.assertEqual(q_near["quality_class"], "Near-exact")
        self.assertEqual(q_near["non_near_tie_flips"], 1)

        # 4. Fewer than 1,000 compared positions -> Unverified (NEVER Lossy!)
        run_small = make_run(lambda i: list(range(100, 220)), lambda i: f"exact_output_{i}", n_reqs=3)
        ag_small = score_timed_outputs_against_reference(run_small, ref_data)
        q_small = classify_quality(ag_small)
        self.assertEqual(q_small["quality_class"], "Unverified")
        self.assertEqual(q_small["reason"], "insufficient_positions")

    def test_prompt_mismatch_excluded_and_n1_spread_and_labels(self):
        # 1 mismatch out of 10 -> 10% invalid/mismatch > 5% -> VOID, and excluded from averages
        cell = {
            "concurrency": 1,
            "cell_wall_s": 5.0,
            "requests": [
                {
                    "valid_fixed_work": True,
                    "prompt_parity": "mismatch" if i == 0 else "match",
                    "template_differs": i == 0,
                    "target_tokens": 100,
                    "client_total_tokens": 108,
                    "t_first_s": 0.05,
                    "t_nth_s": 0.55,
                    "tokens_per_chunk": [1],
                    "inter_chunk_gaps_ms": [5.0],
                }
                for i in range(10)
            ],
        }
        sc = score_cell(cell, require_short_decode_min=True)
        self.assertTrue(sc["cell_void"])
        self.assertEqual(sc["n_valid"], 9)
        self.assertEqual(sc["prompt_parity_mismatch_count"], 1)

        # Single repeat report: must show SMOKE ONLY, "(n=1)", and "Swarm-2 Wall (smoke)" (never "Swarm-4"!)
        fake_run = {
            "pack": {"pack_id": "t", "pack_sha256": "a" * 64, "tier": "development", "smoke_only": True},
            "git": {"git_sha": "abc123", "git_dirty": False},
            "target": {"recipe": {"recipe_id": "r1", "engine_name": "MockEng", "track": "default", "memory_budget_gb": 14.0}, "model_id": "m1"},
            "model_physics": None,
            "device_probe": None,
            "host_before": {"busy_machine_flagged": False},
            "host_after": {"busy_machine_flagged": False},
            "repeats": [{
                "repeat_index": 0,
                "cold_start": {"server_startup_s": 1.0},
                "server_introspection": {},
                "memory": {"peak_phys_footprint_gb": None},
                "scenarios": {
                    "chat": {
                        "concurrency": 1,
                        "cell_wall_s": 1.0,
                        "requests": [
                            {"valid_fixed_work": True, "prompt_parity": "match", "template_differs": False, "target_tokens": 128, "client_total_tokens": 136, "t_first_s": 0.02, "t_nth_s": 0.82, "tokens_per_chunk": [1], "inter_chunk_gaps_ms": [6.0]}
                        ],
                    },
                    "swarm": {
                        "b2": {"concurrency": 2, "swarm_wall_s": 4.2, "sessions": [{"session_id": "s1", "total_wall_s": 4.2, "active_inference_wall_s": 4.0, "pause_total_s": 0.2, "turns": [{"valid_fixed_work": True, "prompt_parity": "match", "t_first_s": 0.1}]}]}
                    },
                },
            }],
        }
        card = score_run(fake_run)
        self.assertIsNone(card["five_line_summary"]["3_chat"]["e2e_user_tok_s"]["spread_pct"])
        self.assertIsNone(card["engine"]["peak_phys_footprint_gb_max"])
        self.assertIsNone(card["engine"]["within_memory_budget"])
        md = render_markdown_report([card])
        self.assertIn("SMOKE PROFILE", md)
        self.assertIn("B2:", md)
        self.assertNotIn("B4:", md)
        self.assertIn("(n=1)", md)
        self.assertIn("unmeasured", md)

    def test_fixed_chunk_buffer_guard_and_swap_flag(self):
        # Fixed 16-token HTTP chunks (oMLX buffering) must NOT be misreported as 16 tok/pass!
        cell = {
            "concurrency": 1,
            "cell_wall_s": 1.0,
            "requests": [
                {
                    "valid_fixed_work": True,
                    "prompt_parity": "match",
                    "template_differs": False,
                    "target_tokens": 128,
                    "client_total_tokens": 128,
                    "t_first_s": 0.05,
                    "t_nth_s": 0.85,
                    "tokens_per_chunk": [16] * 8,
                    "inter_chunk_gaps_ms": [100.0] * 7,
                }
            ],
        }
        sc = score_cell(cell)
        self.assertTrue(sc["stream_buffered"])
        self.assertIsNone(sc["tokens_per_pass_p50"])
        self.assertEqual(sc["median_tokens_per_chunk"], 16.0)

        fake_run = {
            "pack": {"pack_id": "t", "pack_sha256": "a" * 64, "tier": "development", "smoke_only": True},
            "git": {"git_sha": "abc123", "git_dirty": False},
            "target": {"recipe": {"recipe_id": "r1", "engine_name": "oMLX", "track": "default", "memory_budget_gb": 36.0}, "model_id": "m1"},
            "model_physics": None,
            "device_probe": None,
            "host_before": {"busy_machine_flagged": False},
            "host_after": {"busy_machine_flagged": False},
            "repeats": [{
                "repeat_index": 0,
                "cold_start": {"server_startup_s": 1.0},
                "server_introspection": {},
                "memory": {"peak_phys_footprint_gb": 37.2, "swap_delta_mb": 256.0, "swapped": True},
                "scenarios": {"chat": cell},
            }],
        }
        card = score_run(fake_run)
        self.assertTrue(card["engine"]["any_swapped"])
        md = render_markdown_report([card])
        self.assertIn("⚠️SWAPPED", md)


if __name__ == "__main__":
    unittest.main()
