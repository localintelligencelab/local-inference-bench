"""Tests for static dashboard data compilation from published results/."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_dashboard_data  # noqa: E402


class TestDashboardData(unittest.TestCase):
    def test_build_populates_memory_swap_and_key_metrics(self) -> None:
        payload = build_dashboard_data.build()
        rows = {r["result_file"]: r for r in payload["rows"]}
        self.assertGreaterEqual(len(rows), 16)

        # Every official FULL 3x row must have real peak memory (> 1 GB).
        for rel, row in rows.items():
            if not row["smoke_only"]:
                self.assertIsNotNone(row["peak_mem_gb"], f"{rel} missing peak_mem_gb")
                self.assertGreater(row["peak_mem_gb"], 1.0, f"{rel} invalid peak_mem_gb")

        # Known swapped rows must surface any_swapped=True on the dashboard.
        for rel in (
            "results/m5-max-64gb/qwen4-35b-a3b/mlx_lm_nothink.json",
            "results/m5-max-64gb/qwen4-35b-a3b/mlx_lm_think.json",
            "results/m3-air-8gb/qwen3-4b/mlx_lm_default.json",
        ):
            self.assertTrue(rows[rel]["any_swapped"], f"{rel} should flag any_swapped=True")

        # Qwen3.6 Splash row must populate all primary dashboard columns, draft model, startup, and coverage.
        q36 = rows["results/m5-max-64gb/qwen3.6-35b-a3b/splash_default.json"]
        self.assertEqual(q36["b1_tok_s"], 282.0)
        self.assertEqual(q36["peak_mem_gb"], 36.5)
        self.assertEqual(q36["cold_startup_s"], 24.7)
        self.assertEqual(q36["doc32k_s"], 5.33)
        self.assertEqual(q36["agent_s"], 12.2)
        self.assertIsNotNone(q36["ttft_ms"])
        self.assertTrue(q36["quality_qualified"])
        self.assertEqual(q36["requests_compared"], 30)
        self.assertEqual(q36["positions_compared"], 1620)
        self.assertIn("DFlash2", q36["drafter"] or "")
        self.assertEqual(q36["reproduce_recipe"], "recipes/splash_qwen36_dflash2.json")

        # Unrounded >5.0% spread gate must flag ALL THREE Qwen4 failures (including 5.03% mlx-lm think).
        for rel in (
            "results/m5-max-64gb/qwen4-35b-a3b/mlx_lm_think.json",
            "results/m5-max-64gb/qwen4-35b-a3b/splash_default.json",
            "results/m5-max-64gb/qwen4-35b-a3b/uzu_default.json",
        ):
            self.assertTrue(rows[rel]["b1_spread_flagged"], f"{rel} must fail >5.0% unrounded spread gate")
            self.assertGreater(rows[rel]["b1_spread_pct"], 5.0, f"{rel} spread_pct must preserve >5.0 precision")

        # Qwen4 Splash load-curve B1 is 8.19% spread and must also be flagged (>5.0%).
        q4_sp = rows["results/m5-max-64gb/qwen4-35b-a3b/splash_default.json"]
        self.assertTrue(q4_sp["lc_b1_spread_flagged"])
        self.assertGreater(q4_sp["lc_b1_spread_pct"], 5.0)
        self.assertNotIn("236 tok/s", q4_sp["notes"] or "")

        # No Qwen4 row should be quality_qualified (all are Lossy, Unverified, or Separate weights).
        q4_rows = [r for r in payload["rows"] if r["model_slug"] == "qwen4-35b-a3b"]
        self.assertEqual(sum(1 for r in q4_rows if r["quality_qualified"]), 0)

        # Smoke rows (e.g., 1-run mlx-serve Qwen3-4B at 183.4 tok/s) must stay smoke_only=True
        # and docs/index.html must exclude smoke_only rows from headline KPI winners.
        self.assertTrue(rows["results/m5-max-64gb/qwen3-4b/mlx_serve_default.json"]["smoke_only"])
        html = (REPO_ROOT / "docs/index.html").read_text(encoding="utf-8")
        self.assertIn("const officialRows = rows.filter(r => !r.smoke_only);", html)

        # docs/data.json must match serialized payload.
        disk = json.loads((REPO_ROOT / "docs/data.json").read_text(encoding="utf-8"))
        self.assertEqual(len(disk["rows"]), len(payload["rows"]))


if __name__ == "__main__":
    unittest.main()
