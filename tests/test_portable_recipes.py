"""Tests for portable recipe environment expansion and local-path sanitization."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from local_inference_bench.recipes import load_recipe
from scripts.sanitize_scorecard import sanitize_scorecard


class PortableRecipesAndSanitizerTest(unittest.TestCase):
    def test_recipe_env_var_expansion(self):
        with TemporaryDirectory() as td:
            rp = Path(td) / "r.json"
            rp.write_text(
                json.dumps(
                    {
                        "recipe_id": "env_test",
                        "engine_name": "TestEngine",
                        "track": "default",
                        "model_id": "${TEST_LIB_MODEL_ID:-org/default-model}",
                        "model_dir": "${TEST_LIB_MODEL_DIR}",
                        "memory_budget_gb": 16.0,
                        "command": ["serve", "--model", "{model_dir}", "--slots", "${TEST_LIB_SLOTS:-4}"],
                    }
                ),
                encoding="utf-8",
            )
            old = os.environ.get("TEST_LIB_MODEL_DIR")
            os.environ["TEST_LIB_MODEL_DIR"] = "/tmp/models/test"
            try:
                rec = load_recipe(rp)
                self.assertEqual(rec["model_id"], "org/default-model")
                self.assertEqual(rec["model_dir"], "/tmp/models/test")
                self.assertEqual(rec["command"][-1], "4")
            finally:
                if old is None:
                    os.environ.pop("TEST_LIB_MODEL_DIR", None)
                else:
                    os.environ["TEST_LIB_MODEL_DIR"] = old

    def test_sanitize_scorecard_strips_local_paths_and_git_sha(self):
        fake_home = "/Users" + "/example"
        raw = {
            "run_file": f"{fake_home}/work/run.json",
            "git": {"git_sha": "deadbeef1234", "git_dirty": False},
            "engine": {
                "engine_name": "oMLX 0.8.5 (shipped defaults)",
                "model_dir": f"{fake_home}/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots/abc",
                "served_model_name": f"{fake_home}/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots/abc",
            },
            "device_probe": {"probe_path": f"{fake_home}/probe.json", "device_name": "Mac Studio M5 Max"},
        }
        clean = sanitize_scorecard(
            raw,
            hardware_id="m5-max-64gb",
            hardware_name="Mac Studio M5 Max (64 GB)",
            model_slug="qwen4-35b-a3b",
            model_display="Qwen4-35B-A3B",
            engine_family="omlx",
        )
        txt = json.dumps(clean)
        self.assertNotIn(fake_home, txt)
        self.assertIn("mlx-community/Qwen4-35B-A3B-4bit-text", txt)
        self.assertEqual(clean["git"]["git_sha"], "unknown")
