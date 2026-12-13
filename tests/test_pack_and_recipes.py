"""Validation tests for locked public_pack_v1.json, pack_validator, recipes, and zero-mlx/zero-transformers client."""
from __future__ import annotations

import ast
import json
import unittest

from local_inference_bench import REPO_ROOT
from local_inference_bench.pack_validator import validate_pack_dict, validate_pack_file
from local_inference_bench.recipes import load_recipe


class PackAndRecipesV31Test(unittest.TestCase):
    def test_zero_mlx_and_zero_transformers_imports_in_local_inference_bench_package(self):
        pkg = REPO_ROOT / "local_inference_bench"
        for py_file in pkg.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith(("mlx", "transformers", "torch")), f"{py_file.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(("mlx", "transformers", "torch")), f"{py_file.name} imports from {node.module}")

    def test_public_pack_v1_passes_locked_validator(self):
        pack_path = REPO_ROOT / "packs/public_pack_v1.json"
        self.assertTrue(pack_path.is_file(), f"Missing {pack_path}")
        errs = validate_pack_file(pack_path)
        self.assertEqual(errs, [], f"Pack validation errors: {errs}")

        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        self.assertNotIn("seed", pack)
        self.assertEqual(len(pack["scenarios"]["agent_session"]["sessions"]), 3)
        self.assertEqual(len(pack["supplement_windows"]), 40)
        self.assertGreaterEqual(len(pack.get("expected_prompt_tokens") or {}), 2)

        # Negative test: raw seed must be rejected by validator
        bad = dict(pack, seed="leaked")
        bad_errs = validate_pack_dict(bad)
        self.assertTrue(any("seed" in e for e in bad_errs))

    def test_all_recipes_valid_and_fair_mlx_lm_default(self):
        recipe_files = sorted((REPO_ROOT / "recipes").glob("*.json"))
        self.assertGreaterEqual(len(recipe_files), 8)
        for rf in recipe_files:
            r = load_recipe(rf)
            if r["recipe_id"] == "mlx_lm_qwen3_4b":
                cmd_str = " ".join(r["command"])
                # Ensure zero handicapping overrides on mlx_lm default recipe!
                for forbidden in ("--prefill-step-size", "--prompt-concurrency", "--prompt-cache-size", "set_cache_limit"):
                    self.assertNotIn(forbidden, cmd_str)

    def test_schemas_valid_json(self):
        s1 = json.loads((REPO_ROOT / "schema/run_result.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(s1["properties"]["schema_version"]["const"], "local_inference_bench_run_result_1")
        s2 = json.loads((REPO_ROOT / "schema/workload_pack.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(s2["properties"]["schema_version"]["const"], "local_inference_bench_workload_pack_1")


if __name__ == "__main__":
    unittest.main()
