"""Tests for Local Inference Bench model physics (including real Inkling schema) and mandatory device probe."""
from __future__ import annotations

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from local_inference_bench.physics import (
    DeviceProbe,
    ModelPhysics,
    derive_model_physics,
    load_device_probe,
    multi_stream_decode_bound_tok_s,
    single_stream_decode_bound_tok_s,
)
from local_inference_bench.report import render_markdown_report


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    hdr: dict[str, object] = {}
    off = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


class PhysicsAndProbeTest(unittest.TestCase):
    def test_inkling_real_config_and_mtp_exclusion(self):
        cfg = {
            "model_type": "inkling2_loop",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "swa_num_key_value_heads": 8,
                "swa_head_dim": 128,
                "sliding_window_size": 1024,
                "vocab_size": 201024,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": 1152,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            },
        }
        with TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps(cfg))
            _write_fake_safetensors(
                d / "model-00001-of-00001.safetensors",
                {
                    "model.llm.embed.weight": ("BF16", [201024, 2304], 926_000_000),
                    "model.llm.unembed.weight": ("BF16", [201024, 2304], 926_000_000),
                    "model.llm.layers.0.mlp.experts.w13": ("U8", [1], 640_000_000),
                    "model.llm.layers.6.mlp.experts.w13": ("U8", [1], 640_000_000),
                    "model.visual.patch": ("BF16", [1], 637_000_000),
                },
            )
            _write_fake_safetensors(d / "mtp.safetensors", {"layers.0.w": ("BF16", [1], 636_000_000)})
            mp = derive_model_physics(d)

        self.assertEqual(mp.safetensors_files, ("model-00001-of-00001.safetensors",))
        self.assertEqual((mp.num_experts, mp.top_k, mp.bits, mp.quant_format), (128, 8, 4, "NVFP4"))
        self.assertEqual((mp.num_physical_layers, mp.num_layers, mp.num_attn_layers, mp.num_swa_layers), (24, 48, 8, 40))
        self.assertEqual(len(mp.weight_header_sha256), 64)
        # unembed 0.926 + L0 0.04 + L6 0.04 = 1.006 unique; + 2 extra passes of L6 (0.08) = 1.086 active
        self.assertAlmostEqual(mp.unique_active_weight_gb, 1.006, places=3)
        self.assertAlmostEqual(mp.active_weight_gb, 1.086, places=3)

    def test_device_probe_required_and_parses_pinned_studio(self):
        with self.assertRaises(FileNotFoundError):
            load_device_probe("/nonexistent/probe.json")

        with TemporaryDirectory() as td:
            p = Path(td) / "probe.json"
            p.write_text(json.dumps({
                "device": {"device_name": "TestGPU", "memory_size": 68719476736},
                "os": "TestOS",
                "bandwidth": {"per_size": [{"read": {"median_gbs": 500.0}}]},
                "q4_prefill_tflops": 50.0,
                "fp16_tflops": 55.0,
            }))
            dp = load_device_probe(p)
            self.assertEqual(dp.device_name, "TestGPU")
            self.assertEqual(dp.dram_read_bw_gbs, 500.0)
            self.assertEqual(dp.memory_gb, 64.0)

            cfg = {
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "hidden_size": 2560,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "tie_word_embeddings": True,
                "quantization": {"bits": 4, "group_size": 64},
            }
            (Path(td) / "config.json").write_text(json.dumps(cfg))
            mp = derive_model_physics(td)
            bound = single_stream_decode_bound_tok_s(mp, dp, context_tokens=100)
            self.assertGreater(bound["bw_bound_tok_s"], 150.0)
            self.assertLess(bound["bw_bound_tok_s"], 300.0)

    def test_moe_multi_stream_bound_and_report_x_1tok_floor_decomposition(self):
        dp = DeviceProbe(
            probe_path="p.json", probe_sha256="a" * 64, device_name="M5", os_name="macOS",
            memory_gb=128.0, dram_read_bw_gbs=578.03, q4_prefill_tflops=55.89, fp16_tflops=60.0,
        )
        moe = ModelPhysics(
            model_dir="/tmp/q36", model_type="qwen3_5", config_sha256="b" * 64,
            safetensors_files=(), weight_header_sha256="c" * 64, weight_content_hashes={},
            num_physical_layers=40, num_layers=40, num_attn_layers=10, num_linear_layers=30,
            num_swa_layers=0, hidden_size=2048, num_heads=16, num_kv_heads=2, head_dim=256,
            gqa_ratio=8.0, num_experts=256, top_k=8, bits=4, quant_format="mlx_q4",
            kv_dtype="fp16", kv_bytes_per_tok_fp16=20480, gdn_state_bytes_per_step_rw=125829120,
            swa_window_size=0, swa_fixed_kv_mb=0.0, non_embed_active_params_b=3.0,
            embed_params_b=0.5, total_params_b=35.0, total_weight_gb=20.0,
            unique_active_weight_gb=1.85, active_weight_gb=1.85, routed_expert_gb=18.0,
        )
        b4 = multi_stream_decode_bound_tok_s(moe, dp, concurrency=4, context_tokens=128)
        self.assertTrue(b4["moe_aware"])
        self.assertAlmostEqual(b4["expected_unique_experts"], 256.0 * (1.0 - (248.0 / 256.0) ** 4), places=1)
        # Must be far lower than naive active_weight_gb / 4 (~1000 tok/s) because unique experts grow ~3.82x!
        self.assertLess(b4["bw_bound_chip_tok_s"], 750.0)
        self.assertGreater(b4["bw_bound_chip_tok_s"], 450.0)

        # Verify report splits x_1tok_floor into Silicon BW % x Spec Gain x for drafted rows (no >100% BW%).
        plain_sc = {
            "smoke_only": False,
            "engine": {"engine_name": "Plain", "recipe_id": "p", "track": "default", "model_id": "m1", "drafter": None, "peak_phys_footprint_gb_max": 24.0},
            "quality": {"quality_class": "Exact", "positions_compared": 1200, "non_near_tie_flips": 0, "near_tie_flips": 0, "near_tie_margin_nats": 0.25},
            "five_line_summary": {
                "3_chat": {
                    "e2e_user_tok_s": {"median": 65.0, "n_repeats": 3, "min": 64.0, "max": 66.0},
                    "decode_user_tok_s": {"median": 67.0, "n_repeats": 3, "min": 66.0, "max": 68.0},
                    "single_stream_limit_diagnostic": {"decode_limit_share_pct": 67.0, "x_1tok_floor": 0.67},
                },
                "5_load_curve": {"chat": {"b4": {
                    "concurrency": 4,
                    "tok_s_per_chip": {"median": 112.0, "n_repeats": 3, "min": 110.0, "max": 114.0},
                    "e2e_user_tok_s": {"median": 30.0, "n_repeats": 3, "min": 29.0, "max": 31.0},
                    "decode_user_tok_s": {"median": 32.0, "n_repeats": 3, "min": 31.0, "max": 33.0},
                    "ttft_ms": {"median": 466.0, "n_repeats": 3, "min": 460.0, "max": 470.0},
                    "bw_ceiling_diagnostic": {"bw_share_pct": 52.0, "x_1tok_floor": 0.52, "moe_aware": True},
                }}},
            },
        }
        draft_sc = {
            "smoke_only": False,
            "engine": {"engine_name": "Draft", "recipe_id": "d", "track": "tuned", "model_id": "m1", "drafter": "dflash2", "peak_phys_footprint_gb_max": 25.1},
            "quality": {"quality_class": "Unverified", "positions_compared": 0},
            "five_line_summary": {
                "3_chat": {
                    "e2e_user_tok_s": {"median": 128.0, "n_repeats": 3, "min": 127.0, "max": 129.0},
                    "decode_user_tok_s": {"median": 166.8, "n_repeats": 3, "min": 165.0, "max": 168.0},
                    "single_stream_limit_diagnostic": {"decode_limit_share_pct": 144.0, "x_1tok_floor": 1.44},
                },
                "5_load_curve": {"chat": {"b4": {
                    "concurrency": 4,
                    "tok_s_per_chip": {"median": 188.8, "n_repeats": 3, "min": 187.0, "max": 190.0},
                    "e2e_user_tok_s": {"median": 54.0, "n_repeats": 3, "min": 53.0, "max": 55.0},
                    "decode_user_tok_s": {"median": 62.8, "n_repeats": 3, "min": 61.0, "max": 64.0},
                    "ttft_ms": {"median": 518.0, "n_repeats": 3, "min": 510.0, "max": 525.0},
                    "bw_ceiling_diagnostic": {"bw_share_pct": 88.0, "x_1tok_floor": 0.88, "moe_aware": True},
                }}},
            },
        }
        md = render_markdown_report([plain_sc, draft_sc])
        self.assertIn("× 1-Tok Floor", md)
        self.assertIn("**1.44×**", md)
        self.assertIn("67% BW × 2.49× draft", md)
        self.assertIn("52% MoE BW × 1.69× draft", md)
        self.assertNotIn("144%", md)


if __name__ == "__main__":
    unittest.main()
