window.LOCAL_INFERENCE_BENCH_DATA = {
  "schema_version": "local_inference_bench_dashboard_2",
  "rows": [
    {
      "id": "m3-air-8gb__qwen3-4b__air_mlx_lm_qwen3_4b",
      "result_file": "results/m3-air-8gb/qwen3-4b/mlx_lm_default.json",
      "reproduce_recipe": "recipes/mlx_lm.json",
      "hardware_id": "m3-air-8gb",
      "hardware_name": "MacBook Air M3 (8 GB, fanless)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
      "engine_family": "mlx_lm",
      "engine_label": "mlx-lm 0.32.0 (stock default \u00b7 DEV TIMING)",
      "drafter": null,
      "extra_memory_gb": null,
      "cold_startup_s": 0.9,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document"
      ],
      "notes": "DEV TIMING, exclusive, not quiet-verified (on AC power, fanless M3, 93.4 GB/s measured DRAM). B=1 Chat 31.6 [31.5\u201331.8] tok/s (0.9% spread, 0.77x DRAM floor, TTFT 291 ms); 8K cold doc spiked to 5.5 GB and swapped on 8 GB RAM.",
      "weights_note": null,
      "quality_class": "Unverified",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": null,
      "positions_compared": 258,
      "non_near_tie_flips": 1,
      "non_near_tie_flip_rate_pct": 0.39,
      "quality_per_condition": null,
      "b1_tok_s": 31.6,
      "b1_range": [
        31.48,
        31.76
      ],
      "b1_spread_pct": 0.89,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": null,
      "lc_b1_range": null,
      "lc_b1_spread_pct": null,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.77,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 61.5,
      "ttft_ms": 291.5,
      "b4_chip_tok_s": null,
      "b4_user_tok_s": null,
      "b4_x_floor": null,
      "b8_chip_tok_s": null,
      "b8_user_tok_s": null,
      "doc32k_s": null,
      "doc32k_silicon_pct": null,
      "doc8k_s": null,
      "agent_s": null,
      "agent_range": null,
      "agent_spread_pct": null,
      "agent_spread_flagged": false,
      "agent_x_ideal": null,
      "peak_mem_gb": 5.5,
      "any_swapped": true,
      "max_swap_delta_mb": 1162.6,
      "load_curve": []
    },
    {
      "id": "m5-max-64gb__inkling-2-mini__inkling2_omlx_default",
      "result_file": "results/m5-max-64gb/inkling-2-mini/omlx_default.json",
      "reproduce_recipe": "recipes/omlx.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "inkling-2-mini",
      "model_display": "Inkling-2-Mini (NVFP4 Looped)",
      "hf_repo": "thinkingmachines/Inkling-2-Mini",
      "engine_family": "omlx",
      "engine_label": "oMLX 0.8.5 (shipped defaults)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 6.3,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "load_curve"
      ],
      "notes": "Exact (0/1,698 flips); 20K context cap (chat+doc+load_curve) matching Splash; buffered SSE (~10 tok/chunk, p99 stall 149 ms).",
      "weights_note": null,
      "quality_class": "Exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 22,
      "positions_compared": 1698,
      "non_near_tie_flips": 0,
      "non_near_tie_flip_rate_pct": 0.0,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 359,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 97,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 420,
          "non_near_tie_flips": 0
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 350,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 285,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 136,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 51,
          "non_near_tie_flips": 0
        }
      },
      "b1_tok_s": 83.1,
      "b1_range": [
        83.01,
        83.78
      ],
      "b1_spread_pct": 0.93,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 82.0,
      "lc_b1_range": [
        81.56,
        81.98
      ],
      "lc_b1_spread_pct": 0.51,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.8,
      "stream_buffered": true,
      "tok_per_chunk": 9.5,
      "p99_stall_ms": 148.9,
      "ttft_ms": 274.7,
      "b4_chip_tok_s": 109.7,
      "b4_user_tok_s": 29.8,
      "b4_x_floor": 0.51,
      "b8_chip_tok_s": 131.5,
      "b8_user_tok_s": 19.3,
      "doc32k_s": null,
      "doc32k_silicon_pct": null,
      "doc8k_s": 3.85,
      "agent_s": null,
      "agent_range": null,
      "agent_spread_pct": null,
      "agent_spread_flagged": false,
      "agent_x_ideal": null,
      "peak_mem_gb": 35.2,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 82.0,
          "user_tok_s": 79.0,
          "decode_user_tok_s": 83.6,
          "ttft_p50_ms": 193.9,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 87.0,
          "user_tok_s": 47.2,
          "decode_user_tok_s": 51.6,
          "ttft_p50_ms": 481.8,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 109.7,
          "user_tok_s": 29.8,
          "decode_user_tok_s": 33.0,
          "ttft_p50_ms": 540.0,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 131.5,
          "user_tok_s": 19.3,
          "decode_user_tok_s": 21.2,
          "ttft_p50_ms": 1607.8,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__inkling-2-mini__splash_180_inkling2_default",
      "result_file": "results/m5-max-64gb/inkling-2-mini/splash_default.json",
      "reproduce_recipe": "recipes/splash_inkling2_dflash2.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "inkling-2-mini",
      "model_display": "Inkling-2-Mini (NVFP4 Looped)",
      "hf_repo": "thinkingmachines/Inkling-2-Mini",
      "engine_family": "splash",
      "engine_label": "Splash 1.8.0 (Inco AI + DFlash2, defaults)",
      "drafter": "incoai/Inkling-2-Mini-DFlash2@4f9088ea",
      "extra_memory_gb": 0.6,
      "cold_startup_s": 36.7,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve",
        "non_english"
      ],
      "notes": "Near-exact (0.21% flips, 3/1,457); 1.9% B1 spread [125.3\u2013127.7] (1.22x DRAM floor, 3.61 tok/pass); B=4: 249 chip, B=8: 339 chip (1.20x floor), full 32K prefill: 13.34s (56% silicon), 43.4 GB (0 swap).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": 0.81,
      "requests_compared": 30,
      "positions_compared": 1457,
      "non_near_tie_flips": 3,
      "non_near_tie_flip_rate_pct": 0.21,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 356,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 57,
          "non_near_tie_flips": 1
        },
        "agent_cold": {
          "requests": 1,
          "positions": 1,
          "non_near_tie_flips": 0
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 105,
          "non_near_tie_flips": 0
        },
        "swarm_b2": {
          "requests": 4,
          "positions": 14,
          "non_near_tie_flips": 2
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 398,
          "non_near_tie_flips": 0
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 212,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 179,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 78,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 57,
          "non_near_tie_flips": 0
        }
      },
      "b1_tok_s": 126.6,
      "b1_range": [
        125.25,
        127.68
      ],
      "b1_spread_pct": 1.92,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 123.5,
      "lc_b1_range": [
        121.8,
        127.24
      ],
      "lc_b1_spread_pct": 4.4,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 1.22,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 37.1,
      "ttft_ms": 96.3,
      "b4_chip_tok_s": 248.6,
      "b4_user_tok_s": 70.7,
      "b4_x_floor": 1.16,
      "b8_chip_tok_s": 338.5,
      "b8_user_tok_s": 50.2,
      "doc32k_s": 13.34,
      "doc32k_silicon_pct": 56.0,
      "doc8k_s": 2.99,
      "agent_s": 33.4,
      "agent_range": [
        31.1,
        34.29
      ],
      "agent_spread_pct": 9.54,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.75,
      "peak_mem_gb": 43.4,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 123.5,
          "user_tok_s": 118.4,
          "decode_user_tok_s": 124.3,
          "ttft_p50_ms": 97.1,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 182.4,
          "user_tok_s": 88.9,
          "decode_user_tok_s": 92.9,
          "ttft_p50_ms": 123.4,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 248.6,
          "user_tok_s": 70.7,
          "decode_user_tok_s": 74.8,
          "ttft_p50_ms": 129.9,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 338.5,
          "user_tok_s": 50.2,
          "decode_user_tok_s": 54.0,
          "ttft_p50_ms": 359.6,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3-4b__llama_server_qwen3_4b",
      "result_file": "results/m5-max-64gb/qwen3-4b/llama_cpp_unsloth.json",
      "reproduce_recipe": "recipes/llama_cpp_unsloth.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
      "engine_family": "llama_cpp",
      "engine_label": "llama.cpp (Unsloth Q4_K_M GGUF)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 1.0,
      "track": "default",
      "smoke_only": true,
      "n_repeats": 1,
      "provenance": "measured",
      "pack_sha256_prefix": "21404d135efb",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "llama-server Metal backend running Unsloth Q4_K_M GGUF weights.",
      "weights_note": "Separate quantization (GGUF Q4_K_M vs MLX affine 4-bit); listed as separate weight row.",
      "quality_class": "Separate weights",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": null,
      "positions_compared": 0,
      "non_near_tie_flips": null,
      "non_near_tie_flip_rate_pct": null,
      "quality_per_condition": null,
      "b1_tok_s": 128.1,
      "b1_range": [
        128.12,
        128.12
      ],
      "b1_spread_pct": 0.0,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 117.8,
      "lc_b1_range": [
        117.78,
        117.78
      ],
      "lc_b1_spread_pct": 0.0,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": null,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 9.3,
      "ttft_ms": 50.0,
      "b4_chip_tok_s": 362.9,
      "b4_user_tok_s": 92.5,
      "b4_x_floor": null,
      "b8_chip_tok_s": null,
      "b8_user_tok_s": null,
      "doc32k_s": null,
      "doc32k_silicon_pct": null,
      "doc8k_s": 2.56,
      "agent_s": 10.2,
      "agent_range": [
        10.25,
        10.25
      ],
      "agent_spread_pct": 0.0,
      "agent_spread_flagged": false,
      "agent_x_ideal": 0.51,
      "peak_mem_gb": 10.7,
      "any_swapped": false,
      "max_swap_delta_mb": null,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 117.8,
          "user_tok_s": 123.1,
          "decode_user_tok_s": 128.1,
          "ttft_p50_ms": 49.0,
          "status": "smoke_only"
        },
        {
          "b": 2,
          "chip_tok_s": 204.0,
          "user_tok_s": 104.1,
          "decode_user_tok_s": 109.6,
          "ttft_p50_ms": 70.4,
          "status": "smoke_only"
        },
        {
          "b": 4,
          "chip_tok_s": 362.9,
          "user_tok_s": 92.5,
          "decode_user_tok_s": 98.6,
          "ttft_p50_ms": 95.4,
          "status": "smoke_only"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3-4b__mlx_lm_qwen3_4b",
      "result_file": "results/m5-max-64gb/qwen3-4b/mlx_lm_default.json",
      "reproduce_recipe": "recipes/mlx_lm.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
      "engine_family": "mlx_lm",
      "engine_label": "mlx-lm 0.32.3.dev78 (main @0d2be857c)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 0.6,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "load_curve"
      ],
      "notes": "mlx-lm 0.32.3.dev78+g0d2be857c (mlx 0.32.5); Near-exact (0.15% flips); 2.2% B1 spread [154.3\u2013157.8]; chat+doc32K+load_curve at 29.9 GB (full agent+B8 swarm exceeded 44 GB host ceiling (45.3 GB, observed in an earlier full run; not in results/) due to dense 36-layer un-evicted KV cache).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 22,
      "positions_compared": 2039,
      "non_near_tie_flips": 3,
      "non_near_tie_flip_rate_pct": 0.15,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 415,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 188,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 433,
          "non_near_tie_flips": 1
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 352,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 460,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 87,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 104,
          "non_near_tie_flips": 0
        }
      },
      "b1_tok_s": 157.1,
      "b1_range": [
        154.29,
        157.78
      ],
      "b1_spread_pct": 2.22,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 151.4,
      "lc_b1_range": [
        150.72,
        151.91
      ],
      "lc_b1_spread_pct": 0.79,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.62,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 12.7,
      "ttft_ms": 39.9,
      "b4_chip_tok_s": 359.7,
      "b4_user_tok_s": 113.5,
      "b4_x_floor": 0.36,
      "b8_chip_tok_s": 531.5,
      "b8_user_tok_s": 96.0,
      "doc32k_s": 12.92,
      "doc32k_silicon_pct": 73.0,
      "doc8k_s": 1.67,
      "agent_s": null,
      "agent_range": null,
      "agent_spread_pct": null,
      "agent_spread_flagged": false,
      "agent_x_ideal": null,
      "peak_mem_gb": 29.9,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 151.4,
          "user_tok_s": 153.8,
          "decode_user_tok_s": 158.0,
          "ttft_p50_ms": 42.7,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 252.6,
          "user_tok_s": 133.7,
          "decode_user_tok_s": 141.3,
          "ttft_p50_ms": 99.2,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 359.7,
          "user_tok_s": 113.5,
          "decode_user_tok_s": 119.4,
          "ttft_p50_ms": 120.5,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 531.5,
          "user_tok_s": 96.0,
          "decode_user_tok_s": 103.2,
          "ttft_p50_ms": 193.2,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3-4b__mlx_serve_qwen3_4b",
      "result_file": "results/m5-max-64gb/qwen3-4b/mlx_serve_default.json",
      "reproduce_recipe": "recipes/mlx_serve.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
      "engine_family": "mlx_serve",
      "engine_label": "mlx-serve 26.11.4 (Zig + MLX)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 2.1,
      "track": "default",
      "smoke_only": true,
      "n_repeats": 1,
      "provenance": "measured",
      "pack_sha256_prefix": "21404d135efb",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Preliminary n=1 smoke run (not ranked). Native Zig + MLX server; external child-process peak memory was not captured in this smoke run.",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 30,
      "positions_compared": 2165,
      "non_near_tie_flips": 2,
      "non_near_tie_flip_rate_pct": 0.09,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 257,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 192,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 1,
          "positions": 69,
          "non_near_tie_flips": 0
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 146,
          "non_near_tie_flips": 1
        },
        "swarm_b2": {
          "requests": 4,
          "positions": 243,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 409,
          "non_near_tie_flips": 0
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 362,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 247,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 100,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 140,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 183.4,
      "b1_range": [
        183.39,
        183.39
      ],
      "b1_spread_pct": 0.0,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 175.6,
      "lc_b1_range": [
        175.6,
        175.6
      ],
      "lc_b1_spread_pct": 0.0,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": null,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 11.4,
      "ttft_ms": 25.4,
      "b4_chip_tok_s": 322.0,
      "b4_user_tok_s": 82.6,
      "b4_x_floor": null,
      "b8_chip_tok_s": null,
      "b8_user_tok_s": null,
      "doc32k_s": null,
      "doc32k_silicon_pct": null,
      "doc8k_s": 1.42,
      "agent_s": 6.8,
      "agent_range": [
        6.84,
        6.84
      ],
      "agent_spread_pct": 0.0,
      "agent_spread_flagged": false,
      "agent_x_ideal": 0.73,
      "peak_mem_gb": null,
      "any_swapped": false,
      "max_swap_delta_mb": null,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 175.6,
          "user_tok_s": 177.7,
          "decode_user_tok_s": 183.5,
          "ttft_p50_ms": 23.1,
          "status": "smoke_only"
        },
        {
          "b": 2,
          "chip_tok_s": 224.5,
          "user_tok_s": 117.3,
          "decode_user_tok_s": 120.1,
          "ttft_p50_ms": 33.4,
          "status": "smoke_only"
        },
        {
          "b": 4,
          "chip_tok_s": 322.0,
          "user_tok_s": 82.6,
          "decode_user_tok_s": 88.3,
          "ttft_p50_ms": 104.3,
          "status": "smoke_only"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3-4b__omlx_qwen3_4b",
      "result_file": "results/m5-max-64gb/qwen3-4b/omlx_default.json",
      "reproduce_recipe": "recipes/omlx.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
      "engine_family": "omlx",
      "engine_label": "oMLX 0.8.5 (shipped defaults)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 5.8,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Near-exact (0.03% flips, 1/2,867); 0.9% B1 spread [181.1\u2013182.7]; paged KV stays at 26.6 GB across 32K + B8 swarm (0 swap); buffered SSE (~20 tok/chunk).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 30,
      "positions_compared": 2867,
      "non_near_tie_flips": 1,
      "non_near_tie_flip_rate_pct": 0.03,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 512,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 192,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 1,
          "positions": 96,
          "non_near_tie_flips": 0
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 209,
          "non_near_tie_flips": 0
        },
        "swarm_b2": {
          "requests": 4,
          "positions": 322,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 512,
          "non_near_tie_flips": 0
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 306,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 396,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 192,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 130,
          "non_near_tie_flips": 0
        }
      },
      "b1_tok_s": 181.9,
      "b1_range": [
        181.09,
        182.71
      ],
      "b1_spread_pct": 0.89,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 178.3,
      "lc_b1_range": [
        175.88,
        178.69
      ],
      "lc_b1_spread_pct": 1.58,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.72,
      "stream_buffered": true,
      "tok_per_chunk": 20.0,
      "p99_stall_ms": 110.8,
      "ttft_ms": 40.5,
      "b4_chip_tok_s": 441.2,
      "b4_user_tok_s": 128.2,
      "b4_x_floor": 0.44,
      "b8_chip_tok_s": 594.7,
      "b8_user_tok_s": 104.1,
      "doc32k_s": 10.77,
      "doc32k_silicon_pct": 87.0,
      "doc8k_s": 1.7,
      "agent_s": 32.1,
      "agent_range": [
        27.43,
        32.28
      ],
      "agent_spread_pct": 15.11,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.74,
      "peak_mem_gb": 26.6,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 178.3,
          "user_tok_s": 178.0,
          "decode_user_tok_s": 182.6,
          "ttft_p50_ms": 41.4,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 313.0,
          "user_tok_s": 158.7,
          "decode_user_tok_s": 166.9,
          "ttft_p50_ms": 85.5,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 441.2,
          "user_tok_s": 128.2,
          "decode_user_tok_s": 142.3,
          "ttft_p50_ms": 146.3,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 594.7,
          "user_tok_s": 104.1,
          "decode_user_tok_s": 120.2,
          "ttft_p50_ms": 245.3,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3-4b__uzu_qwen35_4b",
      "result_file": "results/m5-max-64gb/qwen3-4b/uzu_qwen35_4b.json",
      "reproduce_recipe": "recipes/uzu.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3-4b",
      "model_display": "Qwen3-4B-Instruct-2507 (4-bit)",
      "hf_repo": "trymirai/Qwen3.5-4B-M",
      "engine_family": "uzu",
      "engine_label": "trymirai/uzu 0.7.10 (Qwen3.5-4B-M + Weaver)",
      "drafter": "bundled speculator (when enabled)",
      "extra_memory_gb": 0.25,
      "cold_startup_s": 10.2,
      "track": "default",
      "smoke_only": true,
      "n_repeats": 1,
      "provenance": "measured",
      "pack_sha256_prefix": "21404d135efb",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Preliminary n=1 smoke run (not ranked). Separate 4B-class model (Qwen3.5-4B-M) & vendor-repacked weights with Weaver speculative decoding; external child-process peak memory was not captured in this smoke run.",
      "weights_note": "Separate model/weights (Qwen3.5-4B-M explore-only); listed as separate weight row.",
      "quality_class": "Separate weights",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": null,
      "positions_compared": 0,
      "non_near_tie_flips": null,
      "non_near_tie_flip_rate_pct": null,
      "quality_per_condition": null,
      "b1_tok_s": 741.1,
      "b1_range": [
        741.12,
        741.12
      ],
      "b1_spread_pct": 0.0,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 655.9,
      "lc_b1_range": [
        655.9,
        655.9
      ],
      "lc_b1_spread_pct": 0.0,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": null,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 12.2,
      "ttft_ms": 135.1,
      "b4_chip_tok_s": 690.7,
      "b4_user_tok_s": 335.8,
      "b4_x_floor": null,
      "b8_chip_tok_s": null,
      "b8_user_tok_s": null,
      "doc32k_s": null,
      "doc32k_silicon_pct": null,
      "doc8k_s": 0.99,
      "agent_s": 5.7,
      "agent_range": [
        5.67,
        5.67
      ],
      "agent_spread_pct": 0.0,
      "agent_spread_flagged": false,
      "agent_x_ideal": null,
      "peak_mem_gb": null,
      "any_swapped": false,
      "max_swap_delta_mb": null,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 655.9,
          "user_tok_s": 706.1,
          "decode_user_tok_s": 799.8,
          "ttft_p50_ms": 22.4,
          "status": "smoke_only"
        },
        {
          "b": 2,
          "chip_tok_s": 648.7,
          "user_tok_s": 337.0,
          "decode_user_tok_s": 774.4,
          "ttft_p50_ms": 219.4,
          "status": "smoke_only"
        },
        {
          "b": 4,
          "chip_tok_s": 690.7,
          "user_tok_s": 335.8,
          "decode_user_tok_s": 833.4,
          "ttft_p50_ms": 415.6,
          "status": "smoke_only"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3.6-35b-a3b__qwen36_mlx_lm_default",
      "result_file": "results/m5-max-64gb/qwen3.6-35b-a3b/mlx_lm_default.json",
      "reproduce_recipe": "recipes/qwen36_mlx_lm.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3.6-35b-a3b",
      "model_display": "Qwen3.6-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen3.6-35B-A3B-4bit",
      "engine_family": "mlx_lm",
      "engine_label": "mlx-lm 0.32.3.dev78 (main @0d2be857c)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 0.7,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "load_curve"
      ],
      "notes": "mlx-lm 0.32.3.dev78+g0d2be857c (mlx 0.32.5); Near-exact (0.12% flips); 0.4% B1 spread; chat+doc32K+agent+load_curve completed at 28.0 GB (0 swap). Full 8-agent Swarm exceeded the 44 GB host safety ceiling (45.6 GB, observed in an earlier full run; not in results/).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 26,
      "positions_compared": 1660,
      "non_near_tie_flips": 2,
      "non_near_tie_flip_rate_pct": 0.12,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 367,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 50,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 1,
          "positions": 7,
          "non_near_tie_flips": 1
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 288,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 229,
          "non_near_tie_flips": 0
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 289,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 257,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 107,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 66,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 126.0,
      "b1_range": [
        125.78,
        126.33
      ],
      "b1_spread_pct": 0.44,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 119.4,
      "lc_b1_range": [
        119.29,
        119.69
      ],
      "lc_b1_spread_pct": 0.33,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.39,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 15.7,
      "ttft_ms": 85.1,
      "b4_chip_tok_s": 251.9,
      "b4_user_tok_s": 71.5,
      "b4_x_floor": 0.41,
      "b8_chip_tok_s": 317.7,
      "b8_user_tok_s": 49.1,
      "doc32k_s": 9.52,
      "doc32k_silicon_pct": 48.0,
      "doc8k_s": 1.69,
      "agent_s": 26.2,
      "agent_range": [
        23.57,
        26.29
      ],
      "agent_spread_pct": 10.4,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.45,
      "peak_mem_gb": 28.0,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 119.4,
          "user_tok_s": 121.4,
          "decode_user_tok_s": 126.1,
          "ttft_p50_ms": 84.8,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 175.5,
          "user_tok_s": 88.4,
          "decode_user_tok_s": 102.1,
          "ttft_p50_ms": 395.7,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 251.9,
          "user_tok_s": 71.5,
          "decode_user_tok_s": 75.8,
          "ttft_p50_ms": 207.8,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 317.7,
          "user_tok_s": 49.1,
          "decode_user_tok_s": 52.0,
          "ttft_p50_ms": 313.1,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3.6-35b-a3b__qwen36_omlx_default",
      "result_file": "results/m5-max-64gb/qwen3.6-35b-a3b/omlx_default.json",
      "reproduce_recipe": "recipes/qwen36_omlx.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3.6-35b-a3b",
      "model_display": "Qwen3.6-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen3.6-35B-A3B-4bit",
      "engine_family": "omlx",
      "engine_label": "oMLX 0.8.5 (shipped defaults)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 6.2,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Near-exact (0.18% flips); buffered SSE streaming (~17 tok/chunk, p99 stall 115 ms); lowest peak memory (26.4 GB).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 30,
      "positions_compared": 1653,
      "non_near_tie_flips": 3,
      "non_near_tie_flip_rate_pct": 0.18,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 245,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 51,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 1,
          "positions": 2,
          "non_near_tie_flips": 1
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 206,
          "non_near_tie_flips": 0
        },
        "swarm_b2": {
          "requests": 4,
          "positions": 133,
          "non_near_tie_flips": 0
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 279,
          "non_near_tie_flips": 1
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 319,
          "non_near_tie_flips": 0
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 207,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 167,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 44,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 149.3,
      "b1_range": [
        148.35,
        153.98
      ],
      "b1_spread_pct": 3.77,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 143.0,
      "lc_b1_range": [
        141.06,
        143.17
      ],
      "lc_b1_spread_pct": 1.48,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.47,
      "stream_buffered": true,
      "tok_per_chunk": 17.0,
      "p99_stall_ms": 114.9,
      "ttft_ms": 99.3,
      "b4_chip_tok_s": 286.1,
      "b4_user_tok_s": 78.4,
      "b4_x_floor": 0.47,
      "b8_chip_tok_s": 310.8,
      "b8_user_tok_s": 44.2,
      "doc32k_s": 7.23,
      "doc32k_silicon_pct": 64.0,
      "doc8k_s": 1.53,
      "agent_s": 23.2,
      "agent_range": [
        20.99,
        23.23
      ],
      "agent_spread_pct": 9.67,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.51,
      "peak_mem_gb": 26.4,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 143.0,
          "user_tok_s": 139.0,
          "decode_user_tok_s": 147.4,
          "ttft_p50_ms": 100.8,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 223.8,
          "user_tok_s": 114.7,
          "decode_user_tok_s": 125.3,
          "ttft_p50_ms": 200.3,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 286.1,
          "user_tok_s": 78.4,
          "decode_user_tok_s": 88.0,
          "ttft_p50_ms": 269.9,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 310.8,
          "user_tok_s": 44.2,
          "decode_user_tok_s": 51.3,
          "ttft_p50_ms": 507.1,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen3.6-35b-a3b__qwen36_splash_default",
      "result_file": "results/m5-max-64gb/qwen3.6-35b-a3b/splash_default.json",
      "reproduce_recipe": "recipes/splash_qwen36_dflash2.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen3.6-35b-a3b",
      "model_display": "Qwen3.6-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen3.6-35B-A3B-4bit",
      "engine_family": "splash",
      "engine_label": "Splash 1.7.6 (Inco AI + DFlash2, defaults)",
      "drafter": "incoai/Qwen3.6-35B-A3B-DFlash2@51ef7b69",
      "extra_memory_gb": 0.9,
      "cold_startup_s": 24.7,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "16be99cf68aa",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Near-exact (0.43% flips); 1.6% B1 spread [278.3\u2013282.7]; 5.33s 32K prefill (86% silicon); 664 chip tok/s at B8; 36.5 GB peak (0.5 GB above 36 GB 35B-class target envelope, 0 swap).",
      "weights_note": null,
      "quality_class": "Near-exact",
      "quality_qualified": true,
      "task_accuracy": null,
      "requests_compared": 30,
      "positions_compared": 1620,
      "non_near_tie_flips": 7,
      "non_near_tie_flip_rate_pct": 0.43,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 4,
          "positions": 312,
          "non_near_tie_flips": 0
        },
        "doc_8k": {
          "requests": 2,
          "positions": 33,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 1,
          "positions": 7,
          "non_near_tie_flips": 1
        },
        "agent_cached_turn": {
          "requests": 3,
          "positions": 288,
          "non_near_tie_flips": 0
        },
        "swarm_b2": {
          "requests": 4,
          "positions": 81,
          "non_near_tie_flips": 1
        },
        "load_chat_b1": {
          "requests": 4,
          "positions": 219,
          "non_near_tie_flips": 1
        },
        "load_chat_b2": {
          "requests": 4,
          "positions": 262,
          "non_near_tie_flips": 1
        },
        "load_chat_b4": {
          "requests": 4,
          "positions": 322,
          "non_near_tie_flips": 0
        },
        "load_doc_8k_b1": {
          "requests": 2,
          "positions": 44,
          "non_near_tie_flips": 2
        },
        "load_doc_8k_b2": {
          "requests": 2,
          "positions": 52,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 282.0,
      "b1_range": [
        278.31,
        282.72
      ],
      "b1_spread_pct": 1.56,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 266.5,
      "lc_b1_range": [
        264.87,
        269.57
      ],
      "lc_b1_spread_pct": 1.76,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.88,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 14.0,
      "ttft_ms": 32.6,
      "b4_chip_tok_s": 531.5,
      "b4_user_tok_s": 147.3,
      "b4_x_floor": 0.87,
      "b8_chip_tok_s": 664.0,
      "b8_user_tok_s": 89.7,
      "doc32k_s": 5.33,
      "doc32k_silicon_pct": 86.0,
      "doc8k_s": 1.01,
      "agent_s": 12.2,
      "agent_range": [
        10.49,
        12.23
      ],
      "agent_spread_pct": 14.24,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.97,
      "peak_mem_gb": 36.5,
      "any_swapped": false,
      "max_swap_delta_mb": 0.5,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 266.5,
          "user_tok_s": 263.3,
          "decode_user_tok_s": 273.5,
          "ttft_p50_ms": 32.9,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 402.3,
          "user_tok_s": 201.8,
          "decode_user_tok_s": 208.4,
          "ttft_p50_ms": 37.8,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 531.5,
          "user_tok_s": 147.3,
          "decode_user_tok_s": 150.1,
          "ttft_p50_ms": 46.2,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 664.0,
          "user_tok_s": 89.7,
          "decode_user_tok_s": 94.9,
          "ttft_p50_ms": 158.3,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen4-35b-a3b__qwen4_mlxlm_plain",
      "result_file": "results/m5-max-64gb/qwen4-35b-a3b/mlx_lm_nothink.json",
      "reproduce_recipe": "recipes/mlx_lm.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen4-35b-a3b",
      "model_display": "Qwen4-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen4-35B-A3B-4bit-text",
      "engine_family": "mlx_lm",
      "engine_label": "mlx-lm (PR #2140 @7b35ab57, thinking OFF)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 2.4,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "6a76e6f3109d",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Plain MLX baseline without drafter; 50.6 GB peak triggered macOS swap on 64 GB unified memory.",
      "weights_note": null,
      "quality_class": "Lossy",
      "quality_qualified": false,
      "task_accuracy": 0.99,
      "requests_compared": 190,
      "positions_compared": 5065,
      "non_near_tie_flips": 98,
      "non_near_tie_flip_rate_pct": 1.93,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 10,
          "positions": 361,
          "non_near_tie_flips": 4
        },
        "doc_8k": {
          "requests": 4,
          "positions": 118,
          "non_near_tie_flips": 2
        },
        "doc_32k": {
          "requests": 4,
          "positions": 83,
          "non_near_tie_flips": 2
        },
        "agent_cold": {
          "requests": 3,
          "positions": 236,
          "non_near_tie_flips": 1
        },
        "agent_cached_turn": {
          "requests": 33,
          "positions": 710,
          "non_near_tie_flips": 18
        },
        "swarm_b2": {
          "requests": 12,
          "positions": 278,
          "non_near_tie_flips": 6
        },
        "swarm_b4": {
          "requests": 24,
          "positions": 526,
          "non_near_tie_flips": 10
        },
        "swarm_b8": {
          "requests": 48,
          "positions": 1077,
          "non_near_tie_flips": 27
        },
        "load_chat_b1": {
          "requests": 10,
          "positions": 413,
          "non_near_tie_flips": 4
        },
        "load_chat_b2": {
          "requests": 10,
          "positions": 378,
          "non_near_tie_flips": 6
        },
        "load_chat_b4": {
          "requests": 10,
          "positions": 409,
          "non_near_tie_flips": 7
        },
        "load_chat_b8": {
          "requests": 10,
          "positions": 218,
          "non_near_tie_flips": 6
        },
        "load_doc_8k_b1": {
          "requests": 4,
          "positions": 99,
          "non_near_tie_flips": 3
        },
        "load_doc_8k_b2": {
          "requests": 4,
          "positions": 85,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b4": {
          "requests": 4,
          "positions": 74,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 79.8,
      "b1_range": [
        77.21,
        80.54
      ],
      "b1_spread_pct": 4.17,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 75.7,
      "lc_b1_range": [
        75.15,
        77.04
      ],
      "lc_b1_spread_pct": 2.5,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.28,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 24.2,
      "ttft_ms": 131.1,
      "b4_chip_tok_s": 178.1,
      "b4_user_tok_s": 51.0,
      "b4_x_floor": 0.31,
      "b8_chip_tok_s": 238.1,
      "b8_user_tok_s": 38.3,
      "doc32k_s": 10.65,
      "doc32k_silicon_pct": 34.0,
      "doc8k_s": 2.32,
      "agent_s": 34.0,
      "agent_range": [
        31.8,
        34.3
      ],
      "agent_spread_pct": 7.36,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.3,
      "peak_mem_gb": 50.6,
      "any_swapped": true,
      "max_swap_delta_mb": 3459.9,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 75.7,
          "user_tok_s": 77.3,
          "decode_user_tok_s": 79.9,
          "ttft_p50_ms": 126.1,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 118.5,
          "user_tok_s": 59.4,
          "decode_user_tok_s": 67.6,
          "ttft_p50_ms": 546.5,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 178.1,
          "user_tok_s": 51.0,
          "decode_user_tok_s": 54.2,
          "ttft_p50_ms": 313.8,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 238.1,
          "user_tok_s": 38.3,
          "decode_user_tok_s": 41.0,
          "ttft_p50_ms": 466.0,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen4-35b-a3b__qwen4_mlxlm_plain_think",
      "result_file": "results/m5-max-64gb/qwen4-35b-a3b/mlx_lm_think.json",
      "reproduce_recipe": "recipes/mlx_lm.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen4-35b-a3b",
      "model_display": "Qwen4-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen4-35B-A3B-4bit-text",
      "engine_family": "mlx_lm",
      "engine_label": "mlx-lm (PR #2140 @7b35ab57, thinking ON)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 2.4,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "6a76e6f3109d",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Plain MLX baseline with reasoning (<think>) enabled.",
      "weights_note": null,
      "quality_class": "Lossy",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": 190,
      "positions_compared": 4789,
      "non_near_tie_flips": 66,
      "non_near_tie_flip_rate_pct": 1.38,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 10,
          "positions": 390,
          "non_near_tie_flips": 3
        },
        "doc_8k": {
          "requests": 4,
          "positions": 112,
          "non_near_tie_flips": 1
        },
        "doc_32k": {
          "requests": 4,
          "positions": 156,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 3,
          "positions": 45,
          "non_near_tie_flips": 0
        },
        "agent_cached_turn": {
          "requests": 33,
          "positions": 461,
          "non_near_tie_flips": 15
        },
        "swarm_b2": {
          "requests": 12,
          "positions": 163,
          "non_near_tie_flips": 4
        },
        "swarm_b4": {
          "requests": 24,
          "positions": 366,
          "non_near_tie_flips": 7
        },
        "swarm_b8": {
          "requests": 48,
          "positions": 816,
          "non_near_tie_flips": 17
        },
        "load_chat_b1": {
          "requests": 10,
          "positions": 387,
          "non_near_tie_flips": 3
        },
        "load_chat_b2": {
          "requests": 10,
          "positions": 514,
          "non_near_tie_flips": 4
        },
        "load_chat_b4": {
          "requests": 10,
          "positions": 455,
          "non_near_tie_flips": 4
        },
        "load_chat_b8": {
          "requests": 10,
          "positions": 511,
          "non_near_tie_flips": 3
        },
        "load_doc_8k_b1": {
          "requests": 4,
          "positions": 79,
          "non_near_tie_flips": 2
        },
        "load_doc_8k_b2": {
          "requests": 4,
          "positions": 204,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b4": {
          "requests": 4,
          "positions": 130,
          "non_near_tie_flips": 2
        }
      },
      "b1_tok_s": 81.3,
      "b1_range": [
        77.73,
        81.82
      ],
      "b1_spread_pct": 5.03,
      "b1_spread_flagged": true,
      "lc_b1_tok_s": 77.8,
      "lc_b1_range": [
        77.44,
        77.96
      ],
      "lc_b1_spread_pct": 0.67,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": 0.29,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 24.7,
      "ttft_ms": 116.5,
      "b4_chip_tok_s": 183.1,
      "b4_user_tok_s": 51.5,
      "b4_x_floor": 0.32,
      "b8_chip_tok_s": 242.0,
      "b8_user_tok_s": 39.0,
      "doc32k_s": 10.53,
      "doc32k_silicon_pct": 34.0,
      "doc8k_s": 2.3,
      "agent_s": 33.4,
      "agent_range": [
        31.15,
        33.52
      ],
      "agent_spread_pct": 7.1,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.3,
      "peak_mem_gb": 50.6,
      "any_swapped": true,
      "max_swap_delta_mb": 1647.1,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 77.8,
          "user_tok_s": 79.1,
          "decode_user_tok_s": 81.6,
          "ttft_p50_ms": 115.4,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 119.8,
          "user_tok_s": 64.2,
          "decode_user_tok_s": 68.0,
          "ttft_p50_ms": 246.4,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 183.1,
          "user_tok_s": 51.5,
          "decode_user_tok_s": 54.8,
          "ttft_p50_ms": 200.5,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 242.0,
          "user_tok_s": 39.0,
          "decode_user_tok_s": 41.6,
          "ttft_p50_ms": 444.0,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen4-35b-a3b__qwen4_omlx_default",
      "result_file": "results/m5-max-64gb/qwen4-35b-a3b/omlx_default.json",
      "reproduce_recipe": "recipes/omlx.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen4-35b-a3b",
      "model_display": "Qwen4-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen4-35B-A3B-4bit-text",
      "engine_family": "omlx",
      "engine_label": "oMLX 0.8.5 (shipped defaults)",
      "drafter": null,
      "extra_memory_gb": 0.0,
      "cold_startup_s": 6.5,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "6a76e6f3109d",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Buffered SSE streaming (~19 tok/chunk, p99 stall 126 ms); strong 32K prefill (5.99s) and multi-stream batching. Quality marked Unverified (190/190 flips): oMLX emits a leading newline token (id 198) after <think>, causing position-0 divergence under prefix comparison.",
      "weights_note": null,
      "quality_class": "Unverified",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": null,
      "positions_compared": 190,
      "non_near_tie_flips": 190,
      "non_near_tie_flip_rate_pct": 100.0,
      "quality_per_condition": null,
      "b1_tok_s": 170.5,
      "b1_range": [
        166.03,
        170.48
      ],
      "b1_spread_pct": 2.61,
      "b1_spread_flagged": false,
      "lc_b1_tok_s": 163.0,
      "lc_b1_range": [
        157.04,
        165.41
      ],
      "lc_b1_spread_pct": 5.13,
      "lc_b1_spread_flagged": true,
      "b1_x_floor": 0.6,
      "stream_buffered": true,
      "tok_per_chunk": 19.0,
      "p99_stall_ms": 126.0,
      "ttft_ms": 124.0,
      "b4_chip_tok_s": 285.9,
      "b4_user_tok_s": 77.3,
      "b4_x_floor": 0.5,
      "b8_chip_tok_s": 324.8,
      "b8_user_tok_s": 46.0,
      "doc32k_s": 5.99,
      "doc32k_silicon_pct": 60.0,
      "doc8k_s": 1.74,
      "agent_s": 20.9,
      "agent_range": [
        18.58,
        21.19
      ],
      "agent_spread_pct": 12.54,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.48,
      "peak_mem_gb": 38.1,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 163.0,
          "user_tok_s": 165.3,
          "decode_user_tok_s": 180.3,
          "ttft_p50_ms": 120.4,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 235.2,
          "user_tok_s": 117.2,
          "decode_user_tok_s": 136.2,
          "ttft_p50_ms": 298.9,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 285.9,
          "user_tok_s": 77.3,
          "decode_user_tok_s": 88.4,
          "ttft_p50_ms": 330.4,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 324.8,
          "user_tok_s": 46.0,
          "decode_user_tok_s": 55.2,
          "ttft_p50_ms": 641.1,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen4-35b-a3b__splash_180_qwen4_default",
      "result_file": "results/m5-max-64gb/qwen4-35b-a3b/splash_default.json",
      "reproduce_recipe": "recipes/splash.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen4-35b-a3b",
      "model_display": "Qwen4-35B-A3B (4-bit)",
      "hf_repo": "mlx-community/Qwen4-35B-A3B-4bit-text",
      "engine_family": "splash",
      "engine_label": "Splash 1.8.0 (Inco AI + DFlash2, defaults)",
      "drafter": "incoai/Qwen4-35B-A3B-DFlash2@c5a91526",
      "extra_memory_gb": 0.8,
      "cold_startup_s": 32.6,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "6a76e6f3109d",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Custom Metal kernels + IncoAI DFlash2 speculative decoding (2.98 tok/pass); Chat B1 withheld (5.4% spread >5% gate); B=4: 436 chip / 128 usr, B=8: 561 chip, 32K prefill: 6.57s (55% silicon), Agent: 17.1s (5.1% spread), 38.1 GB (0 swap).",
      "weights_note": null,
      "quality_class": "Lossy",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": 190,
      "positions_compared": 4421,
      "non_near_tie_flips": 67,
      "non_near_tie_flip_rate_pct": 1.52,
      "quality_per_condition": {
        "chat_b1": {
          "requests": 10,
          "positions": 412,
          "non_near_tie_flips": 1
        },
        "doc_8k": {
          "requests": 4,
          "positions": 54,
          "non_near_tie_flips": 1
        },
        "doc_32k": {
          "requests": 4,
          "positions": 113,
          "non_near_tie_flips": 0
        },
        "agent_cold": {
          "requests": 3,
          "positions": 46,
          "non_near_tie_flips": 0
        },
        "agent_cached_turn": {
          "requests": 33,
          "positions": 367,
          "non_near_tie_flips": 16
        },
        "swarm_b2": {
          "requests": 12,
          "positions": 162,
          "non_near_tie_flips": 8
        },
        "swarm_b4": {
          "requests": 24,
          "positions": 509,
          "non_near_tie_flips": 7
        },
        "swarm_b8": {
          "requests": 48,
          "positions": 729,
          "non_near_tie_flips": 15
        },
        "load_chat_b1": {
          "requests": 10,
          "positions": 334,
          "non_near_tie_flips": 5
        },
        "load_chat_b2": {
          "requests": 10,
          "positions": 434,
          "non_near_tie_flips": 4
        },
        "load_chat_b4": {
          "requests": 10,
          "positions": 368,
          "non_near_tie_flips": 5
        },
        "load_chat_b8": {
          "requests": 10,
          "positions": 439,
          "non_near_tie_flips": 2
        },
        "load_doc_8k_b1": {
          "requests": 4,
          "positions": 149,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b2": {
          "requests": 4,
          "positions": 199,
          "non_near_tie_flips": 1
        },
        "load_doc_8k_b4": {
          "requests": 4,
          "positions": 106,
          "non_near_tie_flips": 1
        }
      },
      "b1_tok_s": 232.3,
      "b1_range": [
        231.96,
        244.61
      ],
      "b1_spread_pct": 5.45,
      "b1_spread_flagged": true,
      "lc_b1_tok_s": 227.9,
      "lc_b1_range": [
        210.49,
        229.15
      ],
      "lc_b1_spread_pct": 8.19,
      "lc_b1_spread_flagged": true,
      "b1_x_floor": 0.82,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 16.6,
      "ttft_ms": 57.8,
      "b4_chip_tok_s": 436.1,
      "b4_user_tok_s": 128.3,
      "b4_x_floor": 0.76,
      "b8_chip_tok_s": 560.7,
      "b8_user_tok_s": 81.3,
      "doc32k_s": 6.57,
      "doc32k_silicon_pct": 55.0,
      "doc8k_s": 1.87,
      "agent_s": 17.1,
      "agent_range": [
        16.84,
        17.72
      ],
      "agent_spread_pct": 5.12,
      "agent_spread_flagged": true,
      "agent_x_ideal": 0.57,
      "peak_mem_gb": 38.1,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 227.9,
          "user_tok_s": 228.7,
          "decode_user_tok_s": 239.3,
          "ttft_p50_ms": 50.1,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 332.9,
          "user_tok_s": 167.3,
          "decode_user_tok_s": 173.6,
          "ttft_p50_ms": 58.6,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 436.1,
          "user_tok_s": 128.3,
          "decode_user_tok_s": 136.7,
          "ttft_p50_ms": 61.9,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 560.7,
          "user_tok_s": 81.3,
          "decode_user_tok_s": 87.5,
          "ttft_p50_ms": 229.7,
          "status": "ok"
        }
      ]
    },
    {
      "id": "m5-max-64gb__qwen4-35b-a3b__uzu_qwen4_35b",
      "result_file": "results/m5-max-64gb/qwen4-35b-a3b/uzu_default.json",
      "reproduce_recipe": "recipes/uzu.json",
      "hardware_id": "m5-max-64gb",
      "hardware_name": "Mac Studio M5 Max (64 GB)",
      "dram_bw_gbs": null,
      "q4_tflops": null,
      "model_slug": "qwen4-35b-a3b",
      "model_display": "Qwen4-35B-A3B (4-bit)",
      "hf_repo": "trymirai/Qwen4-35B-A3B-M",
      "engine_family": "uzu",
      "engine_label": "trymirai/uzu 0.7.10 (Qwen4-35B-A3B-M + speculator)",
      "drafter": "bundled speculator (DFlash block=16 + Weaver)",
      "extra_memory_gb": 1.0,
      "cold_startup_s": 12.7,
      "track": "default",
      "smoke_only": false,
      "n_repeats": 3,
      "provenance": "measured",
      "pack_sha256_prefix": "6a76e6f3109d",
      "scenarios_selected": [
        "chat",
        "document",
        "agent_session",
        "swarm",
        "load_curve"
      ],
      "notes": "Separate vendor-repacked weights; lowest memory footprint (21.6 GB) and fastest 32K cold prefill (5.19s), single-stream oriented.",
      "weights_note": "Separate model/weights (Qwen4-35B-A3B-M explore-only, 31.5 GB + bundled DFlash+Weaver speculator); listed as separate weight row.",
      "quality_class": "Separate weights",
      "quality_qualified": false,
      "task_accuracy": null,
      "requests_compared": null,
      "positions_compared": 0,
      "non_near_tie_flips": null,
      "non_near_tie_flip_rate_pct": null,
      "quality_per_condition": null,
      "b1_tok_s": 186.1,
      "b1_range": [
        177.48,
        194.49
      ],
      "b1_spread_pct": 9.14,
      "b1_spread_flagged": true,
      "lc_b1_tok_s": 165.5,
      "lc_b1_range": [
        165.4,
        168.84
      ],
      "lc_b1_spread_pct": 2.08,
      "lc_b1_spread_flagged": false,
      "b1_x_floor": null,
      "stream_buffered": false,
      "tok_per_chunk": 1.0,
      "p99_stall_ms": 15.4,
      "ttft_ms": 246.6,
      "b4_chip_tok_s": 185.0,
      "b4_user_tok_s": 46.8,
      "b4_x_floor": null,
      "b8_chip_tok_s": 182.7,
      "b8_user_tok_s": 29.6,
      "doc32k_s": 5.19,
      "doc32k_silicon_pct": null,
      "doc8k_s": 1.46,
      "agent_s": 37.6,
      "agent_range": [
        35.77,
        38.18
      ],
      "agent_spread_pct": 6.41,
      "agent_spread_flagged": true,
      "agent_x_ideal": null,
      "peak_mem_gb": 21.6,
      "any_swapped": false,
      "max_swap_delta_mb": 0.0,
      "load_curve": [
        {
          "b": 1,
          "chip_tok_s": 165.5,
          "user_tok_s": 160.3,
          "decode_user_tok_s": 173.9,
          "ttft_p50_ms": 248.4,
          "status": "ok"
        },
        {
          "b": 2,
          "chip_tok_s": 182.6,
          "user_tok_s": 90.0,
          "decode_user_tok_s": 191.3,
          "ttft_p50_ms": 1360.2,
          "status": "ok"
        },
        {
          "b": 4,
          "chip_tok_s": 185.0,
          "user_tok_s": 46.8,
          "decode_user_tok_s": 173.5,
          "ttft_p50_ms": 3921.0,
          "status": "ok"
        },
        {
          "b": 8,
          "chip_tok_s": 182.7,
          "user_tok_s": 29.6,
          "decode_user_tok_s": 190.1,
          "ttft_p50_ms": 5597.4,
          "status": "ok"
        }
      ]
    }
  ]
}
;
