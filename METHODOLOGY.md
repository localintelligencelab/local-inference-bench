# Measurement Methodology & Anti-Gaming Rules

Local Inference Bench is designed so that **anyone on the same hardware can reproduce any published row** and so that no engine can hide memory pressure, startup cost, streaming chunking, high run-to-run variance, or output drift behind a single `tok/s` number.

---

## 1. Three-Layer Decoupled Architecture

1. **Neutral Client (`local_inference_bench/client.py`, `recipes.py`):** Pure Python stdlib + `tokenizers` HTTP/SSE driver. Zero MLX, PyTorch, or `transformers` dependencies at runtime. Talks to any OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`).
2. **Locked Workload Pack (`packs/public_pack_v1.json`):** Versioned, SHA-256 hashed, deterministic real-text pack (`schema: local_inference_bench_workload_pack_1`). *(v0.1 provenance note: initial v0.1 rows preserve their exact measured pre-release `pack_sha256` values; see [`results/README.md`](results/README.md) and run `python3 scripts/verify_pack_prompts.py` for the exact structural diff.)*
   - **Chat (`20`-prompt balanced pool; `full` profile measures `10` prompts per repeat × `256` tokens):** Balanced across prose/editing/analysis (50%), coding (20%), math (15%), and structured JSON (15%).
   - **Cold Document Prefill (`8K` & `32K`):** 4 distinct documents per depth mixing Python 3.12 stdlib code (PSF-2.0, see `NOTICE`) and prose.
   - **Scripted Agent Sessions (`3 × 12` turns):** Realistic coding-agent tool outputs (`read_file`, `grep_search`, `run_tests`, `git_diff`), growing from `~3.5K → ~39K` tokens with prefix-cache reuse and 1 compaction miss per session.
   - **Concurrent Swarm (`B=2, 4, 8`):** Parallel scripted sessions sharing identical system prompt + tool schema.
   - **Pareto Load Curve (`B=1, 2, 4, 8`):** Measures the `Throughput (aggregate tok/s)` vs. `Interactivity (tok/s/stream)` frontier plus `TTFT p50` across concurrent chat streams.
   - **Deterministic Task Sanity Gate (`100` tasks):** Separate offline/endpoint task check (`verify-tasks`) covering math, JSON extraction, code tracing, and strict formatting at `concurrency=1`.
3. **Post-Hoc Scorer (`scorer.py`, `quality.py`, `physics.py`, `report.py`):** Computes median + `[min–max]` spread across `n=3` fresh-server repeats, flags `>5.0%` unrounded spread, computes sampled output agreement, and records startup, memory, swap, and hardware floor normalization.

---

## 2. Core Fairness & Anti-Gaming Rules

1. **Public, Stock Builds Only on the Official Board:** Every ranked engine must be a publicly installable version with pinned commit/version, target HF weights, draft model (if any), and exact launch flags. No benchmark-only patches.
2. **Fresh Server Per Repeat (`n=3`):** In recipe mode, every repeat launches a brand-new server process in an isolated process group with a clean temporary SSD cache directory, recording **cold startup time (`cold_startup_s`)**. Per-cell cryptographic salts prevent accidental cross-cell cache hits while remaining identical across repeats.
3. **Three-State Prompt Parity (`match` / `mismatch` / `unchecked`):** Every prompt's tokenized length is verified against pre-computed `expected_prompt_tokens` keyed by `template_sha256` (requiring `--model-dir` for the local `tokenizer.json`). Mismatched rows are excluded from aggregates rather than silently averaged in.
4. **Sampled Output Agreement vs. Task Sanity — Explicitly Separated:**
   - **Sampled output agreement (`quality.py`):** Evaluates **repeat 0** across all requests that have a matching entry in the offline BF16/FP32-margin reference (`scripts/build_offline_reference.py`), comparing greedy output tokens **up to the first divergence per request** (no server `logprobs` required).
   - Near-ties within `0.25` nats of the reference top logit margin are counted separately from non-near-tie flips.
   - `Exact`: `0` non-near-tie flips over `≥1,000` compared positions.
   - `Near-exact`: `≤0.5%` non-near-tie flip rate over `≥1,000` compared positions.
   - `Lossy`: `>0.5%` non-near-tie flip rate.
   - `<1,000` positions: `Unverified` (never falsely labeled `Lossy`).
   - Separate vendor-repacked weights (e.g. `uzu` `.M` checkpoints, GGUF vs. MLX) are explicitly labeled **`Separate weights`**.
   - **Coverage disclosure:** Every scorecard and dashboard row exposes `requests_compared`, `positions_compared`, `non_near_tie_flips`, and `per_condition` counts. Sampled prefix agreement does **not** prove end-to-end task accuracy; task-level sanity results (`verify-tasks`) are reported as a separate badge when run.
   - **Quality-qualified headline cards:** Dashboard KPI cards only select winners from same-weights rows with `Exact` or `Near-exact` sampled agreement (never crowning a `Lossy`, `Unverified`, or `Separate weights` row).
5. **Hardware Floor Normalization & Exploratory Streaming Heuristic:**
   - Single-stream decode is normalized against `measured_DRAM_BW / active_weight_bytes_per_token` (`× 1-Tok Floor`). Values `>1.00×` require multi-token / speculative decoding.
   - Multi-stream MoE decode computes expected unique activated experts `E * (1 - (1 - k/E)^B)`.
   - *Exploratory diagnostic note:* Inside raw scorecards, `scorer.py` also records a streaming inter-chunk gap estimate (`>2.0 ms` gap count) for unbuffered servers (`pass_bw_share_pct`, `tokens_per_pass`). Because that estimate is derived from HTTP chunk timing rather than GPU hardware performance counters, it is treated strictly as an exploratory diagnostic — **not** as proof of remaining hardware headroom or a headline marketing claim.
6. **Memory, Swap, Environment & Uniform Unrounded Spread Gate:**
   - macOS unified memory is sampled via `proc_pid_rusage` (`ri_phys_footprint` + `ri_lifetime_max_phys_footprint`) across the full process tree, paired with `sysctl vm.swapusage` delta (`>64 MB` flags `⚠️ SWAPPED`).
   - SSE chunk size (`tok/chunk`) and inter-chunk latency (`p99 stall ms`) expose engines that buffer tokens into bursts.
   - **Real-world desktop disclosure & uniform unrounded `≤5.0%` gate:** Unless explicitly labeled quiet-lab verified, our Mac Studio M5 Max and MacBook Air M3 runs execute with **exclusive GPU access**, **normal desktop apps open (not a quiet-verified headless lab machine)**, and `n=3` fresh-server repeats reporting full `[min–max]` spread. **Uniformly across every engine**, any single-stream `Chat B1` headline cell whose **unrounded** `3×` repeat spread exceeds `5.0%` is withheld from the headline column; a `Load Curve B=1` fallback is displayed only if its own unrounded spread is `≤5.0%`.
   - On fanless laptops (e.g. MacBook Air M3), all 3 repeats run back-to-back without cherry-picking so sustained thermal behavior shows up in `[min–max]` spread.
