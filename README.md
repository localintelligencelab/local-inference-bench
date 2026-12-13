# Local Inference Bench

> **An open, reproducible serving benchmark for local AI** *(independent project; inspired by datacenter benchmarks like InferenceX, not affiliated with SemiAnalysis or InferenceX).*
>
> **Same Mac. Same 35B target model. 126 to 282 tok/s — and a 10 GB memory / startup trade-off.**
> We tested three public serving configurations on a 64 GB M5 Max Mac Studio: the fastest used speculative decoding (`282 tok/s` single-stream, `664 tok/s` across 8 concurrent chat streams), while the lightest used **10 GB less peak unified memory** (`26.4 GB` vs. `36.5 GB`) and started in a fraction of the time (`0.7s–6.2s` vs. `24.7s`).
> **Local Inference Bench** opens the harness, locked workload pack, and recipes so you can measure those exact trade-offs on your own hardware.

Built by **Local Intelligence Lab** (GitHub: `localintelligencelab` · X: `@local_ai_labs`) · Apache-2.0 (`NOTICE` includes PSF-2.0 terms for Python 3.12 stdlib fixtures) · **Zero ML runtime dependencies** (`Python 3.10+` stdlib + `tokenizers` only).

---

## Why This Exists

Choosing a local LLM server today usually means guessing from single-number `tok/s` screenshots that hide memory pressure, startup cost, multi-stream scaling, streaming chunk stalls, and silent output drift.

On the **exact same 64 GB Mac Studio M5 Max** and **identical 4-bit target weights** (`mlx-community/Qwen3.6-35B-A3B-4bit`, verified by safetensors SHA-256, thinking disabled, median of 3 fresh-server repeats):

| Serving Configuration | Sampled Agreement (Repeat 0) | Warm 1-Stream Decode | Warm TTFT | 8-Stream Aggregate | Cold Startup | Peak Unified RAM |
|---|---|---|---|---|---|---|
| **Splash 1.7.6** *(+ `incoai/Qwen3.6-35B-A3B-DFlash2`)* | **Near-exact** (`0.43%`, `30 reqs · 1,620 pos · 7 flips`) | **282 tok/s** `[278–283]` (`1.6%` spread) | **33 ms** | **664 tok/s** | 24.7 s | 36.5 GB |
| **oMLX 0.8.5** *(shipped defaults)* | **Near-exact** (`0.18%`, `30 reqs · 1,653 pos · 3 flips`) | **149 tok/s** `[148–154]` (`17 tok/chunk`) | 99 ms | 311 tok/s | 6.2 s | **26.4 GB** |
| **mlx-lm 0.32.3.dev78** *(`main @0d2be857c`, `mlx 0.32.5`)*\* | **Near-exact** (`0.12%`, `26 reqs · 1,660 pos · 2 flips`) | **126 tok/s** `[126–126]` (`0.4%` spread) | 85 ms | 318 tok/s | **0.7 s** | 28.0 GB\* |

*\*`mlx-lm` ran `chat + doc32K + agent + load_curve` at `28.0 GB`; its full 8-stream Swarm exceeded the `44 GB` host safety ceiling (`45.6 GB`, observed in an earlier full run; not in `results/`). Splash additionally loads the `DFlash2` speculative draft model (`+0.9 GB` weights plus draft KV/runtime state).*

The practical takeaway is not just raw speed — it is the **deployment trade-off**:
- **Always-on local server / high throughput:** Splash 1.7.6 + DFlash2 delivers **2.24×** single-stream speed (`282` vs. `126 tok/s`) and **2.1×** aggregate throughput across 8 concurrent chat streams (`664` vs. `311–318 tok/s`), at the cost of `+10.1 GB` peak unified memory vs. oMLX (`36.5` vs. `26.4 GB`) and `24.7s` cold startup.
- **Memory-constrained / interactive desktop:** `oMLX 0.8.5` stays `10 GB` lighter (`26.4 GB`) with `6.2s` startup (while buffering `~17 tok/chunk` on SSE streams), and stock `mlx-lm` starts in `0.7s` with zero extra dependencies.

| Benchmark / Tool | What It Solves | What It Leaves Unsolved for Local AI |
|---|---|---|
| **SemiAnalysis InferenceX / AgentX** | Gold standard for Pareto curves, pinned recipes, and anti-gaming rules | **Datacenter only** — zero Apple Silicon, consumer desktops, or laptops |
| **MLPerf Client v2.0 / Edge** | Controlled client latency + offline accuracy gates | Slow vendor-submission cycle; no open live board tracking rapidly shipping local engines (`mlx-lm`, `oMLX`, `Splash`, `uzu`, `llama.cpp`) |
| **Artificial Analysis Local Board** | Controlled agent replay on desk-scale hardware | Measures speed without output verification; limited Mac/MLX concurrency sweeps and memory/startup trade-offs |
| **`llama-bench` / `mlx_lm.benchmark` / Ollama `--verbose`** | Fast single-stream microbenchmarks (`pp512 / tg128`) | No sampled output agreement, no multi-turn prefix caching, no concurrent load curves, no macOS unified RAM/swap accounting |
| **Local Inference Bench (Ours)** | **Open, reproducible 5-workload suite** + sampled output agreement + `B=1/2/4/8` Pareto curves + startup & unified memory/swap tracking | Launches v0.1 on **M5 Max (64 GB)** + **M3 MacBook Air (8 GB)** — **first contributor call: reproduce `Qwen3.6` on an M4 Max** |

---

## Official v0.1 Results — Public Engines Only (FULL `3×` Repeats)

*Measurement disclosure:*
- **Environment:** Runs execute with **exclusive GPU access** (no competing GPU jobs), **normal desktop apps open (not a quiet-verified headless lab)**, fresh server per repeat (`n=3`), and `[min–max]` spread reported.
- **Uniform unrounded `≤5.0%` spread gate:** Any `Chat B1` headline cell whose unrounded `3×` repeat spread exceeds `5.0%` is uniformly withheld from the headline cell (**3** official single-stream cells withheld on `Qwen4-35B-A3B`: `5.03%`, `5.45%`, `9.14%`). A `Load Curve B=1` fallback is only shown when its own unrounded spread is `≤5.0%`.
- **Sampled output agreement vs. task accuracy:** On repeat 0, requests with a matching offline BF16/FP32-margin reference are compared **up to the first token divergence** (`Exact` = `0` non-near-tie flips over `≥1,000` positions; `Near-exact` `≤0.5%`; `Lossy` `>0.5%`; `Unverified` `<1,000` positions). This measures **sampled prefix agreement**, not end-to-end task accuracy; task-level sanity accuracy is reported separately when run.
- **Agent-session spreads:** All 10 FULL `3×` agent-session cells span 3 distinct multi-turn coding sessions and varied `5.1%–15.1%` (`>5%`), so every agent cell is shown with its spread and excluded from headline claims.
- **Memory budgets:** On the 64 GB Mac Studio, `44 GB` is the host safety ceiling used to stop runaway KV allocations before heavy swap; inside each scorecard, per-model target envelopes (`36 GB` for 35B MoE, `14 GB` for 4B) flag when an engine exceeds its target class footprint (`within_memory_budget`). See [`results/README.md`](results/README.md) for pack provenance across all 16 published scorecards.

### 1. `Qwen3.6-35B-A3B` (4-bit, Thinking OFF · Mac Studio M5 Max 64 GB · Flagship Equal-Quality Comparison)

| Public Engine | Sampled Agreement (Repeat 0) | 1-Stream Decode (`Chat B1`, `≤5.0%` gate) | 4-Stream Decode (`8-Stream`) | Prompt 32K (`% Silicon`) | Agent Session | Peak Mem · Startup |
|---|---|---|---|---|---|---|
| **Splash 1.7.6** *(+ DFlash2)* | **Near-exact** (`0.43%` · `30 reqs / 1,620 pos`) | **0.88×** (`282 tok/s [278–283]`, `1.56%`) | `531 chip / 147 usr` (**`664` B8**) | **86%** (`5.33s`) | `12.2s` *(14.2%)* | 36.5 GB · `24.7s` |
| **oMLX 0.8.5** *(shipped defaults)* | **Near-exact** (`0.18%` · `30 reqs / 1,653 pos`) | **0.47×** (`149 tok/s [148–154]`, `17 tok/chunk`) | `286 chip / 78 usr` (`311` B8) | **64%** (`7.23s`) | `23.2s` *(9.7%)* | **26.4 GB** · `6.2s` |
| **mlx-lm 0.32.3.dev78** *(`main @0d2be857c`, `mlx 0.32.5`)*\* | **Near-exact** (`0.12%` · `26 reqs / 1,660 pos`) | **0.39×** (`126 tok/s [126–126]`, `0.44%`) | `252 chip / 72 usr` (`318` B8) | **48%** (`9.52s`) | `26.2s` *(10.4%)* | 28.0 GB\* · **`0.7s`** |

*\*Task-level sanity grading was not run on Qwen3.6 in v0.1 (`Tasks: not run`). `mlx-lm` completed `chat + doc32K + agent + load_curve` at `28.0 GB`; its full 8-stream Swarm exceeded the `44 GB` host safety ceiling (`45.6 GB`, observed in an earlier full run; not in `results/`).*

### 2. `Inkling-2-Mini` (Apache-2.0 Looped NVFP4 · Mac Studio M5 Max 64 GB)

| Public Engine | Sampled Agreement (Repeat 0) | 1-Stream Decode (`Chat B1`, `≤5.0%` gate) | 4-Stream Decode (`8-Stream`) | Prompt 32K (`% Silicon`) | Peak Mem · Startup |
|---|---|---|---|---|---|
| **Splash 1.8.0** *(+ DFlash2)* | **Near-exact** (`0.21%` · `30 reqs / 1,457 pos`; Tasks `81%`) | **1.22×** (`127 tok/s [125–128]`, `1.92%`) | `249 chip / 71 usr` (`339` B8) | **56%** (`13.34s`) | 43.4 GB · `36.7s` |
| **oMLX 0.8.5** *(defaults, 20K cap)* | **Exact** (`0/1,698` flips · `22 reqs`) | **0.80×** (`83 tok/s [83–84]`, `10 tok/chunk`) | `110 chip / 30 usr` (`132` B8) | — *(20K cap)* | **35.2 GB** · `6.3s` |

### 3. `Qwen4-35B-A3B` (4-bit · Mac Studio M5 Max 64 GB · *No Equal-Quality Same-Weights Winner*)

*Because all shared-weights 4-bit runs diverged from the BF16 reference (`Lossy` or `Unverified`) and `uzu` uses repacked weights, **no headline winner is claimed on Qwen4**. All 3 single-stream `>5.0%` spread failures on the board occur here and are uniformly withheld.*

| Public Engine | Sampled Agreement (Repeat 0) | 1-Stream Decode (`Chat B1`, `≤5.0%` gate) | 4-Stream Decode (`8-Stream`) | Prompt 32K (`% Silicon`) | Agent Session | Peak Mem · Startup |
|---|---|---|---|---|---|---|
| **Splash 1.8.0** *(+ DFlash2)* | Lossy (`1.52%` · `190 reqs / 4,421 pos`) | *Withheld (`5.45%`)* *(LC B=1 also `>5%`: `8.19%`)* | `436 chip / 128 usr` (`561` B8) | **55%** (`6.57s`) | `17.1s` *(5.1%)* | 38.1 GB · `32.6s` |
| **oMLX 0.8.5** *(shipped defaults)*\* | Unverified (`190/190` leading-`\n`) | **0.60×** (`170 tok/s [166–170]`, `19 tok/chunk`) | `286 chip / 77 usr` (`311` B8) | **60%** (`5.99s`) | `20.9s` *(12.5%)* | 38.1 GB · `6.5s` |
| **trymirai/uzu 0.7.10** *(`Qwen4-35B-A3B-M`)* | Separate weights | *Withheld (`9.14%`)* *(LC B=1: `165.5`, `2.08%`)* | `185 chip / 47 usr` | `5.19s` | `37.6s` *(6.4%)* | **21.6 GB** · `12.7s` |
| **mlx-lm** *(PR #2140 `@7b35ab57`, think OFF)* | Lossy (`1.93%` · `5,065 pos`; Tasks `99%`) | **0.28×** (`80 tok/s [77–81]`, `4.17%`) | `178 chip / 51 usr` | **34%** (`10.65s`) | `34.0s` *(7.4%)* | 50.6 GB ⚠️SWAPPED · `2.4s` |
| **mlx-lm** *(PR #2140 `@7b35ab57`, think ON)* | Lossy (`1.38%` · `4,789 pos`) | *Withheld (`5.03%`)* *(LC B=1: `77.9`, `0.67%`)* | `183 chip / 52 usr` | **34%** (`10.53s`) | `33.4s` *(7.1%)* | 50.6 GB ⚠️SWAPPED · `2.4s` |

*\*On `Qwen4-35B-A3B`, `oMLX 0.8.5` emits a leading newline token (`id 198`) immediately after `<think>` on every prompt, causing position-0 divergence under prefix comparison (`190/190` flips, `<1,000` positions → `Unverified`) rather than garbled generation. Plain `mlx-lm` is classed `Lossy` vs. the BF16 reference (`99%` task sanity accuracy), reflecting 4-bit checkpoint quantization drift.*

### 4. `Qwen3-4B-Instruct-2507` (4-bit) — Desktop M5 Max vs. Fanless Laptop M3 Air (8 GB)

| Hardware & Public Engine | Sampled Agreement (Repeat 0) | 1-Stream Decode (`Chat B1`, `≤5.0%` gate) | 4-Stream Decode (`8-Stream`) | Prompt 32K (`% Silicon`) | Peak Mem · Startup |
|---|---|---|---|---|---|
| **M5 Max (64 GB) · oMLX 0.8.5** *(defaults)* | **Near-exact** (`0.03%` · `30 reqs / 2,867 pos`) | **0.72×** (`182 tok/s [181–183]`, `0.89%`; `20 tok/chunk`) | `441 chip / 128 usr` (`595` B8) | **87%** (`10.77s`) | **26.6 GB** · `5.8s` |
| **M5 Max (64 GB) · mlx-lm 0.32.3.dev78** *(`main @0d2be857c`, `mlx 0.32.5`)*\* | **Near-exact** (`0.15%` · `22 reqs / 2,039 pos`) | **0.62×** (`157 tok/s [154–158]`, `2.22%`) | `360 chip / 114 usr` (`532` B8) | **73%** (`12.92s`) | 29.9 GB\* · **`0.6s`** |
| **M3 Air (8 GB, fanless) · mlx-lm 0.32.0** *(DEV TIMING, exclusive, not quiet-verified)* | Unverified (`258` pos, `1` flip) | **0.77×** (`31.6 tok/s [31.5–31.8]`, `0.89%` on `93.4 GB/s` DRAM; TTFT `291ms`) | — *(B=1 only for 8 GB)* | — *(8K doc swapped @ 5.5 GB)* | 5.5 GB ⚠️SWAPPED (8K) · `0.9s` |

*\*On 36-layer dense `Qwen3-4B` (`2.26 GB` weights), `mlx-lm 0.32.3.dev78+g0d2be857c` (`mlx 0.32.5`) completed `chat + doc32K + load_curve` at `29.9 GB`, while `agent_session + B8 swarm` exceeded the `44 GB` host safety ceiling (`45.3 GB`, observed in an earlier full run; not in `results/`); `oMLX 0.8.5` paged KV completed the full suite at `26.6 GB`.*

> **Interactive Dashboard:** Open [`docs/index.html`](docs/index.html) (or GitHub Pages once live) to inspect every row's draft model, startup time, sampled agreement breakdown, raw JSON receipt, reproduction recipe, and `B=1→B=8` Pareto curves.

---

## Quickstart: Reproduce on Your Own Hardware

Requires **Python 3.10+ and `tokenizers` only** (zero MLX, zero PyTorch, zero `transformers`):

```bash
pip install -e .

# 1. Validate the locked workload pack
local-inference-bench validate-pack packs/public_pack_v1.json
```

### Option A: Reproduce the Flagship `Qwen3.6-35B-A3B` Comparison via Pinned Recipes (Recommended)

Recipe mode launches a fresh server per repeat (`n=3`), records cold startup latency, and tracks macOS unified RAM + swap automatically:

```bash
# Target weights: mlx-community/Qwen3.6-35B-A3B-4bit
# Draft weights (Splash only): incoai/Qwen3.6-35B-A3B-DFlash2

# 1. Stock mlx-lm (matches measured M5 Max baseline; excludes 8-stream swarm which exceeded 44 GB ceiling on mlx-lm)
MODEL_DIR=/path/to/Qwen3.6-35B-A3B-4bit \
local-inference-bench run \
  --pack packs/public_pack_v1.json \
  --recipe recipes/qwen36_mlx_lm.json \
  --profile full --repeats 3 \
  --scenarios chat,document,agent_session,load_curve \
  --out out/qwen36_mlx_lm_run.json

# 2. oMLX (shipped defaults)
MODEL_DIR=/path/to/Qwen3.6-35B-A3B-4bit \
local-inference-bench run \
  --pack packs/public_pack_v1.json \
  --recipe recipes/qwen36_omlx.json \
  --profile full --repeats 3 \
  --out out/qwen36_omlx_run.json

# 3. Splash + DFlash2 (speculative decoding)
SPLASH_DIR=/path/to/splash-bundle \
MODEL_DIR=/path/to/Qwen3.6-35B-A3B-4bit \
DRAFT_MODEL_DIR=/path/to/Qwen3.6-35B-A3B-DFlash2 \
local-inference-bench run \
  --pack packs/public_pack_v1.json \
  --recipe recipes/splash_qwen36_dflash2.json \
  --profile full --repeats 3 \
  --out out/qwen36_splash_run.json
```

### Option B: Benchmark Any Already-Running OpenAI-Compatible Server

Pass `--model-dir` pointing to the local model directory containing `tokenizer.json` (required for exact client retokenization and prompt-parity checks; pass `--allow-fallback-tokenizer` only for quick unverified smoke checks):

```bash
local-inference-bench run \
  --pack packs/public_pack_v1.json \
  --base-url http://127.0.0.1:8080 \
  --model-id mlx-community/Qwen3.6-35B-A3B-4bit \
  --model-dir /path/to/Qwen3.6-35B-A3B-4bit \
  --profile full --repeats 3 \
  --out out/my_run.json
```

### Score, Verify Agreement, and Prepare a PR Contribution

```bash
# Score throughput, TTFT, memory, swap, and spread (quality_class = Unverified without --reference)
local-inference-bench score \
  --run out/my_run.json \
  --out out/my_score_raw.json

# Optional: include sampled output agreement + 100-task sanity gate
# (Build a local offline reference once with scripts/build_offline_reference.py)
local-inference-bench score \
  --run out/my_run.json \
  --reference out/offline_reference.json \
  --task-verify out/task_verify.json \
  --out out/my_score_raw.json

local-inference-bench report out/my_score_raw.json

# Strip local paths and attach public metadata before opening a PR
python3 scripts/sanitize_scorecard.py \
  --in out/my_score_raw.json \
  --out results/m4-max-128gb/qwen3.6-35b-a3b/mlx_lm_default.json \
  --hardware-id m4-max-128gb \
  --hardware-name "MacBook Pro M4 Max (128 GB)" \
  --model-slug qwen3.6-35b-a3b \
  --model-display "Qwen3.6-35B-A3B (4-bit)" \
  --engine-family mlx_lm \
  --engine-label "mlx-lm 0.32.x (stock default)" \
  --hf-repo mlx-community/Qwen3.6-35B-A3B-4bit

python3 scripts/build_dashboard_data.py
python3 -m unittest discover -s tests
```

See [METHODOLOGY.md](METHODOLOGY.md) for full measurement math & anti-gaming rules, and [CONTRIBUTING.md](CONTRIBUTING.md) to submit the first **M4 Max** (or M1–M3, RTX 4090/5090, DGX Spark, AMD Strix Halo) reproduction!

---

## Roadmap — Local Intelligence Lab (`localintelligencelab`)

1. **`local-inference-bench`** *(this repo)* — standardized `Model × Hardware × Engine` serving benchmark
2. **Open Local Serving Engine** — single-stream + batched local serving engine evaluated under these exact public rules
3. **`local-intelligence-bench`** — real-world local agent & task capability benchmark
4. **`local-tune-recipe`** — reproducible training data & hill-climbing recipes
5. **Tuned Local Model** — open checkpoint trained with the recipe
6. **`local-vault`** — private on-device security & sandboxing layer
