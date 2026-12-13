# Contributing Hardware & Engine Benchmarks

**First community call:** **Can you reproduce our flagship `Qwen3.6-35B-A3B` comparison on an M4 Max?**

We also welcome submissions across the full local AI hardware spectrum: **Apple Silicon (M1–M5 Air/Pro/Max/Ultra)**, **NVIDIA consumer GPUs (RTX 3090/4090/5090, DGX Spark)**, **AMD (Strix Halo, RX 7900/9070)**, and **Linux/Windows local engines (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`, `LM Studio`, `mlx-lm`, `oMLX`, `Splash`, `uzu`)**.

First successful contributors receive visible credit on the dashboard with a direct link to their PR, full upstream engine-author attribution, and a distinct provenance badge (`Community PR` or `Replicated`).

## How to Submit a Benchmark Run

1. **Use an idle machine** (close heavy GPU/browser workloads; plug laptops into AC power and disclose active vs. fanless cooling and whether desktop apps were open).
2. **Install the zero-ML-dependency CLI and validate the locked pack:**
   ```bash
   pip install -e .
   local-inference-bench validate-pack packs/public_pack_v1.json
   ```
3. **Run a full `3×` repeat benchmark** using `packs/public_pack_v1.json` and a public, unmodified engine release.
   For example, to reproduce the flagship `Qwen3.6-35B-A3B` `mlx-lm` baseline (passing `--scenarios chat,document,agent_session,load_curve` to match the measured M5 Max scope, which excluded 8-stream `swarm` after exceeding the 44 GB ceiling; omit `--scenarios` on 96–128 GB Macs or on `oMLX`/`Splash` to run all 5 scenarios):
   ```bash
   MODEL_DIR=/path/to/Qwen3.6-35B-A3B-4bit \
   local-inference-bench run \
     --pack packs/public_pack_v1.json \
     --recipe recipes/qwen36_mlx_lm.json \
     --profile full \
     --repeats 3 \
     --scenarios chat,document,agent_session,load_curve \
     --out out/run.json

   # Score speed, startup, memory, swap, and spread (add --reference & --task-verify if available)
   local-inference-bench score --run out/run.json --out out/score_raw.json
   ```
   *(If benchmarking an already-running server via `--base-url`, also pass `--model-dir /path/to/model` so the client loads `tokenizer.json` for exact retokenization and prompt-parity verification.)*
4. **Sanitize before opening a PR** (strips local filesystem paths and attaches public metadata):
   ```bash
   python3 scripts/sanitize_scorecard.py \
     --in out/score_raw.json \
     --out results/m4-max-128gb/qwen3.6-35b-a3b/mlx_lm_default.json \
     --hardware-id m4-max-128gb \
     --hardware-name "MacBook Pro M4 Max (128 GB)" \
     --model-slug qwen3.6-35b-a3b \
     --model-display "Qwen3.6-35B-A3B (4-bit)" \
     --engine-family mlx_lm \
     --engine-label "mlx-lm 0.32.x (stock default)" \
     --hf-repo mlx-community/Qwen3.6-35B-A3B-4bit

   python3 scripts/build_dashboard_data.py
   python3 -m unittest discover -s tests -q
   ```
5. **Open a Pull Request** including:
   - Exact hardware spec (chip/GPU, RAM/VRAM, OS & driver version, active vs. fanless cooling, AC power)
   - Exact engine version / commit SHA, upstream engine attribution, draft model (if any), and model Hugging Face revision
   - Environment disclosure (`quiet-verified` headless vs. desktop apps open)
   - Your sanitized `results/<hardware>/<model>/<engine>.json` + rebuilt `docs/data.json` and `docs/data.js`

## Provenance Labels
- **`measured` (`Author-run`)**: Run directly by repository maintainers.
- **`reported` (`Community PR`)**: Submitted via community PR passing automated schema, parity, spread-gate, and hygiene checks.
- **`replicated` (`Replicated`)**: Independently reproduced by a second contributor or maintainer on matching hardware and recipe.
