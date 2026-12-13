# Benchmark Results & Pre-Release Pack Provenance

Every JSON scorecard under `results/<hardware>/<model>/<engine>.json` preserves its **original measured `pack_sha256`** unchanged.

## Pack Hash Provenance Table

All **13 official FULL `3×` rows** and **3 preliminary `Smoke (n=1)` rows** in v0.1 were measured on pre-release pack files that share the **exact same 318 prompt texts and tasks** (`content_sha256 = 1d3325a1e2a7`) as [`packs/public_pack_v1.json`](../packs/public_pack_v1.json).

> **Important replay-equivalence disclosure:** When publishing `packs/public_pack_v1.json`, the internal per-cell system salt prefix was renamed to `[lib-salt ...]` (2 tokens shorter than the pre-release salt prefix), and `expected_prompt_tokens` was recomputed accordingly. Because prompt token lengths shifted by 2 tokens in the system salt, **exact token-for-token replay equivalence between pre-release runs and `public_pack_v1.json` is not claimed**. All future contributor runs and newly generated offline references use `packs/public_pack_v1.json` (`7d3b2029814d`) directly and are strictly comparable to one another.

| Pack SHA-256 (prefix) | Rows Using It | Exact Difference vs. `packs/public_pack_v1.json` (`7d3b2029814d`) |
|---|---|---|
| **`7d3b2029814d`** | Published `packs/public_pack_v1.json` | Canonical v0.1 public release pack (`7` pre-computed tokenizer templates matched to `local-inference-bench`'s `[lib-salt ...]` prefix, interleaved `chat` order, public schema/pack IDs). All future contributor runs use this file directly. |
| **`6a76e6f3109d`** | FULL `3×` M5 Max `Qwen4-35B-A3B` rows | **Byte-identical scenarios, documents, agent turns, swarm, supplement windows, and quality tasks** (`content_sha256 = 1d3325a1e2a7`). Differs in pre-release metadata headers (`pack_id`, `schema_version`) and the 2-token pre-release salt prefix in `expected_prompt_tokens`. |
| **`16be99cf68aa`** | 8 FULL `3×` rows (`Qwen3.6-35B-A3B`, `Inkling-2-Mini`, M5 `Qwen3-4B`, M3 Air `Qwen3-4B`) | **Byte-identical scenarios, documents, agent turns, swarm, supplement windows, and quality tasks** (`content_sha256 = 1d3325a1e2a7`). Contained `5` tokenizer templates in `expected_prompt_tokens` prior to adding the `2` Qwen4 templates (`5 → 7`), plus pre-release metadata and salt prefix. |
| **`21404d135efb`** | 3 preliminary `Smoke (n=1)` M5 `Qwen3-4B` rows (`llama.cpp`, `mlx-serve`, `uzu`) | Same `20` chat prompt texts (`chat_01`–`chat_20`) in sequential order before domain interleaving (`prose / coding / math / json`) for balanced smoke slices; contained `3` tokenizer templates plus pre-release metadata and salt prefix. Excluded from the default Official FULL `3×` board view until refreshed on `public_pack_v1.json`. |

## Verify Locally

Run the built-in verifier to check `packs/public_pack_v1.json` and audit every scorecard under `results/`:

```bash
python3 scripts/verify_pack_prompts.py
```
