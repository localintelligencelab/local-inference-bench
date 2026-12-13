"""Pack-agnostic Offline Reference Builder (stock mlx-lm, native BF16 + FP32 logit margins).

Takes any locked Local Inference Bench workload pack (`packs/public_pack_v1.json` or custom pack)
and generates a hashed reference file containing:
  - exact greedy continuations (`token_ids` + `output_text`)
  - FP32 logit margins (`top1_lp - top2_lp`) and top-5 token IDs/logprobs at every generated step
  - calibrated near-tie threshold (`calibrated_near_tie_margin_nats`) + metadata

Runs strictly offline using stock `mlx_lm.load()` in native serving dtype (BF16) — never calls
any candidate OpenAI-compatible server (mlx_lm.server, oMLX, Splash, llama-server, uzu, Ollama, etc.).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))

from local_inference_bench import BENCH_VERSION, REF_SCHEMA_VERSION, inject_salt_into_messages, make_cell_salt, sha256_file
from local_inference_bench.pack_validator import validate_pack_file
from local_inference_bench.physics import derive_model_physics


def _greedy_with_fp32_margins(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    n_tokens: int,
    *,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    # Chunked prefill of prompt[:-1] (skip unused lm_head on non-final chunks when model.model exists)
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        inner = inner.language_model
    prefix = prompt_ids[:-1]
    pos = 0
    while pos < len(prefix):
        end = min(pos + chunk_size, len(prefix))
        inp = mx.array([prefix[pos:end]], dtype=mx.int32)
        if callable(inner):
            h = inner(inp, cache=cache)
            mx.eval(h, [c.state for c in cache if hasattr(c, "state")])
            del h
        else:
            out_l = model(inp, cache=cache)
            mx.eval(out_l, [c.state for c in cache if hasattr(c, "state")])
            del out_l
        pos = end

    cur_tok = prompt_ids[-1]
    gen_ids: list[int] = []
    margins: list[float] = []
    top5_ids_all: list[list[int]] = []
    top5_lps_all: list[list[float]] = []
    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())

    for _ in range(n_tokens):
        logits = model(mx.array([[cur_tok]], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
        log_p = logits - mx.logsumexp(logits)
        k_fetch = min(16, int(log_p.shape[0]))
        t_idx = mx.argpartition(-log_p, kth=k_fetch - 1)[:k_fetch]
        t_val = log_p[t_idx]
        mx.eval(t_idx, t_val)
        pairs = sorted(zip(t_idx.tolist(), t_val.tolist()), key=lambda x: (-x[1], x[0]))[:5]
        top_ids = [int(p[0]) for p in pairs]
        top_lps = [round(float(p[1]), 6) for p in pairs]
        margin = round(top_lps[0] - top_lps[1], 6) if len(top_lps) >= 2 else 99.0

        nxt = top_ids[0]
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        margins.append(margin)
        top5_ids_all.append(top_ids)
        top5_lps_all.append(top_lps)
        cur_tok = nxt

    detok = getattr(tokenizer, "detokenizer", None)
    if detok is not None:
        detok.reset()
        for tid in gen_ids:
            detok.add_token(tid)
        detok.finalize()
        out_text = detok.text
    else:
        out_text = tokenizer.decode(gen_ids)
    return {
        "prompt_tokens": len(prompt_ids),
        "token_ids": gen_ids,
        "margins": margins,
        "top5_ids": top5_ids_all,
        "top5_logprobs": top5_lps_all,
        "output_text": out_text,
    }


def _collect_pack_requests(pack: dict[str, Any], profile: str, *, include_supplement: bool) -> list[tuple[str, str, Any, int]]:
    """Return deterministic list of (request_key, mode='chat'|'raw', payload, target_tokens)."""
    prof = pack["profiles"][profile]
    sc = pack["scenarios"]
    pack_id = str(pack["pack_id"])
    selected = set(prof.get("scenarios") or [])
    items: list[tuple[str, str, Any, int]] = []
    seen: set[str] = set()

    def add(rkey: str, mode: str, payload: Any, ntok: int) -> None:
        if rkey not in seen:
            seen.add(rkey)
            items.append((rkey, mode, payload, ntok))

    if "chat" in selected and "chat" in sc:
        n_req = int(prof.get("chat_requests", len(sc["chat"]["prompts"])))
        ntok = int(prof.get("chat_target_tokens", sc["chat"]["target_tokens"]))
        salt = make_cell_salt(pack_id, "chat", "b1")
        for p in sc["chat"]["prompts"][:n_req]:
            add(f"chat:b1:{p['id']}", "chat", inject_salt_into_messages(p["messages"], salt), ntok)

    if "document" in selected and "document" in sc:
        depths = prof.get("document_depths", list(sc["document"]["depths"].keys()))
        ntok = int(prof.get("document_target_tokens", sc["document"]["target_tokens"]))
        n_d = int(prof.get("document_requests_per_depth", 4))
        for depth in depths:
            if depth not in sc["document"]["depths"]:
                continue
            salt = make_cell_salt(pack_id, "document", f"{depth}_b1")
            for d in sc["document"]["depths"][depth][:n_d]:
                add(f"document:{depth}_b1:{d['id']}", "chat", inject_salt_into_messages(d["messages"], salt), ntok)

    if "agent_session" in selected and "agent_session" in sc:
        all_s = sc["agent_session"].get("sessions") or []
        by_id = {s["id"]: s for s in all_s}
        max_t = int(prof.get("agent_max_turns", 12))
        sids: list[str] = []
        if isinstance(prof.get("agent_session_ids_by_repeat"), list):
            for grp in prof["agent_session_ids_by_repeat"]:
                for sid in grp:
                    if sid not in sids:
                        sids.append(sid)
        else:
            sids = list(prof.get("agent_session_ids") or [all_s[0]["id"]])
        for sid in sids:
            sess = by_id[sid]
            salt = make_cell_salt(pack_id, "agent_session", sid)
            sys_p = f"{salt}\n\n{sess['system_prompt']}"
            for turn in sess["turns"][:max_t]:
                msgs = [{"role": "system", "content": sys_p}] + [dict(m) for m in turn["messages"]]
                add(f"agent_session:{sid}:t{turn['turn_index']}", "chat", msgs, int(turn["target_tokens"]))

    if "swarm" in selected and "swarm" in sc:
        concs = prof.get("swarm_concurrencies", [2, 4, 8])
        max_t = int(prof.get("swarm_max_turns", 6))
        for b in concs:
            b_int = int(b)
            salt = make_cell_salt(pack_id, "swarm", f"b{b_int}")
            for sess in sc["swarm"]["sessions"][:b_int]:
                sys_p = f"{salt}\n\n{sess['system_prompt']}"
                for turn in sess["turns"][:max_t]:
                    msgs = [{"role": "system", "content": sys_p}] + [dict(m) for m in turn["messages"]]
                    add(f"swarm:b{b_int}:{sess['id']}:t{turn['turn_index']}", "chat", msgs, int(turn["target_tokens"]))

    if "load_curve" in selected and "load_curve" in sc:
        chat_concs = prof.get("load_curve_chat_concurrencies", [1, 2, 4, 8])
        chat_reqs = int(prof.get("load_curve_chat_requests", 10))
        chat_tok = int(prof.get("load_curve_chat_target_tokens", sc["load_curve"]["chat_target_tokens"]))
        pool_chat = sc["chat"]["prompts"]
        for b in chat_concs:
            b_int = int(b)
            salt = make_cell_salt(pack_id, "load_curve_chat", f"b{b_int}")
            for i in range(max(b_int, chat_reqs)):
                p = pool_chat[i % len(pool_chat)]
                add(f"load_curve_chat:b{b_int}:{p['id']}", "chat", inject_salt_into_messages(p["messages"], salt), chat_tok)
        doc_concs = prof.get("load_curve_doc8k_concurrencies", [1, 2, 4])
        doc_reqs = int(prof.get("load_curve_doc8k_requests", 4))
        doc_tok = int(prof.get("load_curve_doc8k_target_tokens", sc["load_curve"]["doc_target_tokens"]))
        pool_doc = sc["document"]["depths"].get("8k", [])
        for b in doc_concs:
            b_int = int(b)
            salt = make_cell_salt(pack_id, "load_curve_doc8k", f"b{b_int}")
            for i in range(max(b_int, doc_reqs)):
                if not pool_doc:
                    break
                d = pool_doc[i % len(pool_doc)]
                add(f"load_curve_doc8k:b{b_int}:{d['id']}", "chat", inject_salt_into_messages(d["messages"], salt), doc_tok)

    if include_supplement:
        for w in pack.get("supplement_windows") or []:
            add(f"supplement:{w['id']}", "raw", w["prompt_text"], int(w["target_tokens"]))

    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--profile", choices=("quick", "full"), default="quick")
    ap.add_argument("--include-supplement", action="store_true", default=True)
    ap.add_argument("--no-supplement", dest="include_supplement", action="store_false")
    ap.add_argument("--near-tie-margin", type=float, default=0.25)
    ap.add_argument("--nothink", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    errs = validate_pack_file(args.pack)
    if errs:
        raise SystemExit(f"Pack failed validation:\n" + "\n".join(errs))

    import mlx.core as mx
    import mlx_lm

    pack_path = args.pack.resolve()
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    pack_sha = sha256_file(pack_path)
    physics = derive_model_physics(args.model_dir)

    print(f"[REF-BUILD] Loading stock mlx_lm model {args.model_id} from {args.model_dir}...", flush=True)
    mx.set_cache_limit(512 * 1024 * 1024)
    model, tokenizer = mlx_lm.load(str(args.model_dir))
    items = _collect_pack_requests(pack, args.profile, include_supplement=args.include_supplement)
    print(f"[REF-BUILD] Generating native-BF16 greedy references + FP32 margins for {len(items)} items...", flush=True)

    t0 = time.monotonic()
    entries: dict[str, Any] = {}
    total_pos = 0
    ctk = {"enable_thinking": False} if args.nothink else {}

    for idx, (rkey, mode, payload, ntok) in enumerate(items, 1):
        if mode == "chat":
            p_ids = list(tokenizer.apply_chat_template(payload, tokenize=True, add_generation_prompt=True, **ctk))
        else:
            p_ids = list(tokenizer.encode(payload, add_special_tokens=False))
        rec = _greedy_with_fp32_margins(model, tokenizer, p_ids, ntok)
        entries[rkey] = rec
        total_pos += len(rec["token_ids"])
        if idx % 5 == 0:
            mx.clear_cache()
        if idx % 10 == 0 or idx == len(items):
            print(f"  [{idx}/{len(items)}] {rkey}: {len(rec['token_ids'])} tok (total_pos={total_pos}, {time.monotonic()-t0:.1f}s)", flush=True)

    ref = {
        "schema_version": REF_SCHEMA_VERSION,
        "bench_version": BENCH_VERSION,
        "pack_id": pack.get("pack_id"),
        "pack_schema_version": pack.get("schema_version"),
        "pack_sha256": pack_sha,
        "profile_covered": args.profile,
        "reference_engine": f"stock mlx_lm {getattr(mlx_lm, '__version__', 'unknown')} (mlx {mx.__version__})",
        "reference_dtype": "native_bf16_activations_fp32_logit_margins",
        "reference_model_id": args.model_id,
        "weight_content_hashes": physics.weight_content_hashes,
        "calibrated_near_tie_margin_nats": args.near_tie_margin,
        "calibration_note": "Initial threshold; update with measured stock-vs-stock calibration receipt when available.",
        "total_entries": len(entries),
        "total_positions": total_pos,
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    print(f"[REF-BUILD] Wrote {args.out} ({len(entries)} entries, {total_pos} positions, {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
