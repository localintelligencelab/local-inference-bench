"""Stdlib-only Model Physics, Content Weight Hashing, & Hardware Device Probe loader.

Zero silent hardware defaults: without an explicit measured device probe JSON,
hardware ceiling and limit-share fields remain None.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import sha256_file

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ModelPhysics:
    model_dir: str
    model_type: str
    config_sha256: str
    safetensors_files: tuple[str, ...]
    weight_header_sha256: str
    weight_content_hashes: dict[str, str]
    num_physical_layers: int
    num_layers: int
    num_attn_layers: int
    num_linear_layers: int
    num_swa_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    gqa_ratio: float
    num_experts: int
    top_k: int
    bits: int
    quant_format: str
    kv_dtype: str
    kv_bytes_per_tok_fp16: int
    gdn_state_bytes_per_step_rw: int
    swa_window_size: int
    swa_fixed_kv_mb: float
    non_embed_active_params_b: float
    embed_params_b: float
    total_params_b: float
    total_weight_gb: float
    unique_active_weight_gb: float
    active_weight_gb: float
    routed_expert_gb: float
    qsa_indexer_budget: int = 0
    qsa_indexer_compress_ratio: int = 4
    qsa_indexer_head_dim: int = 0
    qsa_indexer_n_heads: int = 0
    ple_bytes_per_tok: int = 0
    hc_count: int = 0
    hc_lowrank: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["safetensors_files"] = list(self.safetensors_files)
        return d


@dataclass(frozen=True)
class DeviceProbe:
    probe_path: str
    probe_sha256: str
    device_name: str
    os_name: str
    memory_gb: float | None
    dram_read_bw_gbs: float
    q4_prefill_tflops: float | None
    fp16_tflops: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_auxiliary_safetensors(fp: Path) -> bool:
    name = fp.name.lower()
    return name.startswith("mtp") or "draft" in name or "speculator" in name


def content_sha256_fast(fp: Path) -> str:
    """Return content SHA-256 of a weight file.

    For Hugging Face cache symlinks pointing into `blobs/<64-hex-sha256>`, returns the
    content-addressed blob digest directly (O(1), verified by HF download); otherwise hashes bytes.
    """
    try:
        if fp.is_symlink():
            target = fp.resolve()
            if target.parent.name == "blobs" and _HEX64.match(target.name):
                return f"hf_blob:{target.name}"
    except Exception:
        pass
    return f"sha256:{sha256_file(fp)}"


def _read_safetensors_headers(
    model_dir: Path,
) -> tuple[list[str], str, dict[str, str], dict[str, tuple[str, list[int], int]]]:
    tensors: dict[str, tuple[str, list[int], int]] = {}
    used_files: list[str] = []
    content_hashes: dict[str, str] = {}
    hdr_hasher = hashlib.sha256()
    for fp in sorted(model_dir.glob("*.safetensors")):
        if _is_auxiliary_safetensors(fp):
            continue
        used_files.append(fp.name)
        content_hashes[fp.name] = content_sha256_fast(fp)
        with fp.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            raw_hdr = f.read(hdr_len)
        hdr_hasher.update(fp.name.encode("utf-8"))
        hdr_hasher.update(raw_hdr)
        hdr = json.loads(raw_hdr)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            tensors[name] = (meta["dtype"], meta["shape"], end - start)
    return used_files, hdr_hasher.hexdigest() if used_files else "", content_hashes, tensors


def _parse_quantization(cfg: dict[str, Any], tc: dict[str, Any]) -> tuple[int, int, str]:
    qcfg = cfg.get("quantization") or tc.get("quantization")
    if isinstance(qcfg, dict) and "bits" in qcfg:
        bits = int(qcfg["bits"])
        gs = int(qcfg.get("group_size", 64))
        mode = str(qcfg.get("mode", f"mlx_q{bits}"))
        return bits, gs, mode
    qcfg2 = cfg.get("quantization_config") or tc.get("quantization_config")
    if isinstance(qcfg2, dict):
        algo = str(qcfg2.get("quant_algo") or qcfg2.get("quant_method") or "").upper()
        if "NVFP4" in algo or "FP4" in algo:
            return 4, int(qcfg2.get("group_size", 16)), algo or "NVFP4"
        if "FP8" in algo:
            return 8, int(qcfg2.get("group_size", 32)), algo or "FP8"
        if "bits" in qcfg2:
            return int(qcfg2["bits"]), int(qcfg2.get("group_size", 64)), algo or f"q{qcfg2['bits']}"
    return 16, 64, str(tc.get("torch_dtype", cfg.get("torch_dtype", "bf16")))


def _layer_visit_counts(phys_layers: int, model_type: str, tc: dict[str, Any]) -> list[int]:
    loop_cfg = tc.get("loop_config")
    if isinstance(loop_cfg, dict) and "num_passes" in loop_cfg:
        core_start = int(loop_cfg.get("core_start", 0))
        core_end = int(loop_cfg.get("core_end", phys_layers))
        num_passes = int(loop_cfg.get("num_passes", 1))
        return [num_passes if core_start <= i < core_end else 1 for i in range(phys_layers)]
    if "inkling2_loop" in model_type and "num_loops" in tc:
        mult = int(tc["num_loops"])
        return [mult] * phys_layers
    return [1] * phys_layers


def _extract_layer_index(tensor_name: str) -> int | None:
    parts = tensor_name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def derive_model_physics(model_dir: Path | str, *, weights_file: Path | str | None = None) -> ModelPhysics:
    """Derive exact model physics from config.json & safetensors headers (or explicit GGUF weights_file)."""
    path = Path(model_dir).resolve()
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in model directory: {path}")
    cfg_bytes = cfg_path.read_bytes()
    cfg = json.loads(cfg_bytes)
    tc = cfg.get("text_config", cfg)

    phys_layers = int(tc["num_hidden_layers"])
    model_type = str(tc.get("model_type", cfg.get("model_type", "unknown")))
    visits = _layer_visit_counts(phys_layers, model_type, tc)
    num_layers = sum(visits)

    layer_types = tc.get("layer_types")
    swa_window = 0
    num_swa_layers = 0
    if "inkling2_loop" in model_type or tc.get("local_layer_ids"):
        local_set = {int(i) for i in (tc.get("local_layer_ids") or [])}
        num_swa_layers = sum(visits[i] for i in range(phys_layers) if i in local_set)
        num_attn = sum(visits[i] for i in range(phys_layers) if i not in local_set)
        num_linear = 0
        swa_window = int(tc.get("sliding_window_size", 1024))
    elif layer_types:
        num_linear = sum(visits[i] for i, t in enumerate(layer_types[:phys_layers]) if "linear" in str(t).lower())
        num_attn = num_layers - num_linear
    else:
        num_linear = 0
        num_attn = num_layers

    hidden = int(tc["hidden_size"])
    num_heads = int(tc["num_attention_heads"])
    num_kv_heads = int(tc.get("num_key_value_heads", num_heads))
    head_dim = int(tc.get("head_dim", hidden // num_heads))
    gqa_ratio = num_heads / max(1, num_kv_heads)
    vocab = int(tc["vocab_size"])
    tie = bool(tc.get("tie_word_embeddings", False))

    num_experts = int(tc.get("num_experts") or tc.get("num_local_experts") or tc.get("n_routed_experts") or 0)
    top_k = int(tc.get("num_experts_per_tok", 0) or 0)
    bits, group_size, quant_format = _parse_quantization(cfg, tc)

    kv_dtype = "fp16"
    kv_bytes_per_tok = num_attn * num_kv_heads * head_dim * 2 * 2
    swa_kv_heads = int(tc.get("swa_num_key_value_heads", num_kv_heads))
    swa_head_dim = int(tc.get("swa_head_dim", head_dim))
    swa_fixed_kv_mb = round((num_swa_layers * swa_window * swa_kv_heads * swa_head_dim * 4) / 1e6, 2) if num_swa_layers else 0.0

    inter = int(tc.get("intermediate_size", 0) or 0)
    moe_inter = int(tc.get("moe_intermediate_size", inter) or 0)
    n_shared = int(tc.get("n_shared_experts", 1 if tc.get("shared_expert_intermediate_size") else 0) or 0)
    shared_inter = int(tc.get("shared_expert_intermediate_size", 0) or 0) * (1 if n_shared else 0)

    attn_q_mult = 2 if (
        model_type.startswith("qwen3_5")
        or "qwen3_5" in str(cfg.get("model_type", ""))
        or model_type.startswith("qwen4")
        or "qwen4" in str(cfg.get("model_type", ""))
        or tc.get("output_gate_type") is not None
    ) else 1
    qsa_budget = int(tc.get("indexer_budget", 0) or 0)
    qsa_compress = int(tc.get("indexer_compress_ratio", 4) or 4)
    qsa_idx_hdim = int(tc.get("indexer_head_dim", 0) or 0)
    qsa_idx_nheads = int(tc.get("indexer_n_heads", 0) or 0)
    qsa_idx_kv_heads = int(tc.get("indexer_kv_heads", 1) or 1) if qsa_idx_hdim else 0
    per_attn_indexer_params = (qsa_idx_nheads + qsa_idx_kv_heads) * qsa_idx_hdim * hidden if qsa_idx_hdim else 0
    per_attn_params = (attn_q_mult * num_heads + 2 * num_kv_heads) * head_dim * hidden + num_heads * head_dim * hidden + per_attn_indexer_params

    hc_count = int(tc.get("hc_count", 0) or 0)
    hc_lowrank = int(tc.get("hc_lowrank", 0) or 0)
    per_layer_hc_params = 2 * (2 * hc_lowrank * (hc_count * hidden) + hc_count * (hc_count * hidden)) if (hc_count > 1 and hc_lowrank > 0) else 0

    if num_linear > 0:
        lin_k_heads = int(tc.get("linear_num_key_heads", num_heads))
        lin_v_heads = int(tc.get("linear_num_value_heads", num_heads))
        lin_k_dim = int(tc.get("linear_key_head_dim", head_dim))
        lin_v_dim = int(tc.get("linear_value_head_dim", head_dim))
        qk_dim = lin_k_heads * lin_k_dim
        v_dim = lin_v_heads * lin_v_dim
        per_lin_params = hidden * (2 * qk_dim + 2 * v_dim + 2 * lin_v_heads) + v_dim * hidden
    else:
        per_lin_params = 0

    if num_experts > 0:
        active_mlp_per_layer = (top_k * 3 * hidden * moe_inter) + (3 * hidden * shared_inter) + (hidden * num_experts)
        total_mlp_per_layer = (num_experts * 3 * hidden * moe_inter) + (3 * hidden * shared_inter) + (hidden * num_experts)
    else:
        active_mlp_per_layer = 3 * hidden * inter
        total_mlp_per_layer = active_mlp_per_layer

    phys_attn = sum(1 for i in range(phys_layers) if not (layer_types and "linear" in str(layer_types[i]).lower()))
    phys_lin = phys_layers - phys_attn
    non_embed_active_params = (
        (num_attn + num_swa_layers) * per_attn_params
        + num_linear * per_lin_params
        + num_layers * (active_mlp_per_layer + per_layer_hc_params)
    )
    non_embed_total_params = (
        phys_attn * per_attn_params
        + phys_lin * per_lin_params
        + phys_layers * (total_mlp_per_layer + per_layer_hc_params)
    )
    embed_params = vocab * hidden * (1 if tie else 2)
    total_params = non_embed_total_params + embed_params

    # PLE n-gram table (Qwen4): 16 hashed heads x 128 dims read per token (not the full 20.5B table!).
    ple_n_heads = 0
    ple_head_dim = 0
    if tc.get("ngram_heads_vocab_sizes"):
        ple_n_heads = len(tc["ngram_heads_vocab_sizes"])
    elif tc.get("heads_per_ngram") and tc.get("ngram_size"):
        ple_n_heads = int(tc["heads_per_ngram"]) * max(1, int(tc["ngram_size"]) - 1)
    if ple_n_heads > 0:
        ple_dim = int(tc.get("ple_embed_dim", hidden) or hidden)
        ple_head_dim = ple_dim // max(1, ple_n_heads)
    bpw_est = (bits + (32.0 / group_size)) / 8.0 if bits < 16 else 2.0
    ple_bytes_per_tok = int(round(ple_n_heads * ple_head_dim * bpw_est)) if ple_n_heads > 0 else 0

    # If recipe serves a separate single weight file (e.g., GGUF), hash & size THAT file honestly!
    if weights_file is not None:
        wf = Path(weights_file).resolve()
        used_files = [wf.name]
        hdr_sha = ""
        content_hashes = {wf.name: content_sha256_fast(wf)}
        total_bytes = wf.stat().st_size
        routed_bytes = 0
        unique_active_bytes = float(total_bytes)
        visit_active_bytes = float(total_bytes)
        quant_format = wf.suffix.lstrip(".") or quant_format
    else:
        used_files, hdr_sha, content_hashes, headers = _read_safetensors_headers(path)
        if headers:
            text_headers = {
                k: v for k, v in headers.items()
                if not (k.startswith("vision") or ".visual." in k or k.startswith("visual."))
            }
            total_bytes = sum(nb for _, _, nb in text_headers.values())
            routed_bytes = 0
            unique_active_bytes = 0.0
            visit_active_bytes = 0.0
            expert_frac = (top_k / num_experts) if (num_experts > 0 and top_k > 0) else 1.0
            for name, (_, _, nb) in text_headers.items():
                is_embed = "embed_tokens" in name or name.endswith(".embed.weight") or name == "embed.weight"
                if is_embed and not tie:
                    continue
                # PLE n-gram tables (e.g. Qwen4 20.5B) are sparse row lookups (16 rows/tok), not dense sweeps.
                if "ngram_embedding" in name or "ple_ngram" in name or "ngram_tables" in name:
                    continue
                is_routed = ("switch_mlp" in name or ".experts." in name) and "shared" not in name
                if is_routed:
                    routed_bytes += nb
                    eff = nb * expert_frac
                else:
                    eff = float(nb)
                unique_active_bytes += eff
                layer_idx = _extract_layer_index(name)
                mult = visits[layer_idx] if (layer_idx is not None and 0 <= layer_idx < phys_layers) else 1
                visit_active_bytes += eff * mult
        else:
            bpw = (bits + (32.0 / group_size)) / 8.0 if bits < 16 else 2.0
            total_bytes = int(total_params * bpw)
            routed_bytes = int(phys_layers * num_experts * 3 * hidden * moe_inter * bpw) if num_experts > 0 else 0
            unique_active_bytes = float((non_embed_active_params * (phys_layers / max(1, num_layers)) + (embed_params if tie else embed_params / 2)) * bpw)
            visit_active_bytes = float((non_embed_active_params + (embed_params if tie else embed_params / 2)) * bpw)

    gdn_rw_bytes = 0
    if num_linear > 0:
        lv_heads = int(tc.get("linear_num_value_heads", num_heads))
        lk_heads = int(tc.get("linear_num_key_heads", num_kv_heads))
        lk_dim = int(tc.get("linear_key_head_dim", head_dim))
        lv_dim = int(tc.get("linear_value_head_dim", head_dim))
        conv_k = int(tc.get("linear_conv_kernel_dim", 4))
        conv_dim = lk_heads * lk_dim * 2 + lv_heads * lv_dim
        gdn_rw_bytes = num_linear * 2 * (lv_heads * lk_dim * lv_dim * 4 + max(0, conv_k - 1) * conv_dim * 2)

    return ModelPhysics(
        model_dir=str(path),
        model_type=model_type,
        config_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
        safetensors_files=tuple(used_files),
        weight_header_sha256=hdr_sha,
        weight_content_hashes=content_hashes,
        num_physical_layers=phys_layers,
        num_layers=num_layers,
        num_attn_layers=num_attn,
        num_linear_layers=num_linear,
        num_swa_layers=num_swa_layers,
        hidden_size=hidden,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        gqa_ratio=round(gqa_ratio, 4),
        num_experts=num_experts,
        top_k=top_k,
        bits=bits,
        quant_format=quant_format,
        kv_dtype=kv_dtype,
        kv_bytes_per_tok_fp16=kv_bytes_per_tok,
        gdn_state_bytes_per_step_rw=gdn_rw_bytes,
        swa_window_size=swa_window,
        swa_fixed_kv_mb=swa_fixed_kv_mb,
        non_embed_active_params_b=round(non_embed_active_params / 1e9, 4),
        embed_params_b=round(embed_params / 1e9, 4),
        total_params_b=round(total_params / 1e9, 4),
        total_weight_gb=round(total_bytes / 1e9, 4),
        unique_active_weight_gb=round(unique_active_bytes / 1e9, 4),
        active_weight_gb=round(visit_active_bytes / 1e9, 4),
        routed_expert_gb=round(routed_bytes / 1e9, 4),
        qsa_indexer_budget=qsa_budget,
        qsa_indexer_compress_ratio=qsa_compress,
        qsa_indexer_head_dim=qsa_idx_hdim,
        qsa_indexer_n_heads=qsa_idx_nheads,
        ple_bytes_per_tok=ple_bytes_per_tok,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
    )


def load_device_probe(probe_path: Path | str) -> DeviceProbe:
    p = Path(probe_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Device probe file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    probe_sha = sha256_file(p)
    dev = data.get("device") if isinstance(data.get("device"), dict) else {}
    device_name = str(dev.get("device_name") or data.get("device_name") or "unknown")
    os_name = str(data.get("os") or data.get("os_name") or "unknown")
    mem_bytes = dev.get("memory_size")
    memory_gb = round(float(mem_bytes) / (1024**3), 2) if mem_bytes else data.get("memory_gb")

    dram_bw = None
    if "dram_read_bw_gbs" in data:
        dram_bw = float(data["dram_read_bw_gbs"])
    elif isinstance(data.get("bandwidth"), dict):
        bw = data["bandwidth"]
        per_size = bw.get("per_size") or []
        if per_size and isinstance(per_size[-1], dict) and "read" in per_size[-1]:
            dram_bw = float(per_size[-1]["read"]["median_gbs"])
        elif isinstance(bw.get("combined"), dict) and "read" in bw["combined"]:
            dram_bw = float(bw["combined"]["read"]["median_gbs"])
    if dram_bw is None or dram_bw <= 0:
        raise ValueError(f"Device probe missing positive DRAM read bandwidth: {p}")

    q4_tf = float(data["q4_prefill_tflops"]) if data.get("q4_prefill_tflops") is not None else None
    fp16_tf = float(data["fp16_tflops"]) if data.get("fp16_tflops") is not None else None
    return DeviceProbe(
        probe_path=str(p),
        probe_sha256=probe_sha,
        device_name=device_name,
        os_name=os_name,
        memory_gb=memory_gb,
        dram_read_bw_gbs=round(dram_bw, 3),
        q4_prefill_tflops=round(q4_tf, 3) if q4_tf is not None else None,
        fp16_tflops=round(fp16_tf, 3) if fp16_tf is not None else None,
    )


def single_stream_decode_bound_tok_s(
    physics: ModelPhysics,
    probe: DeviceProbe,
    *,
    context_tokens: int,
) -> dict[str, Any]:
    weight_bytes = physics.active_weight_gb * 1e9
    eff_kv_ctx = min(context_tokens, physics.qsa_indexer_budget + 3) if physics.qsa_indexer_budget > 0 else context_tokens
    kv_bytes = float(eff_kv_ctx) * physics.kv_bytes_per_tok_fp16
    if physics.qsa_indexer_budget > 0 and physics.qsa_indexer_head_dim > 0:
        idx_blocks = float(context_tokens) / max(1.0, float(physics.qsa_indexer_compress_ratio))
        kv_bytes += physics.num_attn_layers * idx_blocks * physics.qsa_indexer_head_dim * 2.0
    gdn_bytes = float(physics.gdn_state_bytes_per_step_rw)
    swa_bytes = float(physics.swa_fixed_kv_mb) * 1e6 if context_tokens >= physics.swa_window_size else (
        float(physics.swa_fixed_kv_mb) * 1e6 * (context_tokens / max(1, physics.swa_window_size))
    )
    ple_bytes = float(physics.ple_bytes_per_tok)
    total_bytes = weight_bytes + kv_bytes + gdn_bytes + swa_bytes + ple_bytes
    max_tok_s = (probe.dram_read_bw_gbs * 1e9) / max(1.0, total_bytes)
    return {
        "context_tokens": context_tokens,
        "bytes_per_token": int(total_bytes),
        "weight_bytes": int(weight_bytes),
        "kv_bytes": int(kv_bytes),
        "gdn_rw_bytes": int(gdn_bytes),
        "swa_bytes": int(swa_bytes),
        "ple_bytes": int(ple_bytes),
        "bw_bound_tok_s": round(max_tok_s, 3),
        "bound_kind": "single_stream_memory_bandwidth_bound",
    }


def multi_stream_decode_bound_tok_s(
    physics: ModelPhysics,
    probe: DeviceProbe,
    *,
    concurrency: int,
    context_tokens: int,
) -> dict[str, Any]:
    """Compute B-stream 1-token-per-pass memory-bandwidth chip ceiling.

    For dense models, shared weights amortize as `W / B`. For MoE models, `B` independent
    streams activate `E * (1 - (1 - k/E)^B)` expected unique experts per step, so only the
    shared/dense portion amortizes as `1/B` while routed expert reads grow with unique experts.
    """
    b = max(1, int(concurrency))
    moe_aware = bool(physics.num_experts > 0 and physics.top_k > 0 and physics.routed_expert_gb > 0)
    expected_unique_experts = None
    if moe_aware and b > 1:
        loop_mult = physics.num_layers / max(1, physics.num_physical_layers)
        routed_1_gb = min(
            physics.active_weight_gb,
            physics.routed_expert_gb * (physics.top_k / float(physics.num_experts)) * loop_mult,
        )
        shared_gb = max(0.0, physics.active_weight_gb - routed_1_gb)
        unique_frac = 1.0 - ((1.0 - (physics.top_k / float(physics.num_experts))) ** b)
        expected_unique_experts = round(physics.num_experts * unique_frac, 2)
        step_weight_gb = shared_gb + physics.routed_expert_gb * unique_frac * loop_mult
        weight_bytes_per_tok = (step_weight_gb * 1e9) / float(b)
    else:
        weight_bytes_per_tok = (physics.active_weight_gb * 1e9) / float(b)
    eff_kv_ctx = min(context_tokens, physics.qsa_indexer_budget + 3) if physics.qsa_indexer_budget > 0 else context_tokens
    kv_bytes = float(eff_kv_ctx) * physics.kv_bytes_per_tok_fp16
    if physics.qsa_indexer_budget > 0 and physics.qsa_indexer_head_dim > 0:
        idx_blocks = float(context_tokens) / max(1.0, float(physics.qsa_indexer_compress_ratio))
        kv_bytes += physics.num_attn_layers * idx_blocks * physics.qsa_indexer_head_dim * 2.0
    gdn_bytes = float(physics.gdn_state_bytes_per_step_rw)
    swa_bytes = float(physics.swa_fixed_kv_mb) * 1e6 if context_tokens >= physics.swa_window_size else (
        float(physics.swa_fixed_kv_mb) * 1e6 * (context_tokens / max(1, physics.swa_window_size))
    )
    total_bytes_per_tok = weight_bytes_per_tok + kv_bytes + gdn_bytes + swa_bytes + float(physics.ple_bytes_per_tok)
    max_chip_tok_s = (probe.dram_read_bw_gbs * 1e9) / max(1.0, total_bytes_per_tok)
    return {
        "concurrency": b,
        "context_tokens": context_tokens,
        "bytes_per_token": int(total_bytes_per_tok),
        "bw_bound_chip_tok_s": round(max_chip_tok_s, 2),
        "moe_aware": moe_aware,
        "expected_unique_experts": expected_unique_experts,
        "bound_kind": "multi_stream_moe_memory_bandwidth_bound" if moe_aware else "multi_stream_memory_bandwidth_bound",
    }


def prefill_compute_estimate_s(
    physics: ModelPhysics,
    probe: DeviceProbe,
    *,
    prompt_tokens: int,
    cached_prefix_tokens: int = 0,
) -> dict[str, Any] | None:
    """Prefill compute floor estimate INCLUDING both linear matmul AND causal attention FLOPs.

    Supports incremental prefill (`new_tokens = prompt_tokens - cached_prefix_tokens`) attending
    over `prompt_tokens` total context.
    """
    if not probe.q4_prefill_tflops:
        return None
    total_n = float(max(1, prompt_tokens))
    cached = float(max(0, min(cached_prefix_tokens, prompt_tokens - 1)))
    new_n = total_n - cached
    matmul_flops = 2.0 * (physics.non_embed_active_params_b * 1e9) * new_n
    # Causal attention for `new_n` query tokens attending over `cached` + lower-triangular `new_n`:
    # QK^T + AV = 4 * new_n * (cached + new_n/2) * num_heads * head_dim per global attention visit.
    # For QSA sparse attention (qsa_indexer_budget > 0), cap attended keys per query at budget+3
    # and add compressed causal indexer scoring FLOPs.
    attn_pairs = new_n * (cached + 0.5 * new_n)
    if physics.qsa_indexer_budget > 0:
        bcap = float(physics.qsa_indexer_budget + 3)
        # Integral of min(pos, bcap) over pos in [cached, cached + new_n]
        if cached >= bcap:
            sparse_pairs = new_n * bcap
        elif total_n <= bcap:
            sparse_pairs = attn_pairs
        else:
            below = bcap - cached
            above = total_n - bcap
            sparse_pairs = below * (cached + 0.5 * below) + above * bcap
        attn_flops = 4.0 * physics.num_attn_layers * sparse_pairs * physics.num_heads * physics.head_dim
        if physics.qsa_indexer_head_dim > 0 and physics.qsa_indexer_n_heads > 0:
            idx_pairs = attn_pairs / max(1.0, float(physics.qsa_indexer_compress_ratio))
            attn_flops += 2.0 * physics.num_attn_layers * idx_pairs * physics.qsa_indexer_n_heads * physics.qsa_indexer_head_dim
    else:
        attn_flops = 4.0 * physics.num_attn_layers * attn_pairs * physics.num_heads * physics.head_dim
    if physics.num_swa_layers and physics.swa_window_size:
        w = min(total_n, float(physics.swa_window_size))
        attn_flops += 4.0 * physics.num_swa_layers * new_n * w * physics.num_heads * physics.head_dim
    total_flops = matmul_flops + attn_flops
    est_s = total_flops / (probe.q4_prefill_tflops * 1e12)
    return {
        "kind": "arithmetic_estimate_matmul_plus_attention",
        "new_tokens": int(new_n),
        "total_tokens": int(total_n),
        "matmul_gflops": round(matmul_flops / 1e9, 2),
        "attention_gflops": round(attn_flops / 1e9, 2),
        "estimated_compute_floor_s": round(est_s, 4),
    }
