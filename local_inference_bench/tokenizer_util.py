"""Portable, MLX-free, Transformers-free client-side tokenizer & N-th token locator.

Runtime dependency: stdlib + `tokenizers` (Hugging Face Rust wheel, zero MLX, zero PyTorch,
zero `transformers`). Expected prompt token counts come from pre-computed tables in the
locked workload pack (`expected_prompt_tokens[template_sha256]`).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

from . import sha256_file


class TokenCounter(Protocol):
    name: str
    template_sha256: str | None
    tokenizer_file_sha256: str | None

    def encode(self, text: str) -> list[int]: ...
    def count(self, text: str) -> int: ...


class WhitespaceRegexTokenizer:
    """Deterministic stdlib-only fallback tokenizer for offline unit tests."""

    def __init__(self) -> None:
        self.name = "stdlib_regex_fallback"
        self.template_sha256 = None
        self.tokenizer_file_sha256 = None
        self._pat = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for m in self._pat.findall(text):
            h = int.from_bytes(hashlib.blake2b(m.encode("utf-8"), digest_size=4).digest(), "little")
            out.append(h % 200000)
        return out

    def count(self, text: str) -> int:
        return len(self.encode(text))


class FastTokenizersWrapper:
    """Lightweight `tokenizers.Tokenizer` wrapper (no `transformers`, no `mlx`, no `torch`)."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir.resolve()
        self.template_sha256: str | None = None
        self.tokenizer_file_sha256: str | None = None

        tcfg = self.model_dir / "tokenizer_config.json"
        if tcfg.is_file():
            try:
                raw = json.loads(tcfg.read_text(encoding="utf-8"))
                tpl = raw.get("chat_template")
                if isinstance(tpl, str) and tpl:
                    self.template_sha256 = hashlib.sha256(tpl.encode("utf-8")).hexdigest()
            except Exception:
                pass
        chat_jinja = self.model_dir / "chat_template.jinja"
        if self.template_sha256 is None and chat_jinja.is_file():
            self.template_sha256 = hashlib.sha256(chat_jinja.read_bytes()).hexdigest()

        tok_json = self.model_dir / "tokenizer.json"
        if not tok_json.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {self.model_dir}")
        self.tokenizer_file_sha256 = sha256_file(tok_json)

        try:
            from tokenizers import Tokenizer  # type: ignore

            self._tok = Tokenizer.from_file(str(tok_json))
            self.name = "tokenizers:Tokenizer"
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {tok_json} via `tokenizers` (local-inference-bench uses `tokenizers` only; zero mlx/transformers): {e}"
            ) from e

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def count(self, text: str) -> int:
        return len(self.encode(text))


def load_tokenizer(model_dir: Path | str | None, *, allow_fallback: bool = False) -> TokenCounter:
    if model_dir is None:
        if allow_fallback:
            return WhitespaceRegexTokenizer()
        raise ValueError("model_dir is required to load tokenizer.json")
    try:
        return FastTokenizersWrapper(Path(model_dir))
    except Exception:
        if allow_fallback:
            return WhitespaceRegexTokenizer()
        raise


def lookup_expected_prompt_tokens(
    pack: dict[str, Any],
    template_sha256: str | None,
    request_key: str,
    *,
    nothink: bool = False,
) -> int | None:
    """Look up pre-computed expected prompt token count from the pack (zero runtime template engine)."""
    if not template_sha256:
        return None
    table = pack.get("expected_prompt_tokens")
    if not isinstance(table, dict):
        return None
    key = f"{template_sha256}:nothink" if nothink else template_sha256
    bucket = table.get(key) or table.get(template_sha256)
    if not isinstance(bucket, dict):
        return None
    val = bucket.get(request_key)
    return int(val) if isinstance(val, int) else None


def analyze_chunk_stream(
    chunks: list[dict[str, Any]],
    tokenizer: TokenCounter,
    target_tokens: int,
) -> dict[str, Any]:
    """Locate exact client-measured arrival time of the N-th token & burst cadence."""
    if not chunks:
        return {
            "client_total_tokens": 0,
            "client_retokenized_ids": [],
            "target_tokens": target_tokens,
            "valid_fixed_work": False,
            "invalid_reason": "empty_output",
            "t_first_s": None,
            "t_nth_s": None,
            "t_last_s": None,
            "chunk_count": 0,
            "chunks_to_nth": 0,
            "tokens_per_chunk": [],
            "inter_chunk_gaps_ms": [],
        }

    full_text = "".join(c["text"] for c in chunks)
    full_ids = tokenizer.encode(full_text)
    total_tokens = len(full_ids)
    t_first = float(chunks[0]["t_rel_s"])
    t_last = float(chunks[-1]["t_rel_s"])

    cum_parts: list[str] = []
    prev_count = 0
    tokens_per_chunk: list[int] = []
    t_nth: float | None = None
    nth_idx: int | None = None

    for idx, ch in enumerate(chunks):
        cum_parts.append(ch["text"])
        cum_count = tokenizer.count("".join(cum_parts))
        tokens_per_chunk.append(max(0, cum_count - prev_count))
        if t_nth is None and cum_count >= target_tokens:
            t_nth = float(ch["t_rel_s"])
            nth_idx = idx
        prev_count = cum_count

    end_idx = (nth_idx + 1) if nth_idx is not None else len(chunks)
    gaps_ms = [
        round((float(chunks[i]["t_rel_s"]) - float(chunks[i - 1]["t_rel_s"])) * 1000.0, 3)
        for i in range(1, end_idx)
    ]
    valid = total_tokens >= target_tokens and t_nth is not None
    return {
        "client_total_tokens": total_tokens,
        "client_retokenized_ids": full_ids,
        "target_tokens": target_tokens,
        "valid_fixed_work": valid,
        "invalid_reason": None if valid else f"early_stop:{total_tokens}<{target_tokens}",
        "t_first_s": round(t_first, 6),
        "t_nth_s": round(t_nth, 6) if t_nth is not None else None,
        "t_last_s": round(t_last, 6),
        "chunk_count": len(chunks),
        "chunks_to_nth": end_idx,
        "tokens_per_chunk": tokens_per_chunk[:end_idx],
        "inter_chunk_gaps_ms": gaps_ms,
    }
