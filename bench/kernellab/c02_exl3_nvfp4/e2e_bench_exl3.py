#!/usr/bin/env python3
"""
End-to-end ExLlamaV3 serving/generation throughput, peak VRAM, and deterministic
token-parity benchmark for Campaign 02.

Compares 4 cache configurations at 16K, 64K, 131K, and 262K prompt lengths:
  1. nvfp4_pr738 : CacheLayer_nvfp4 with EXL3_NVFP4_FUSED=0 (original PR #738 path)
  2. nvfp4_fused : CacheLayer_nvfp4 with EXL3_NVFP4_FUSED=1 (our fused SM120 CUDA + BC_Attention graphs)
  3. quant_q4    : CacheLayer_quant (k_bits=4, v_bits=4)
  4. fp16        : CacheLayer_fp16

Supports two modes:
  --model-dir /path/to/exl3_model  Real ExLlamaV3 Model + Cache prefill + greedy decode benchmark
                                   using a deterministic real-text/real-code corpus prompt (NOT random
                                   token IDs), recording prefill time (s), decode tok/s, peak VRAM,
                                   greedy token match, mean logprob diff, and perplexity delta.
  --synthetic-stack                Multi-layer ExLlamaV3 Cache + Attention dispatch/QSA stack
                                   matching Qwen4-35B-A3B geometry (D=256, n_q=16, n_kv=2, QSA)
                                   with real non-zero KV tokens populated across ALL layers and
                                   symmetric KV-append steps across all 4 cache modes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Any

import torch

PAGE_SIZE = 256


# Deterministic coherent real-text and real-code corpus segments (ASCII-only).
# Assembled with section headers and numeric variation so long prompts reflect real
# natural-language and code token distributions rather than uniform random vocab IDs.
_CORPUS_SECTIONS: tuple[str, ...] = (
    """# Systems Architecture Notes: Paged Key-Value Cache Memory Hierarchy
Modern transformer inference is bounded by HBM memory bandwidth during autoregressive decode.
For each generated token, every full-attention layer reads the entire historical Key and Value
cache for all active sequences in the batch while performing only a small number of multiply-add
operations per byte loaded. Quantizing KV caches from FP16 (16 bits per value) down to NVFP4
(4 bits per value plus one E4M3FN scale byte per 16 elements, or 4.5 bits effective) reduces
the HBM footprint by 3.56x, allowing 256K-token contexts to remain resident on a single GPU.
""",
    """```python
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PagePoolConfig:
    page_size: int = 256
    num_kv_heads: int = 8
    head_dim: int = 128
    max_pages: int = 4096

    @property
    def nvfp4_bytes_per_token(self) -> int:
        token_dim = self.num_kv_heads * self.head_dim
        return 2 * (token_dim // 2 + token_dim // 16)


class BlockAllocator:
    def __init__(self, max_pages: int) -> None:
        self._free: List[int] = list(range(max_pages - 1, -1, -1))
        self._owners: Dict[int, List[int]] = {}

    def allocate(self, seq_id: int, count: int) -> List[int]:
        if len(self._free) < count:
            raise MemoryError(f"Requested {count} pages, only {len(self._free)} available")
        pages = [self._free.pop() for _ in range(count)]
        self._owners.setdefault(seq_id, []).extend(pages)
        return pages

    def release(self, seq_id: int) -> int:
        pages = self._owners.pop(seq_id, [])
        self._free.extend(reversed(pages))
        return len(pages)
```
""",
    """## Online Softmax and Split-K Reduction
Flash-Decoding partitions the KV sequence across multiple thread blocks along the sequence
dimension so that single-batch decoding saturates all streaming multiprocessors on wide GPUs.
Each split maintains a running maximum logit m_i, a rescaled partition sum l_i, and an
unnormalized output vector o_i in FP32. When combining splits, the global maximum M = max_i m_i
is computed first, every split weight w_i = exp2(m_i - M) is applied to both l_i and o_i, and
the final output is normalized by 1 / sum_i (l_i * w_i). Optional attention sinks contribute
exp2(sink_h - M) directly to the denominator without altering the numerator.
""",
    """```python
import math


def online_softmax_merge(
    partials: list[tuple[float, float, list[float]]],
    sink_logit: float | None = None,
) -> list[float]:
    if not partials:
        return []
    m_global = max(m for m, _, _ in partials)
    if sink_logit is not None:
        m_global = max(m_global, sink_logit)
    if not math.isfinite(m_global):
        return [0.0] * len(partials[0][2])
    dim = len(partials[0][2])
    acc = [0.0] * dim
    denom = math.exp(sink_logit - m_global) if sink_logit is not None else 0.0
    for m_i, l_i, o_i in partials:
        if not math.isfinite(m_i):
            continue
        w = math.exp(m_i - m_global)
        denom += l_i * w
        for d in range(dim):
            acc[d] += o_i[d] * w
    inv_l = (1.0 / denom) if denom > 0.0 else 0.0
    return [v * inv_l for v in acc]
```
""",
    """## Sparse Indexer Attention and CUDA Graph Capture
In sparse block-selection architectures such as QSA, a lightweight indexer projects each query
and compares it against mean-pooled block keys covering four tokens per block. The top-K
complete blocks plus the causal tail block form a fixed-width index list padded with negative
one sentinels. Because the workspace geometry and CUDA Graph topology depend only on the
padded width K_pad and batch shape, the entire decode layer (projections, RoPE, cache append,
indexer scoring, top-K, sparse NVFP4 gather, and output projection) can be captured into a
single CUDA Graph and replayed with zero host allocations across decode steps.
""",
    """```python
def select_top_blocks(
    scores: list[float],
    k: int,
    compress_ratio: int,
    query_pos: int,
) -> list[int]:
    num_complete = (query_pos + 1) // compress_ratio
    valid = [(scores[i], -i, i) for i in range(min(len(scores), num_complete))]
    valid.sort(reverse=True)
    chosen = [idx for _, _, idx in valid[:k]]
    tokens: list[int] = []
    for blk in chosen:
        base = blk * compress_ratio
        for offset in range(compress_ratio):
            tok = base + offset
            if tok <= query_pos:
                tokens.append(tok)
    tail_base = num_complete * compress_ratio
    for tok in range(tail_base, query_pos + 1):
        tokens.append(tok)
    return tokens
```
""",
)


def build_real_corpus_prompt_ids(
    tokenizer: Any,
    target_len: int,
    corpus_file: str = "",
) -> tuple[torch.Tensor, str]:
    """
    Build a deterministic coherent real-text/real-code prompt of exact token length `target_len`.
    Returns (prompt_ids [1, target_len] int64, source_description).
    """
    if corpus_file and os.path.isfile(corpus_file):
        with open(corpus_file, "r", encoding="utf-8", errors="ignore") as f:
            base_text = f.read()
        source_desc = f"file:{os.path.basename(corpus_file)}"
    else:
        base_text = ""
        source_desc = "builtin_systems_python_corpus"

    def _encode(text: str) -> list[int]:
        ids = tokenizer.encode(text)
        if isinstance(ids, torch.Tensor):
            return ids.view(-1).tolist()
        if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
            return list(ids[0])
        return list(ids)

    tokens: list[int] = []
    if base_text:
        base_ids = _encode(base_text)
        if not base_ids:
            raise RuntimeError(f"Corpus file {corpus_file} tokenized to 0 tokens")
        part = 0
        while len(tokens) < target_len:
            if part == 0:
                tokens.extend(base_ids)
            else:
                hdr_ids = _encode(f"\n\n--- Document Continuation {part} ---\n\n")
                tokens.extend(hdr_ids)
                tokens.extend(base_ids)
            part += 1
    else:
        # Encode each corpus section once, then assemble with numbered headers for deterministic variation
        sec_ids = [_encode(sec) for sec in _CORPUS_SECTIONS]
        chapter = 1
        while len(tokens) < target_len:
            hdr = _encode(f"\n\n### Chapter {chapter}: Technical Reference Section {chapter}\n")
            tokens.extend(hdr)
            # Rotate section order deterministically per chapter
            for j in range(len(sec_ids)):
                tokens.extend(sec_ids[(j + chapter - 1) % len(sec_ids)])
            chapter += 1

    # Finish with a natural continuation prompt so greedy decode generates meaningful text/code
    tail = _encode("\n\nSummary of the key engineering principles described above:\n1.")
    if target_len > len(tail) + 16:
        prompt_list = tokens[: target_len - len(tail)] + tail
    else:
        prompt_list = tokens[:target_len]
    return torch.tensor([prompt_list], dtype=torch.long), source_desc


def _build_cache(mode: str, model: Any, max_tokens: int) -> Any:
    from exllamav3 import Cache
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_nvfp4, CacheLayer_quant

    if mode in ("nvfp4_pr738", "nvfp4_fused"):
        return Cache(model, max_num_tokens=max_tokens, layer_type=CacheLayer_nvfp4)
    if mode == "quant_q4":
        return Cache(model, max_num_tokens=max_tokens, layer_type=CacheLayer_quant, k_bits=4, v_bits=4)
    if mode == "fp16":
        return Cache(model, max_num_tokens=max_tokens, layer_type=CacheLayer_fp16)
    raise ValueError(f"Unknown cache mode: {mode}")


def _clear_model_bc_attn(model: Any) -> None:
    """Clear all cached BC_Attention instances on a model so cache/mode refs drop cleanly."""
    for mod in model.modules:
        if hasattr(mod, "bc_attn") and isinstance(mod.bc_attn, dict):
            mod.bc_attn.clear()
        for sub in mod:
            if hasattr(sub, "bc_attn") and isinstance(sub.bc_attn, dict):
                sub.bc_attn.clear()


def _warmup_real_model_mode(
    model: Any,
    warmup_ids: torch.Tensor,
    mode: str,
    device: torch.device,
) -> None:
    """
    Run an untimed 8192-token multi-chunk prefill + 2-token decode warmup for one
    cache mode so both IS_SPLIT=False and IS_SPLIT=True Triton/CUDA JIT compilations
    happen completely outside timed measurements.
    Isolated in its own function scope so zero local tensors/caches persist on return.
    """
    os.environ["EXL3_NVFP4_FUSED"] = "0" if mode == "nvfp4_pr738" else "1"
    _clear_model_bc_attn(model)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    warmup_len = int(warmup_ids.shape[1])
    warmup_decode_steps = 2
    warmup_max_tokens = ((warmup_len + warmup_decode_steps + PAGE_SIZE * 2) // PAGE_SIZE) * PAGE_SIZE
    cache = None
    try:
        cache = _build_cache(mode, model, warmup_max_tokens)
        for ly in cache.layers.values():
            ly.alloc(device)
        cache.initialized = True
        num_pages = warmup_max_tokens // PAGE_SIZE
        bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()

        pos = 0
        chunk = 512
        logits = None
        with torch.inference_mode():
            while pos < warmup_len:
                c = min(chunk, warmup_len - pos)
                ids = warmup_ids[:, pos : pos + c].to(device)
                params = {
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "block_table": bt[:, : (pos + c + PAGE_SIZE - 1) // PAGE_SIZE].contiguous(),
                    "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
                    "positions": torch.tensor([pos], dtype=torch.int32),
                    "causal": True,
                    "batch_shape": (1, warmup_max_tokens),
                }
                logits = model.forward(ids, params)
                pos += c

            next_tok = int(logits[:, -1, :].float().argmax(dim=-1).item())
            del logits
            for _ in range(warmup_decode_steps):
                ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                cur_pages = (pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
                params = {
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "block_table": bt[:, :cur_pages].contiguous(),
                    "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
                    "positions": torch.tensor([pos], dtype=torch.int32),
                    "causal": True,
                    "batch_shape": (1, warmup_max_tokens),
                }
                logits = model.forward(ids, params)
                next_tok = int(logits[:, -1, :].float().argmax(dim=-1).item())
                pos += 1
            torch.cuda.synchronize(device)
        print(
            f"[WARMUP {mode:12s}] ok ({warmup_len} prefill + {warmup_decode_steps} decode tokens)",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARMUP {mode:12s}] skipped: {type(exc).__name__}: {exc}", flush=True)
    finally:
        if cache is not None:
            for ly in cache.layers.values():
                ly.free()
            try:
                cache.detach_from_model()
            except Exception:
                pass
            del cache
        _clear_model_bc_attn(model)


def run_real_model_e2e(
    model_dir: str,
    prompt_lens: list[int],
    decode_steps: int,
    modes: list[str],
    device: torch.device,
    corpus_file: str = "",
) -> list[dict[str, Any]]:
    """Run real ExLlamaV3 model prefill + greedy decode benchmark and token/logprob/PPL parity check."""
    from exllamav3 import Config, Model, Tokenizer

    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.load(progressbar=False)
    tokenizer = Tokenizer.from_config(config)

    # Pre-loop untimed JIT/kernel warmup (8192 multi-chunk prefill + 2 decode) once per mode
    # so both IS_SPLIT=False and IS_SPLIT=True Triton kernels compile outside timed runs.
    warmup_ids, _ = build_real_corpus_prompt_ids(tokenizer, 8192, corpus_file=corpus_file)
    for warmup_mode in modes:
        _warmup_real_model_mode(model, warmup_ids, warmup_mode, device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    del warmup_ids
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    def _run_one_mode(
        plen: int,
        max_tokens: int,
        prompt_ids: torch.Tensor,
        prompt_source: str,
        mode: str,
    ) -> tuple[dict[str, Any], list[int] | None, list[float] | None, float | None, float | None]:
        os.environ["EXL3_NVFP4_FUSED"] = "0" if mode == "nvfp4_pr738" else "1"
        # Clear cached BC_Attention instances FIRST so prior mode's cache refs are dropped
        # before flushing VRAM and resetting peak memory stats.
        _clear_model_bc_attn(model)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        live_before_bytes = torch.cuda.memory_allocated(device)
        live_before_gib = live_before_bytes / (1024.0 ** 3)

        rec: dict[str, Any] = {
            "prompt_len": plen,
            "prompt_source": prompt_source,
            "decode_steps": decode_steps,
            "mode": mode,
            "live_before_gib": round(live_before_gib, 3),
        }
        cache = None
        gen_tokens_out: list[int] | None = None
        step_logprobs_out: list[float] | None = None
        prefill_s_out: float | None = None
        tok_s_out: float | None = None
        try:
            cache = _build_cache(mode, model, max_tokens)
            for ly in cache.layers.values():
                ly.alloc(device)
            cache.initialized = True
            torch.cuda.synchronize(device)
            kv_cache_allocated_gib = max(0, torch.cuda.memory_allocated(device) - live_before_bytes) / (1024.0 ** 3)

            num_pages = max_tokens // PAGE_SIZE
            bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()

            # Chunked prefill
            chunk = 512
            pos = 0
            logits = None
            ids = None
            params = None
            t_pre0 = time.perf_counter()
            with torch.inference_mode():
                while pos < plen:
                    c = min(chunk, plen - pos)
                    ids = prompt_ids[:, pos : pos + c].to(device)
                    params = {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "block_table": bt[:, : (pos + c + PAGE_SIZE - 1) // PAGE_SIZE].contiguous(),
                        "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
                        "positions": torch.tensor([pos], dtype=torch.int32),
                        "causal": True,
                        "batch_shape": (1, max_tokens),
                    }
                    logits = model.forward(ids, params)
                    pos += c
                torch.cuda.synchronize(device)
                t_pre1 = time.perf_counter()
                prefill_peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

                # Extract first token from prefill output, then free prefill logits before decode peak measurement
                last_logits = logits[:, -1, :].float()
                lprobs = torch.log_softmax(last_logits, dim=-1)
                next_tok = int(last_logits.argmax(dim=-1).item())
                gen_tokens = [next_tok]
                step_logprobs = [float(lprobs[0, next_tok].item())]
                logits = last_logits = lprobs = ids = params = None
                del logits, last_logits, lprobs, ids, params

                # Reset peak memory stats right after prefill and right before decode loop
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

                # Greedy decode steps + logprob/perplexity tracking
                warmup_steps = min(3, max(1, decode_steps // 4)) if decode_steps >= 2 else 0
                t_dec0 = time.perf_counter()
                for step in range(decode_steps):
                    if step == warmup_steps:
                        torch.cuda.synchronize(device)
                        t_dec0 = time.perf_counter()
                    ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    cur_pages = (pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
                    params = {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "block_table": bt[:, :cur_pages].contiguous(),
                        "cache_seqlens": torch.tensor([pos], dtype=torch.int32),
                        "positions": torch.tensor([pos], dtype=torch.int32),
                        "causal": True,
                        "batch_shape": (1, max_tokens),
                    }
                    logits = model.forward(ids, params)
                    last_logits = logits[:, -1, :].float()
                    lprobs = torch.log_softmax(last_logits, dim=-1)
                    next_tok = int(last_logits.argmax(dim=-1).item())
                    gen_tokens.append(next_tok)
                    step_logprobs.append(float(lprobs[0, next_tok].item()))
                    pos += 1
                torch.cuda.synchronize(device)
                t_dec1 = time.perf_counter()
                decode_peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

            prefill_s = max(1e-9, t_pre1 - t_pre0)
            timed_steps = max(1, decode_steps - warmup_steps)
            dec_s = max(1e-9, t_dec1 - t_dec0)
            tok_s = timed_steps / dec_s
            ms_per_tok = (dec_s * 1000.0) / timed_steps
            peak_gib = max(prefill_peak_gib, decode_peak_gib)
            mean_nll = -sum(step_logprobs) / max(1, len(step_logprobs))
            rec.update(
                {
                    "status": "ok",
                    "prefill_s": round(prefill_s, 3),
                    "prefill_tok_s": round(plen / prefill_s, 1),
                    "decode_tok_s": round(tok_s, 2),
                    "decode_ms_per_tok": round(ms_per_tok, 2),
                    "peak_vram_gib": round(peak_gib, 3),
                    "prefill_peak_vram_gib": round(prefill_peak_gib, 3),
                    "decode_peak_vram_gib": round(decode_peak_gib, 3),
                    "kv_cache_allocated_gib": round(kv_cache_allocated_gib, 3),
                    "mean_nll": round(mean_nll, 6),
                    "ppl": round(math.exp(min(mean_nll, 20.0)), 6),
                    "tokens": gen_tokens,
                    "step_logprobs": [round(x, 6) for x in step_logprobs],
                }
            )
            gen_tokens_out = gen_tokens
            step_logprobs_out = step_logprobs
            prefill_s_out = prefill_s
            tok_s_out = tok_s
        except torch.cuda.OutOfMemoryError:
            rec["status"] = "oom"
        except Exception as exc:
            rec["status"] = f"error: {type(exc).__name__}: {exc}"
        finally:
            if cache is not None:
                for ly in cache.layers.values():
                    ly.free()
                try:
                    cache.detach_from_model()
                except Exception:
                    pass
                del cache
            _clear_model_bc_attn(model)

        return rec, gen_tokens_out, step_logprobs_out, prefill_s_out, tok_s_out

    records: list[dict[str, Any]] = []
    for plen in prompt_lens:
        max_tokens = ((plen + decode_steps + PAGE_SIZE * 2) // PAGE_SIZE) * PAGE_SIZE
        prompt_ids, prompt_source = build_real_corpus_prompt_ids(tokenizer, plen, corpus_file=corpus_file)

        tokens_by_mode: dict[str, list[int]] = {}
        logprobs_by_mode: dict[str, list[float]] = {}
        prefill_by_mode: dict[str, float] = {}
        decode_by_mode: dict[str, float] = {}

        for mode in modes:
            rec, gen_tokens, step_logprobs, prefill_s, tok_s = _run_one_mode(
                plen, max_tokens, prompt_ids, prompt_source, mode
            )
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            if gen_tokens is not None and step_logprobs is not None and prefill_s is not None and tok_s is not None:
                tokens_by_mode[mode] = gen_tokens
                logprobs_by_mode[mode] = step_logprobs
                prefill_by_mode[mode] = prefill_s
                decode_by_mode[mode] = tok_s
            records.append(rec)
            print(
                f"[REAL plen={plen:6d} {mode:12s}] status={rec.get('status')} "
                f"prefill={rec.get('prefill_s')}s ({rec.get('prefill_tok_s')} tok/s) "
                f"decode={rec.get('decode_tok_s')} tok/s ({rec.get('decode_ms_per_tok')} ms/tok) "
                f"vram={rec.get('peak_vram_gib')}GiB (dec={rec.get('decode_peak_vram_gib')}GiB "
                f"kv={rec.get('kv_cache_allocated_gib')}GiB base={rec.get('live_before_gib')}GiB) "
                f"ppl={rec.get('ppl')}",
                flush=True,
            )

        # Deterministic token-parity, logprob/PPL delta, and prefill/decode ratios: nvfp4_fused vs nvfp4_pr738
        if "nvfp4_pr738" in tokens_by_mode and "nvfp4_fused" in tokens_by_mode:
            t_ref = tokens_by_mode["nvfp4_pr738"]
            t_got = tokens_by_mode["nvfp4_fused"]
            lp_ref = logprobs_by_mode["nvfp4_pr738"]
            lp_got = logprobs_by_mode["nvfp4_fused"]
            matches = sum(a == b for a, b in zip(t_ref, t_got))
            pct = 100.0 * matches / max(1, len(t_ref))
            lp_diffs = [abs(a - b) for a, b in zip(lp_ref, lp_got)]
            max_lp_diff = max(lp_diffs) if lp_diffs else 0.0
            mean_lp_diff = sum(lp_diffs) / max(1, len(lp_diffs))
            ppl_ref = math.exp(min(-sum(lp_ref) / max(1, len(lp_ref)), 20.0))
            ppl_got = math.exp(min(-sum(lp_got) / max(1, len(lp_got)), 20.0))
            ppl_delta = abs(ppl_got - ppl_ref)
            pre_ratio = prefill_by_mode["nvfp4_pr738"] / max(1e-9, prefill_by_mode["nvfp4_fused"])
            dec_ratio = decode_by_mode["nvfp4_fused"] / max(1e-9, decode_by_mode["nvfp4_pr738"])
            for r in records:
                if r.get("prompt_len") == plen and r.get("mode") == "nvfp4_fused":
                    r["parity_vs_pr738"] = {
                        "token_matches": matches,
                        "total_tokens": len(t_ref),
                        "token_match_pct": round(pct, 2),
                        "max_abs_logprob_diff": round(max_lp_diff, 6),
                        "mean_abs_logprob_diff": round(mean_lp_diff, 6),
                        "ppl_ref_pr738": round(ppl_ref, 6),
                        "ppl_fused": round(ppl_got, 6),
                        "abs_ppl_delta": round(ppl_delta, 6),
                        "prefill_speedup_vs_pr738": round(pre_ratio, 3),
                        "decode_speedup_vs_pr738": round(dec_ratio, 3),
                    }
            print(
                f"[PARITY plen={plen}] nvfp4_fused vs nvfp4_pr738: {matches}/{len(t_ref)} ({pct:.1f}%) "
                f"| prefill={pre_ratio:.2f}x | decode={dec_ratio:.2f}x "
                f"| max_lp_diff={max_lp_diff:.6f} | mean_lp_diff={mean_lp_diff:.6f} | ppl_delta={ppl_delta:.6f}",
                flush=True,
            )

    return records


def _populate_all_layers_nonzero(
    layers: list[Any],
    plen: int,
    bt: torch.Tensor,
    n_kvh: int,
    hd: int,
    device: torch.device,
) -> None:
    """
    Populate ALL layers across the full [0, plen) context with deterministic real non-zero KV data.
    Layer 0 is quantized/populated in 2048-token chunks, then layers 1..N-1 receive distinct
    per-layer circular page shifts of layer 0's tensors so every layer and every page holds real
    non-zero data identically across nvfp4_pr738 and nvfp4_fused.
    """
    chunk = 2048
    g = torch.Generator(device="cpu").manual_seed(7770)
    k_tmpl = (torch.randn((1, chunk, n_kvh, hd), generator=g) * 0.5).half().to(device)
    v_tmpl = (torch.randn((1, chunk, n_kvh, hd), generator=g) * 0.5).half().to(device)

    pos = 0
    step_idx = 0
    while pos < plen:
        c = min(chunk, plen - pos)
        sl_t = torch.tensor([pos], dtype=torch.int32, device=device)
        # Deterministic per-chunk phase shift along head_dim so chunks are not identical
        shift = (step_idx * 17) % hd
        kc = torch.roll(k_tmpl[:, :c], shifts=shift, dims=-1).contiguous()
        vc = torch.roll(v_tmpl[:, :c], shifts=(shift * 3) % hd, dims=-1).contiguous()
        layers[0].update_kv_direct(sl_t, bt, kc, vc, c)
        pos += c
        step_idx += 1
    del k_tmpl, v_tmpl

    # Copy layer 0 tensors into layers 1..N-1 with deterministic per-layer page roll over valid pages.
    # Two-slice copy matches torch.roll(src[:valid_pages], shifts=page_shift, dims=0) with zero temp alloc.
    valid_pages = (plen + PAGE_SIZE - 1) // PAGE_SIZE
    src_tensors = layers[0].get_tensors()
    for lid in range(1, len(layers)):
        dst_tensors = layers[lid].get_tensors()
        page_shift = (lid * 7) % max(1, valid_pages)
        for src_t, dst_t in zip(src_tensors, dst_tensors):
            if page_shift > 0 and valid_pages > 1:
                dst_t[:page_shift].copy_(src_t[valid_pages - page_shift : valid_pages])
                dst_t[page_shift:valid_pages].copy_(src_t[: valid_pages - page_shift])
            else:
                dst_t[:valid_pages].copy_(src_t[:valid_pages])


def run_synthetic_stack_e2e(
    num_layers: int,
    prompt_lens: list[int],
    decode_steps: int,
    modes: list[str],
    qsa_mode: bool,
    device: torch.device,
) -> list[dict[str, Any]]:
    """
    Multi-layer ExLlamaV3 Cache + Attention stack benchmark (Qwen4-35B-A3B full-attention geometry:
    D=256, n_q_heads=16, n_kv_heads=2, optional QSA topk=512 cr=4).
    Populates ALL layers with real non-zero KV tokens, runs symmetric KV-append + attend across
    all 4 cache modes (including fp16 QSA), and verifies max abs diff across all layers.
    """
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_nvfp4, CacheLayer_quant
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn import attn_dispatch
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
    from exllamav3.util.tensor import g_tensor_cache

    n_qh, n_kvh, hd = 16, 2, 256
    sm_scale = 1.0 / math.sqrt(hd)
    attn_ns = SimpleNamespace(num_q_heads=n_qh, num_kv_heads=n_kvh, head_dim=hd, sm_scale=sm_scale)
    k_pad, k_valid = 2080, 2048

    def _run_mode(
        plen: int,
        max_tokens: int,
        num_pages: int,
        mode: str,
        ref_outs_cpu: list[torch.Tensor] | None,
    ) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
        """Isolated per-mode runner so all layer tensors, kp/vp, and qk/sk/qv/sv drop on return."""
        os.environ["EXL3_NVFP4_FUSED"] = "0" if mode == "nvfp4_pr738" else "1"
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        live_before_bytes = torch.cuda.memory_allocated(device)
        live_before_gib = live_before_bytes / (1024.0 ** 3)

        rec: dict[str, Any] = {
            "prompt_len": plen,
            "decode_steps": decode_steps,
            "num_layers": num_layers,
            "qsa": qsa_mode,
            "mode": mode,
            "live_before_gib": round(live_before_gib, 3),
        }
        layers: list[Any] = []
        dcaches: list[dict[str, Any]] = []
        mode_ref_outs_cpu: list[torch.Tensor] | None = None
        try:
            bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
            for lid in range(num_layers):
                if mode in ("nvfp4_pr738", "nvfp4_fused"):
                    ly = CacheLayer_nvfp4(None, attn_ns, lid, max_tokens)
                elif mode == "quant_q4":
                    ly = CacheLayer_quant(None, attn_ns, lid, max_tokens, k_bits=4, v_bits=4)
                else:
                    ly = CacheLayer_fp16(None, attn_ns, lid, max_tokens)
                ly.alloc(device)
                layers.append(ly)
            torch.cuda.synchronize(device)
            kv_cache_allocated_gib = max(0, torch.cuda.memory_allocated(device) - live_before_bytes) / (1024.0 ** 3)

            # Populate ALL layers across full [0, plen) with real non-zero KV tokens
            _populate_all_layers_nonzero(layers, plen, bt, n_kvh, hd, device)
            torch.cuda.synchronize(device)
            setup_peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

            g = torch.Generator(device="cpu").manual_seed(777)
            q = (torch.randn((1, 1, n_qh, hd), generator=g) * 0.5).half().to(device)
            kn = (torch.randn((1, 1, n_kvh, hd), generator=g) * 0.5).half().to(device)
            vn = (torch.randn((1, 1, n_kvh, hd), generator=g) * 0.5).half().to(device)
            indices = torch.full((1, k_pad), -1, dtype=torch.int32, device=device)
            indices[0, :k_valid] = torch.linspace(0, plen - 1, k_valid, device=device).int()

            dcaches = [{} for _ in range(num_layers)]
            warmup = 2 if decode_steps > 2 else max(0, decode_steps - 1)
            t0 = time.perf_counter()
            final_step_outs: list[torch.Tensor] = [torch.empty(0) for _ in range(num_layers)]

            # Reset peak stats right before decode loop to isolate decode peak VRAM
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                for step in range(decode_steps):
                    if step == warmup:
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                    pos = plen + step
                    sl_t = torch.tensor([pos], dtype=torch.int32, device=device)
                    for lid, ly in enumerate(layers):
                        if qsa_mode and pos >= 2048:
                            # Symmetric KV append across ALL 4 modes (including fp16!)
                            ly.update_kv_direct(sl_t, bt, kn, vn, 1)
                            if mode == "nvfp4_fused":
                                sp = ext.nvfp4_attn_choose_splits(1, 1, n_qh, n_kvh, hd, k_pad, device.index)
                                _, po_n, ml_n = ext.nvfp4_attn_workspace_sizes(1, 1, n_qh, n_kvh, hd, sp)
                                po = g_tensor_cache.get_bucketed(device, po_n, torch.float32, "nvfp4_qsa_po")
                                ml = g_tensor_cache.get_bucketed(device, ml_n, torch.float32, "nvfp4_qsa_ml")
                                out_l = ext.nvfp4_qsa_sparse_attn(
                                    q.view(1, n_qh, hd), ly.qk, ly.sk, ly.qv, ly.sv,
                                    bt, indices, 1, 1, sm_scale, None, po, ml, sp,
                                )
                                po = ml = None
                                del po, ml
                            elif mode == "nvfp4_pr738":
                                kp, vp = ly.get_kv(sl_t + 1, bt)
                                out_l = qsa_sparse_attend_rows(
                                    q.view(1, n_qh, hd), kp.view(-1, n_kvh, hd), vp.view(-1, n_kvh, hd),
                                    indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                                )
                                kp = vp = None
                                del kp, vp
                            elif mode == "quant_q4":
                                qk, sk, qv, sv, kb, vb = ly.get_qkv()
                                out_l = qsa_sparse_attend_rows(
                                    q.view(1, n_qh, hd), qk, qv, indices, sm_scale,
                                    block_table=bt, page_size=PAGE_SIZE, qc=(sk, sv, kb, vb), n_kv_heads=n_kvh,
                                )
                                qk = sk = qv = sv = kb = vb = None
                                del qk, sk, qv, sv, kb, vb
                            else:
                                out_l = qsa_sparse_attend_rows(
                                    q.view(1, n_qh, hd), ly.k.view(-1, n_kvh, hd), ly.v.view(-1, n_kvh, hd),
                                    indices, sm_scale, block_table=bt, page_size=PAGE_SIZE,
                                )
                        else:
                            out_l = attn_dispatch(
                                q, kn, vn, cache=ly, block_table=bt, cache_seqlens=sl_t,
                                causal=True, sm_scale=sm_scale, dispatch_cache=dcaches[lid],
                            )
                        if step == decode_steps - 1:
                            final_step_outs[lid] = out_l.clone()
                        out_l = None
                        del out_l
                    sl_t = None
                    del sl_t
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                decode_peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

            timed = max(1, decode_steps - warmup)
            sec = max(1e-9, t1 - t0)
            peak_gib = max(setup_peak_gib, decode_peak_gib)
            outs_cpu = [o.detach().float().cpu() for o in final_step_outs]
            out_abs_max = max(float(o.abs().max().item()) for o in outs_cpu)
            assert out_abs_max > 0.0, f"All-zero output detected in synthetic stack ({mode})"
            rec.update(
                {
                    "status": "ok",
                    "decode_tok_s": round(timed / sec, 2),
                    "decode_ms_per_tok": round((sec * 1000.0) / timed, 2),
                    "peak_vram_gib": round(peak_gib, 3),
                    "decode_peak_vram_gib": round(decode_peak_gib, 3),
                    "kv_cache_allocated_gib": round(kv_cache_allocated_gib, 3),
                    "out_abs_max_all_layers": round(out_abs_max, 6),
                }
            )
            if mode == "nvfp4_pr738":
                mode_ref_outs_cpu = outs_cpu
            elif mode == "nvfp4_fused" and ref_outs_cpu is not None:
                per_layer_diffs = [
                    float((got - ref).abs().max().item())
                    for got, ref in zip(outs_cpu, ref_outs_cpu)
                ]
                rec["parity_max_abs_vs_pr738"] = round(max(per_layer_diffs), 6)
                rec["parity_per_layer_max_abs"] = [round(d, 6) for d in per_layer_diffs]
        except torch.cuda.OutOfMemoryError:
            rec["status"] = "oom"
        finally:
            for ly in layers:
                ly.free()
            layers.clear()
            for dc in dcaches:
                dc.clear()
            dcaches.clear()

        return rec, mode_ref_outs_cpu

    records: list[dict[str, Any]] = []
    for plen in prompt_lens:
        max_tokens = ((plen + decode_steps + PAGE_SIZE) // PAGE_SIZE) * PAGE_SIZE
        num_pages = max_tokens // PAGE_SIZE

        ref_outs_by_layer_cpu: list[torch.Tensor] | None = None
        for mode in modes:
            rec, maybe_ref_cpu = _run_mode(plen, max_tokens, num_pages, mode, ref_outs_by_layer_cpu)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            if maybe_ref_cpu is not None:
                ref_outs_by_layer_cpu = maybe_ref_cpu
            records.append(rec)
            print(f"[plen={plen:6d} {mode:12s}] {rec}", flush=True)

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Campaign 02 E2E ExLlamaV3 throughput & VRAM benchmark")
    parser.add_argument("--exl3-dir", default="/tmp/kernellab-c02-exl3")
    parser.add_argument("--model-dir", default="", help="Path to local EXL3 model weights (runs real model generation)")
    parser.add_argument("--corpus-file", default="", help="Optional text/code file for deterministic real-model prompt")
    parser.add_argument("--synthetic-stack", action="store_true", help="Run multi-layer synthetic ExLlamaV3 cache stack")
    parser.add_argument("--num-layers", type=int, default=10, help="Full-attention layers in synthetic stack (Qwen4-35B-A3B has 10)")
    parser.add_argument("--qsa", action="store_true", help="Use QSA sparse path in synthetic stack")
    parser.add_argument("--prompt-lens", default="16384,65536,131072,262144")
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--modes", default="nvfp4_pr738,nvfp4_fused,quant_q4,fp16")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if os.path.isdir(args.exl3_dir) and args.exl3_dir not in sys.path:
        sys.path.insert(0, args.exl3_dir)

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required to run E2E benchmark.", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    prompt_lens = [int(x.strip()) for x in args.prompt_lens.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.model_dir:
        records = run_real_model_e2e(
            args.model_dir, prompt_lens, args.decode_steps, modes, device, corpus_file=args.corpus_file
        )
    else:
        records = run_synthetic_stack_e2e(args.num_layers, prompt_lens, args.decode_steps, modes, args.qsa, device)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "model_dir": args.model_dir or "synthetic_stack",
                    "records": records,
                },
                f,
                indent=2,
            )
        print(f"Saved E2E results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
