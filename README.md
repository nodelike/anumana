# Anumana

Open local-AI inference lab and workbench by [Nodelike](https://nodelike.com). We measure frontier open models on real consumer Macs, phones, and single GPUs, track quantization and long-context cliffs, build sanitizer-verified GPU kernels, and send fixes back upstream to `NVIDIA/hyperflare-inference`, `vLLM`, `SGLang`, `FlashInfer`, `llama.cpp`, `mlx-lm`, `oMLX`, and `ExLlamaV3`.

- **Research & Reports:** [nodelike.com/research](https://nodelike.com/research)
- **Upstream PR Ledger:** [nodelike.com/upstream](https://nodelike.com/upstream)
- **Brand & Visual System:** [nodelike.com/brand](https://nodelike.com/brand)
- **QuantCliff-128K Harness:** [github.com/nodelike/QuantCliff-128K](https://github.com/nodelike/QuantCliff-128K)
- **QuantCliff-128K Dataset (CC-BY-4.0):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K)

## Published Research

Full write-ups, interactive charts, and citations live at [nodelike.com/research](https://nodelike.com/research).

| # | Report | Scope | Links |
| :--- | :--- | :--- | :--- |
| 03 | **Native SM120 Block-Scaled Fused MoE + Multi-LoRA Kernels on Blackwell** | `sm_120a` CuTeDSL grouped-GEMM + fused LoRA B (`nvfp4`, `mxfp4`, `mxfp8`, `fp8`, `bf16`) inside SM120's `99 KB` SMEM cap | [Read on nodelike.com](https://nodelike.com/research/03-anumana-sm120-moe-lora) · [SGLang PR #57650](https://github.com/sgl-project/sglang/pull/57650) |
| 02 | **Autonomous GPU Kernels Across Blackwell and Ada** | Closed-loop 5-gate verifier + production E4M3FN `nvfp4` paged decode, sparse QSA, and GDN kernels on Blackwell `sm_120` & Ada L4 `sm_89` | [Read on nodelike.com](https://nodelike.com/research/02-anumana-kernellab-sm120) · [Verifier](bench/kernellab/) · [Campaign 01 JSON](results/kernellab/campaign_01_summary.json) · [Campaign 02 Logs](results/kernellab/c02_exl3_nvfp4/) |
| 01 | **The Qwen4-35B-A3B Quantization Cliff** | 6-point BPW curve (`16-bit` to `2.1-bit`) + isolated `128K` KV-cache sweep (`0` infra errors) | [Read on nodelike.com](https://nodelike.com/research/01-qwen4-quantcliff-curve) · [Markdown mirror](reports/01-qwen4-quantcliff-curve.md) |

## Native SM120 MoE + Multi-LoRA Kernels (Report No. 3)

Native Blackwell `sm_120a` CuTeDSL grouped-GEMM kernels that fuse LoRA `B` directly into the FP32 Tensor Core accumulator inside workstation Blackwell's `99 KB` (`101,376 B`) per-CTA dynamic shared-memory cap (`sgl-project/sglang#57650`). Full write-up at [nodelike.com/research/03-anumana-sm120-moe-lora](https://nodelike.com/research/03-anumana-sm120-moe-lora).

- **Live Multi-LoRA Serving (`nvidia/Qwen3-30B-A3B-NVFP4`, `B=32`):** Hits **`5,591.0 tok/s`** with 1 rank-16 adapter (**`1.39x`** vs Marlin `4,010.5 tok/s`) and **`5,465.5 tok/s`** with 8 concurrent adapters (**`1.60x`** vs Marlin `3,423.1 tok/s`, cutting ITL p50 from `9.42 ms` to `5.82 ms`). Both exceed stock `enable_lora=False` FlashInfer/TRT-LLM decode (`4,931.0 tok/s`, `+10.8%` at 8 adapters) because the underlying SM120 CuTeDSL base path already runs at `5,417.3 tok/s` (`+9.9%`).
- **448 L2-Flushed Microbenchmarks (`4` Formats x `4` MoE Architectures):** Across `nvfp4`, `mxfp4`, `mxfp8`, and `fp8` (`T=1..8192`, `r=8..64`), fused block-scaled kernels beat unfused CuTeDSL with **`0/336` regressions** (up to **`2.14x`**), beat Marlin by up to **`7.73x`** (**`1,407.01 TFLOP/s`** fused NVFP4, **`1,529.9 GB/s`** base FP8), and hold strictly lower `rel_l2` than Marlin on all **`336/336`** block-scaled rows.
- **Zero Spill & Full Verification:** **`0 B`** local register spill (`STACK:0`, `LOCAL:0`, `LocalLD=0`, `LocalST=0`) across all `15` compiled `sm_120a` cubins (`37` to `162` regs/thread, `36,864` to `97,280 B` SMEM), `24/24` smoke tests, **`0` device errors** across all 4 `compute-sanitizer` tools, and **`298/298`** pytest checks.

## Anumana-KernelLab (Report No. 2)

Two-phase GPU kernel research across Blackwell `sm_120` (NVIDIA RTX PRO 6000 `96GB GDDR7`, `1,454.34 GB/s` measured roofline) and Ada Lovelace `sm_89` (NVIDIA L4 `24GB`). Full write-up at [nodelike.com/research/02-anumana-kernellab-sm120](https://nodelike.com/research/02-anumana-kernellab-sm120).

- **Immutable 5-Gate Verifier:** [`bench/kernellab/`](bench/kernellab/) (`python3 -m bench.kernellab`) enforces AST contract checks, FP32/FP64 oracle fuzzing, 4-tool `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`), `256 MiB` L2-flush cold benchmarking with blind held-out shapes, and `ptxas`/`ncu` zero-spill and roofline telemetry.
- **Phase 2 Two-Arch Production E4M3FN NVFP4 (`c02_exl3_nvfp4`):** On Blackwell `sm_120`, reaches **`1,415.3 GB/s`** cold and **`1,469.4 GB/s`** CUDA Graph (`0/90` spills, `0/4` sanitizer errors), beating unfused NVFP4 Triton by **`7.04x`** (`0/30` regressions) and matching NVIDIA FlashInfer `0.7.7` XQA NVFP4 (**`1.01x`** HBM Graph parity). On Ada L4 `sm_89` (where FlashInfer XQA NVFP4 cannot run), replacing a stack-LUT spill collapse with one PTX `prmt.b32` register permute lifted dense decode from **`0.69x` to `6.08x`** (`238.1 GB/s` peak) and sparse QSA decode to **`71.07x`** (up to **`183.87x`**). Accelerates real `Qwen3-8B` `262K` decode to **`73.64 tok/s`** (`4.93x` vs unfused Triton `14.94 tok/s`, `2.30x` vs FP16) at **`13.876 GiB`** decode peak VRAM (`-65.1%` vs FP16 `39.801 GiB`).
- **Phase 1 `kv4_paged_decode_sm120` & `gdn_recurrent_sm120`:** `kv4` reaches **`1,258.29 GB/s`** (`86.52%` roofline), beats FlashInfer FP8 E4M3 by **`1.27x` to `1.78x`** at `131K` context, and expands live 96 GB vLLM KV capacity to **`6.91M` tokens** (`3.11x` BF16, `1.66x` FP8) with **`21/24` vs `21/24`** (`0` regressions) on `QuantCliff-128K`. `gdn` hits **`1,310.72 GB/s`** (`90.12%` roofline) and **`1.15x` to `1.22x`** cold-L2 speedup vs `fla 0.6.1`. Across `55` Phase 1 candidates, 4-tool `compute-sanitizer` caught **`5` of `44`** fuzz-passing kernels (`11.4%`).
- **Raw Artifacts:** [`campaign_01_summary.json`](results/kernellab/campaign_01_summary.json) · [`step4_e2e_qwen4_sm120.json`](results/kernellab/step4_e2e_qwen4_sm120.json) · [`kv4` archive](results/kernellab/kv4_paged_decode_sm120/archive.jsonl) · [`gdn` archive](results/kernellab/gdn_recurrent_sm120/archive.jsonl) · [`c02_exl3_nvfp4` two-arch logs](results/kernellab/c02_exl3_nvfp4/)

## Upstream Contributions

Verified upstream ledger (synced `2026-12-22`) at [nodelike.com/upstream](https://nodelike.com/upstream).

### Merged Tier-1 PRs (8)

| Engine | PR | Contribution | Verification |
| :--- | :--- | :--- | :--- |
| `Hyperflare` | [`NVIDIA/hyperflare-inference#1000`](https://github.com/NVIDIA/hyperflare-inference/pull/1000) | `GemmaCall`: handle JSON Schema unions and nullable wrappers | Bounded recursive walker; `9/9` `gemma_call` + `140/140` output tests on Linux aarch64 |
| `Hyperflare` | [`NVIDIA/hyperflare-inference#999`](https://github.com/NVIDIA/hyperflare-inference/pull/999) | Server: sanitize non-finite generation logprobs to `-9999.0` | Prevents OpenAI SDK JSON parse crashes across Chat, Completions, and Responses |
| `vLLM` | [`vllm-project/vllm#73244`](https://github.com/vllm-project/vllm/pull/73244) | Defer `TritonExperts` activation quant under DP without EP (FP8/INT8 MoE + LoRA startup crash) | `5` regression tests fail on base, all pass on fix |
| `llama.cpp` | [`ggml-org/llama.cpp#34254`](https://github.com/ggml-org/llama.cpp/pull/34254) | DFlash: load and apply optional attention biases | Loads `123/123` tensors (was `91`); `1.29x` decode on M5 Metal, exact greedy match |
| `oMLX` | [`jundot/omlx#6479`](https://github.com/jundot/omlx/pull/6479) | Tool calling: keep quoted `<function=` and `<tool_call>` tags as text (supersedes `#6236`) | Credited co-author merge; fixes `#6233` and drifted Qwen4 calls |
| `ExLlamaV3` | [`turboderp-org/exllamav3#739`](https://github.com/turboderp-org/exllamav3/pull/739) | CPU MoE: shut down and skip idle component workers on unload/load | `14` new nogpu tests fail on dev, all pass on fix; `39` passed across four test files |
| `ExLlamaV3` | [`turboderp-org/exllamav3#722`](https://github.com/turboderp-org/exllamav3/pull/722) | `NanbeigeForCausalLM` looped transformer and looped DFlash2 support | `3.19x` decode at c1 (`16.89` to `53.95 tok/s`); `768/768` greedy-exact at c3 on L4 |
| `ExLlamaV3` | [`turboderp-org/exllamav3#713`](https://github.com/turboderp-org/exllamav3/pull/713) | DFlash2 speculative decoding on looped targets (Inkling 2 Mini) + `selector_softcap_mode` | `1.62x` decode at c1 (`50.04` to `80.94 tok/s`) on L4; `61/61` CUDA tests |

- **Active Open (11):** [`sglang#57650`](https://github.com/sgl-project/sglang/pull/57650) · [`sglang#56900`](https://github.com/sgl-project/sglang/pull/56900) · [`hyperflare-inference#1312`](https://github.com/NVIDIA/hyperflare-inference/pull/1312) · [`vllm#73495`](https://github.com/vllm-project/vllm/pull/73495) · [`vllm#73469`](https://github.com/vllm-project/vllm/pull/73469) · [`flashinfer#10663`](https://github.com/flashinfer-ai/flashinfer/pull/10663) · [`flashinfer#10662`](https://github.com/flashinfer-ai/flashinfer/pull/10662) · [`llama.cpp#34342`](https://github.com/ggml-org/llama.cpp/pull/34342) · [`mlx-lm#2163`](https://github.com/ml-explore/mlx-lm/pull/2163) · [`omlx#6286`](https://github.com/jundot/omlx/pull/6286) · [`local-ai-registry#685`](https://github.com/sybil-solutions/local-ai-registry/pull/685)

## Workbench

Everything here runs locally with zero hidden evals or proprietary wrappers.

```bash
# Inspect Anumana-KernelLab Pareto frontier & compute-sanitizer audit stats
python3 -m bench.kernellab status --archive results/kernellab/kv4_paged_decode_sm120/archive.jsonl
python3 -m bench.kernellab status --archive results/kernellab/gdn_recurrent_sm120/archive.jsonl

# Run the immutable 5-gate sm_120 verifier on a candidate kernel
python3 -m bench.kernellab verify \
  --task kv4_paged_decode_sm120 \
  --candidate results/kernellab/kv4_paged_decode_sm120/best_kernel.py

# Frontier drop radar (~5s, stdlib-only: HF, OpenRouter, ModelScope, engine PRs)
python3 bench/radar.py --dry-run --markdown

# Local benchmark against any OpenAI-compatible server
python3 bench/bench_openai.py \
  --device apple-m5-32gb \
  --engine "oMLX v0.8.6rc1" \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --api-key-env OMLX_API_KEY

# Run all 6 local-ai-registry lab gates uncapped
python3 bench/bench_openai.py \
  --lab-gates \
  --recipe recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY

# 24-bit ANSI streaming client with dimmed thinking, code highlighting, and live tok/s + GiB telemetry
python3 bench/stream.py \
  --model qwen4 \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY \
  "Write a small spinlock in Rust using AtomicBool with acquire/release ordering."
```

## Hardware Fleet & Verified Recipes

| Device ID | Hardware | Memory / Bandwidth | Verified Recipe |
| :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | MacBook Pro (Apple M5, 10-core GPU) | 32 GB unified, 153 GB/s | [`Qwen4-35B-A3B oQ3e-mtp` (128K, 927/46.8 tok/s, 22.35 GiB)](recipes/apple-m5-32gb/README.md) · [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) |
| `apple-m2-8gb` | MacBook Air (Apple M2) | 8 GB unified, 100 GB/s | `hardware/apple-m2-8gb.json` |
| `apple-m1-8gb` | MacBook Pro (Apple M1, 8-core GPU) | 8 GB unified, 68.25 GB/s | `hardware/apple-m1-8gb.json` |
| `xiaomi-17-pro` | Xiaomi 17 Pro (Snapdragon 8 Elite Gen 5) | LPDDR5X, 84.8 GB/s | `hardware/xiaomi-17-pro.json` |

## Repo Layout

```text
anumana/
├── bench/
│   ├── kernellab/  # 5-gate sm_120 verifier, MAP-Elites archive, seeds, E2E Qwen4 verifier
│   └── ...         # Drop radar, QuantCliff-128K pipeline, streaming CLI, lab-gate runner
├── hardware/       # Registry-aligned hardware specs keyed by device slug
├── recipes/        # Reproducible serving configs per device
├── reports/        # Report 01 Markdown mirror (Reports 02+ live with interactive charts on nodelike.com/research)
└── results/
    ├── kernellab/  # Campaign 01 & Campaign 02 two-arch JSONs, JSONL archives, champion kernels
    └── ...         # Raw timestamped JSON runs and reproducible Markdown result cards
```

## Validation

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
