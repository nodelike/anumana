# Anumana

Open local-AI inference lab and workbench by [Nodelike](https://nodelike.com). We measure frontier open models on real consumer Macs, phones, and single GPUs, track quantization and long-context cliffs, and send fixes back upstream to `vLLM`, `SGLang`, `FlashInfer`, `llama.cpp`, `mlx-lm`, `oMLX`, and `ExLlamaV3`.

- **Research & Reports:** [nodelike.com/research](https://nodelike.com/research)
- **Upstream PR Ledger:** [nodelike.com/upstream](https://nodelike.com/upstream)
- **QuantCliff-128K Harness:** [github.com/nodelike/QuantCliff-128K](https://github.com/nodelike/QuantCliff-128K)
- **QuantCliff-128K Dataset (CC-BY-4.0):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K)

## Published Research

Full write-ups, interactive charts, and citations live at [nodelike.com/research](https://nodelike.com/research).

| # | Report | Scope | Links |
| :--- | :--- | :--- | :--- |
| 02 | **Anumana-KernelLab on Blackwell `sm_120`** | Closed-loop 5-gate verifier + `nvfp4` paged decode & GDN kernels on RTX PRO 6000 (`96GB GDDR7`) | [Read on nodelike.com](https://nodelike.com/research/02-anumana-kernellab-sm120) · [Verifier](bench/kernellab/) · [Campaign 01 JSON](results/kernellab/campaign_01_summary.json) |
| 01 | **The Qwen4-35B-A3B Quantization Cliff** | 6-point BPW curve (`16-bit` to `2.1-bit`) + isolated `128K` KV-cache sweep (`0` infra errors) | [Read on nodelike.com](https://nodelike.com/research/01-qwen4-quantcliff-curve) · [Markdown mirror](reports/01-qwen4-quantcliff-curve.md) |

## Anumana-KernelLab (Report No. 2)

Closed-loop kernel synthesis and adversarial verification on a single NVIDIA RTX PRO 6000 Blackwell (`96GB GDDR7`, `sm_120`, `1,454.34 GB/s` measured streaming roofline). Full write-up at [nodelike.com/research/02-anumana-kernellab-sm120](https://nodelike.com/research/02-anumana-kernellab-sm120).

- **Immutable 5-Gate Verifier:** [`bench/kernellab/`](bench/kernellab/) (`python3 -m bench.kernellab`) enforces AST contract checks, FP32 oracle fuzzing, 4-tool `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`), `256 MiB` L2-flush cold benchmarking with blind held-out shapes, and `ncu` roofline/stall telemetry.
- **`kv4_paged_decode_sm120` (`kv4_gen12_i3_cuda_sm120_1stage_lb16_nospill`):** Reaches **`1,258.29 GB/s` (`86.52%` of the `1,454.34 GB/s` GDDR7 roofline)** on held-out `bs=16, 131K`. Beats **FlashInfer FP8 E4M3** by **`1.27x` to `1.78x`** at `131K` context (`D=128`, `bs=1..16`) and **`1.40x` to `1.67x`** at Qwen4 native `D=256`, saving **`7.803 ms/step`** across 10 dense layers at `bs=16, 131K` (`20.295 ms` to `12.492 ms`). Expands live 96 GB vLLM KV-cache capacity to **`6.91M` KV tokens** (`52.75` concurrent `128K` seqs): **`3.11x`** BF16 (`2.22M`) and **`1.66x`** FP8 (`4.18M`).
- **`gdn_recurrent_sm120` (`gdn_gen2_i2_bv32_alg_stream`):** Reaches **`1,310.72 GB/s` (`90.12%` roofline)** at `bs=64` and delivers **`1.15x` to `1.22x`** cold-L2 micro-kernel speedup vs `fla 0.6.1` at `bs=1, 4` (`1.20x` eager cold at `bs=1, 4, H=16`; `1.18x` / `1.12x` vs stock vLLM packed decode). By Amdahl's Law, the 30 GDN layers are a small slice of total decode step time in 40-layer `Qwen/Qwen4-35B-A3B-FP8` (dominated by MoE/MLP and QSA), yielding **`+0.5%` to `+2.1%`** end-to-end decode throughput gains across clean `bs=1, 4` shapes (up to `+6.3%` at `bs=16, 8K`) with `1.000000` step-0 probability cosine similarity.
- **Safety Audit (`compute-sanitizer`):** Across `55` evaluated candidates (`25` GDN + `30` KV4), Gate 2 FP32 fuzzing caught `11`, and 4-tool `compute-sanitizer` caught **`5` of `44`** fuzz-passing candidates (`2` GDN `memcheck`, `3` KV4 `racecheck`), leaving `39` fully verified kernels.
- **Live 40-Layer `Qwen4-35B-A3B-FP8` `QuantCliff-128K` Verification:** **`21/24` vs `21/24`** passed (`0` regressions across `16` long-context repo tasks and `8` precision-code tasks, including **`4/4` at `131K` context**, `21/24` first-token agreement, `0.975` mean next-token probability cosine similarity). Note: Qwen4's 10 QSA layers use `indexer_budget=2048` sparse attention, so KV4 unlocks the `3.11x`/`1.66x` VRAM capacity gain immediately while dense `131K` attention realizes the `7.803 ms/step` compute savings.
- **Raw Artifacts:** [`campaign_01_summary.json`](results/kernellab/campaign_01_summary.json) · [`step4_e2e_qwen4_sm120.json`](results/kernellab/step4_e2e_qwen4_sm120.json) · [`kv4` archive](results/kernellab/kv4_paged_decode_sm120/archive.jsonl) · [`gdn` archive](results/kernellab/gdn_recurrent_sm120/archive.jsonl)

## Upstream PR Scoreboard

Live ledger at [nodelike.com/upstream](https://nodelike.com/upstream).

- **Merged (4):** [`vllm#73244`](https://github.com/vllm-project/vllm/pull/73244) · [`llama.cpp#34254`](https://github.com/ggml-org/llama.cpp/pull/34254) · [`exllamav3#713`](https://github.com/turboderp-org/exllamav3/pull/713) · [`exllamav3#722`](https://github.com/turboderp-org/exllamav3/pull/722)
- **Active Open:** [`vllm#73469`](https://github.com/vllm-project/vllm/pull/73469) · [`llama.cpp#34342`](https://github.com/ggml-org/llama.cpp/pull/34342) · [`sglang#56900`](https://github.com/sgl-project/sglang/pull/56900) · [`flashinfer#10662`](https://github.com/flashinfer-ai/flashinfer/pull/10662) · [`flashinfer#10663`](https://github.com/flashinfer-ai/flashinfer/pull/10663) · [`omlx#6286`](https://github.com/jundot/omlx/pull/6286) · [`omlx#6236`](https://github.com/jundot/omlx/pull/6236) · [`mlx-lm#2163`](https://github.com/ml-explore/mlx-lm/pull/2163) · [`local-ai-registry#685`](https://github.com/sybil-solutions/local-ai-registry/pull/685)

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
├── reports/        # Markdown mirrors of reports published on nodelike.com/research
└── results/
    ├── kernellab/  # Campaign 01 & Step 4 E2E JSONs, JSONL archives, champion kernels
    └── ...         # Raw timestamped JSON runs and reproducible Markdown result cards
```

## Validation

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
