# Anumana

*Anumana* (Sanskrit: *inference*). An open local-AI inference lab and workbench: we run frontier open models on real consumer Macs, phones, and single GPUs, debug real serving engines (`vLLM`, `SGLang`, `FlashInfer`, `llama.cpp`, `mlx-lm`, `oMLX`, `ExLlamaV3`), and publish deterministic configs, drop radar, and failure cliffs.

Everything here is reproducible on your own machine with zero hidden evals or cherry-picked screenshots.

## Flagship Benchmark: `QuantCliff-128K`

Most quantization evaluations stop at 512-token perplexity or aggregate scores that hide where models actually break. `QuantCliff-128K` is a **2,632-task**, 100% deterministic sandbox-verified benchmark (plus a stratified 300-task `QuantCliff-Lite-300` calibration suite) built to expose precision and long-context cliffs across four pillars: `precision_code`, `kv128k_repo` (exact tokenizer lengths up to 128K), `tool_recovery`, and `spec_decode_suite`.

- **Standalone Harness & Leaderboard:** [github.com/nodelike/QuantCliff-128K](https://github.com/nodelike/QuantCliff-128K) (mirrored under `bench/quantcliff/`)
- **Public Dataset (CC-BY-4.0, `eval_only: true`):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K)

## Latest Findings

### Study #1: `Qwen4-35B-A3B` Precision & KV Curve (`QuantCliff-Lite-300`, 0 infra aborts)

Running `Qwen/Qwen4-35B-A3B` end-to-end across real serving engines (`vLLM`, `oMLX`, `llama.cpp`) showed aggregate scores sitting almost flat (`64.0%` to `66.0%`) while hiding two sharp cliffs:

- **Format matters more than bit-width on long-horizon coding:** 4-bit GGUF (`UD-Q4_K_M`, `llama-server`) collapsed **-75% relative** on `spec_decode_suite` (`25.0% -> 6.2%`, `2/32`), while 4-bit `NVFP4` (`15.6%`) and even 3-bit MLX `oQ3e-mtp` (`15.6%`) held **2.5x higher** on the same tasks.
- **8-bit KV cache is lossless; 4-bit KV is a trap:** Both `FP8` KV (`90.9%` overall, `94.7%` at 128K) and `affine8` KV (`94.8%` overall, `94.7%` at 128K) held up cleanly at 128K, while `Q4_0` KV dropped **-6.5 pp** overall (`94.8% -> 88.3%`), crashed **-15.0 pp at 64K (`75.0%`)**, and slowed decode **5.2x (`78.9 -> 15.2 tok/s`)**.
- **Aggregate parity hides symmetric task churn:** Even `BF16` vs `FP8` on the exact same GPU and `vLLM` server flipped **43/300 (14.3%)** individual task outcomes (`BF16` vs 3-bit `oQ3e-mtp` flipped **37/300 = 12.3%**).

*Next studies in flight on the leaderboard:* `Qwen4-35B-A3B` 2-bit (`UD-IQ2_XXS`), `Nanbeige4.3-3B` (2x looped dense), `Inkling-2-Mini` (3x looped MoE), and `Gemma-4-26B-A4B-it` (PTQ vs official Google QAT).

## Frontier Drop Radar (`bench/radar.py`)

A zero-dependency stdlib radar (~5s runtime) that scans Hugging Face (`text-generation` + `image-text-to-text`), OpenRouter, ModelScope, and upstream `transformers` / `vllm` / `llama.cpp` PRs, then cross-checks against live `exllamav3` and `omlx` architecture support so we spot breakout drops early:

```bash
python3 bench/radar.py --dry-run --markdown
```

## Hardware Fleet

| Device ID | Hardware | Memory | Bandwidth / Notes |
| :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | MacBook Pro (Apple M5, 10-core GPU) | 32 GB unified | 153 GB/s · `oMLX`, `llama.cpp`, `Splash` |
| `apple-m2-8gb` | MacBook Air (Apple M2) | 8 GB unified | 100 GB/s · constrained 8 GB Apple Silicon |
| `apple-m1-8gb` | MacBook Pro (Apple M1, 8-core GPU) | 8 GB unified | 68.25 GB/s · low-bandwidth 8 GB baseline |
| `xiaomi-17-pro` | Xiaomi 17 Pro (Snapdragon 8 Elite Gen 5) | LPDDR5X | 84.8 GB/s · mobile/edge inference (Android) |

## Verified Hardware Results

| Device | Model | Quant / Engine | Context | Prefill (tok/s) | Decode (tok/s) | Tool Call | Peak Memory | Result / Recipe |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | `Qwen4-35B-A3B` | `oQ3e-mtp` · oMLX `v0.8.6rc1` | 128K | 927 | 46.8 | PASS | 22.35 GiB | [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) · [result](results/20261208-101019Z_apple-m5-32gb-qwen4.md) · [recipe](recipes/apple-m5-32gb/README.md) |

Headline `apple-m5-32gb` throughput (`927 tok/s` cold prefill, `46.8 tok/s` decode) comes from the verified upstream `local-ai-registry` [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) run; our saved local 6-gate card ([20261208-101019Z_apple-m5-32gb-qwen4.md](results/20261208-101019Z_apple-m5-32gb-qwen4.md)) logged `898.4 tok/s` cold prefill, `44.8 tok/s` sustained 30s decode, and `22.35 GiB` peak Metal+CPU footprint.

## Repo Layout

```text
anumana/
├── hardware/         # Registry-aligned hardware specs keyed by device slug
├── recipes/          # Copy-paste serving configs per device (e.g. recipes/apple-m5-32gb/)
├── bench/            # Drop radar, QuantCliff-128K pipeline, Ghostty streaming CLI, lab-gate runner, and registry exporter
└── results/          # Raw timestamped JSON runs + reproducible Markdown result cards
```

## Live Streaming CLI (Ghostty / 24-bit ANSI)

A zero-dependency streaming client for any local OpenAI-compatible server with Aura Noir dimmed thinking, incremental fenced code highlighting, live `tok/s` + oMLX Metal+CPU GiB telemetry, and real server usage/timings:

```bash
python3 bench/stream.py \
  --model qwen4 \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY \
  "Write a small spinlock in Rust using AtomicBool with acquire/release ordering."
```

Pass prompts as positional arguments or on `stdin`. Defaults point to `http://127.0.0.1:8000/v1` (`--recipe recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json` loads device/context metadata automatically). If `OMLX_API_KEY` is unset for `127.0.0.1` / `localhost`, it reads `~/.omlx/settings.json` locally without printing the key. Use `--no-color` (or `NO_COLOR=1`) for plain output, or `--force-color` when piping ANSI.

## Quick Run & Lab Gates

```bash
# Quick local benchmark
python3 bench/bench_openai.py \
  --device apple-m5-32gb \
  --engine "oMLX v0.8.6rc1" \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --api-key-env OMLX_API_KEY

# All 6 local-ai-registry lab gates uncapped
python3 bench/bench_openai.py \
  --lab-gates \
  --recipe recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY
```

## Validation & Registry Export

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
