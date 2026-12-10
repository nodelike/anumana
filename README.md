# Anumana

Open local-AI inference lab and workbench by [Nodelike](https://nodelike.com). We measure frontier open models on real consumer Macs, phones, and single GPUs, track quantization and long-context cliffs, and send fixes back upstream to `vLLM`, `SGLang`, `FlashInfer`, `llama.cpp`, `mlx-lm`, `oMLX`, and `ExLlamaV3`.

- **Research & Reports:** [nodelike.com/research](https://nodelike.com/research)
- **Upstream PR Ledger:** [nodelike.com/upstream](https://nodelike.com/upstream)
- **QuantCliff-128K Harness:** [github.com/nodelike/QuantCliff-128K](https://github.com/nodelike/QuantCliff-128K)
- **QuantCliff-128K Dataset (CC-BY-4.0):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K)

## Published Research

Full write-ups, interactive charts, and citations live at [nodelike.com/research](https://nodelike.com/research). Markdown mirrors are kept in `reports/`.

| # | Report | Scope | Links |
| :--- | :--- | :--- | :--- |
| 01 | **The Qwen4-35B-A3B Quantization Cliff** | 6-point BPW curve (`16-bit` to `2.1-bit`) + isolated `128K` KV-cache sweep (`0` infra errors) | [Read on nodelike.com](https://nodelike.com/research/01-qwen4-quantcliff-curve) · [Markdown mirror](reports/01-qwen4-quantcliff-curve.md) |

## Workbench

Everything here runs locally with zero hidden evals or proprietary wrappers.

```bash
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
├── bench/      # Drop radar, QuantCliff-128K pipeline, streaming CLI, lab-gate runner, registry exporter
├── hardware/   # Registry-aligned hardware specs keyed by device slug
├── recipes/    # Reproducible serving configs per device
├── reports/    # Markdown mirrors of reports published on nodelike.com/research
└── results/    # Raw timestamped JSON runs and reproducible Markdown result cards
```

## Validation

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
