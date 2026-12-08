# benchnode

Reproducible local AI benchmarks, verified inference recipes, and hardware configs across everyday consumer devices — from phones and 8 GB Macs to 32 GB Apple Silicon and beyond.

Built to test what actually works for real local work (load, chat, reasoning, tool calling, long-context recall, and sustained tok/s) and feed validated recipes upstream (e.g. [`sybil-solutions/local-ai-registry`](https://github.com/sybil-solutions/local-ai-registry) and Hugging Face model cards).

## Hardware Tested

| Device ID | Hardware | Memory | Bandwidth / Notes |
| :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | MacBook Pro (Apple M5, 10-core GPU) | 32 GB unified | 153 GB/s · `oMLX`, `llama.cpp`, `Splash` |
| `apple-m2-8gb` | MacBook Air (Apple M2) | 8 GB unified | 100 GB/s · constrained 8 GB Apple Silicon |
| `apple-m1-8gb` | MacBook Pro (Apple M1, 8-core GPU) | 8 GB unified | 68.25 GB/s · low-bandwidth 8 GB baseline |
| `xiaomi-17-pro` | Xiaomi 17 Pro | Android / Termux | Mobile/edge local inference (`llama.cpp`) |

## Verified Results

| Device | Model | Quant / Engine | Context | Prefill (tok/s) | Decode (tok/s) | Tool Call | Recipe |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | `Qwen4-35B-A3B` | `oQ3e-mtp` · oMLX `v0.8.6rc1` | 64K | *pending first run* | *pending first run* | *pending* | [recipe](recipes/apple-m5-32gb/README.md) |

## Structure

```text
benchnode/
├── hardware/    # Hardware specs keyed by device slug (no personal hostnames)
├── recipes/     # Copy-paste configs per device (e.g. recipes/apple-m5-32gb/)
├── bench/       # Zero-dependency OpenAI-compatible benchmark & smoke script
└── results/     # Raw timestamped JSON runs + shareable markdown cards
```

## Quick Run

```bash
# Against local oMLX (set OMLX_API_KEY in your shell, never commit keys)
python3 bench/bench_openai.py \
  --device apple-m5-32gb \
  --engine "oMLX v0.8.6rc1" \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --api-key-env OMLX_API_KEY
```

Raw JSON results are written to `results/`.
