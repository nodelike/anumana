# benchnode

Reproducible local AI benchmarks, verified inference recipes, and hardware configs across everyday consumer devices — from phones and 8 GB Macs to 32 GB Apple Silicon and beyond.

Built to test what actually works for real local work (load, chat, reasoning, tool calling, long-context recall, and sustained tok/s) and feed validated recipes upstream (e.g. [`sybil-solutions/local-ai-registry`](https://github.com/sybil-solutions/local-ai-registry) and Hugging Face model cards).

## Fleet

| Node | Device | Memory | Bandwidth / Notes |
| :--- | :--- | :--- | :--- |
| `throne` | MacBook Pro (Apple M5, 10-core GPU) | 32 GB unified | 153 GB/s · primary local coding box (`oMLX`, `llama.cpp`, `Splash`) |
| `nexus` | MacBook Air (Apple M2) | 8 GB unified | 100 GB/s · constrained 8 GB Apple Silicon testing |
| `sanctum` | MacBook Pro (Apple M1) | 8 GB unified | 68.25 GB/s · low-bandwidth 8 GB baseline |
| `pocket` | Xiaomi 17 Pro | Android / Termux | Mobile/edge local inference (`llama.cpp`, Termux) |

## Verified Results

| Node | Model | Quant / Engine | Context | Prefill (tok/s) | Decode (tok/s) | Tool Call | Recipe |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `throne` | `Qwen4-35B-A3B` | `oQ3e-mtp` · oMLX `v0.8.6rc1` | 64K | *pending first run* | *pending first run* | *pending* | [recipe](recipes/throne-m5-32gb/README.md) |

## Structure

```text
benchnode/
├── nodes/       # Hardware specs for each node in the fleet
├── recipes/     # Copy-paste configs per node (oMLX, llama-server, harnesses)
├── bench/       # Zero-dependency OpenAI-compatible benchmark & smoke script
└── results/     # Raw timestamped JSON runs + shareable markdown cards
```

## Quick Run

```bash
# Against local oMLX (set OMLX_API_KEY in your shell, never commit keys)
python3 bench/bench_openai.py \
  --node throne \
  --engine "oMLX v0.8.6rc1" \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --api-key-env OMLX_API_KEY
```

Raw JSON and a formatted summary card are written to `results/`.
