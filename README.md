# benchnode

Reproducible local AI benchmarks, verified inference recipes, and hardware configs across everyday consumer devices, from phones and 8 GB Macs to 32 GB Apple Silicon and beyond.

Built to test what actually works for real local work (load, chat, reasoning, tool calling, long-context recall, and sustained tok/s) and feed validated recipes upstream (e.g. [`sybil-solutions/local-ai-registry`](https://github.com/sybil-solutions/local-ai-registry) and Hugging Face model cards).

## Hardware Tested

| Device ID | Hardware | Memory | Bandwidth / Notes |
| :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | MacBook Pro (Apple M5, 10-core GPU) | 32 GB unified | 153 GB/s · `oMLX`, `llama.cpp`, `Splash` |
| `apple-m2-8gb` | MacBook Air (Apple M2) | 8 GB unified | 100 GB/s · constrained 8 GB Apple Silicon |
| `apple-m1-8gb` | MacBook Pro (Apple M1, 8-core GPU) | 8 GB unified | 68.25 GB/s · low-bandwidth 8 GB baseline |
| `xiaomi-17-pro` | Xiaomi 17 Pro | Android / Termux | Mobile/edge local inference (`llama.cpp`) |

## Verified Results

| Device | Model | Quant / Engine | Context | Prefill (tok/s) | Decode (tok/s) | Tool Call | Peak Memory | Result / Recipe |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `apple-m5-32gb` | `Qwen4-35B-A3B` | `oQ3e-mtp` · oMLX `v0.8.6rc1` | 128K | 927 | 46.8 | PASS | 22.35 GiB | [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) · [result](results/20261208-101019Z_apple-m5-32gb-qwen4.md) · [recipe](recipes/apple-m5-32gb/README.md) |

Headline `apple-m5-32gb` throughput (`927 tok/s` cold prefill, `46.8 tok/s` decode) reflects the verified upstream `local-ai-registry` [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) run; our saved local 6-gate card ([20261208-101019Z_apple-m5-32gb-qwen4.md](results/20261208-101019Z_apple-m5-32gb-qwen4.md)) recorded `898.4 tok/s` cold prefill, `44.8 tok/s` sustained 30s decode, and `22.35 GiB` peak Metal+CPU footprint.

## Structure

```text
benchnode/
├── hardware/    # Registry-aligned hardware specs keyed by device slug (no personal hostnames)
├── recipes/     # Copy-paste configs per device (e.g. recipes/apple-m5-32gb/)
├── bench/       # Zero-dependency live streaming CLI, benchmark/lab-gate runner, recipe validator, and registry exporter
└── results/     # Raw timestamped JSON runs + shareable Markdown result cards
```

## Live Streaming CLI (Ghostty / 24-bit ANSI)

Stream local OpenAI-compatible responses straight in Ghostty (or any 24-bit Truecolor terminal) with zero external dependencies, Aura Noir dimmed thinking + incremental fenced code syntax highlighting, live `tok/s` + oMLX Metal+CPU GiB telemetry, and real server `usage` / `timings` summary:

```bash
python3 bench/stream.py \
  --model qwen4 \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY \
  "Write a small spinlock in Rust using AtomicBool with acquire/release ordering."
```

Defaults target `http://127.0.0.1:8000/v1`, model `qwen4`, device `apple-m5-32gb`, and context `128k` (or pass `--recipe recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json` to load display metadata automatically). Prompts can be passed as positional arguments or piped on `stdin`. When `OMLX_API_KEY` is unset and `--base-url` points to `127.0.0.1` / `localhost`, `bench/stream.py` reads `~/.omlx/settings.json` locally without ever echoing the key. Pass `--no-color` (or set `NO_COLOR=1`) for plain output, or `--force-color` when piping ANSI output.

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

Pass `--max-tokens 0` in quick mode for uncapped generation. Both a timestamped JSON record and a Markdown result card are written to `results/`.

## Registry Lab Gates (`--lab-gates`)

Run all 6 `sybil-solutions/local-ai-registry` `lab/lab.py` gates uncapped (`load`, `chat`, `reasoning`, `tools`, `context`, `speed`) with server-tokenizer decode counting and memory telemetry:

```bash
python3 bench/bench_openai.py \
  --lab-gates \
  --recipe recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OMLX_API_KEY
```

Optional overrides: `--ctx`, `--seqs`, `--model`, `--server-pid`, `--out-dir`.

## Validation and Upstream Registry Export

Validate `hardware/devices.json`, all `recipes/**/*.json` (128K KV floor above 8 GB VRAM, uncapped thinking/output, pinned 40-char HF SHAs, oMLX cache isolation flags), `export_registry.py` output, and Markdown lint checks:

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
```

Export a `benchnode` recipe into an upstream `registry/launches/<launch_id>.json` with a deterministic 12-hex host `pin()` matching `lab/lab.py`:

```bash
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
