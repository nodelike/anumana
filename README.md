# Anumana

> *Anumana* (classical Sanskrit: *inference*): open local-AI inference lab, benchmarks, model drop radar, and verified consumer-hardware recipes.

## Flagship Benchmark: `QuantCliff-128K`

`QuantCliff-128K` is a 2,632-task, 100% deterministic sandbox-verified benchmark (with a stratified 300-task `QuantCliff-Lite-300` calibration suite) built to expose where 3-bit and 4-bit quantization and 128K KV cache compression actually fail across four pillars: `precision_code`, `kv128k_repo` (exact Qwen4 tokenizer lengths up to 128K), `tool_recovery`, and `spec_decode_suite`.

- **Standalone Harness & Leaderboard:** [github.com/nodelike/QuantCliff-128K](https://github.com/nodelike/QuantCliff-128K) (mirrored under `bench/quantcliff/`)
- **Public Dataset (CC-BY-4.0, `eval_only: true`):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K)

**Live `Qwen/Qwen4-35B-A3B` calibration (`QuantCliff-Lite-300`, 300/300 vs 300/300, 0 infra aborts):**
- BF16 on GCP G4 96GB scored **65.7% (197/300)** vs 3-bit `oQ3e-mtp` (`KV-affine8`) on Apple M5 32GB at **66.0% (198/300)** (`+0.3 pp` aggregate).
- Aggregate parity masks **37/300 (12.3%) paired task-outcome flips** (`18` BF16-only regressions, `19` oQ3e-only improvements), with `spec_decode_suite` dropping **-9.4 pp (37.5% relative)** from **25.0% (8/32)** to **15.6% (5/32)**.
- On `kv128k_repo`, `oQ3e-mtp` (`KV-affine8`) held **94.8% (73/77)** overall and **94.7% (18/19)** at 128K (vs BF16 `92.2%` overall, `84.2%` at 128K; servers require `--max-model-len 147456`).

## Frontier Drop Radar (`bench/radar.py`)

Zero-dependency stdlib radar (~5s runtime) monitoring Hugging Face (`text-generation` + `image-text-to-text`), OpenRouter, ModelScope, and upstream `transformers` / `vllm` / `llama.cpp` PRs, cross-checked against live `exllamav3` and `omlx` architecture support:

```bash
python3 bench/radar.py --dry-run --markdown
```

## Hardware Tested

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

Headline `apple-m5-32gb` throughput (`927 tok/s` cold prefill, `46.8 tok/s` decode) reflects the verified upstream `local-ai-registry` [PR #685](https://github.com/sybil-solutions/local-ai-registry/pull/685) run; our saved local 6-gate card ([20261208-101019Z_apple-m5-32gb-qwen4.md](results/20261208-101019Z_apple-m5-32gb-qwen4.md)) recorded `898.4 tok/s` cold prefill, `44.8 tok/s` sustained 30s decode, and `22.35 GiB` peak Metal+CPU footprint.

## Structure

```text
anumana/
├── hardware/         # Registry-aligned hardware specs keyed by device slug (no personal hostnames)
├── recipes/          # Copy-paste configs per device (e.g. recipes/apple-m5-32gb/)
├── bench/            # Drop radar, QuantCliff-128K pipeline, live streaming CLI, lab-gate runner, and registry exporter
└── results/          # Raw timestamped JSON runs + shareable Markdown result cards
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

## Validation and Upstream Registry Export

```bash
python3 bench/check_recipes.py
python3 -m unittest discover -s bench -v
python3 bench/export_registry.py recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json
```
