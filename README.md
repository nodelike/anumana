# Anumana

> *Anumana* (classical Sanskrit: *inference*): open local-AI inference research, empirical benchmarks, model drop radar, verified consumer-hardware recipes, and upstream engine engineering by [`nodelike`](https://github.com/nodelike).

## Upstream Engine Contributions

| Repository | PR | Scope | Verified Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| `turboderp-org/exllamav3` | [#713](https://github.com/turboderp-org/exllamav3/pull/713) | Looped-target DFlash2 (`Inkling 2 Mini`), `selector_softcap_mode`, autosplit tap budgeting, unpadded vocab clamping | **1.62x** on L4 (`50.0 -> 80.9 tok/s`), **2.76x** on RX 9070 XT (`71.4 -> 196.9 tok/s`) | **MERGED** |
| `turboderp-org/exllamav3` | [#722](https://github.com/turboderp-org/exllamav3/pull/722) | `NanbeigeForCausalLM` (22x2 looped transformer) + `Nanbeige4.3-3B-Dflash2` support | **64/64** exact HF FP16 parity, **3.19x** c1 (`16.89 -> 53.95 tok/s`) & **2.62x** c3 (`136.56 tok/s`, 768/768 exact) on L4 | OPEN |
| `jundot/omlx` | [#6236](https://github.com/jundot/omlx/pull/6236) | Fix quoted `<function=` in prose triggering false XML tool-call parsing | 1,746 tests passing, CI green | OPEN |
| `sybil-solutions/local-ai-registry` | [#685](https://github.com/sybil-solutions/local-ai-registry/pull/685) | Verified Apple M5 32 GB `Qwen4-35B-A3B` `oQ3e-mtp` 128K launch config | **927 tok/s** cold prefill, **46.8 tok/s** decode, 6/6 gates PASS | OPEN |

## Flagship Benchmark: `QuantCliff-128K`

`QuantCliff-128K` is a 2,632-task, 100% deterministic sandbox-verified benchmark (with a stratified 300-task `QuantCliff-Lite-300` calibration suite) built to expose where 3-bit and 4-bit quantization and 128K KV cache compression actually fail across four pillars: `precision_code`, `kv128k_repo` (exact Qwen4 tokenizer lengths up to 128K), `tool_recovery`, and `spec_decode_suite`.

Harness and verifiers live under `bench/quantcliff/` (standalone `nodelike/QuantCliff-128K` repo and public Hugging Face dataset publishing alongside full BF16 vs quantized calibration results).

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
| `xiaomi-17-pro` | Xiaomi 17 Pro | Android / Termux | Mobile/edge local inference (`llama.cpp`) |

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
