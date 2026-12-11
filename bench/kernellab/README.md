# Anumana-KernelLab

Anumana-KernelLab is a standalone, agent-agnostic, MIT-licensed verification, benchmarking, and lineage archive harness for GPU kernel research.

The core rule is simple: **the verifier, reference checks, sanitizer harness, and held-out shapes are immutable, while the kernel proposer is completely pluggable.** You can drive the exact same gates with Claude Code, Codex, Antigravity, Aider, Cursor, a 180-line OpenAI/Anthropic API loop, or a human engineer editing `.cu` / Triton files by hand.

For our own Blackwell `sm_120` campaigns (Campaign 01 and Campaign 02), we used **Sikemux** as the multi-agent orchestration layer on top of this harness (coordinating parallel search islands, remote GPU runners, and independent adversarial code reviewers). Everything needed to verify, benchmark, audit, or run closed-loop evolution independently lives right here in `bench/kernellab/` with zero lock-in.

---

## Quickstart

Zero extra dependencies are required for CLI inspection, offline stats audits, lineage exports, and CPU unit tests (Python 3.10+ stdlib). For live GPU verification and benchmarking, run inside your CUDA + PyTorch (+ Triton / CUDA Toolkit with `compute-sanitizer` and `ncu`) environment.

```bash
git clone https://github.com/nodelike/benchnode.git
cd benchnode
python3 -m bench.kernellab --help
```

### 1. Verify a candidate kernel (`verify`)

Runs the immutable 5-Gate Adversarial Verifier: static AST anti-cheat, numerical + edge-case fuzzing (with optional exact FP64 reference probe), 4-tool `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck` under `PYTORCH_NO_CUDA_MEMORY_ALLOCATOR=1`), L2-flushed dev + blind held-out timing, and NCU / `ptxas` / SASS zero-spill checks.

```bash
# Full GPU verification + ptxas zero-spill gate
python3 -m bench.kernellab verify \
  --task gdn_recurrent_sm120 \
  --candidate bench/kernellab/seeds/gdn_recurrent_triton.py \
  --fp64-ref \
  --ptxas-log results/kernellab/c02_exl3_nvfp4/r3_sm120/ptxas_r3_multiarch.log \
  --max-spills 0 \
  --archive /tmp/klab_archive.jsonl

# CPU-only smoke check (Gate 1 AST + Gate 2 fuzz via MiniTensor, zero GPU)
python3 -m bench.kernellab verify \
  --task gdn_recurrent_sm120 \
  --candidate /path/to/cpu_candidate.py \
  --device cpu --skip-sanitizer --skip-bench --skip-ncu --fp64-ref --json
```

### 2. Benchmark with 95% CIs, L2 vs HBM split, and zero-leak VRAM audit (`bench`)

Runs repeated independent trials with explicit L2 cache flushes, computes median, mean, std, IQR, 95% Student-t CI, and 95% bootstrap CI, aggregates geomean + per-shape min/max split by L2-resident vs HBM-streaming working sets, and asserts zero cross-mode VRAM carryover (`live_before_mib` and `peak_mib`).

```bash
# Live GPU repeated-trial benchmark (256 MiB L2 flush, 96 MiB sm_120 L2 classification)
python3 -m bench.kernellab bench \
  --task kv4_paged_decode_sm120 \
  --candidate results/kernellab/kv4_paged_decode_sm120/best_kernel.py \
  --trials 5 --warmup 5 --iters 25 --l2-flush-mib 256 --l2-cache-mib 96 \
  --out /tmp/bench_report.json

# Offline CPU re-aggregation and VRAM leak audit of any raw trial JSON
python3 -m bench.kernellab bench --from-json /path/to/raw_trials.json --json
```

### 3. Inspect, rank, and export evolution lineage (`archive`)

Auto-detects both Campaign 01 JSONL archives (`archive.jsonl`) and Campaign 02 evolution logs (`evolution_log.json`). Exports ASCII tables, Markdown, JSON, or CSV.

```bash
# Trace Campaign 02 attribution ladder (Seed v0 -> Gen 1 .. Gen 5)
python3 -m bench.kernellab archive \
  --archive results/kernellab/c02_exl3_nvfp4/evolution_log.json \
  --mode ladder

# Trace Campaign 01 GDN champion lineage
python3 -m bench.kernellab archive \
  --archive results/kernellab/gdn_recurrent_sm120/archive.jsonl \
  --mode ladder

# Rank top 5 passing Campaign 01 KV4 candidates and export Markdown
python3 -m bench.kernellab archive \
  --archive results/kernellab/kv4_paged_decode_sm120/archive.jsonl \
  --mode rank --only-passed --top-k 5 --format markdown
```

### 4. Run a minimal closed-loop evolution baseline (`evolve`)

Plugs any OpenAI-compatible API, Anthropic API, or external CLI coding agent (`--cmd`) into the immutable verifier and archive with automatic rollback on gate failure or regression.

```bash
# Option A: Any external CLI agent (Claude Code, Codex, Antigravity, Aider, Cursor, custom script)
python3 -m bench.kernellab evolve \
  --task gdn_recurrent_sm120 \
  --seed bench/kernellab/seeds/gdn_recurrent_triton.py \
  --archive /tmp/evolve_archive.jsonl \
  --out-dir /tmp/evolve_run \
  --max-gens 5 \
  --cmd 'my-agent --prompt "{prompt_file}" --in "{candidate_in}" --out "{candidate_out}"'

# Option B: OpenAI-compatible endpoint (OpenAI, DeepSeek, OpenRouter, vLLM, etc.)
OPENAI_API_KEY=... python3 -m bench.kernellab evolve \
  --task gdn_recurrent_sm120 \
  --seed bench/kernellab/seeds/gdn_recurrent_triton.py \
  --archive /tmp/evolve_archive.jsonl \
  --out-dir /tmp/evolve_run \
  --provider openai --model gpt-4.1 --max-gens 5

# Option C: Anthropic Messages API
ANTHROPIC_API_KEY=... python3 -m bench.kernellab evolve \
  --task gdn_recurrent_sm120 \
  --seed bench/kernellab/seeds/gdn_recurrent_triton.py \
  --archive /tmp/evolve_archive.jsonl \
  --out-dir /tmp/evolve_run \
  --provider anthropic --model claude-sonnet-4-20250514 --max-gens 5
```

---

## Architecture

The proposer never touches verifier code, timing harnesses, or blind held-out shapes (`bench/kernellab/heldout_shapes.py`). Archive feedback sent back to the proposer (`KernelArchive.render_feedback`) strips held-out shape identifiers and exposes only dev metrics, bottleneck diagnostics, and sanitizer failure lines.

```text
+-------------------------------------------------------------------+
|  PLUGGABLE PROPOSER (bring your own agent or engineer)            |
|  - External CLI agents: Claude Code, Codex, Antigravity, Aider    |
|  - Minimal API loop: bench/kernellab/evolve.py (OpenAI/Anthropic) |
|  - Multi-agent orchestration: Sikemux (used for our campaigns)    |
|  - Human GPU kernel engineer                                      |
+---------------------------------+---------------------------------+
                                  | candidate source (.py / .cu)
                                  v
+-------------------------------------------------------------------+
|  IMMUTABLE VERIFICATION & BENCHMARK GATES (bench/kernellab/)      |
|  Gate 1: Static AST anti-cheat (no SDPA/cuBLAS/stream/timer hacks)|
|  Gate 2: FP32/FP64 reference parity + adversarial edge fuzzing    |
|  Gate 3: 4-tool compute-sanitizer (mem/race/init/sync, no pool)   |
|  Gate 4: Repeated L2-flushed trials (95% CI, L2 vs HBM, 0-leak)   |
|  Gate 5: NCU counters + ptxas/SASS zero-spill register gate       |
+---------------------------------+---------------------------------+
                                  | pass/fail + redacted feedback
                                  v
+-------------------------------------------------------------------+
|  LINEAGE & MAP-ELITES ARCHIVE (archive.py + lineage.py)           |
|  - Append-only JSONL / JSON attribution ladder (Seed -> Gen 1..N) |
|  - Pareto frontier (speedup, roofline %, numerical error)         |
|  - Sanitizer catch-rate audit + Markdown / CSV / JSON exports     |
+-------------------------------------------------------------------+
```

```mermaid
flowchart LR
    P["Pluggable Proposer<br/>(CLI Agent / evolve.py API / Sikemux / Human)"] -->|candidate kernel| G1["Gate 1: Static AST<br/>Anti-Cheat"]
    G1 --> G2["Gate 2: FP32/FP64 Parity<br/>& Edge Fuzzing"]
    G2 --> G3["Gate 3: 4-Tool<br/>compute-sanitizer"]
    G3 --> G4["Gate 4: L2-Flushed Bench<br/>95% CI + VRAM Audit"]
    G4 --> G5["Gate 5: NCU + ptxas/SASS<br/>Register-Spill Gate"]
    G5 -->|append record| A["Lineage & Pareto Archive<br/>(JSONL / JSON)"]
    A -->|redacted feedback<br/>no held-out leakage| P
```

---

## Reproducibility Checklist

Every benchmark claim published out of Anumana-KernelLab follows six non-negotiable rules:

1. **Gate-0 live source audit before spending GPU hours**: Audit live `main` branches and open PRs of relevant Tier-1 engines (ExLlamaV3, FlashInfer, vLLM, SGLang, llama.cpp, FLA) to verify the optimization gap is real and uncontested, and match upstream storage and scale layouts (for example, FP8 E4M3 block-16 scales for NVFP4 rather than custom FP32 scales).
2. **Matched same-precision baselines**: Always benchmark against the strongest shipping same-precision baseline (e.g., FlashInfer XQA NVFP4 and ExLlamaV3 Q4/FP16 alongside NVFP4 Triton), never only against a weaker or wider precision.
3. **4-tool `compute-sanitizer` with allocator pooling disabled**: Run `memcheck`, `racecheck`, `initcheck`, and `synccheck` with `PYTORCH_NO_CUDA_MEMORY_ALLOCATOR=1` and `--error-exitcode=42` so caching allocators cannot mask out-of-bounds reads or shared-memory hazards.
4. **Zero-spill `ptxas` and SASS verification**: Parse `ptxas -v` logs and `cuobjdump --dump-sass` output (`STL`/`LDL` counts) to guarantee `0 bytes spill stores, 0 bytes spill loads` on hot decode kernels.
5. **95% confidence intervals and L2 vs HBM disclosure**: Report repeated independent trials (not single runs) with median, std, IQR, 95% Student-t CI, and 95% bootstrap CI, explicitly separating L2-resident working sets from HBM-streaming shapes and reporting both cold L2-flushed and CUDA Graph replay numbers.
6. **Zero-leak VRAM isolation**: Isolate every baseline mode in its own function scope, flush caches and reset peak memory stats *after* freeing prior tensors, and log `live_before_mib` alongside `peak_mib` so cross-mode VRAM carryover is provably zero.

---

## Campaigns in This Repository

### Campaign 01: Blackwell `sm_120` GDN Recurrent Decode & KV4 Paged Decode

- **Harness & seeds**: `bench/kernellab/tasks.py`, `bench/kernellab/gates.py`, `bench/kernellab/heldout_shapes.py`, `bench/kernellab/seeds/`, `bench/kernellab/e2e_verify.py`
- **Verified results**:
  - `results/kernellab/campaign_01_summary.json` (55 candidates evaluated across 2 targets, 5 sanitizer catches after passing unit tests, 39 all-gates-passing kernels)
  - `results/kernellab/gdn_recurrent_sm120/archive.jsonl` (champion `gdn_gen2_i2_bv32_alg_stream`: `1.083x` held-out geomean vs FLA 0.6.1, `1310.7 GB/s`, `90.1%` GDDR7 roofline)
  - `results/kernellab/kv4_paged_decode_sm120/archive.jsonl` (champion `kv4_gen12_i3_cuda_sm120_1stage_lb16_nospill`: `1.133x` held-out geomean vs FlashInfer 0.7.7 FP8 E4M3 at half KV footprint, `1258.3 GB/s`, `86.5%` roofline)

### Campaign 02: ExLlamaV3 Fused SM120 NVFP4 Paged KV Decode + QSA + `BC_Attention`

- **Harness & scripts**: `bench/kernellab/c02_exl3_nvfp4/` (`bench_4baselines.py`, `e2e_bench_exl3.py`, `verify_sanitizer_and_parity.py`, `run_4tool_sanitizer.sh`)
- **Verified results**:
  - `results/kernellab/c02_exl3_nvfp4/evolution_log.json` (Seed v0 -> Gen 5 attribution ladder: `3.874x` cold geomean over Seed v0, `1415.3 GB/s` / `97.0%` measured HBM roofline cold in R3, `0` spill bytes across all 90 `sm_120f` kernels, 4-tool sanitizer PASS)
  - `results/kernellab/c02_exl3_nvfp4/r3_sm120/final_bench_r3.json` and `results/kernellab/c02_exl3_nvfp4/r3_sm89_l4/bench_sm89.json` (two-architecture 30-shape 4-baseline verification on Blackwell `sm_120` and Ada `sm_89` vs NVFP4 Triton PR #738, ExLlamaV3 Q4, ExLlamaV3 FP16, and FlashInfer XQA NVFP4)
  - `results/kernellab/c02_exl3_nvfp4/r3_sm120/ptxas_r3_multiarch.log`, `results/kernellab/c02_exl3_nvfp4/r3_sm120/sanitizer_r3_summary.log`, and `results/kernellab/c02_exl3_nvfp4/r3_sm89_l4/sanitizer_sm89_summary.log`

---

## Module Map

| File | Purpose |
| --- | --- |
| `bench/kernellab/cli.py` | Unified CLI (`verify`, `bench`, `archive`, `evolve`, `remote-eval`, `status`) |
| `bench/kernellab/__main__.py` | `python3 -m bench.kernellab` entrypoint |
| `bench/kernellab/gates.py` | Immutable 5-Gate Adversarial Verifier (AST, fuzz, 4-tool sanitizer, L2 bench, NCU/ptxas) |
| `bench/kernellab/stats.py` | Repeated-trial 95% Student-t/bootstrap CIs, L2 vs HBM split, VRAM leak audit, ptxas/SASS spill gate, FP64 parity |
| `bench/kernellab/lineage.py` | Unified Campaign 01 JSONL + Campaign 02 JSON archive inspector, ranker, ladder builder, and exporter |
| `bench/kernellab/evolve.py` | Minimal model-agnostic closed-loop runner (OpenAI/Anthropic API or `--cmd` external agent) |
| `bench/kernellab/archive.py` | Append-only MAP-Elites JSONL archive, Pareto frontier, and redacted feedback renderer |
| `bench/kernellab/tasks.py` | Task specs, reference kernels, input generators, and effective byte models |
| `bench/kernellab/heldout_shapes.py` | Blind held-out shape definitions (never exposed to proposers) |
| `bench/kernellab/runner.py` | Remote GCP `gcloud` SCP/SSH evaluation helper |
| `bench/kernellab/tests/test_kernellab_cli.py` | CPU-only unit tests for CLI, stats/95% CI, L2/HBM split, real C01/C02 archives, and `--cmd` dry-run |

---

## Running Tests (CPU-Only)

```bash
# With pytest
pytest bench/kernellab/tests/test_kernellab_cli.py bench/test_kernellab.py

# Or with Python stdlib unittest (zero dependencies)
python3 -m unittest discover -s bench/kernellab/tests -v
python3 -m unittest bench/test_kernellab.py -v
```

---

## License

MIT License. Copyright (c) 2026 nodelike. See the repository root `LICENSE` file for full terms.
