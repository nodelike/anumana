# Report #1: The Qwen4-35B-A3B Quantization Cliff (16-bit to 2.1-bit + 128K KV Sweep)

![Qwen4-35B-A3B 6-point BPW and KV cliff curve](assets/quantcliff_qwen4_curve_aura_noir.png)

*1,954 sandbox-verified task runs across 6 weight precisions (`16`, `8`, `4`, `4`, `3`, `2.1` bpw) and 2 isolated 128K KV-cache swaps. Zero LLM-as-a-judge, zero infrastructure errors, 100% deterministic code and stateful tool replay on `QuantCliff-Lite-300` (`canary: QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612`).*

Most quantization evaluations stop at 512-token WikiText perplexity or a single aggregate pass rate. Neither tells you when a model quietly breaks on real engineering work. I ran `Qwen/Qwen4-35B-A3B` from full BF16 all the way down to `UD-IQ2_XXS` (~2.1 bpw) across `vLLM`, `llama.cpp`, and `oMLX`, then held the weights fixed and swapped only the KV-cache dtype at up to 128K exact Qwen4 tokens.

## Three Sharp Takeaways

1. **The weight cliff hits below 3 bits, not at 4 bits or 3 bits.** Overall `pass@1` stays flat from BF16 (`65.7%`, `197/300`) through FP8 (`64.7%`), NVFP4 (`65.0%`), GGUF `UD-Q4_K_M` (`64.0%`), and 3-bit MLX `oQ3e-mtp` (`66.0%`). Drop to `UD-IQ2_XXS` (~2.1 bpw) and overall accuracy breaks by **-5.0 pp** to `60.7% (182/300)`: `precision_code` falls **-7.3 pp** (`69.8%` to `62.5%`, with SQLite down **-12.5 pp**) and `tool_recovery` falls **-5.3 pp** (`53.7%` to `48.4%`), while 128K repo retrieval stays completely intact (`92.2%` overall, `94.7%` at 128K).
2. **At 4 bits, quantization format beats raw bit-width on long-horizon coding.** `RadixArk NVFP4` (`65.0%` overall, `90.9 tok/s`, `spec_decode_suite` `15.6%`) and 3-bit MLX `oQ3e-mtp` (`66.0%` overall, `spec_decode_suite` `15.6%`) both hold **2.5x higher** on long-horizon architectural refactors (`spec_decode_suite`) than 4-bit GGUF `UD-Q4_K_M` (`64.0%` overall, `78.9 tok/s`, `spec_decode_suite` `6.2%`, a **-75% relative** drop vs BF16's `25.0%`).
3. **8-bit KV is lossless at 128K; 4-bit KV is a trap.** Holding weights fixed on the 77-task `kv128k_repo` suite, `FP8 KV` (`vLLM`, `--kv-cache-dtype fp8`) scores **90.9% (70/77, +1.3 pp vs BF16 KV on the same FP8 weights)** and `94.7% (18/19)` at 128K while speeding up decode to **66.1 tok/s** (vs `54.6 tok/s` with BF16 KV). Switching `UD-Q4_K_M` to `Q4_0 KV` (`llama.cpp`, `-ctk q4_0 -ctv q4_0`) drops **-6.5 pp** overall (`94.8%` to `88.3%`), craters **-15.0 pp** at 64K (`90.0%` to `75.0%`), and slows decode to **15.2 tok/s** (**4.3x slower** than `FP8 KV` and **2.0x slower** than the same `UD-Q4_K_M` weights with default F16 KV on `kv128k_repo`).

**Practical bottom line right now:** On a single Blackwell/Hopper GPU, run `RadixArk NVFP4` or `FP8` weights with `FP8` KV cache. On a 32 GB Apple Silicon Mac, 3-bit `oQ3e-mtp` with `affine8` KV holds BF16 aggregate parity at `49.6 tok/s`. Avoid `Q4_0` KV cache on Qwen4, and do not drop below 3 bits for coding or tool-calling workloads.

---

## Experimental Setup & Exact Artifact Revisions

Every task in `QuantCliff-Lite-300` (`N=300`, stratified from the 2,632-task `QuantCliff-128K` benchmark) is graded deterministically in an isolated sandbox: Python, Rust, C, SQLite, or a stateful multi-turn JSON tool simulator. All 8 runs used `temperature=0.0`, `max_tokens=16384`, `max_tool_turns=12`, and `timeout=900s`, with `--max-model-len 147456` (`131,072` prompt tokens + `16,384` completion headroom) so the 19 exact-128K prompts (`131,048..131,071` Qwen4 tokens before chat template) never truncate on input.

| Run Label | Hugging Face Repo / Variant | Exact HF Commit SHA | Approx BPW | Size on Disk | Engine & Hardware | KV Cache |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| BF16 (baseline) | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | 16.0 | 113.65 GB | `vLLM` (GCP G4 RTX PRO 6000 96GB) | BF16 (default) |
| FP8 | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | 8.0 | 60.17 GB | `vLLM` (GCP G4 96GB) | BF16 (default) |
| FP8 + FP8-KV | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | 8.0 | 60.17 GB | `vLLM` (GCP G4 96GB) | FP8 (`--kv-cache-dtype fp8`) |
| NVFP4 | `RadixArk/Qwen4-35B-A3B-NVFP4` | `b5e5f103d0413640b83981af5b9cb932fd0e6d53` | ~4.0 | 46.88 GB | `vLLM` (GCP G4 96GB) | BF16 (default) |
| GGUF `UD-Q4_K_M` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | ~4.0 | 35.18 GB | `llama.cpp` (GCP G4 96GB) | F16 (default) |
| GGUF `UD-Q4_K_M` + `Q4_0-KV` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | ~4.0 | 35.18 GB | `llama.cpp` (GCP G4 96GB) | `Q4_0` (`-ctk q4_0 -ctv q4_0`) |
| MLX `oQ3e-mtp` | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `95e250a45e26d247056b33964ccea908bc3ac1cf` | ~3.0 | 30.86 GB (16.8 GiB resident w/ PLE SSD offload) | `oMLX v0.8.6rc1` (Apple M5 32GB, 153 GB/s) | `affine8` (8-bit) |
| GGUF `UD-IQ2_XXS` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`) | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | ~2.1 | 23.40 GB | `llama.cpp` (GCP G4 96GB) | F16 (default) |

*Note on file sizes: `Qwen4-35B-A3B` includes a large Per-Layer Embedding (PLE / n-gram) table alongside the 35B MoE parameters, which is why BF16 safetensors total 113.65 GB and why oMLX's `qwen4_ple_ssd_offload` drops resident memory on a 32 GB Mac from 28.7 GiB to 16.8 GiB.*

---

## 1. Full 6-Point BPW Curve (`QuantCliff-Lite-300`, N=300)

All 6 weight points completed `300/300` tasks with `0` infrastructure errors. Deltas are vs `Qwen4-35B-A3B BF16 (GCP G4 96GB)`.

| Run Label | HF Commit (short) | Overall pass@1 | Delta vs Base | `precision_code` (96) | `kv128k_repo` (77) | `tool_recovery` (95) | `spec_decode_suite` (32) | Median tok/s | Mean infer (s) | Truncated (16K) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** (GCP G4 96GB) | `c93e56b8` | **65.7% (197/300)** | baseline | 69.8% (67/96) | 92.2% (71/77) | 53.7% (51/95) | **25.0% (8/32)** | 71.9 | 50.8s | 12.0% (36/300) |
| **FP8** (GCP G4 96GB) | `96ea0a85` | **64.7% (194/300)** | -1.0 pp | 71.9% (69/96) | 89.6% (69/77) | 51.6% (49/95) | 21.9% (7/32) | 89.5 | 41.4s | 9.7% (29/300) |
| **NVFP4** (GCP G4 96GB) | `b5e5f103` | **65.0% (195/300)** | -0.7 pp | 69.8% (67/96) | 92.2% (71/77) | 54.7% (52/95) | 15.6% (5/32) | **90.9** | **39.7s** | 11.3% (34/300) |
| **GGUF `UD-Q4_K_M`** (GCP G4 96GB) | `3260a77d` | **64.0% (192/300)** | -1.7 pp | 69.8% (67/96) | 94.8% (73/77) | 52.6% (50/95) | **6.2% (2/32)** | 78.9 | 59.0s | 11.0% (33/300) |
| **MLX `oQ3e-mtp`** (M5 32GB, `affine8` KV) | `95e250a4` | **66.0% (198/300)** | +0.3 pp | 71.9% (69/96) | 94.8% (73/77) | 53.7% (51/95) | 15.6% (5/32) | 49.6 | 112.6s | 12.3% (37/300) |
| **GGUF `UD-IQ2_XXS`** (GCP G4 96GB) | `3260a77d` | **60.7% (182/300)** | **-5.0 pp** | **62.5% (60/96)** | 92.2% (71/77) | **48.4% (46/95)** | 15.6% (5/32) | 69.2 | 61.3s | 11.0% (33/300) |

### What jumps out in the 6-point table

- **16-bit down to 3-bit is remarkably flat in aggregate.** Across BF16, FP8, NVFP4, `UD-Q4_K_M`, and 3-bit `oQ3e-mtp`, total solved tasks stay inside a tight 6-task band (`192/300` to `198/300`, `64.0%` to `66.0%`).
- **`UD-IQ2_XXS` (~2.1 bpw) is where exact coding and stateful tool-calling actually crack.** `precision_code` drops 7 tasks (`67/96 -> 60/96`, `-7.3 pp`), `tool_recovery` drops 5 tasks (`51/95 -> 46/95`, `-5.3 pp`), and overall pass rate falls 15 tasks below BF16 (`197/300 -> 182/300`, `-5.0 pp`).
- **Retrieval (`kv128k_repo`) is the *last* thing to break under weight quantization.** Even at `2.1` bpw, `UD-IQ2_XXS` hits `92.2% (71/77)` overall and `94.7% (18/19)` at 128K. If you only benchmark needle-in-a-haystack retrieval, a broken 2-bit quant looks fine.
- **NVFP4 is the throughput and quality sweet spot on Blackwell.** `RadixArk/Qwen4-35B-A3B-NVFP4` matches BF16 within `-0.7 pp` (`195/300` vs `197/300`), runs **1.26x faster** than BF16 (`90.9` vs `71.9 tok/s`, fastest of all 6 runs), and beats `UD-Q4_K_M` by `2.5x` on `spec_decode_suite` (`15.6%` vs `6.2%`).

### Language Breakdown (`N=300`)

| Run Label | `c` (24) | `json_tools` (95) | `python` (77) | `rust` (80) | `sqlite` (24) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 (GCP G4 96GB) | 66.7% (16/24) | 53.7% (51/95) | 67.5% (52/77) | 72.5% (58/80) | 83.3% (20/24) |
| FP8 (GCP G4 96GB) | 79.2% (19/24) | 51.6% (49/95) | 70.1% (54/77) | 63.7% (51/80) | 87.5% (21/24) |
| NVFP4 (GCP G4 96GB) | 58.3% (14/24) | 54.7% (52/95) | 72.7% (56/77) | 63.7% (51/80) | 91.7% (22/24) |
| GGUF `UD-Q4_K_M` (GCP G4 96GB) | 70.8% (17/24) | 52.6% (50/95) | 71.4% (55/77) | **60.0% (48/80)** | 91.7% (22/24) |
| MLX `oQ3e-mtp` (M5 32GB, `affine8` KV) | 62.5% (15/24) | 53.7% (51/95) | 70.1% (54/77) | 72.5% (58/80) | 83.3% (20/24) |
| GGUF `UD-IQ2_XXS` (GCP G4 96GB) | 62.5% (15/24) | **48.4% (46/95)** | 67.5% (52/77) | 65.0% (52/80) | **70.8% (17/24)** |

Two language signals stand out: `UD-Q4_K_M` takes a **-12.5 pp** hit on Rust (`72.5% -> 60.0%`, `58/80 -> 48/80`, tightly correlated with its `spec_decode_suite` drop), while `UD-IQ2_XXS` loses **-12.5 pp** on SQLite (`83.3% -> 70.8%`, `20/24 -> 17/24`) where exact window-frame, `NULL`, and tie-breaking semantics punish 2-bit weight noise.

---

## 2. Isolated 128K KV-Cache Sweep (`kv128k_repo`, N=77)

Weight quantization did not break 128K retrieval, so I isolated the KV cache directly: same GPU (`GCP G4 96GB`), same engine, same weights, swapping *only* the KV-cache dtype on all `77` tasks of `kv128k_repo`.

| Run Label | Weights & Engine | KV Dtype | `kv128k_repo` (77) | Delta vs Same Weights Default KV | Delta vs BF16 Baseline | `kv128k_repo` Median tok/s | Mean infer (s) | Truncated |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 (reference) | `Qwen4-35B-A3B` (`vLLM`) | BF16 | 92.2% (71/77) | reference | baseline | 52.8 | 35.5s | 0.0% (0/77) |
| FP8 (default KV) | `Qwen4-35B-A3B-FP8` (`vLLM`) | BF16 | 89.6% (69/77) | baseline | -2.6 pp | 54.6 | 32.7s | 0.0% (0/77) |
| **FP8 + `FP8-KV`** | `Qwen4-35B-A3B-FP8` (`vLLM`) | **FP8** | **90.9% (70/77)** | **+1.3 pp** | -1.3 pp | **66.1** | **34.2s** | 1.3% (1/77) |
| GGUF `UD-Q4_K_M` (default KV) | `UD-Q4_K_M` (`llama.cpp`) | F16 | 94.8% (73/77) | baseline | +2.6 pp | 30.3 | 74.0s | 0.0% (0/77) |
| **GGUF `UD-Q4_K_M` + `Q4_0-KV`** | `UD-Q4_K_M` (`llama.cpp`) | **`Q4_0`** | **88.3% (68/77)** | **-6.5 pp** | -3.9 pp | **15.2** | **126.0s** | 0.0% (0/77) |
| MLX `oQ3e-mtp` (reference) | `oQ3e-mtp` (`oMLX`, M5 32GB) | `affine8` | 94.8% (73/77) | n/a | +2.6 pp | 43.5 | 124.3s | 0.0% (0/77) |

- **`FP8` KV is a pure win.** On the exact same `Qwen4-35B-A3B-FP8` weights and `vLLM` server, enabling `--kv-cache-dtype fp8` halves KV memory, improves `kv128k_repo` pass rate by **+1.3 pp** (`69/77 -> 70/77`, with `94.7%` at 128K), and increases `kv128k_repo` median decode throughput by **1.21x** (`54.6 -> 66.1 tok/s`). Paired overlap against default BF16 KV on the same FP8 weights: `66` both pass, `4` both fail, `3` regressions, `4` improvements (`+1` net).
- **`Q4_0` KV is a double penalty (accuracy AND speed).** On the exact same `UD-Q4_K_M` weights and `llama.cpp` server, setting `-ctk q4_0 -ctv q4_0` drops `kv128k_repo` by **-6.5 pp** (`73/77 -> 68/77`), crashes **-15.0 pp at 64K** (`90.0% -> 75.0%`), and cuts decode speed to **15.2 tok/s**: **2.0x slower** than the same `UD-Q4_K_M` weights with default F16 KV on `kv128k_repo` (`30.3 tok/s`) and **4.3x slower** than `FP8-KV` on `vLLM` (`66.1 tok/s`). Paired overlap against F16 KV on the same `UD-Q4_K_M` weights: `67` both pass, `3` both fail, `6` regressions vs `1` improvement (`-5` net). On Rust `kv128k_repo` tasks specifically, `Q4_0-KV` fell to `85.0% (34/40)` vs `95.0% (38/40)` on `FP8-KV`.

---

## 3. Context-Bucket & Needle-Depth Breakdown (`kv128k_repo`, N=77)

### Exact Context-Bucket Curve (`16K` to `128K` Qwen4 tokens)

| Run Label | 16K (20) | 32K (18) | 64K (20) | 128K (19) | 128K vs 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | -10.8 pp |
| FP8 (GCP G4 96GB) | 90.0% (18/20) | 94.4% (17/18) | 85.0% (17/20) | 89.5% (17/19) | -0.5 pp |
| **FP8 + `FP8-KV`** (GCP G4 96GB) | 90.0% (18/20) | 88.9% (16/18) | **90.0% (18/20)** | **94.7% (18/19)** | +4.7 pp |
| NVFP4 (GCP G4 96GB) | 90.0% (18/20) | 100.0% (18/18) | 90.0% (18/20) | 89.5% (17/19) | -0.5 pp |
| GGUF `UD-Q4_K_M` (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 94.7% (18/19) | -0.3 pp |
| **GGUF `UD-Q4_K_M` + `Q4_0-KV`** (GCP G4 96GB) | 90.0% (18/20) | 94.4% (17/18) | **75.0% (15/20)** | 94.7% (18/19) | +4.7 pp |
| MLX `oQ3e-mtp` (M5 32GB, `affine8` KV) | 95.0% (19/20) | 94.4% (17/18) | 95.0% (19/20) | 94.7% (18/19) | -0.3 pp |
| GGUF `UD-IQ2_XXS` (GCP G4 96GB) | 95.0% (19/20) | 94.4% (17/18) | 85.0% (17/20) | 94.7% (18/19) | -0.3 pp |

### Needle-Depth Recall (`0.10` to `0.90` prompt depth)

| Run Label | 0.10 (19) | 0.35 (20) | 0.65 (20) | 0.90 (18) |
| :--- | ---: | ---: | ---: | ---: |
| BF16 (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| FP8 (GCP G4 96GB) | 89.5% (17/19) | 95.0% (19/20) | 85.0% (17/20) | 88.9% (16/18) |
| **FP8 + `FP8-KV`** (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 95.0% (19/20) | 88.9% (16/18) |
| NVFP4 (GCP G4 96GB) | 89.5% (17/19) | 90.0% (18/20) | 95.0% (19/20) | 94.4% (17/18) |
| GGUF `UD-Q4_K_M` (GCP G4 96GB) | 94.7% (18/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| **GGUF `UD-Q4_K_M` + `Q4_0-KV`** (GCP G4 96GB) | 89.5% (17/19) | **85.0% (17/20)** | 90.0% (18/20) | **88.9% (16/18)** |
| MLX `oQ3e-mtp` (M5 32GB, `affine8` KV) | 94.7% (18/19) | 95.0% (19/20) | 95.0% (19/20) | 94.4% (17/18) |
| GGUF `UD-IQ2_XXS` (GCP G4 96GB) | 84.2% (16/19) | 90.0% (18/20) | 100.0% (20/20) | 94.4% (17/18) |

Notice how `Q4_0-KV` degrades recall at `0.35` (`95.0% -> 85.0%`, `-10.0 pp`) and `0.90` (`100.0% -> 88.9%`, `-11.1 pp`), whereas 8-bit KV (`FP8-KV` on vLLM and `affine8` on oMLX) holds `>= 84.2%` at every depth and `>= 88.9%` at every context bucket.

---

## 4. Paired Task-Level Churn Analysis (Why Aggregate Scores Lie)

Aggregate pass rates look calm from BF16 down to 3-bit (`65.7%` to `66.0%`), but per-task paired comparison against the exact same BF16 baseline shows constant underlying churn. Even greedy decoding (`temperature=0.0`) on the exact same GPU and `vLLM` server flips over 14% of individual task outcomes when moving from BF16 to FP8.

### Weight Curve Paired Overlap vs BF16 Baseline (`N=300`)

| Candidate Run | Shared Tasks | Both Pass | Both Fail | Regressions (BF16 Only) | Improvements (Run Only) | Total Flips | Flip Rate | Net Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 (GCP G4 96GB) | 300 | 174 | 83 | 23 | 20 | **43** | **14.3%** | -3 |
| NVFP4 (GCP G4 96GB) | 300 | 173 | 81 | 24 | 22 | **46** | **15.3%** | -2 |
| GGUF `UD-Q4_K_M` (GCP G4 96GB) | 300 | 174 | 85 | 23 | 18 | **41** | **13.7%** | -5 |
| MLX `oQ3e-mtp` (M5 32GB, `affine8` KV) | 300 | 179 | 84 | 18 | 19 | **37** | **12.3%** | +1 |
| GGUF `UD-IQ2_XXS` (GCP G4 96GB) | 300 | 167 | 88 | **30** | **15** | **45** | **15.0%** | **-15** |

### Isolated KV Swap Paired Overlap vs Same Weights Default KV (`N=77`)

| KV Comparison (Same Weights, Same Engine, Same GPU) | Shared Tasks | Both Pass | Both Fail | Regressions (Default KV Only) | Improvements (Quant KV Only) | Total Flips | Flip Rate | Net Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FP8` (BF16 KV) -> `FP8 + FP8-KV` (`vLLM`) | 77 | 66 | 4 | 3 | 4 | 7 | 9.1% | **+1** |
| `UD-Q4_K_M` (F16 KV) -> `UD-Q4_K_M + Q4_0-KV` (`llama.cpp`) | 77 | 67 | 3 | **6** | **1** | 7 | 9.1% | **-5** |

This is the cleanest signal in the entire study:
- From BF16 down to 3-bit (`FP8`, `NVFP4`, `UD-Q4_K_M`, `oQ3e-mtp`), task flips are **nearly symmetric** (`23 vs 20`, `24 vs 22`, `23 vs 18`, `18 vs 19`). Quantization nudges the reasoning trajectory on borderline tasks, causing roughly equal numbers of wins and losses.
- At **`UD-IQ2_XXS` (~2.1 bpw)**, the flip rate stays similar (`45/300 = 15.0%`), but the symmetry breaks **2:1 against the quant** (`30` regressions vs `15` improvements, net `-15`).
- The exact same asymmetry shows up when swapping **F16 KV to `Q4_0` KV** (`6` regressions vs `1` improvement, net `-5`), while **BF16 KV to `FP8` KV** stays balanced (`3` regressions vs `4` improvements, net `+1`).

---

## 5. Related Work & How This Extends It

Several strong empirical studies of `Qwen4-35B-A3B` landed in the first week after launch. This report builds directly on three of them rather than re-running what they already established:

- **Unsloth Dynamic v3.1 ([`unsloth.ai/docs/models/qwen4`](https://unsloth.ai/docs/models/qwen4)):** Published a 21-quant GGUF curve (`UD-IQ1_S` through `UD-Q8_K_XL`) measuring mean KLD, Top-1 agreement, 4-benchmark accuracy (GSM8K, MATH-500, CRUXEval-O, MMLU-Pro), BFCL v3 AST tool calling, and 32K/64K/128K RULER retrieval, plus an MLX Dynamic 4-bit recipe (`unsloth/Qwen4-35B-A3B-MLX-4bit`) that cut mean KLD by 87% vs stock `mlx_lm.convert -q` (`0.0432` vs `0.3356`). **What we add:** a unified cross-ecosystem evaluation across `vLLM` (BF16, FP8, `RadixArk NVFP4`), `llama.cpp` (GGUF `UD-Q4_K_M`, `UD-IQ2_XXS`), and `oMLX` (3-bit `oQ3e-mtp` on Apple M5 32GB) on identical sandbox-executed coding, stateful tool-recovery, and 128K repository tasks.
- **vLLM & Inferact ([`vllm.ai/blog/2026-12-04-qwen4-35b-a3b`](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)) and ISTA-DASLab `GSQ-RCO` ([`discussions/35`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/35)):** vLLM disclosed that Qwen4 only keeps a KV cache on its 10 Qwen Sparse Attention (QSA) layers and was trained for NVFP4 KV cache. In ISTA-DASLab's `GSQ-RCO` thread, `anm2211` warned that native NVFP4 KV training does not transfer cleanly to quantized models in `llama.cpp`, and `miifanboy` measured 128K/256K WikiText-2 KLD sweeps showing `q4_0/q4_0` KV degrades sharply compared to `q8_0/q8_0` and `q5_1/q5_1`. **What we resolve:** the first isolated, executable 128K coding and repo-retrieval head-to-head on KV dtypes, confirming that `vLLM` `FP8` KV is lossless (`90.9%`, `+1.3 pp` vs BF16 KV on the same FP8 weights, `66.1 tok/s`) while `llama.cpp` `Q4_0` KV drops `-6.5 pp` overall (`-15.0 pp` at 64K) and runs `4.3x` slower (`15.2 tok/s`).
- **MoE Router Noise Floor ([`u/Distinct-Pie2389`](https://www.reddit.com/r/LocalLLaMA/comments/1yh2ds4/), [`u/FantasticNature7590`](https://www.reddit.com/r/LocalLLaMA/comments/1yedmpg/), [`u/EvolvingDior`](https://www.reddit.com/r/LocalLLM/comments/1yh5v62/i_ran_qwen435ba3b_bf16_rtx_pro_6000_96gb_vs_3bit/)):** Community audits documented that running Qwen4 BF16 against its own BF16 reference with minor batching or placement changes already incurs `0.014 to 0.016` mean KLD and flips roughly `4.5%` of top tokens, and that roughly `150/900` BFCL tool-calling cases flip between runs even when aggregate scores stay flat. That router-churn floor matches the symmetric `12.3%` to `15.3%` task-level churn we observe from BF16 down to 3-bit before the asymmetry breaks 2:1 negative at `UD-IQ2_XXS` (`30` regressions vs `15` improvements). Following direct feedback from `u/EvolvingDior` and `u/pmttyji` on `r/LocalLLM`, our next two calibration columns will add a **BF16-vs-BF16 repeat control** (to measure the exact task-level router noise floor directly on `QuantCliff-Lite-300`) and **`ISTA-DASLab GSQ-RCO IQ3_S`** (`3.50 bpw`).

---

## 6. Exact Reproduction Commands

### Install the Harness & Fetch `QuantCliff-Lite-300`

```bash
git clone https://github.com/nodelike/QuantCliff-128K.git
cd QuantCliff-128K
pip install -e ".[parquet,hf]"

python3 -c '
from huggingface_hub import hf_hub_download
p = hf_hub_download("nodelike/QuantCliff-128K", "data/quantcliff_lite_300-test.parquet", repo_type="dataset")
print(p)
'
```

### Server Launch Flags (All 128K-Safe with `147,456` Context)

1. **`vLLM` (BF16, FP8, NVFP4, and isolated `FP8-KV` on GCP G4 RTX PRO 6000 96GB):**

```bash
# BF16 baseline (swap model for Qwen/Qwen4-35B-A3B-FP8 or RadixArk/Qwen4-35B-A3B-NVFP4)
vllm serve Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --host 127.0.0.1 --port 8001 \
  --max-model-len 147456 \
  --trust-remote-code

# Isolated FP8-KV sweep (same FP8 weights, add --kv-cache-dtype fp8)
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  --host 127.0.0.1 --port 8002 \
  --max-model-len 147456 \
  --kv-cache-dtype fp8 \
  --trust-remote-code
```

2. **`llama.cpp` (`UD-Q4_K_M`, `UD-IQ2_XXS`, and isolated `Q4_0-KV` on GCP G4 96GB):**

```bash
# GGUF UD-Q4_K_M default F16 KV (swap GGUF file for UD-IQ2_XXS)
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --alias "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M" \
  --host 127.0.0.1 --port 8002 \
  -c 147456 -ngl 99 -fa on --jinja

# Isolated Q4_0-KV sweep (same UD-Q4_K_M weights, add -ctk q4_0 -ctv q4_0)
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --alias "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M" \
  --host 127.0.0.1 --port 8002 \
  -c 147456 -ngl 99 -fa on --jinja \
  -ctk q4_0 -ctv q4_0
```

3. **`oMLX v0.8.6rc1` (`oQ3e-mtp` + `affine8` KV on Apple M5 32GB):**

Exact serving recipe and `model_settings` (`qwen4_ple_ssd_offload: true`, `mtp_enabled: true`, `turboquant_kv_scheme: "affine8"`, `max_context_window: 131072`) live in [`recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json`](../recipes/apple-m5-32gb/qwen4-35b-a3b-oq3e-mtp.json).

### Running `quantcliff eval` and `quantcliff compare`

```bash
# Full 300-task QuantCliff-Lite-300 calibration run
python3 -m quantcliff eval \
  --dataset /path/to/quantcliff_lite_300-test.parquet \
  --base-url http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen4-35B-A3B \
  --label "Qwen4-35B-A3B BF16 (GCP G4 96GB)" \
  --temperature 0.0 \
  --max-tokens 16384 \
  --max-tool-turns 12 \
  --timeout 900 \
  --concurrency 6 \
  --checkpoint qwen4_bf16.ckpt.jsonl \
  --out-dir evals/bf16

# Isolated 77-task kv128k_repo KV-cache sweep
python3 -m quantcliff eval \
  --dataset /path/to/quantcliff_lite_300-test.parquet \
  --pillar kv128k_repo \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --label "Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB)" \
  --temperature 0.0 \
  --max-tokens 16384 \
  --timeout 900 \
  --concurrency 6 \
  --checkpoint qwen4_fp8_kvfp8.ckpt.jsonl \
  --out-dir evals/k1_fp8_kvfp8

# Generate paired comparison Markdown and JSON
python3 -m quantcliff compare \
  --reports evals/bf16/*.json evals/fp8/*.json evals/nvfp4/*.json \
            evals/q4km/*.json evals/oq3e/*.json evals/iq2xxs/*.json \
  --out-md qwen4_bpw_curve_compare.md \
  --out-json qwen4_bpw_curve_compare.json
```

Raw comparison artifacts are also published directly in [`nodelike/QuantCliff-128K`](https://github.com/nodelike/QuantCliff-128K/blob/main/results/qwen4_bpw_curve_compare.md) (`qwen4_bpw_curve_compare.md`, `qwen4_kv_sweep_compare.md`, and their paired JSONs).

---

## 7. Honest Limitations & What's Next

I want to be explicit about where the signal is rock-solid and where sample size or caps still leave error bars:

1. **`spec_decode_suite` has `N=32` in Lite-300 and hits the 16K completion cap.** On `N=32`, binomial 95% Wilson confidence intervals are wide: BF16 `25.0% (8/32)` is `[13.3%, 42.1%]`, `NVFP4` / `oQ3e-mtp` / `UD-IQ2_XXS` `15.6% (5/32)` are `[6.9%, 31.8%]`, and `UD-Q4_K_M` `6.2% (2/32)` is `[1.7%, 20.1%]`. More importantly, because Qwen4 thinks inside `<think>...</think>` before emitting code, **14 to 21 of the 32 `spec_decode_suite` tasks** hit `finish_reason="length"` at `16,384` tokens (`19/32` on BF16, `17/32` on FP8, `20/32` on NVFP4, `21/32` on `UD-Q4_K_M`, `19/32` on `oQ3e-mtp`, `14/32` on `UD-IQ2_XXS`). That means `UD-Q4_K_M`'s `6.2%` collapse is a strong hypothesis, not yet a closed case.
2. **Per-bucket `kv128k_repo` granularity (`N=18` to `20`).** On a 19-task 128K bucket, a single task flip shifts the percentage by `5.3 pp`. The aggregate 77-task KV comparison (`-6.5 pp` on `Q4_0-KV` with `6` regressions vs `1` improvement) and the 64K drop (`-15.0 pp`, `3` tasks) are clear, while individual 1-task differences across buckets (`89.5%` vs `94.7%`) sit inside single-task noise.
3. **Cross-engine vs isolated comparisons.** Three pairs are strictly single-variable controlled on the exact same GPU and serving engine: `BF16 vs FP8 vs NVFP4` (`vLLM`), `FP8 BF16-KV vs FP8 FP8-KV` (`vLLM`), and `UD-Q4_K_M F16-KV vs UD-Q4_K_M Q4_0-KV` (`llama.cpp`). By contrast, `oQ3e-mtp` runs on a different stack (Apple M5 32GB, `oMLX`, MLX quantization, MTP head, `affine8` KV), so its `+0.3 pp` vs BF16 reflects the full Apple Silicon local recipe rather than a pure weight-only ablation.
4. **Single-seed greedy decoding (`temperature=0.0`).** Every run is deterministic `pass@1` at `temperature=0.0`. As the `43/300` BF16-vs-FP8 flip count shows, small logit perturbations can branch thinking chains into different solutions, so paired overlap and multi-pillar deltas matter much more than any 1-point aggregate lead.

### What's Next

- **BF16-vs-BF16 repeat control & `ISTA-DASLab GSQ-RCO IQ3_S` (`3.50 bpw`) calibration columns:** Directly calibrating the MoE router noise floor on `QuantCliff-Lite-300` and adding the `GSQ-RCO IQ3_S` quant requested by `r/LocalLLM` readers (`u/EvolvingDior`, `u/pmttyji`).
- **Full `N=261` `spec_decode_suite` at `32K` output cap (`--max-tokens 32768`):** Re-running the entire 261-task long-horizon suite without 16K truncation to nail down the exact `NVFP4` vs `UD-Q4_K_M` vs `oQ3e-mtp` gap with tight confidence intervals.
- **Multi-architecture expansion on `QuantCliff-128K`:**
  - `Nanbeige4.3-3B` (2x looped dense architecture, BF16 vs quantized)
  - `Inkling-2-Mini` (3x looped MoE architecture)
  - `Gemma-4-26B-A4B-it` (post-training quantization vs official Google QAT checkpoints)

If you run `QuantCliff-Lite-300` on your own rig (EXL3, AWQ, FP8 on Hopper, MLX on M4/M5 Max, or `llama.cpp` `Q8_0` KV), open a PR with your JSON report in [`nodelike/QuantCliff-128K`](https://github.com/nodelike/QuantCliff-128K).
