# Apple M5 (32 GB, 153 GB/s)

## Qwen4-35B-A3B (`oQ3e-mtp`) on oMLX

- **Model:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`95e250a45e26d247056b33964ccea908bc3ac1cf`, 28.74 GB on disk, 56.8B total incl. PLE N-gram table and 2B MTP head)
- **Engine:** oMLX `v0.8.6rc1` (release commit `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7`; pinned `cp313` wheel in the recipe, with `cp311` and `cp312` wheels also available on the same GitHub release)
- **Config:** [`qwen4-35b-a3b-oq3e-mtp.json`](qwen4-35b-a3b-oq3e-mtp.json)
- **Launch ID:** `omlx-qwen4-35b-a3b-oq3e-mtp-128k`

### Registry Compliance and Design Notes

- **128K KV floor (`max_context_window: 131072`, `seqs: 1`):** `sybil-solutions/local-ai-registry` requires any card above 8 GB VRAM to hold at least 131,072 KV tokens (`ctx * seqs + 1024 * seqs >= 131072`). Setting `max_context_window` to `131072` with `seqs: 1` yields 132,096 KV tokens and clears the floor on 32 GB Apple Silicon.
- **Uncapped thinking and output:** `thinking_budget_enabled` is `false`, `thinking_budget_tokens` is removed, and `max_tokens` is omitted so neither reasoning nor final generation is artificially truncated during lab gates or real coding sessions.
- **Cache isolation (oMLX issue `#517`):** The launch command passes `--no-hf-cache`, `--no-cache`, and `--headless` alongside `HF_HUB_OFFLINE=1` and `OMLX_HF_CACHE_ENABLED=false`. This prevents oMLX from scanning the ambient Hugging Face cache, serving stale models, or inflating prefill metrics via prefix caching across runs.
- **Measured host needs:** `needs.disk_gb` is set to `29` on `fast_storage: "nvme"` (for PLE SSD offload), and `needs.host_ram_gb` is set to `30` based on the live 128K run (`22.35 GiB` peak oMLX Metal+CPU footprint, `26.21 GiB` peak host wired, `29.55 GiB` peak host used est). On a desktop 32 GB Mac running background apps, set oMLX `memory_guard_tier` to `aggressive` so the 106K+ cold prefill clears the preflight guard cleanly.

### Verified 6-Gate Lab Results

All 6 `sybil-solutions/local-ai-registry` lab gates passed uncapped (`load chat reasoning tools context speed`) on Base Apple M5 32 GB (`10`-core GPU, `153 GB/s`) with hot and SSD prefix caches cleared before the run:

| Metric | Measured Value |
| :--- | :--- |
| Overall Lab Gates | **PASS** (`6/6`: `load`, `chat`, `reasoning`, `tools`, `context`, `speed`) |
| Context / KV | `131,072` ctx x `1` seq (`132,096` KV tokens; `106,264` cold prompt tokens recalled exact vault code `58213`) |
| Cold Prefill (106K tokens) | **898.4 tok/s** (`118.28s`) |
| Sustained Decode (30s window) | **44.8 tok/s** (`44.79 tok/s`, `1,347` tokenizer-counted tokens / `30.07s`, `2,057` total tokens) |
| TTFT (chat / speed) | `0.21s` / `1.536s` |
| Tool Call (2-turn `get_weather`) | **PASS** (`1.14s` + `2.27s`, echoed random 8-hex code) |
| Peak Server Footprint (Metal + CPU) | **22.35 GiB** (`26.21 GiB` peak host wired, `29.55 GiB` peak host used est) |
| Measured `needs.host_ram_gb` | `30` GB (`32 GB` unified memory Mac required) |
| Result Card / Raw JSON | [20261208-101019Z_apple-m5-32gb-qwen4.md](../../results/20261208-101019Z_apple-m5-32gb-qwen4.md) / [JSON](../../results/20261208-101019Z_apple-m5-32gb-qwen4.json) |

### Why these model flags matter on 32 GB

- `qwen4_ple_ssd_offload: true`: streams the 12-13 GB Per-Layer N-gram Embedding table from internal NVMe SSD via `mmap` instead of filling unified memory.
- `mtp_enabled: true`: uses the embedded 2B Lightning MTP head for speculative multi-token decode.
- `turboquant_kv_enabled: true` (`affine8`, 8-bit): cuts KV cache memory roughly in half so 128K context fits comfortably in 32 GB unified memory without hurting recall quality.
- `trust_remote_code: true`: required for Qwen4's custom tokenizer/processor files in the repo (along with the `omlx[grammar]` extra for `xgrammar`).
