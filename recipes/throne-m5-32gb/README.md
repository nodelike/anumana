# throne — Base Apple M5 (32 GB, 153 GB/s)

## Qwen4-35B-A3B (`oQ3e-mtp`) on oMLX

- **Model:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (28.74 GB on disk, 56.8B total incl. PLE N-gram table & 2B MTP head)
- **Engine:** oMLX `v0.8.6rc1`
- **Config:** [`qwen4-35b-a3b-oq3e-mtp.json`](qwen4-35b-a3b-oq3e-mtp.json)

### Why these flags matter on 32 GB
- `qwen4_ple_ssd_offload: true`: streams the ~12–13 GB Per-Layer N-gram Embedding table from SSD via `mmap` instead of filling unified memory.
- `mtp_enabled: true`: uses the embedded 2B Lightning MTP head for speculative multi-token decode.
- `turboquant_kv_enabled: true` (`affine8`, 8-bit): cuts KV cache RAM roughly in half for 64K context without hurting quality.
- `thinking_budget_enabled: true` (`8192`): keeps Qwen4 reasoning sharp while preventing runaway thinking loops on small coding edits.
- `trust_remote_code: true`: required for Qwen4's custom tokenizer/processor files in the repo.
