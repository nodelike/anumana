#!/usr/bin/env bash
# Idempotent one-command bootstrap for Anumana-KernelLab Campaign 02 on Colab G4 (RTX PRO 6000, sm_120).
# Usage:
#   bash setup_colab_g4.sh [--exl3-dir /tmp/kernellab-c02-exl3] [--install-flashinfer]

set -euo pipefail

EXL3_DIR="/tmp/kernellab-c02-exl3"
INSTALL_FLASHINFER=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exl3-dir)
            EXL3_DIR="$2"
            shift 2
            ;;
        --install-flashinfer)
            INSTALL_FLASHINFER=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

echo "=== Campaign 02 Colab G4 Bootstrap ==="
echo "[1/6] Checking GPU, CUDA toolchain, and compute-sanitizer..."
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH." >&2
    exit 1
fi
nvcc --version

if ! command -v compute-sanitizer >/dev/null 2>&1; then
    echo "ERROR: compute-sanitizer not found in PATH." >&2
    exit 1
fi
compute-sanitizer --version

python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not available in PyTorch"
dev = torch.cuda.current_device()
props = torch.cuda.get_device_properties(dev)
cc = f"{props.major}.{props.minor}"
print(f"PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda} | GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, {props.total_memory / (1024**3):.1f} GiB)")
if props.major < 12:
    print(f"WARNING: Expected Blackwell sm_120 (got sm_{props.major}{props.minor}); native e2m1x2 PTX path will use fallback.")
PY

echo "[2/6] Verifying ExLlamaV3 checkout at ${EXL3_DIR}..."
if [[ ! -f "${EXL3_DIR}/setup.py" ]]; then
    echo "Cloning turboderp-org/exllamav3 and fetching PR #738..."
    git clone https://github.com/turboderp-org/exllamav3.git "${EXL3_DIR}"
    git -C "${EXL3_DIR}" fetch origin pull/738/head:feat/sm120-fused-nvfp4-decode
    git -C "${EXL3_DIR}" checkout feat/sm120-fused-nvfp4-decode
    echo "NOTE: Sync or apply our Campaign 02 kernel files into ${EXL3_DIR} before building if running on a fresh host."
elif [[ -d "${EXL3_DIR}/.git" ]]; then
    echo "Found existing git repo at ${EXL3_DIR} (branch: $(git -C "${EXL3_DIR}" rev-parse --abbrev-ref HEAD), HEAD: $(git -C "${EXL3_DIR}" rev-parse --short HEAD))."
else
    echo "Found synced source tree at ${EXL3_DIR}."
fi

echo "[3/6] Installing Python build dependencies (ninja, packaging, safetensors, tokenizers)..."
python3 -m pip install -q --upgrade ninja packaging safetensors tokenizers marisa-trie

echo "[4/6] Building exllamav3_ext with TORCH_CUDA_ARCH_LIST=12.0a (enables native Blackwell e2m1x2 PTX)..."
export TORCH_CUDA_ARCH_LIST="12.0a"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
pushd "${EXL3_DIR}" >/dev/null
python3 -m pip install --no-build-isolation --no-deps -e .
popd >/dev/null

echo "[5/6] Verifying fused NVFP4 CUDA extension symbols..."
python3 - <<'PY'
import torch
from exllamav3.ext import exllamav3_ext as ext

required = [
    "nvfp4_quant_cache_paged",
    "nvfp4_dequant_cache_paged",
    "nvfp4_paged_attn_decode",
    "nvfp4_qsa_sparse_attn",
    "nvfp4_attn_workspace_sizes",
    "nvfp4_attn_choose_splits",
]
missing = [name for name in required if not hasattr(ext, name)]
assert not missing, f"Missing extension symbols: {missing}"
print("Verified extension symbols:", ", ".join(required))
PY

echo "[6/6] Checking FlashInfer XQA NVFP4 availability (Rule #120 external SM120 baseline)..."
if [[ "${INSTALL_FLASHINFER}" -eq 1 ]]; then
    python3 -m pip install -q flashinfer-python || echo "WARNING: flashinfer-python pip install failed; continuing without FlashInfer."
fi

python3 - <<'PY'
import importlib
try:
    fi = importlib.import_module("flashinfer")
    ver = getattr(fi, "__version__", "unknown")
    has_xqa = hasattr(fi, "xqa") or hasattr(fi, "decode")
    print(f"FlashInfer installed: version={ver}, decode/xqa_attr={has_xqa}")
    try:
        from flashinfer.xqa import xqa as _xqa_fn
        print("FlashInfer XQA callable found: flashinfer.xqa.xqa")
    except Exception as e:
        print(f"FlashInfer XQA direct module note: {e}")
except ImportError:
    print("FlashInfer not installed. Pass --install-flashinfer or install flashinfer-python to enable the FlashInfer XQA NVFP4 roofline baseline.")
PY

echo "=== Bootstrap complete ==="
