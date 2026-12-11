#!/usr/bin/env bash
# Runs all 4 NVIDIA compute-sanitizer tools (memcheck, racecheck, initcheck, synccheck)
# against dense (including D=512, gate, v_head_dim<head_dim), QSA sparse (including D=512,
# gate, v_head_dim<head_dim), raw CUDA Graphs, and BC_Attention QSA NVFP4 graph capture +
# replay (bsz=1 & bsz>1 + dynamic block-table width growth).
# Exits non-zero on ANY error reported by any tool.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIFY_SCRIPT="${SCRIPT_DIR}/verify_sanitizer_and_parity.py"
LOG_DIR="${1:-/tmp/kernellab-c02-sanitizer-logs}"
mkdir -p "${LOG_DIR}"

if ! command -v compute-sanitizer >/dev/null 2>&1; then
    echo "ERROR: compute-sanitizer not found in PATH." >&2
    exit 1
fi

echo "=== Campaign 02: 4-Tool compute-sanitizer Gate ==="
echo "Verify script: ${VERIFY_SCRIPT}"
echo "Log directory: ${LOG_DIR}"

TOOLS=("memcheck" "racecheck" "initcheck" "synccheck")
FAILED=0

for tool in "${TOOLS[@]}"; do
    LOG_FILE="${LOG_DIR}/sanitizer_${tool}.log"
    EXTRA_FLAGS=()
    if [[ "${tool}" == "memcheck" ]]; then
        # Upstream ExLlamaV3 Graph::capture_end() (graph.cu:148) intentionally probes
        # cudaGraphKernelNodeGetParams() and catches cudaErrorInvalidDeviceFunction to detect
        # Driver-API (Triton QSA indexer) graph nodes before falling back to cuGraphKernelNodeGetParams().
        # Disable runtime API-return reporting so memcheck focuses strictly on GPU memory safety.
        EXTRA_FLAGS+=(--leak-check=no --report-api-errors=no)
    elif [[ "${tool}" == "racecheck" ]]; then
        EXTRA_FLAGS+=(--racecheck-report=all)
    elif [[ "${tool}" == "initcheck" ]]; then
        EXTRA_FLAGS+=(--check-api-memory-access=yes)
    fi

    echo ""
    echo "--- Running compute-sanitizer --tool ${tool} ---"
    set +e
    compute-sanitizer \
        --tool "${tool}" \
        "${EXTRA_FLAGS[@]}" \
        --error-exitcode=1 \
        --print-limit=50 \
        python3 "${VERIFY_SCRIPT}" --mode sanitizer \
        > "${LOG_FILE}" 2>&1
    RC=$?
    set -e

    if [[ ${RC} -ne 0 ]]; then
        echo "[FAIL] compute-sanitizer --tool ${tool} exited with code ${RC} (see ${LOG_FILE})"
        tail -n 40 "${LOG_FILE}"
        FAILED=1
    else
        SUMMARY_LINE="$(grep -E "ERROR SUMMARY|RACECHECK SUMMARY|PASS:" "${LOG_FILE}" | tail -n 3 || true)"
        echo "[PASS] compute-sanitizer --tool ${tool}"
        if [[ -n "${SUMMARY_LINE}" ]]; then
            echo "${SUMMARY_LINE}"
        fi
    fi
done

echo ""
if [[ ${FAILED} -ne 0 ]]; then
    echo "=== SANITIZER GATE FAILED ==="
    exit 1
fi

echo "=== ALL 4 COMPUTE-SANITIZER TOOLS PASSED WITH 0 ERRORS ==="
