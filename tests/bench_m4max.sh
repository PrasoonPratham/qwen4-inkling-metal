#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

echo "=== 1. FP64 CPU Reference Tests ==="
python3 "${ROOT_DIR}/tests/test_reference.py"

echo ""
echo "=== 2. Tokenizer & Chat Template Tests ==="
python3 "${ROOT_DIR}/tests/test_tokenizer.py"

echo ""
echo "=== 3. Metal Kernel Verification & M4 Max GEMV Bandwidth ==="
cmake --build "${BUILD_DIR}" --target test_kernels
"${BUILD_DIR}/test_kernels"

if [[ -x "${BUILD_DIR}/qwen4" ]] && ls "${ROOT_DIR}"/model/model-*.safetensors >/dev/null 2>&1; then
    echo ""
    echo "=== 4. End-to-End Benchmarks (Raw vs MTP vs DFlash2) ==="
    for mode in off mtp dflash2; do
        echo "--- Mode: --spec ${mode} ---"
        "${BUILD_DIR}/qwen4" \
            --model "${ROOT_DIR}/model" \
            --spec "${mode}" \
            --temp 0 \
            --bench \
            --bench-prompt 512 \
            --bench-gen 128
    done
else
    echo ""
    echo "[SKIP] End-to-end qwen4 binary or model shards not ready yet."
fi
