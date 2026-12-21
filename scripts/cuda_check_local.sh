#!/usr/bin/env bash
# Compiles CUDA kernel files with real nvcc inside a local Docker image (no GPU needed) and runs
# the PDL SASS scan on the objects. Catches nvcc, ptxas and PDL load-rule problems before a box
# session. Usage:
#   scripts/cuda_check_local.sh [--arch 120a] [--suspects] [file.cu ...]
# Defaults to the Inkling kernel files. The image needs nvcc, ptxas, cuobjdump, nvdisasm and
# python3. Build it with LOOPY_CUDA_CHECK_IMAGE pointing at any CUDA 12.8+ toolkit image.
set -euo pipefail
export DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.41}"
IMAGE="${LOOPY_CUDA_CHECK_IMAGE:-loopy-cuda-check:latest}"
ARCH="120a"
SCAN_ARGS=(--summary)
FILES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch) ARCH="$2"; shift 2 ;;
        --suspects) SCAN_ARGS=(--suspects); shift ;;
        *) FILES+=("$1"); shift ;;
    esac
done
if [[ ${#FILES[@]} -eq 0 ]]; then
    FILES=(inkling2.cu inkling2_prefill.cu)
    for f in inkling2_attn.cu inkling2_prefill_attn.cu inkling2_dspark.cu inkling2_mega.cu inkling2_batch.cu; do
        [[ -f "crates/loopy-cuda/kernels/$f" ]] && FILES+=("$f")
    done
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${LOOPY_CUDA_CHECK_OUT:-$ROOT/target/cuda_check}"
mkdir -p "$OUT"
rm -f "$OUT"/*.o "$OUT"/*.log
docker run --rm -v "$ROOT:/repo:ro" -v "$OUT:/o" "$IMAGE" bash -c '
set -u
arch="$1"; shift
cd /repo/crates/loopy-cuda/kernels
fail=0
for f in "$@"; do
    extra=""
    [[ "$f" == "inkling2.cu" || "$f" == "inkling2_attn.cu" || "$f" == "inkling2_dspark.cu" || "$f" == "qwen4_ref_f64.cu" ]] && extra="--fmad=false"
    if nvcc -c -O3 -std=c++17 --generate-line-info -Xcompiler -fPIC -I. \
        -gencode "arch=compute_${arch},code=sm_${arch}" $extra -Xptxas -warn-spills \
        "$f" -o "/o/$f.o" > "/o/$f.log" 2>&1; then
        echo "nvcc ok   $f ($(grep -c -i warning "/o/$f.log" || true) warnings)"
    else
        echo "nvcc FAIL $f"; sed -n 1,60p "/o/$f.log"; fail=1
    fi
done
exit $fail
' _ "$ARCH" "${FILES[@]}"
docker run --rm -v "$ROOT:/repo:ro" -v "$OUT:/o" "$IMAGE" \
    python3 /repo/scripts/pdl_sass_scan.py /o "${SCAN_ARGS[@]}"
