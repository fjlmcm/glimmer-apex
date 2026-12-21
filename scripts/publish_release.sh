#!/usr/bin/env bash
# Publish local verified multi-arch CUDA binary (bin/loopy-linux-x64.gz) to GitHub Releases.
# Usage: ./scripts/publish_release.sh [v0.1.0]
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-v0.1.0}"
BIN="$DIR/bin/loopy-linux-x64"
GZ="$DIR/bin/loopy-linux-x64.gz"
SUMS="$DIR/bin/SHA256SUMS.txt"

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: GitHub CLI ('gh') is not installed. Install with: brew install gh" >&2
  exit 1
fi

if [[ ! -f "$GZ" ]]; then
  if [[ -f "$BIN" ]]; then
    echo "[release] Compressing $BIN -> $GZ ..."
    gzip -6 -c "$BIN" > "$GZ"
  else
    echo "Error: Missing $GZ (and $BIN). Push tag '$TAG' to trigger GitHub Actions build instead." >&2
    exit 1
  fi
fi

(
  cd "$DIR/bin"
  if [[ -f "loopy-linux-x64" ]]; then
    shasum -a 256 loopy-linux-x64 loopy-linux-x64.gz > SHA256SUMS.txt
  else
    shasum -a 256 loopy-linux-x64.gz > SHA256SUMS.txt
  fi
)

echo "[release] Creating GitHub Release $TAG with multi-arch CUDA binary (sm_80/86/89/90/120a)..."
gh release create "$TAG" "$GZ" "$SUMS" \
  --title "Glimmer-Apex ($TAG) — Multi-Arch CUDA Binary (RTX 3090 / 4090 / 5090 / L4 / A100 / H100 / PRO 6000)" \
  --notes "Prebuilt stripped Linux x86_64 CUDA binary embedding native SASS across 5 NVIDIA generations: **sm_80 (A100)**, **sm_86 (RTX 3090)**, **sm_89 (RTX 4090 / L4)**, **sm_90 (H100)**, and **sm_120a (RTX 5090 / RTX PRO 6000 Blackwell)**.

Includes all 6 Glimmer-Apex breakthroughs (1M Paged FP8 KV + SWA Rings, Q8_32 BF16 Tensor-Core 50-Layer ViT, Zero-Re-Prefill 96-Slot Batching, L2-Fused Multinomial Sampling, and Kernel-Fused 51-Layer Control Vectors). Automatically fetched by \`./scripts/deploy_local_gpu.sh\`."
