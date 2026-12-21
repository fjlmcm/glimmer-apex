#!/usr/bin/env bash
# Glimmer-Apex · Bare-Metal Linux NVIDIA GPU One-Click Launcher
# Supports: RTX 3090 (24G) | RTX 4090 (24G) | RTX 4090/4090D (48G Modded) | RTX 5090 (32G) | L4 (24G ECC) | A100 | H100 | RTX PRO 6000 (96G)
# Works on local Ubuntu/Debian workstations, RunPod, Vast.ai, Lambda, or Docker GPU containers.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_PATH="${LOOPY_BIN:-$ROOT/bin/loopy-linux-x64}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-1048576}"
CVEC_SCALE="${CVEC_SCALE:-0.0}"     # Set CVEC_SCALE=1.0 to fuse 51-layer orthogonal control vectors
ENABLE_VISION="${ENABLE_VISION:-1}" # Set ENABLE_VISION=0 on 24GB GPUs to unlock ~789K-964K physical KV tokens
MEGA_KV_POOL="${MEGA_KV_POOL:-0}"   # Set MEGA_KV_POOL=1 on >=48GB GPUs to expand shared KV pool beyond 1M (e.g. 3.05M-3.80M tokens on 48GB!)

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[glimmer-apex] Error: nvidia-smi not found. A CUDA-capable NVIDIA GPU (sm_80+) is required." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' \r\n')"
CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"

if [[ "$CC_RAW" -lt 80 ]]; then
  echo "[glimmer-apex] Error: GPU '$GPU_NAME' (sm_$CC_RAW) is older than Ampere sm_80." >&2
  exit 1
fi

# Auto-select empirically verified slot ceiling based on physical VRAM unless overridden by GLIMMER_PARALLEL.
if [[ -n "${GLIMMER_PARALLEL:-}" ]]; then
  PARALLEL="$GLIMMER_PARALLEL"
elif (( VRAM_MIB >= 70000 )); then
  PARALLEL=64   # 80GB H100 / A100-80G / 96GB RTX PRO 6000 Blackwell -> 64-slot sweet spot (~1,816 tok/s + full 1M KV)
elif (( VRAM_MIB >= 46000 )); then
  PARALLEL=96   # 48GB Modded RTX 4090/4090D / L40S / RTX 6000 Ada -> 96-slot peak (~1,343 tok/s + full 1M or 3.05M-3.80M Mega-KV)
elif (( VRAM_MIB >= 38000 )); then
  PARALLEL=32   # 40GB A100 -> full 1M context + Q8_32 ViT + 32 slots
elif (( VRAM_MIB >= 30000 )); then
  if [[ "$ENABLE_VISION" == "0" ]]; then
    PARALLEL=64 # 32GB RTX 5090 Text-Only -> 64 slots + full 1,048,576 (1M) KV in 29.1 GiB (~1,785 tok/s)
  else
    PARALLEL=48 # 32GB RTX 5090 Multimodal -> 48 slots + Q8_32 ViT-50 + full 1,048,576 (1M) KV in 30.2 GiB
  fi
else
  PARALLEL=16   # 24GB RTX 4090 / RTX 3090 / L4 -> 16 slots + Q8_32 ViT-50 + 211K-446K KV (or 581K-816K with ENABLE_VISION=0)
fi

if [[ "$MEGA_KV_POOL" == "1" ]] && [[ -z "${LOOPY_GLIMMER_TOTAL_PAGES:-}" ]] && (( VRAM_MIB >= 45000 )); then
  VIS_MIB=2260
  [[ "$ENABLE_VISION" == "0" ]] && VIS_MIB=0
  # Base 30B (16.9G) + DFlash-2 (2.25G) + runtime/CUDA-Graph reserve (2.2G) + SWA rings (78 MiB/slot)
  AVAIL_KV_MIB=$(( VRAM_MIB - 21900 - VIS_MIB - PARALLEL * 79 ))
  if (( AVAIL_KV_MIB > 6656 )); then
    export LOOPY_GLIMMER_TOTAL_PAGES=$(( AVAIL_KV_MIB * 1000 / 1625 ))
    echo "[glimmer-apex] MEGA_KV_POOL=1 enabled: expanding shared Paged FP8 KV pool to ${LOOPY_GLIMMER_TOTAL_PAGES} pages ($(( LOOPY_GLIMMER_TOTAL_PAGES * 256 )) physical tokens)"
  fi
fi

echo "[glimmer-apex] Detected GPU: $GPU_NAME (${VRAM_MIB} MiB, sm_${CC_RAW}) | CTX=$CTX_SIZE | PARALLEL=$PARALLEL | VISION=$ENABLE_VISION | CVEC_SCALE=$CVEC_SCALE"

resolve_release_url() {
  if [[ -n "${LOOPY_RELEASE_URL:-}" ]]; then
    echo "$LOOPY_RELEASE_URL"
    return 0
  fi
  local origin slug
  origin="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
  if [[ "$origin" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
    slug="${BASH_REMATCH[1]}"
    echo "https://github.com/${slug}/releases/latest/download/loopy-linux-x64.gz"
    return 0
  fi
  echo ""
}

if [[ ! -x "$BIN_PATH" ]]; then
  mkdir -p "$(dirname "$BIN_PATH")"
  REL_URL="$(resolve_release_url)"
  if [[ -f "${BIN_PATH}.gz" ]]; then
    echo "[glimmer-apex] Extracting local ${BIN_PATH}.gz ..."
    gunzip -c "${BIN_PATH}.gz" > "$BIN_PATH"
    chmod +x "$BIN_PATH"
  elif [[ -n "$REL_URL" ]] && curl -fsSL --retry 3 "$REL_URL" | gunzip > "${BIN_PATH}.tmp" 2>/dev/null; then
    mv "${BIN_PATH}.tmp" "$BIN_PATH"
    chmod +x "$BIN_PATH"
    echo "[glimmer-apex] Downloaded prebuilt multi-arch CUDA binary from $REL_URL"
  else
    rm -f "${BIN_PATH}.tmp"
    echo "[glimmer-apex] Building native CUDA binary from source for sm_${CC_RAW}..."
    ARCH="$CC_RAW"
    [[ "$ARCH" == "120" ]] && ARCH="120a"
    if ! command -v cargo >/dev/null 2>&1; then
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
      export PATH="$HOME/.cargo/bin:$PATH"
    fi
    (
      cd "$ROOT"
      LOOPY_CUDA_ARCHS="$ARCH" cargo build --release --features cuda --bin loopy
      strip target/release/loopy
      cp target/release/loopy "$BIN_PATH"
      chmod +x "$BIN_PATH"
    )
  fi
fi

mkdir -p "$MODEL_DIR"
AUTH_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

dl() {
  local out="$MODEL_DIR/$1" url="$2"
  if [[ ! -s "$out" ]]; then
    echo "[dl] Downloading $1 ..."
    curl -fsSL --retry 4 --retry-delay 2 "${AUTH_ARGS[@]}" -o "${out}.part" "$url"
    mv "${out}.part" "$out"
    echo "[dl] Completed $1"
  fi
}

dl Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" &
PID_M=$!
dl dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" &
PID_D=$!
PID_V=""
if [[ "$ENABLE_VISION" == "1" ]]; then
  mkdir -p "$MODEL_DIR/mmproj"
  dl mmproj/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" &
  PID_V=$!
fi
PID_C=""
if [[ "$CVEC_SCALE" != "0" && "$CVEC_SCALE" != "0.0" ]]; then
  dl Muse-Glimmer-1.5-30B-refusal-direction.gguf "https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction/resolve/main/Muse-Glimmer-1.5-30B-refusal-direction.gguf" &
  PID_C=$!
fi

wait "$PID_M"
wait "$PID_D"
[[ -n "$PID_V" ]] && wait "$PID_V"
[[ -n "$PID_C" ]] && wait "$PID_C"

EXTRA_ARGS=()
if [[ "$ENABLE_VISION" == "1" ]]; then
  EXTRA_ARGS+=(--mmproj "$MODEL_DIR/mmproj/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
else
  export LOOPY_GLIMMER_MMPROJ=off
fi
if [[ "$CVEC_SCALE" != "0" && "$CVEC_SCALE" != "0.0" ]]; then
  EXTRA_ARGS+=(--cvec "$MODEL_DIR/Muse-Glimmer-1.5-30B-refusal-direction.gguf" --cvec-scale "$CVEC_SCALE")
fi

export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
echo "[glimmer-apex] Starting OpenAI API & Web UI on http://${HOST}:${PORT} ..."
exec "$BIN_PATH" serve "$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --assistant "$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  "${EXTRA_ARGS[@]}" \
  --model-alias Muse-Glimmer-1.5-30B-Apex \
  --host "$HOST" \
  --port "$PORT" \
  --ctx-size "$CTX_SIZE" \
  --parallel "$PARALLEL" \
  --max-tokens 8192 \
  --default-reasoning-effort high
