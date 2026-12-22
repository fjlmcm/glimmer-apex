#!/usr/bin/env bash
# Glimmer-Apex v0.3.0 · Bare-Metal Linux NVIDIA GPU One-Click Launcher (General Generation + Native Decision Engine)
# Supports: RTX 3090 (24G) | RTX 4090 (24G / 1M+ViT via KV_BITS=4) | 2x RTX 4090 (48G via GLIMMER_TP=2)
#           RTX 4090/4090D (48G Modded -> 206,971 decisions/h & 7.06M KV!) | RTX 5090 (32G sm_120a NVFP4) | L4 | A100 | H100 | PRO 6000 (96G)
# Works on local Ubuntu/Debian workstations, RunPod, Vast.ai, Lambda, or Docker GPU containers.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_PATH="${LOOPY_BIN:-$ROOT/bin/loopy-linux-x64}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-1048576}"
CVEC_SCALE="${CVEC_SCALE:-0.0}"     # Set CVEC_SCALE=1.0 to fuse 51-layer orthogonal control vectors
ENABLE_VISION="${ENABLE_VISION:-1}" # Keep 1 for 50-layer ViT; set 0 on 24GB GPUs for extra FP8 KV headroom
KV_BITS="${KV_BITS:-}"              # Optional: 4 (NF4_64 -> unlocks FULL 1,048,576 1M + ViT + 16 slots on 24GB RTX 4090!), 8 (FP8 default), or 16
GLIMMER_TP="${GLIMMER_TP:-1}"       # Set GLIMMER_TP=2 for Zero-NCCL CUDA P2P / Mapped-Ring Tensor Parallelism across 2 GPUs
MEGA_KV_POOL="${MEGA_KV_POOL:-0}"   # Set MEGA_KV_POOL=1 to expand shared Paged KV pool across all remaining GPU VRAM (3.4M-7.06M tokens on 48GB!)
DECISION_MODE="${DECISION_MODE:-0}" # Set DECISION_MODE=1 for dedicated POST /v1/decide Mega-Pool (--spec off --mega-pool, skips DFlash-2 VRAM)

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[glimmer-apex] Error: nvidia-smi not found. A CUDA-capable NVIDIA GPU (sm_80+) is required." >&2
  exit 1
fi

GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' \r\n')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' \r\n')"
CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"

if [[ "$CC_RAW" -lt 80 ]]; then
  echo "[glimmer-apex] Error: GPU '$GPU_NAME' (sm_$CC_RAW) is older than Ampere sm_80." >&2
  exit 1
fi
if [[ "$GLIMMER_TP" == "2" ]] && (( GPU_COUNT < 2 )); then
  echo "[glimmer-apex] Error: GLIMMER_TP=2 requested, but only ${GPU_COUNT} GPU detected." >&2
  exit 1
fi

EFF_VRAM_MIB="$VRAM_MIB"
if [[ "$GLIMMER_TP" == "2" ]]; then
  EFF_VRAM_MIB=$(( VRAM_MIB * 2 ))
fi

# Auto-select empirically verified slot ceiling based on physical VRAM unless overridden by GLIMMER_PARALLEL.
if [[ -n "${GLIMMER_PARALLEL:-}" ]]; then
  PARALLEL="$GLIMMER_PARALLEL"
elif [[ "$GLIMMER_TP" == "2" ]] && (( EFF_VRAM_MIB >= 46000 )); then
  PARALLEL=64   # 2x 24GB RTX 4090 / 3090 (48GB TP=2) -> 64 slots + ViT-50 + DFlash-2 + full 1,048,576 (1M) FP8 KV
elif (( VRAM_MIB >= 70000 )); then
  PARALLEL=64   # 80GB H100 / A100-80G / 96GB RTX PRO 6000 Blackwell -> 64-slot sweet spot (~1,816+ tok/s + full 1M KV)
elif (( VRAM_MIB >= 46000 )); then
  PARALLEL=96   # 48GB Modded RTX 4090/4090D / L40S / RTX 6000 Ada -> 96-slot peak (~1,343 tok/s + full 1M or 3.05M-3.80M Mega-KV)
elif (( VRAM_MIB >= 38000 )); then
  PARALLEL=32   # 40GB A100 -> full 1M context + Q8_32 ViT + 32 slots
elif (( VRAM_MIB >= 30000 )); then
  PARALLEL=64   # 32GB RTX 5090 (v0.2.0) -> 64 slots + Q8_32 ViT-50 + 16-slot DFlash-2 + full 1,048,576 (1M) FP8 KV in 29.3 GiB (2,073 tok/s!)
else
  PARALLEL=16   # 24GB RTX 4090 / 3090 / L4 -> 16 slots + Q8_32 ViT-50 + 571K FP8 KV (or FULL 1,048,576 1M KV with KV_BITS=4!)
fi

if [[ "$DECISION_MODE" == "1" ]]; then
  MEGA_KV_POOL=1
  echo "[glimmer-apex] DECISION_MODE=1 enabled: Dedicated 0-Decode Decision Mega-Pool (--spec off --mega-pool)"
fi

echo "[glimmer-apex] Detected GPU: $GPU_NAME (${VRAM_MIB} MiB x ${GLIMMER_TP}, sm_${CC_RAW}) | MODE=$([[ "$DECISION_MODE" == "1" ]] && echo decision || echo general+hybrid) | CTX=$CTX_SIZE | PARALLEL=$PARALLEL | TP=$GLIMMER_TP | KV_BITS=${KV_BITS:-8} | MEGA_POOL=$MEGA_KV_POOL | VISION=$ENABLE_VISION"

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
PID_D=""
if [[ "$DECISION_MODE" != "1" ]]; then
  dl dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" &
  PID_D=$!
fi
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
[[ -n "$PID_D" ]] && wait "$PID_D"
[[ -n "$PID_V" ]] && wait "$PID_V"
[[ -n "$PID_C" ]] && wait "$PID_C"

EXTRA_ARGS=()
if [[ "$DECISION_MODE" == "1" ]]; then
  EXTRA_ARGS+=(--spec off --mega-pool)
else
  EXTRA_ARGS+=(--assistant "$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
  if [[ "$MEGA_KV_POOL" == "1" ]]; then
    EXTRA_ARGS+=(--mega-pool)
  fi
fi
if [[ "$ENABLE_VISION" == "1" ]]; then
  EXTRA_ARGS+=(--mmproj "$MODEL_DIR/mmproj/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
else
  export LOOPY_GLIMMER_MMPROJ=off
fi
if [[ "$CVEC_SCALE" != "0" && "$CVEC_SCALE" != "0.0" ]]; then
  EXTRA_ARGS+=(--cvec "$MODEL_DIR/Muse-Glimmer-1.5-30B-refusal-direction.gguf" --cvec-scale "$CVEC_SCALE")
fi
if [[ -n "$KV_BITS" ]]; then
  EXTRA_ARGS+=(--kv-bits "$KV_BITS")
fi
if [[ "$GLIMMER_TP" != "1" && -n "$GLIMMER_TP" ]]; then
  EXTRA_ARGS+=(--tp "$GLIMMER_TP")
fi

export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:/usr/local/cuda-12.8/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
echo "[glimmer-apex] Starting OpenAI Chat + Native /v1/decide API & Web UI on http://${HOST}:${PORT} ..."
exec "$BIN_PATH" serve "$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  "${EXTRA_ARGS[@]}" \
  --model-alias Muse-Glimmer-1.5-30B-Apex \
  --host "$HOST" \
  --port "$PORT" \
  --ctx-size "$CTX_SIZE" \
  --parallel "$PARALLEL" \
  --max-tokens 8192 \
  --default-reasoning-effort high
