#!/usr/bin/env bash
# Download and verify bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf (34.746 GiB).
set -euo pipefail

CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
mkdir -p "$CACHE_DIR"

QWEN4_URL="${LOOPY_QWEN4_URL:-https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf}"
QWEN4_PATH="$CACHE_DIR/Qwen4-35B-A3B-Q4_K_M.gguf"
QWEN4_BYTES=37308182816
MIN_FREE_GB="${LOOPY_QWEN4_MIN_FREE_GB:-60}"

file_size() {
    stat -f%z "$1" 2>/dev/null || stat -c%s "$1"
}

free_space_bytes() {
    python3 -c '
import shutil, sys
print(shutil.disk_usage(sys.argv[1]).free)
' "$1"
}

verify_qwen4_gguf() {
    local file="$1"
    local expected_bytes="$2"
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Missing file: $file" >&2
        return 1
    fi
    local actual_bytes
    actual_bytes=$(file_size "$file")
    if [[ "$actual_bytes" -ne "$expected_bytes" ]]; then
        echo "ERROR: Size mismatch for $file: got $actual_bytes bytes, expected $expected_bytes bytes" >&2
        return 1
    fi
    python3 -c '
import struct, sys
path = sys.argv[1]
with open(path, "rb") as f:
    magic = f.read(4)
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    assert magic == b"GGUF", f"Bad GGUF magic: {magic!r}"
    assert ver == 3, f"Unexpected GGUF version: {ver}"
    # Read first 64 KiB of KV metadata to confirm qwen4exp architecture string is present.
    head = f.read(65536)
    assert b"qwen4exp" in head, "GGUF header does not contain qwen4exp architecture"
print(f"Verified {path}: magic=GGUF v{ver}, arch=qwen4exp, tensors={n_tensors}, kv={n_kv}, bytes={sys.argv[2]}")
' "$file" "$actual_bytes"
}

cur_bytes=0
if [[ -f "$QWEN4_PATH" ]]; then
    cur_bytes=$(file_size "$QWEN4_PATH")
fi

if [[ "$cur_bytes" -eq "$QWEN4_BYTES" ]]; then
    echo "Already downloaded: $QWEN4_PATH ($cur_bytes bytes)"
    verify_qwen4_gguf "$QWEN4_PATH" "$QWEN4_BYTES"
    exit 0
fi

free_bytes=$(free_space_bytes "$CACHE_DIR")
free_gb=$((free_bytes / 1000000000))
remaining_bytes=$((QWEN4_BYTES - cur_bytes))
if [[ "$remaining_bytes" -lt 0 ]]; then
    echo "Existing file ($cur_bytes bytes) is larger than expected ($QWEN4_BYTES bytes); removing before re-download." >&2
    rm -f "$QWEN4_PATH"
    cur_bytes=0
    remaining_bytes="$QWEN4_BYTES"
fi

# Require >= MIN_FREE_GB free when starting fresh, or >= remaining + 22 GB headroom when resuming.
min_needed_bytes=$((MIN_FREE_GB * 1000000000))
if [[ "$cur_bytes" -gt 0 ]]; then
    resume_needed=$((remaining_bytes + 22000000000))
    if [[ "$resume_needed" -lt "$min_needed_bytes" ]]; then
        min_needed_bytes="$resume_needed"
    fi
fi

if [[ "$free_bytes" -lt "$min_needed_bytes" ]]; then
    echo "ERROR: Insufficient disk space in $CACHE_DIR: ${free_gb} GB free, need at least $((min_needed_bytes / 1000000000)) GB." >&2
    exit 1
fi

echo "Disk check OK: ${free_gb} GB free in $CACHE_DIR."
echo "Downloading $QWEN4_URL -> $QWEN4_PATH"
curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$QWEN4_PATH" "$QWEN4_URL"
verify_qwen4_gguf "$QWEN4_PATH" "$QWEN4_BYTES"
echo "Qwen4-35B-A3B Q4_K_M ready at $QWEN4_PATH"
