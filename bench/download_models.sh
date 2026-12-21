#!/usr/bin/env bash
set -euo pipefail

CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
mkdir -p "$CACHE_DIR/MTP"

MAIN_URL="https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main/gemma-4-26B_q4_0-it.gguf"
MAIN_PATH="$CACHE_DIR/gemma-4-26B_q4_0-it.gguf"
MAIN_BYTES=14439363584

MTP_URL="https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
MTP_PATH="$CACHE_DIR/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
MTP_LINK="$CACHE_DIR/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
MTP_BYTES=461766816

Q2K_URL="https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q2_K.gguf"
Q2K_PATH="$CACHE_DIR/google_gemma-4-26B-A4B-it-Q2_K.gguf"
Q2K_BYTES=10951927936

file_size() {
    stat -f%z "$1" 2>/dev/null || stat -c%s "$1"
}

verify_gguf() {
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
print(f"Verified {path}: magic=GGUF v{ver}, tensors={n_tensors}, kv={n_kv}")
' "$file"
}

download_resumable() {
    local url="$1"
    local dest="$2"
    local expected_bytes="$3"
    if [[ -f "$dest" ]]; then
        local cur
        cur=$(file_size "$dest")
        if [[ "$cur" -eq "$expected_bytes" ]]; then
            echo "Already downloaded: $dest ($cur bytes)"
            return 0
        fi
    fi
    echo "Downloading $url -> $dest"
    curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$dest" "$url"
}

download_resumable "$MTP_URL" "$MTP_PATH" "$MTP_BYTES"
verify_gguf "$MTP_PATH" "$MTP_BYTES"
ln -sf "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf" "$MTP_LINK"

download_resumable "$MAIN_URL" "$MAIN_PATH" "$MAIN_BYTES"
verify_gguf "$MAIN_PATH" "$MAIN_BYTES"

if [[ "${LOOPY_SKIP_Q2:-0}" != "1" ]]; then
    download_resumable "$Q2K_URL" "$Q2K_PATH" "$Q2K_BYTES"
    verify_gguf "$Q2K_PATH" "$Q2K_BYTES"
fi

echo "All models downloaded and verified in $CACHE_DIR"
