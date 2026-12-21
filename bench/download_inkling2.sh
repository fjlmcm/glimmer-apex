#!/usr/bin/env bash
# Download and verify ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf (16.417 GiB).
# NVFP4 experts on layers 0-19, Q8_0 for every other weight matrix, F32 loop controllers.
# Then the DSpark drafter unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf (481 MiB),
# which `--spec mtp --assistant <drafter>` uses. LOOPY_INKLING2_DSPARK=0 skips it.
set -euo pipefail

CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
mkdir -p "$CACHE_DIR"

INKLING2_URL="${LOOPY_INKLING2_URL:-https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-NVFP4.gguf}"
INKLING2_PATH="$CACHE_DIR/Inkling-2-Mini-NVFP4.gguf"
INKLING2_BYTES=17627963488
# LFS object id of the file on Hugging Face. Checked only with LOOPY_INKLING2_VERIFY_SHA=1,
# because hashing 17.6 GB takes about a minute.
INKLING2_SHA256="d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37"
MIN_FREE_GB="${LOOPY_INKLING2_MIN_FREE_GB:-30}"

DSPARK_URL="${LOOPY_INKLING2_DSPARK_URL:-https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf}"
DSPARK_PATH="$CACHE_DIR/dspark-Inkling-2-Mini-Q8_0.gguf"
DSPARK_BYTES=503889952
DSPARK_SHA256="3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"

file_size() {
    stat -f%z "$1" 2>/dev/null || stat -c%s "$1"
}

free_space_bytes() {
    python3 -c '
import shutil, sys
print(shutil.disk_usage(sys.argv[1]).free)
' "$1"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

verify_inkling2_gguf() {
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
    # general.architecture is the first key, so the first 64 KiB of metadata holds the string.
    head = f.read(65536)
    assert b"inkling2_loop" in head, "GGUF header does not contain inkling2_loop architecture"
    assert n_tensors == 744, f"Expected 744 tensors, found {n_tensors}"
print(f"Verified {path}: magic=GGUF v{ver}, arch=inkling2_loop, tensors={n_tensors}, kv={n_kv}, bytes={sys.argv[2]}")
' "$file" "$actual_bytes"
    if [[ "${LOOPY_INKLING2_VERIFY_SHA:-0}" == "1" ]]; then
        local actual_sha
        actual_sha=$(sha256_of "$file")
        if [[ "$actual_sha" != "$INKLING2_SHA256" ]]; then
            echo "ERROR: SHA-256 mismatch for $file: got $actual_sha, expected $INKLING2_SHA256" >&2
            return 1
        fi
        echo "SHA-256 OK: $actual_sha"
    fi
}

# The drafter is small, so its SHA-256 is always checked.
download_dspark() {
    if [[ "${LOOPY_INKLING2_DSPARK:-1}" == "0" ]]; then
        return 0
    fi
    local have=0
    if [[ -f "$DSPARK_PATH" ]]; then
        have=$(file_size "$DSPARK_PATH")
    fi
    if [[ "$have" -gt "$DSPARK_BYTES" ]]; then
        echo "Existing drafter ($have bytes) is larger than expected; removing before re-download." >&2
        rm -f "$DSPARK_PATH"
        have=0
    fi
    if [[ "$have" -ne "$DSPARK_BYTES" ]]; then
        echo "Downloading $DSPARK_URL -> $DSPARK_PATH"
        curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$DSPARK_PATH" "$DSPARK_URL"
    fi
    local actual_bytes actual_sha
    actual_bytes=$(file_size "$DSPARK_PATH")
    if [[ "$actual_bytes" -ne "$DSPARK_BYTES" ]]; then
        echo "ERROR: Size mismatch for $DSPARK_PATH: got $actual_bytes bytes, expected $DSPARK_BYTES" >&2
        return 1
    fi
    actual_sha=$(sha256_of "$DSPARK_PATH")
    if [[ "$actual_sha" != "$DSPARK_SHA256" ]]; then
        echo "ERROR: SHA-256 mismatch for $DSPARK_PATH: got $actual_sha, expected $DSPARK_SHA256" >&2
        return 1
    fi
    echo "DSpark drafter ready at $DSPARK_PATH (SHA-256 OK)"
}

cur_bytes=0
if [[ -f "$INKLING2_PATH" ]]; then
    cur_bytes=$(file_size "$INKLING2_PATH")
fi

if [[ "$cur_bytes" -eq "$INKLING2_BYTES" ]]; then
    echo "Already downloaded: $INKLING2_PATH ($cur_bytes bytes)"
    verify_inkling2_gguf "$INKLING2_PATH" "$INKLING2_BYTES"
    download_dspark
    exit 0
fi

free_bytes=$(free_space_bytes "$CACHE_DIR")
free_gb=$((free_bytes / 1000000000))
remaining_bytes=$((INKLING2_BYTES - cur_bytes))
if [[ "$remaining_bytes" -lt 0 ]]; then
    echo "Existing file ($cur_bytes bytes) is larger than expected ($INKLING2_BYTES bytes); removing before re-download." >&2
    rm -f "$INKLING2_PATH"
    cur_bytes=0
    remaining_bytes="$INKLING2_BYTES"
fi

# Require >= MIN_FREE_GB free when starting fresh, or >= remaining + 10 GB headroom when resuming.
min_needed_bytes=$((MIN_FREE_GB * 1000000000))
if [[ "$cur_bytes" -gt 0 ]]; then
    resume_needed=$((remaining_bytes + 10000000000))
    if [[ "$resume_needed" -lt "$min_needed_bytes" ]]; then
        min_needed_bytes="$resume_needed"
    fi
fi

if [[ "$free_bytes" -lt "$min_needed_bytes" ]]; then
    echo "ERROR: Insufficient disk space in $CACHE_DIR: ${free_gb} GB free, need at least $((min_needed_bytes / 1000000000)) GB." >&2
    exit 1
fi

echo "Disk check OK: ${free_gb} GB free in $CACHE_DIR."
echo "Downloading $INKLING2_URL -> $INKLING2_PATH"
curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$INKLING2_PATH" "$INKLING2_URL"
verify_inkling2_gguf "$INKLING2_PATH" "$INKLING2_BYTES"
echo "Inkling 2 Mini NVFP4 ready at $INKLING2_PATH"
download_dspark
