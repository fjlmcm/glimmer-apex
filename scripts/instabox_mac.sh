#!/usr/bin/env bash
# Run and benchmark loopy on an instabox macOS VM (Apple M4 Pro, 16 GB, paravirtual Metal GPU).
# A macOS box is a 24-hour minimum lease, so `up` asks for --accept-24h-minimum.
#
# GPU jobs on the box are serialized with a mkdir lock (`gpu_lock`), because one 11.8 GiB model
# load already uses most of the VM's 16 GB.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BOX="${LOOPY_MAC_BOX:-loopy-macmini}"
REMOTE_REPO="${LOOPY_REMOTE_REPO:-loopy}"
REMOTE_LLAMA_DIR="${LOOPY_REMOTE_LLAMA_DIR:-llama.cpp}"
LLAMA_COMMIT="${LOOPY_LLAMA_COMMIT:-56354d960f6da37d0de1d52f3cc5254b24298423}"
MODEL_REPO="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL_REV="ba0c5c9d155d34392e68273e50d182deee651f1d"
MODEL_FILE="Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
MODEL_BYTES=24229947680

CMD="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

box() {
    instabox exec "$BOX" --timeout "${LOOPY_EXEC_TIMEOUT:-600}" -- bash -lc "$1" 2> >(grep -v 'is outdated' >&2)
}

cmd_up() {
    if instabox get "$BOX" >/dev/null 2>&1; then
        instabox start "$BOX" || true
    else
        instabox create --name "$BOX" --template macos --accept-24h-minimum
    fi
    box 'sysctl -n machdep.cpu.brand_string hw.memsize; sw_vers -productVersion'
}

# Push the working tree (tracked + untracked, not ignored) to $HOME/$REMOTE_REPO on the box.
# LOOPY_REMOTE_REPO picks another directory, so parallel workers do not clobber each other.
cmd_sync() {
    local tmp_list tmp_tar
    tmp_list="$(mktemp "${TMPDIR:-/tmp}/loopy-files.XXXXXX")"
    tmp_tar="$(mktemp "${TMPDIR:-/tmp}/loopy-src.XXXXXX.tar.gz")"
    (
        cd "$REPO_ROOT"
        git ls-files -co --exclude-standard | grep -vE '^(target/|bench/__pycache__/|.*\.pyc$|.*\.gguf$|.*\.loopy-pack$|.*\.png$)' \
            | while read -r f; do [[ -f "$f" ]] && echo "$f"; done >"$tmp_list"
        COPYFILE_DISABLE=1 tar -czf "$tmp_tar" -T "$tmp_list"
    )
    local remote_tar="/tmp/loopy_src_${REMOTE_REPO//\//_}.tar.gz"
    instabox push "$BOX" "$tmp_tar" "$remote_tar" 2> >(grep -v 'is outdated' >&2)
    box "mkdir -p \"\$HOME/$REMOTE_REPO\" && tar -xzf $remote_tar -C \"\$HOME/$REMOTE_REPO\" 2>/dev/null && rm -f $remote_tar"
    rm -f "$tmp_list" "$tmp_tar"
    echo "Synced repo to $BOX:~/$REMOTE_REPO"
}

cmd_setup() {
    box "
        set -euo pipefail
        mkdir -p \"\$HOME/.cache/loopy/models\" \"\$HOME/logs\"
        if ! command -v cargo >/dev/null 2>&1 && [[ ! -x \"\$HOME/.cargo/bin/cargo\" ]]; then
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
        fi
        if [[ ! -d \"\$HOME/$REMOTE_LLAMA_DIR\" ]]; then
            git clone https://github.com/ggml-org/llama.cpp.git \"\$HOME/$REMOTE_LLAMA_DIR\"
        fi
        cd \"\$HOME/$REMOTE_LLAMA_DIR\"
        if [[ \"\$(git rev-parse HEAD)\" != \"$LLAMA_COMMIT\" ]]; then
            git fetch origin && git checkout -q $LLAMA_COMMIT
        fi
        # The paravirtual GPU reports only MTLGPUFamilyApple5, so stock llama.cpp runs most ops on
        # the CPU. The patch lets GGML_METAL_FORCE_SIMDGROUP=1 turn simdgroup ops back on.
        if git diff --quiet -- ggml/src/ggml-metal/ggml-metal-device.m; then
            git apply \"\$HOME/$REMOTE_REPO/bench/mac/llama_force_simdgroup.patch\"
        fi
        if [[ ! -x build/bin/llama-server ]]; then
            cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF
            cmake --build build --target llama-bench llama-server llama-cli llama-tokenize llama-perplexity -j12
        fi
        cd \"\$HOME/.cache/loopy/models\"
        size=\$(stat -f%z $MODEL_FILE 2>/dev/null || echo 0)
        if [[ \"\$size\" -ne $MODEL_BYTES ]]; then
            curl -fL -C - --retry 10 --retry-delay 3 -o $MODEL_FILE \
                https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$MODEL_FILE
        fi
        ls -la \"\$HOME/.cache/loopy/models\"
    "
}

cmd_build() {
    box "set -euo pipefail; source \$HOME/.cargo/env; cd \"\$HOME/$REMOTE_REPO\" && cargo build --release -p loopy-cli 2>&1 | tail -20"
}

# Runs a command on the box while holding the GPU lock (one model load at a time).
cmd_gpu() {
    local cmd="$*"
    box "
        source \$HOME/.cargo/env
        export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
        export QWEN4_MAC_MODEL=\"\$HOME/.cache/loopy/models/$MODEL_FILE\"
        source \$HOME/$REMOTE_REPO/bench/mac/gpu_lock.sh
        gpu_lock_acquire
        cd \"\$HOME/$REMOTE_REPO\"
        $cmd
    "
}

cmd_pull() {
    mkdir -p "$REPO_ROOT/bench/results"
    for f in "$@"; do
        instabox pull "$BOX" "$REMOTE_REPO/$f" "$REPO_ROOT/$f" 2> >(grep -v 'is outdated' >&2) || true
    done
}

cmd_stop() {
    instabox stop "$BOX"
}

case "$CMD" in
    up) cmd_up "$@" ;;
    sync) cmd_sync "$@" ;;
    setup) cmd_setup "$@" ;;
    build) cmd_build "$@" ;;
    gpu) cmd_gpu "$@" ;;
    exec) box "$*" ;;
    pull) cmd_pull "$@" ;;
    stop) cmd_stop "$@" ;;
    *)
        echo "Usage: $0 {up|sync|setup|build|gpu <cmd>|exec <cmd>|pull <paths...>|stop}" >&2
        exit 1
        ;;
esac
