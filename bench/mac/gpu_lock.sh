# Box-wide GPU lock for the instabox Mac VM. Source this file, then call gpu_lock_acquire.
# The lock is a directory holding the owner's PID. A waiter clears it when that PID is gone,
# so an instabox exec killed at its 600 s cap does not block later jobs.
GPU_LOCK_DIR=/tmp/loopy_gpu.lock

gpu_lock_acquire() {
    local waited=0
    while ! mkdir "$GPU_LOCK_DIR" 2>/dev/null; do
        local owner
        owner="$(cat "$GPU_LOCK_DIR/pid" 2>/dev/null || true)"
        if [[ -n "$owner" ]] && ! kill -0 "$owner" 2>/dev/null; then
            echo "gpu_lock: clearing stale lock from dead pid $owner" >&2
            rm -rf "$GPU_LOCK_DIR"
            continue
        fi
        if (( waited % 60 == 0 )); then
            echo "gpu_lock: waiting for pid ${owner:-?} ($(ps -o command= -p "${owner:-0}" 2>/dev/null | cut -c1-80))" >&2
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo $$ >"$GPU_LOCK_DIR/pid"
    trap 'rm -rf "$GPU_LOCK_DIR"' EXIT
}
