#!/usr/bin/env bash
set -euo pipefail

# Optional auto-pull before launching (comma- or space-separated built-in aliases, hf:// URIs, or https:// URLs).
# Example:
#   LOOPY_PULL_MODELS="glimmer-1.5-30b-nvfp4,glimmer-1.5-30b-dflash-nvfp4"
if [[ -n "${LOOPY_PULL_MODELS:-}" ]]; then
  for item in ${LOOPY_PULL_MODELS//,/ }; do
    [[ -z "$item" ]] && continue
    /usr/local/bin/loopy pull "$item"
  done
fi

if [[ $# -eq 0 ]]; then
  exec /usr/local/bin/loopy --help
fi

case "$1" in
  -*|models|pull|run|serve|inspect|pack|bench|compare|reference|help)
    exec /usr/local/bin/loopy "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
