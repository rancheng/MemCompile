#!/usr/bin/env bash
# Run from the repository root. No paid calls unless explicitly requested.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$HOME/vllm_venv/bin/python"
action="${1:-status}"
case "$action" in
    sample|route|status|extract|build|evaluate|supply|audit|analysis|checks|final) ;;
    *) echo "Unknown action $action" >&2; exit 2;;
esac
if (($#)); then shift; fi
exec "$python" -u -m "xbench_l.v3.$action" "$@"
