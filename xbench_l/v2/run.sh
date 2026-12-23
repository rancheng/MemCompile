#!/usr/bin/env bash
# From the repository root. The default action only reads status.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src
python="$HOME/vllm_venv/bin/python"
action="${1:-status}"
case "$action" in
    sample|status|extract|build|evaluate|audit|analysis|review|checks|final) ;;
    *) echo "Unknown action $action" >&2; exit 2;;
esac
if (($#)); then shift; fi
if [[ "$action" == final ]]; then
    "$python" -u -m xbench_l.v2.audit
    "$python" -u -m xbench_l.v2.analysis
    exec "$python" -u -m xbench_l.v2.final
fi
exec "$python" -u -m "xbench_l.v2.$action" "$@"
