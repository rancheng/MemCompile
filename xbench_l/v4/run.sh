#!/usr/bin/env bash
# Recipe v4 pilot, from the repository root. Development data only.
#   run.sh build      Track B on 60 environments, then Track M (existing 55, then 10 fresh)
#   run.sh evaluate   lock membership, validate, export blind review packets
#   run.sh report     offline statistics from saved files
# Every paid call is logged in data/xbench_l_dev/v4/calls.jsonl; reruns replay cached replies.
set -uo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src
python="$HOME/vllm_venv/bin/python"
out=data/xbench_l_dev/v4
free=$(df --output=avail -BG "$out" | tail -1 | tr -dc 0-9)
if (( free < 2 )); then echo "Less than 2 GB free" >&2; exit 3; fi
case "${1:-}" in
  build)
    "$python" -u -m xbench_l.v4.track_b --execute --workers 8 --limit "${B_LIMIT:-2200}"
    "$python" -u -m xbench_l.v4.track_m existing --execute --workers 8 --limit "${M1_LIMIT:-2450}"
    "$python" -u -m xbench_l.v4.track_m fresh --execute --workers 8 --limit "${M2_LIMIT:-3400}"
    ;;
  evaluate)
    curl -sf -m 20 http://127.0.0.1:8023/v1/models >/dev/null || { echo "Reader server down" >&2; exit 4; }
    "$python" -u -m xbench_l.v4.evaluate --execute --workers 8 --limit 3950 && "$python" -u -m xbench_l.v4.export
    ;;
  report) "$python" -u -m xbench_l.v4.analysis ;;
  *) echo "usage: run.sh build|evaluate|report" >&2; exit 2 ;;
esac
