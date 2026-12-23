#!/usr/bin/env bash
# One detached, bounded development job. No scheduled jobs or vLLM management.
set -euo pipefail
umask 077
D=data/xbench_l_dev/v3
run=xbench_l/v3/run.sh
if [[ ${1:-} != --execute || $# -gt 2 ]]; then
    echo 'Use --execute [--after-extract] only for an authorized unfinished run.' >&2
    exit 2
fi
exec 9>"$D/pipeline.lock"
flock -n 9 || { echo "Another v3 pipeline is active." >&2; exit 1; }
if [[ ${2:-} == --after-extract ]]; then
    # Block on the existing extraction process instead of launching duplicate jobs.
    flock -x "$D/v3.lock" true
    [[ -e "$D/topics.jsonl" ]] || { echo "Extraction incomplete. Inspect the worker." >&2; exit 1; }
elif [[ -n ${2:-} ]]; then
    exit 2
fi
[[ ! -e "$D/PAUSE" ]] || { echo "Paused." >&2; exit 1; }
if [[ ! -e "$D/membership.json" ]]; then
    date -u
    if [[ -e "$D/before_overflow.json" ]]; then
        export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        "$HOME/vllm_venv/bin/python" -u -m xbench_l.v3.overflow --execute --workers 10
    else
        bash "$run" build --execute --workers 10
    fi
fi
date -u
bash "$run" audit --build-only
if [[ ! -e "$D/done.json" ]]; then
    date -u
    bash "$run" evaluate --execute
fi
date -u
bash "$run" audit
bash "$run" supply
bash "$run" analysis
date -u
echo "Verified v3 development build and evaluation. Independent review remains separate."
