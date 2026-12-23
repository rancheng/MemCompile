#!/usr/bin/env bash
# Launch from the repository root. The caller redirects all output to a private file.
set -euo pipefail
umask 077
export PYTHONPATH=.:src:data/xbench_l_pilot/private/deps
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
py="$HOME/vllm_venv/bin/python"
D=data/xbench_l_dev
B="$D/private/batches"
refresh() {
    "$py" -u xbench_l/dev_inventory.py
    "$py" -u xbench_l/dev_export.py "$@"
    "$py" -u xbench_l/dev_report.py
}
case ${1:-} in
    follow|resume|snapshot|final|status) ;;
    *) echo 'Specify status, snapshot, resume, follow or final'; exit 2 ;;
esac
if [[ ${1:-} == status ]]; then
    exec "$py" -u xbench_l/dev_status.py
fi
exec 9>"$D/supervisor.lock"
flock -n 9 || { echo 'A supervisor is already running'; exit 1; }
if [[ ${1:-} == snapshot ]]; then
    refresh
    exit
fi
if [[ ${1:-} == follow ]]; then
    # First launch hands over from the initial two-batch process.
    first=$(cat "$D/pipeline.pid")
    while kill -0 "$first" 2>/dev/null; do
        if [[ -f "$B/SE01/done.json" && ! -f "$D/first_snapshot" ]]; then
            refresh && touch "$D/first_snapshot"
        fi
        sleep 20
    done
    refresh
fi
if [[ ${1:-} != final ]]; then
    for batch in SE01 DC01 SE13 DC11 DC21; do
        [[ -f "$B/$batch/done.json" ]] && continue
        [[ ! -e "$D/PAUSE" ]] || exit 3
        # Restart on transient failures only. dev_calls also holds the paid writer lock.
        for delay in 0 60 180; do
            sleep "$delay"
            if "$py" -u xbench_l/dev_pipeline.py "$batch"; then break; fi
            [[ ! -e "$D/PAUSE" ]] || exit 3
            if [[ $(wc -l < "$D/calls.jsonl") -ge 8980 ]]; then break; fi
        done
        if [[ "$batch" != DC21 || ! -f "$B/$batch/done.json" ]]; then refresh; fi
        [[ -f "$B/$batch/done.json" ]] || { echo "Incomplete $batch"; exit 3; }
    done
fi
refresh --final
sha256sum "$D"/*.json "$D"/*.jsonl "$D"/private/batches/*/plan.json \
    xbench_l/dev*.py xbench_l/dev.sh xbench_l/{claude_transport,prepare,fetch,topics,extract,floor}.py \
    scripts/{build_cross_thread_bench,build_v3_pair_plan,xbench_x5_complement}.py ram/client.py \
    experiments/instruments/xbench_v2_1/{contract.json,judge_rubric.txt,reader_prompt.txt} > "$D/checksums.sha256"
sha256sum --quiet -c "$D/checksums.sha256"
echo 'Verified development build complete'
