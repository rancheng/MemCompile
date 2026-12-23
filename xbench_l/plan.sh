set -eu
D=data/xbench_l_pilot
"$PY" xbench_l/prepare.py
"$PY" scripts/build_v3_pair_plan.py --corpus "$D/corpus.jsonl" --split "$D/split.json" --envs "$D/envs.json" --out "$D/all_pairs.json"
"$PY" xbench_l/run.py build --dry-run | tee "$D/dry.log"
