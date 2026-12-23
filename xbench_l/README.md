# XBench-L development pilot

Run from the repository root. All paths are local to this checkout. Keep the whole pilot private, especially `private/DO_NOT_RELEASE_authors.jsonl`, source caches, model predictions and audit evidence. The reader-facing files are `corpus.jsonl` and `questions.jsonl`. Both are development material only. Exclude every exposed topic from future test selection.

## Offline verification

The environment used Python 3.12 with tokenizers 0.23.2, NumPy 2.3.5, requests 2.34.2, Beautiful Soup 4.15.0, Protego 0.7.0, libarchive-c 5.3 and system libarchive. Use the project Qwen tokenizer in `~/models/Qwen3.5-9B`.

```bash
export PY="$HOME/vllm_venv/bin/python"
export PYTHONPATH=.:src:data/xbench_l_pilot/private/deps
export PYTHONDONTWRITEBYTECODE=1
"$PY" xbench_l/check.py
"$PY" xbench_l/stats.py
"$PY" xbench_l/verify.py
```

The check rebuilds corpus objects without network access and exports a copy of the certified rows without private gate traces. Statistics also read the former v3 development comparison files. The `by_env` arrays give completed pairs, proposals, survivors and successful distinct pairs in that order. Quantiles are min, p10, p25, p50, p75, p90, max.

## Collection and model execution

Use a clean checkout with a fresh data directory for a **new** authorized pilot. Re-check site terms and robots before new collection. The cached documents are a snapshot. For this run robots and terms were first reviewed manually. On a fresh run the forum fetcher stops after downloading a missing terms document for review. The Discourse topic IDs are the fixed selections for this pilot. The quarterly lists change, so their inventory check uses the original saved listings. The archive index is at [Internet Archive](https://archive.org/details/stackexchange). Only the 2024 publisher upload was used.

```bash
umask 077
mkdir -p data/xbench_l_pilot/private
printf '*\n' > data/xbench_l_pilot/.gitignore
"$PY" xbench_l/fetch.py se
"$PY" xbench_l/fetch.py dc
"$PY" xbench_l/extract.py
"$PY" xbench_l/topics.py
"$PY" xbench_l/inventory.py
bash xbench_l/plan.sh
```

The original archives were discarded after verifying the hashes and extracting the candidate records to minimize unrelated personal data. The offline checks use the retained projections. Recomputing the wider supply counts requires the matching archives.

The script uses the legacy plan's `test_convs` and `test` argument names to enumerate all pairs. Every row is development data. For paid execution, use a configured Claude CLI, with no model override or RAM_OPENAI_BASE. The failed native route is omitted from the rerun commands. The local Qwen server should already be up. The build returns 3 for incomplete pair coverage, so verify that the log ends with the v3 incomplete marker, inspect failures and reconcile calls before starting X5. Running these commands again incurs costs.

```bash
"$PY" xbench_l/run.py build
"$PY" xbench_l/run.py x5
"$PY" xbench_l/floor.py
"$PY" xbench_l/check.py
"$PY" xbench_l/stats.py
"$PY" xbench_l/verify.py
```

`calls.jsonl` precedes each paid invocation and `responses.jsonl` joins on sequential ID. A numeric job indexes `pilot.json`, an X5 job uses question text and a floor grade job lists ordered question IDs. The digest covers the native request body before CLI translation. The main ledger includes the ten failed API requests. CLI output reports model usage and turn count. Count each attempt at least once and charge extra reported turns even for failed responses. `logical.jsonl` gives client-level outcomes after retries, excluding the interrupted native run. No independent visibility into provider-internal transport or billing. `floor_calls.jsonl` and `floor.jsonl` are local requests and answers keyed by question ID. Verdicts in `grades.jsonl` follow their corresponding ID lists.
