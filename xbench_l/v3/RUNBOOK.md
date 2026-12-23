# XBench-L recipe v3 development run

Use the repository root. The [protocol](protocol.md) and [workstream report](../../experiments/ram_vnext/g20261214/WS_RECIPE_V3_DEV.md) describe the decision rules and results. All output stays in the ignored private directory `data/xbench_l_dev/v3/`. Never promote any part of this material to test. Leave earlier data, the server and its configuration untouched.

**Completed 15 December 2026 UTC.** All 380 pairs on 40 starts, 379 targeted searches and the validation panels are complete. The ledger closed at 4,597 of 7,000 charged calls, with no unmatched requests. Membership contains two retained items and no certified extras. The independent review is 38 items short. Only `review_packet.jsonl` is for the reviewer. Do not use the resume commands on the completed output. Use the [offline checks](#offline-finalization) below.

## Inspect without making a call

```bash
D=data/xbench_l_dev/v3
bash xbench_l/v3/run.sh status
tail -n 8 "$D/extract.log"
tail -n 8 "$D/backfill.log"
tail -n 12 "$D/pipeline.log"
bash xbench_l/v3/run.sh sample
bash xbench_l/v3/run.sh checks
```

The 380 initial pair jobs cover the 40-start complement. Extraction writes one checkpoint per pair and one general topic sentence per core. The pipeline replays those jobs by request hash and then writes and certifies questions. A process marked Z has exited. Logs are append-only and include earlier failures. Use the latest dated entry and live PID to distinguish current activity. `status` counts real requests only. Any `offline_checks` files are synthetic test output excluded from the ledgers and measurements.

The script uses the existing `~/vllm_venv/bin/python`, v2 renderer, v2 independence screen, Claude CLI in fresh tool-free sessions and the running Qwen endpoint on port 8023. No new source downloads are necessary. All CLI requests, including the route check and failures, are prelogged in `calls.jsonl`. Join with `responses.jsonl` by integer ID. Bodies with both actual roles are gzip-compressed under `requests/<sha256>.json.gz`. Charge at least one per invocation plus any reported extra turns. A missing reply reserves two. The ceiling is 7,000, including validation. The construction ceiling is 6,400 with a buffer and a second turn reserved per open call. Provider-internal attempts and invoices are unobserved. Local reader attempts are separate in `local_calls.jsonl` and `local_responses.jsonl`.

## Resume interrupted work

Inspect remaining charges, the most recent failure and live PIDs. Do not reset a ledger, delete a pin or restart an endpoint. Pause by creating `$D/PAUSE` and allow open requests to finish. Resolve the cause before moving this marker aside. A persistent connection failure means wait for transport recovery. A hash mismatch, model mismatch, unmatched reader delivery, schema failure after retries, quota exhaustion or unexpected stop needs investigation before resuming. Reuse the original command and logs. Never repeat a delivered reader answer to obtain another grade.

For an interrupted v3 run only, after all old workers have exited, choose the command for the current stage. **Before membership, use the construction command below.** Once `membership.json` exists, the following command audits the build, evaluates and verifies it. It takes a separate pipeline lock. The explicit authorization covers only this development run. There is no reason to run a paid stage after `done.json`.

```bash
umask 077
D=data/xbench_l_dev/v3
nohup setsid bash xbench_l/v3/continue.sh --execute >> "$D/pipeline.log" 2>&1 </dev/null &
echo $! > "$D/pipeline.pid"
```

The original extraction used `nohup setsid bash xbench_l/v3/run.sh extract --execute --workers 8`. The original pipeline used `--execute --after-extract` to wait for that process. A separate `route --execute` call verified Haiku before generation. It is automatically replayed.

### Extraction transport recovery

The final unresolved pair was retried alongside the 195 question-independent topic jobs using `backfill.py`. These share the same lock, prompts, code pins and ledger. After 12 unusable deliveries on `DEVSE05-p77/extract`, the CLI had reported five multi-turn continuations despite the one-turn setting. The other seven attempts were timeouts or connection failures. `before_overflow.json` authenticates the 809-invocation ledger prefixes before this correction. `transport_pins.json` fixes the supplemental launcher and original build pins. The original pins remain intact.

The construction command uses `gate_transport.py`, which inherits the `overflow.py` handling of the snapshot. The original standalone `build` and `extract` commands do not recognize the extended request. Only an extraction with at least 12 undeliverable attempts, at least two continuations and zero usable single-turn responses can get a 30,000-token output limit in place of 9,000. The model, effort, full input, one-turn requirement, parser, 3,328-token gold-input limit and every gate stay fixed. All old attempts count. The new request uses a distinct job suffix and SHA-256. `overflow/` records the join. Both audits replay this logic offline and check the original ledger prefixes.

### Certification transport recovery and construction command

`before_fallback.json` preserves the ledger prefixes through invocation 2,899. One single-thread gate had five automatic mixed-model returns and a connection failure. Every mixed-model result is unusable. The pinned `gate_transport.py` rejects incomplete certification if there are six or more failed attempts, at least three mixed-model results, and no usable delivery. It records their IDs in `fallback/` without grading any fallback answer. This rule applies only to construction gates. It cannot bypass a gate or select a reader answer. `gate_transport_pins.json` and the evaluation pins bind the record.

During connection instability the build can run with fewer workers. This changes concurrency only. The following construction command stops at the membership lock. Use the continuation command above for the remaining audit, evaluation and analysis.

```bash
umask 077
D=data/xbench_l_dev/v3
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup setsid flock -n "$D/pipeline.lock" "$HOME/vllm_venv/bin/python" -u \
    -m xbench_l.v3.gate_transport --execute --workers 6 >> "$D/pipeline.log" 2>&1 </dev/null &
echo $! > "$D/pipeline.pid"
```

## Outputs and protection against selection on outcomes

* `sample.json`, `corpus.jsonl`, `cores.json` and `split.json` cover all 40 starts. Only fully rendered development text belongs in retrieval. Keep core flags, keys, labels, private maps and annotations out of retrieval.
* `questions.jsonl` is the retained development set with at most three distinct pairs per start. `extras.jsonl` holds certified reserves. `bench.jsonl` includes both with flags and certification records. `pairs.jsonl` includes every disposition and distinguishes full semantic passes from final quota decisions. Excess collections outside the certified quota stay in `rejects.jsonl`. `search.json` records deterministic processing waves, any targeted options and any unattempted options.
* `extract_pins.json` and `build_pins.json` protect the inputs, implementation and protocol. `membership.json` fixes retained IDs, extras and review sample before any reader access. `review_packet.jsonl` is the only file needed for the independent review. It has item ID, question, key, required facts with citations and the two whole core threads. No outcomes or gate annotations. Do not send the remaining directory to a reviewer. The workstream performs no defect review.
* `evaluation_plan.json` fixes coverage before the first reader call. All retained questions are evaluated. Include certified extras as an auxiliary cohort if at least four remaining paid charges per evaluated item plus 40 are available. `evaluation_pins.json` locks evaluation code and membership. `answers/` and `grades/` are per-delivery and per-blind-batch checkpoints. The joins are in `answers.jsonl`, `grades.jsonl` and `scores.jsonl`. `done.json` follows complete grading.
* `preflight.json` and `audit.json` record structural replays. `measurements.json`, `lengths.json`, `environments.jsonl`, `funnel.json`, `supply.json`, `supply_by_site.jsonl` and `projections.json` support the report. The supply calculation reads only historical inventory and size statistics, never fresh source text. Keep all files private.
* In `funnel.json`, `relation_bounds` counts distinct pairs behind the non-collection options, caps at three per start and grants unlimited collections in the other available slots, subject to the family quota. In `projections.json`, `construction` scales the observed retained yield. The `pooled_quota` sensitivity scales relations and available collections separately and rounds the quota once per projected source family. A cost of `infinite` means the observed yield for a required family is zero. No fresh test set is allocated.

## Offline finalization

With all workers stopped, these commands use no models or network. The preflight and the complete replay verify saved prompts, single-source and guess tests, length counts, whole outside coverage, exact packet contents, timestamps and blind grades. The complete replay also checks the old manifests. Structural replay cannot substitute for the independent defect review or a formal external audit.

```bash
umask 077
D=data/xbench_l_dev/v3
bash xbench_l/v3/run.sh audit --build-only
bash xbench_l/v3/run.sh audit
bash xbench_l/v3/run.sh supply
bash xbench_l/v3/run.sh analysis
# After the report is complete, rerun all offline checks and verify the manifest.
bash xbench_l/v3/run.sh final
sha256sum --quiet -c "$D/manifest.sha256"
```

The manifest covers v3 source files, this runbook, the report, inputs exported into v3, real checkpoints, raw request archives, replies and analysis. Operational logs, PIDs, locks, synthetic rehearsal files and the manifest itself are excluded. The existing parent runbook is covered by the v2 manifest. The version-specific instructions here preserve that hash.

To exercise resumption, packet generation, synthetic grading and estimates without calls, run the following after `supply.json` exists. This command patches CLI and HTTP transports, blocks subprocesses and sockets, and removes the private temporary rehearsal directory at exit. All displayed counts and verdicts are synthetic.

```bash
PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 \
    "$HOME/vllm_venv/bin/python" -m xbench_l.v3.rehearse
```

Repeat with `--sparse` to test a zero-yield family and too few qualifying questions. This fixture checks that an empty stratum cannot produce a finite positive-quota cost and that an undersized packet is flagged. Neither rehearsal writes any real question, grade or charge.
