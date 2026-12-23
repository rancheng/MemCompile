# XBench-L development build

Everything here is development material. No output, pilot, reserve, rejected candidate, forum listing, or question may be promoted to test. An independent future collector must exclude the source URLs in `private/never_test.jsonl`, the rendered development hashes in `private/development_text_hashes.json` and other train/dev exposures. Do not share the raw caches, original names, prompts or logs. Use the existing Qwen endpoint on port 8023. No CUDA jobs or server restarts.

Run from the repository root. The driver uses `~/vllm_venv/bin/python`, dependencies in the existing pilot's private deps directory and the locally configured Claude CLI. Leave the pilot unchanged. The wrapper sets the Python path, disables bytecode and uses umask 077. No credentials belong in this directory.

## Read progress without starting a job

```bash
D=data/xbench_l_dev
bash xbench_l/dev.sh status
ps -fp "$(cat "$D/pipeline.pid")" "$(cat "$D/follow.pid")"
tail -n 12 "$D/pipeline.log"
tail -n 12 "$D/follow.log"
head -n 6 experiments/ram_vnext/g20261214/WS_DEV_BUILD.md
```

The original `pipeline.pid` services SE01 then DC01. The detached `follow.pid` waits for that process and updates exports after SE01, then resumes unfinished batches in SE01, DC01, SE13, DC11, DC21 order. Once it takes over, only the second process is expected. A short empty follow log is normal while waiting. A completed run ends with `Verified development build complete`. The older `build1.log` ends in an intentional checkpoint after 286 charges for the first end-to-end check. Its successful requests were replayed by hash. The live totals are in the ledgers. The report and top-level exports are snapshots, refreshed after batches. The early six-item smoke checkpoint is included in the final run. A one-off offline export also captured the first 38 certifications while reader validation was underway.

- `private/batches/*/plan.json` fixes membership, core IDs, corpus SHA-256 and all core pairs. The internal v3 key `test` means enumerate all pairs. The split is development. The five plans cover 60 environments and 560 pairs. Never regenerate or reorder a running plan.
- `pre_x5.jsonl.pairs.jsonl` is the per-batch X0–X4 completion ledger. Pre-X5 rows are candidates. On resumed pairs the native n_admitted counts only new rows. The exported pairs.jsonl adds cumulative n_pre_x5 from the entire candidate file. Per-question `checks/*.json` records X5 and the outside-thread screen. `bench.jsonl` is rewritten only at a certification checkpoint, `answers/*.json` stores individual Qwen responses, `grades/*.json` the shuffled judge keys and binary verdicts. `done.json` follows all grades. The wrapper stops on missing pair coverage, malformed grades or unresolved validation.
- `calls.jsonl` precedes every external invocation. Join with `responses.jsonl` by integer ID. Count each attempt including failures, plus reported turns above one. The single-writer lock, in-flight reservations and ten-call buffer protect the 9,000 cap. A missing outcome remains charged, with one extra turn reserved on restart. `replay.jsonl` records cache hits. `local_calls.jsonl` and `local_responses.jsonl` cover Qwen. Do not reset or truncate any ledger.
- `corpus.jsonl`, `questions.jsonl` and `split.json` are the local dev exports. `extra=true` marks repeated pairs or surplus items. The paid judge scores them too. The legacy pilot is linked by digest as separate development material and stays outside the recipe estimates. Keep `cores.json`, the questions' annotations and all private attribution out of retrieval. `private/DO_NOT_RELEASE_authors.jsonl` holds per-post identities and URLs.

## Resume after an interruption

First inspect the two live processes, latest errors and budget. Do not launch another paid process if either driver is active. The following command uses the existing authorization and spends only the remaining budget. The driver skips complete batches, reuses successful responses by job and native request hash and preserves partial pairs. The legacy API client uses a local CLI transport, with tools off and up to two retries. An 18-failure streak halts the worker. The supervisor permits two delayed restarts. A persistent outage, changed model ID, invalid input or budget exhaustion requires inspection. Do not reset the cap, accept a degraded item, or substitute a model.

```bash
umask 077
D=data/xbench_l_dev
nohup setsid bash xbench_l/dev.sh resume >> "$D/follow.log" 2>&1 < /dev/null &
echo $! > "$D/follow.pid"
```

To request a checkpoint stop, create `data/xbench_l_dev/PAUSE`. It takes effect at the next paid request boundary. In-flight calls still finish. Move the marker aside after resolving the cause and before resuming. If the supervisor is still handing over, wait for it to exit first. No source collection commands are needed for resumption.

## Offline finalization and audit

The supervisor runs finalization automatically. With workers stopped, use `snapshot` in place of `final` for incomplete data. Both modes make zero model or collection calls. Run long checks detached.

```bash
umask 077
D=data/xbench_l_dev
nohup setsid bash xbench_l/dev.sh final > "$D/final.log" 2>&1 < /dev/null &
echo $! > "$D/final.pid"
tail -n 5 "$D/final.log"
# After the verified completion line
sha256sum --quiet -c "$D/checksums.sha256"
```

Finalization checks all 560 pair results, attribution and identity stability, token counts, support membership, outside coverage, extra flags, four Qwen results per question, raw Opus verdicts, request digests, and disjointness. It rebuilds the rendered corpus from selected raw records, then writes `audit.json`, `replay_audit.json`, `measurements.json`, `supply.json`, tag and category tables, and `experiments/ram_vnext/g20261214/WS_DEV_BUILD.md`. A failed assertion is a failed audit. This local replay does not replace independent review.

## Source snapshot

The original collection used `dev_sources.py` for current terms, robots and the 26-site archive pass, `dev_common.py` for the denylist, `dev_se.py` for projection and `dev_expand.py` for 12 inventory-only sites. All archive requests went to Archive.org infrastructure. The pilot publisher index anchors file checksums. Bulk files were deleted after processing. `dev_forum.py`, `dev_dc.py` and `dev_survey.py` cached site/category lists, development topics and activity samples. The DC collection expanded in bounded passes from top lists to category top and latest pages as groups fell short. The local per-host HTTP ledger and per-category files preserve the snapshot. `dev_prepare.py` staged batches in readiness order. For reproduction use saved plans and frozen membership. Live lists and asynchronous acquisition order can change. Do not run fresh collection against this workspace or use an inventory-only projection as test data.

## Recipe v2 development pilot

**Complete on 15 December 2026 UTC.** All 180 pairs, 55 machine certifications, 275 blind grades and two locked reviews are present. The paid ledger closed at 1,987 charges, with 220 local requests. There is no live pilot job to resume. Use the offline commands below for verification. No further model calls are needed.

Use only the existing 20-environment draw in `data/xbench_l_dev/v2/sample.json`. [Protocol and scope](v2/protocol.md) and [pilot report](../experiments/ram_vnext/g20261214/WS_RECIPE_V2_PILOT.md). All commands below run from the repository root. These paths are private, including the compressed request bodies. Leave all v1 ledgers, checkpoints and pins unchanged. No new collection or vLLM changes are required.

### Read progress

```bash
D=data/xbench_l_dev/v2
bash xbench_l/v2/run.sh status
for stage in extract build evaluate audit preflight final; do
    if [[ -e "$D/$stage.log" ]]; then tail -n 10 "$D/$stage.log"; fi
done
bash xbench_l/v2/run.sh sample
bash xbench_l/v2/run.sh checks
```

`sample` verifies the existing draw. `checks` runs offline fault injections and compares all matched v1 reader messages and token counts. Neither uses a model. Logs prefixed `offline_` come from disposable simulations with network and subprocess calls blocked. Their simulated counts and labels are excluded from every pilot ledger and result. Status shows all paid attempts, reported extra turns and conservative reserves for open calls. A process marked Z has exited. Confirm the PID and log before starting anything. The first detached run was `extract --execute`. The subsequent `build --execute` replays extraction and then writes questions and certifies the entire sample. The paid stages are mutually exclusive.

### Resume only unfinished work under the same authorization

Resume each unfinished stage separately. Skip the build if `membership.json` is present. The pilot locked the two evidence review sheets between the stages to hide outcomes. No paid action is needed after `done.json`. The lock protects concurrent invocations. Use `touch "$D/PAUSE"` to request a stop at a call boundary. Allow in-flight calls to finish. Move the marker aside before continuing. A hash mismatch or an unpaired reader call needs inspection. Do not erase any logs or regenerate completed answers.

```bash
umask 077
D=data/xbench_l_dev/v2
# For an incomplete build
nohup setsid bash xbench_l/v2/run.sh build --execute --workers 10 >> "$D/build.log" 2>&1 </dev/null &
echo $! > "$D/build.pid"

# Separately, after the build exits and the packet notes are locked
nohup setsid bash xbench_l/v2/run.sh evaluate --execute >> "$D/evaluate.log" 2>&1 </dev/null &
echo $! > "$D/evaluate.pid"
```

The charge ceiling is 4,500 for **all** v2 CLI attempts including failures and excess reported turns, with a 4,050 build ceiling, in-flight reserves and a four-call buffer. Provider-internal retries and invoices are opaque. Local HTTP attempts are separate. `calls.jsonl` and `responses.jsonl` join on integer ID. `requests/<sha256>.json.gz` contains the hashed request, including both roles for Sonnet. `local_calls.jsonl` and `local_responses.jsonl` use their own IDs. Every paid invocation is prelogged, including retries. `*_pins.json` guards stage inputs and code. Replays require exact request bytes, phase and attempt numbers. `extracted/`, `written/` and `pairs/` hold immutable checkpoints. `membership.json` pins the accepted IDs, eligible environments, first three pairs per qualifying environment and the blind review sample before evaluation. `answers/` and `grades/` retain individual deliveries and shuffled batch joins. Review findings never alter membership.

The first writing process stopped deliberately before any semantic gate. `pre_parser/` stores the original source snapshot, first pins, 23 initial checkpoints and a correction note. The final parser deduplicates fact IDs repeated under context and accepts a complete JSON object after an unmatched opening Markdown JSON fence. `envelopes/` records four jobs with eight obsolete retries. All charges remain in the single ledger. Always replay with the corrected build pins. No model prompts changed in this correction.

### Offline reproduction

Review instructions and TSV fields are in [review_protocol.md](v2/review_protocol.md). For this pilot the two packet assessments were entered and locked **before** `evaluate --execute`. The presampled 30 used `review packets 1 30` and `review lock`. Ordinals 31–55 used `review packets 31 55` and `review lock-extra`. Discrepancy labels after grading used `review errors` with the same ranges, then `review final` and `review final-extra`. Existing locked notes are read-only. The saved grades and both reviews are required to regenerate the completed report tables.

After the paid workers exit, these commands require no model access. `audit` and `analysis` reproduce the measured panels, while `final` includes the saved review and hash verification. `review` displays a range from the 55 packets in this fixed order. Use only internal terminals for the evidence and answers.

```bash
umask 077
D=data/xbench_l_dev/v2
bash xbench_l/v2/run.sh audit
bash xbench_l/v2/run.sh analysis
bash xbench_l/v2/run.sh review packets 1 3
bash xbench_l/v2/run.sh review errors 1 3
nohup setsid bash xbench_l/v2/run.sh final >> "$D/final.log" 2>&1 </dev/null &
echo $! > "$D/final.pid"
# After the success message
sha256sum --quiet -c "$D/manifest.sha256"
```

The report tables use `estimates.json` (paired comparisons), `funnel.json`, `details.json`, `sensitivity.json`, `projections.json`, `quality.json` and `context.json`. The 30-item and full reviews are summarized separately in `review_summary.json` and `all_review_summary.json`. A per-environment view is in `environments.tsv`. Reprint the numeric Markdown rows from the audited estimates with the following offline command.

```bash
PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.:src "$HOME/vllm_venv/bin/python" -m xbench_l.v2.tables
```

The final manifest includes the local report, this runbook, v2 code, protocols, data, request archives and review sheets. Operational logs, locks without data, PID files and the manifest itself are excluded. The v1 build and diagnosis each retain their original manifests. To check those independently, run `sha256sum --quiet -c data/xbench_l_dev/checksums.sha256` and `sha256sum --quiet -c data/xbench_l_dev/diagnosis/manifest.sha256` from the repository root.
