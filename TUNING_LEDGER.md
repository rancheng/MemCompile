# G-2026-12-14 / P · tuning ledger for memcompile

Only the former 107-question XBench split (19 environments) is used for
development here. [The rule](CHECKS.md) was committed in `9844c6a5` before
the new measurements. No sealed or public final questions, answer-based
filter, tuning of comparators or change to the rubric. No B4 decision.
The strongest control's tuning count is still needed for the 2× check.

Count a device, precision, reader binding or algorithm change as a separate
resolved configuration. Each row counts distinct development questions.
Cold/warm comparisons, reopens, repeated checks, three seeds, and testing
the identical default through the public API do not create new settings.
Digest prefixes identify the full SHA-256 in the archived observations.

## Prior and matched measurements

Each diagnostic after P34 used only `x3-CONVX066-p237-0`, the first
question of the 103,508-token history nearest 100K. All reranked the
full candidate set, with no answer generation.

| Run | Runtime | Changed setting | Digest prefix | Questions |
| --- | --- | --- | --- | ---: |
| P34 | `221e30ca` | Original CPU float32, uncapped views, separate padded batches, handle cache | `e02f0b94` | 107 |
| Cache-CPU | `4c4f712f` | SQLite feature and term caches, CPU float32 | `2f2b150e` | 1 |
| Cache-CUDA | `cd2e729b` | CUDA bfloat16, host vocabulary lookups, tied binary projection | `54066377` | 1 |
| Views-CUDA | `4fbf9f1c` | First four distinct query views | `67ef971b` | 1 |
| Batch-CUDA | `7351f686` | Joint right-padded, length-sorted windows without duplicate batch tails | `3f5450ad` | 1 |
| Tokens-CUDA | `0cae2874` | Persistent document tokens, offsets and line costs, pinned tokenizer reuse | `e8ac60ec` | 1 |
| Prefix-CUDA | `3e1e3247` | Reuse the causal query prefix across windows | `2349db40` | 1 |

Sources are [P34](tests/results/fresh.jsonl.xz) and the
[matched measurements](tests/results/matched.json.xz). Prefix-CUDA binds
the in-process reader. The next table binds the HTTP reader for comparison
with the actual panel, which changes the digest even for N = all.

## Registered sweep

All rows use the installed `3e1e3247` wheel, four views, joint windows,
cached tokenization, the shared prefix, and identical packing. N affects
the reranked prefix of the fused list. Unscored turns remain available
for backfill. `all` scores every expanded candidate. No reader call during
the sweep.

| Device | N | Config hash prefix | Questions |
| --- | ---: | --- | ---: |
| CUDA | 16 | `5e7023e092169d7b` | 107 |
| CUDA | 32 | `2895b969d8073fd4` | 107 |
| CUDA | 48 | `7f47dc8c31c6b363` | 107 |
| CUDA | 64 | `6e4b6d616d860e36` | 107 |
| CUDA | 96 | `ad94feb66d59d88d` | 107 |
| CUDA | all | `f299fdf20581f8fe` | 107 |
| CPU | 16 | `377d5e448667cb8c` | 107 |
| CPU | 32 | `4546378e10daf6fc` | 107 |
| CPU | 48 | `b5d14ef2e7506439` | 107 |
| CPU | 64 | `497eadbbd418e9fe` | 107 |
| CPU | 96 | `2cc3912a4764c7c5` | 107 |
| CPU | all | `a23aae391a9c5b22` | 107 |

All 12 device × N combinations finished. Each covered 107
distinct questions with indexed reads in all 19 histories. Matched cold
starts and additional cold measurements reuse these same questions.
The [CUDA](tests/results/cuda.json.xz) and [CPU](tests/results/cpu.json.xz)
archives contain the manifests, query IDs, chosen turn IDs, packet
digests, timings and memory peaks.

## Answer panel and decision

The CUDA rule selected **96**. The public default was built from
`3e48bea7` and used with the HTTP reader for the same 107 questions
and all three seeds, 101, 202 and 303. The 321 calls are repetitions
under the CUDA 96 configuration already counted above. Its hash is
`ad94feb66d59d88d2935125d6b5361427b8712bf6a85d6df40035ba8bbbf5f8f`.
The [panel](tests/results/panel.json.xz) used 41 blind answer batches
and one known-answer check, with no retries.

The result was 200/321 versus 196/321 for the recorded A2 comparator,
+1.2461 pp with a one-sided paired lower bound of −4.9844 pp.
The predeclared joint loss condition was false. Retain 96. No second
answer panel or additional development search. Restart and device-switch
checks use the same settings and one already-counted question. The
append check uses a synthetic query on a disposable copy.

## Counts for B4

This continuation evaluated **18** resolved settings on **107**
unique old development questions. Six ran on one question each and
12 on all 107, for 1,290 configuration–question pairs. Including P34,
the stage P total recorded here is **19** settings on **107** unique
questions and **1,397** configuration–question pairs. Count that bound
conservatively even where device or reader binding alone changes the
hash. No inference here establishes compliance relative to another arm.

## Separately recorded checks

* Recorded A2 feature/order and response replay, complete tokenizer
  equivalence, blind-panel reconstruction and accounting preflight each
  touch the same 107 development questions. These checks substitute
  historical inputs and introduce no new candidate configuration.
* The bare tests, bf16 memory probes at batches 1, 4 and 8, allocation
  failure and recovery, projection and prefix comparisons, storage races,
  budget tests, dummy judge, synthetic timing-harness checks, HTTP
  transport and install examples use zero development questions.
