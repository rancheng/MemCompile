# G-2026-12-14 / P · memcompile 0.2.0.dev0

Development work on `g1214-pkg`. No gate decision. Only the former
107-question XBench split was used. No sealed data, public final split,
vLLM changes, push, release or changes outside `pkg/` in this worktree.

## Scope and decision

**The public local default is N = 96.** On CUDA, warm retrieval took
1.73 s median across the 88 warm questions. On the 103,508-token
history it took 1.70 s median on three warm questions. The first
query there took 26.47 s including 23.92 s of document preparation. With the
supplied local Qwen endpoint, `ask` took 10.05 s median on that
history and 8.55 s across all 321 calls, including indexed retrieval
and generation. First-use indexing and model loading are separate
costs. The CPU fallback remains slow. Warm N = 96 retrieval took
134.72 s median on this shared host and 105.63 s on the
103,508-token history. With a new index on that same history the
first CPU query took 1,113.60 s. CPU speed and cold indexing remain
product problems.

The blind end-to-end result was **200/321 (62.31%)** versus recorded
A2_OneShot **196/321 (61.06%)**. The point difference of +1.2461 pp
and one-sided 95% lower bound of −4.9844 pp did not trigger a move to
all candidates. Only N = 96 received the paid comparison. See the
[delivery curve](#delivery-curve-and-timing-conventions),
[latencies and memory](#time-and-memory-by-setting),
[reproduction commands](#reproduction-from-the-repository-root)
and [remaining work](#remaining-work).

## Public end-to-end accuracy

Only N = 96 received new answer judgments. Each of the 107 former XBench
test questions is now development data. All three fixed seeds were
run through a noneditable `memcompile` wheel at `3e48bea7`. Each of
19 new stores was populated from literal turns. With only a path and
`HTTPReader("http://127.0.0.1:8023/v1")` supplied, the package resolved
to CUDA bfloat16 and N = 96. The config SHA-256 was
`ad94feb66d59d88d2935125d6b5361427b8712bf6a85d6df40035ba8bbbf5f8f`.
It matched the selected sweep row before every reader dispatch.
No retrieval overrides, archived features, rankings, gold or evaluations
were passed to the package.

For each seed the runner called `context(q, 3328)` and then
`ask(q, seed=seed)`. The local Qwen/Qwen3.5-9B reader used temperature
0.1, top-p 0.95, thinking off and 768 reserved output tokens. All 321
contexts were identical to those returned inside `ask` and matched the
sweep packets. A separate check reproduced every packet, message,
prompt count and request against the frozen v2.1 packer and verified
321 unique response IDs and physical charges. The 19 closed stores
matched the CUDA sweep files byte for byte.

| System | 101 /107 | 202 /107 | 303 /107 | Correct /321 | Accuracy | Seed SD, pp | Total reader tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded A2_OneShot | 68 | 64 | 64 | 196 | 61.06% | 2.16 | 1,121,975 |
| memcompile N = 96 | 70 | 66 | 64 | 200 | 62.31% | 2.86 | 1,122,917 |

The historical labels were reconstructed from the pinned 442 mixed
Stage 2 batches and their 455 attempts. Only the new answers went to
the blind external `claude-opus-5-5` judge through the frozen v2.1
instrument. The contract digest is
`0178ce36ec0b6f649b3a0de7aa08cff8a27113cf6372e58cf3561301a2de18d2`.
The rubric file hashes to
`3418ba643e1deadbbce2f546ba6ce5371b455a60afbb57694330744c6fd26106`.
The original batch formatter sent question, reference and candidate
answer only. The 321 items were shuffled with seed 20261213,
without deduplication. One known-answer check, 40 batches of eight
and one single-item batch used **42 physical judge requests**, all valid
on the first attempt. Temperature 0, max 128 tokens per judge request.
[Archived calls, verdicts and attempts](tests/results/panel.json.xz)
rescore identically without any API access.

Pair on environment, question and seed. Both systems were correct on
171 pairs and both wrong on 96. The new system gained 29 and lost 25.
Following the Stage 2 cluster bootstrap, NumPy `default_rng(20261213)`
draws 19 sorted environment indices with replacement 10,000 times,
pooling all questions and seeds within the sampled environments.
The paired accuracy difference is **+1.2461 pp**. The linear fifth
percentile is **−4.9844 pp** (one-sided 95% lower bound). The two-sided
95% interval is **[−6.1114, +8.9242] pp**. A second calculation using
expanded per-pair differences reproduced all three percentiles.

The override requires a point loss strictly greater than 2 pp **and**
a lower bound strictly below −5 pp. Neither condition occurred.
**Keep N = 96.** The interval includes losses and gains. These are
descriptive development results with a historical comparator. There
is no evidence here of a statistically established gain, a held-out
result or an independent R6 audit.

All 321 responses finished with `stop`. The reader recorded 1,060,359
input and 62,558 output tokens, mean 3,498.18 combined per call. The
maximum actual and reserved totals were 4,040 and 4,096. The client
peaked at 3.61 GiB RSS. Reader server memory and judge usage are separate.

| Public calls | n | Context median / p95 s | Ask median / p95 s | Both calls median / p95 s |
| --- | ---: | ---: | ---: | ---: |
| All questions × seeds | 321 | 1.87 / 9.55 | 8.55 / 17.00 | 10.60 / 22.72 |
| 103,508-token history | 12 | 1.69 / 15.87 | 10.05 / 16.26 | 11.74 / 29.97 |

Context includes the first cache build on each history. Each subsequent
`ask` does its own retrieval with indexed documents and includes the
local HTTP generation. The last column measures the paired operations
per request. A client that only needs an answer can call `ask` directly.
These measurements do not predict latency for the in-process CPU 9B reader.

## What changed

* `70418f59` renamed the import, distribution, tools, tests, XDG directories
  and database environment variable. The old candidate database can still
  be opened by its explicit path. No legacy data is moved. The bare tier
  has zero mandatory third-party dependencies. See the [quickstart](README.md).
* `4c4f712f` persists both view indexes, term data and source-checked
  float16 vectors in one SQLite file. `add` updates FTS and term data.
  A first read can populate derived tables. The corpus stays append-only.
  Cache publication is transactional and skipped if the namespace advanced
  during inference. A late parent/root invalidates dependent context.
  `aa878be7` also checks for missing term data on reopen.
* `cd2e729b` selects native CUDA bfloat16 when available, otherwise CPU
  float32. A CUDA allocation failure in automatic mode releases the failed
  retrieval and retries on CPU before reader dispatch. Pinning `device`
  disables fallback. Device, dtype, feature digests and reranker settings
  appear in the resolved JSON and affect the config hash. A change to N,
  reader or query never demands document re-embedding.
* `4fbf9f1c`, `7351f686`, `0cae2874` and `3e1e3247` keep the first four
  distinct query views including the question, rerank the top N of the
  expanded set by pre-rerank fusion, then keep unscored turns in fused
  order for backfill. Both views share length-sorted right-padded batches
  of up to eight real windows. Each question shares one causal prefix
  across windows. Each turn retains its raw and contextual maxima, fusion
  weights and A2 priority. Document tokens, character offsets and line
  counts have their own SQLite hash. Long query-dependent cuts use source
  characters and are re-encoded. Final packet admission still counts the
  literal, chronologically rendered request.
* No reader seed influences retrieval. The comparison uses the pinned
  Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B, 384/256 document/query
  embedding prefixes, 512-token reranker windows with 64-token overlap,
  and Qwen3.5-9B framing. The reader has 3,328 input and 768 reserved output
  tokens. The supplied endpoint and in-process reader have distinct hashes.

## Device fit and matched measurements

Shared Intel Core i7-14700KF, 31.1 GiB RAM, RTX 3090 24 GiB, driver
595.99.02, Python 3.12.3, SQLite 3.45.1 and PyTorch 2.13.0+cu130. The
existing vLLM engine held about 21,032 MiB. A fully resident synthetic
probe found 2,484.8 MiB free after CUDA initialization. Both bf16 networks
loaded at 2,272.7 MiB allocated. Four 512-token windows left only 48.8 MiB
free. Eight 384-token embedding inputs then raised CUDA OOM. No service
configuration was changed. The [fit probe and logs](tests/results/fit.json.xz)
include the exact original probe source.

The implementation gathers the two tied vocabulary tables on the host
(about 592 MiB saved on device) and computes the transformer layers and
the two-label projection on the selected device. The CUDA allocator
retried an allocation during the capped-views diagnostic. That run
completed on CUDA. Separately limiting only the test process's PyTorch
allocator to 1.5% produced a real OOM, a warning, a successful CPU query
and zero PyTorch CUDA bytes still allocated. Tests also simulate OOM
during retrieval and reject silent fallback for explicit CUDA.

Matched development question `x3-CONVX066-p237-0`, first in the history
closest to 100K by summed Qwen3.5 reader token counts of literal bodies
(103,508 tokens, 923 turns). Full rerank, no answer generation. Each row
is a single run of the same query three times. Columns are wall seconds.
The first column distinguishes empty-cache builds from existing-index
reads. Load and ingest are separate. Warm uses the same handle. Reopen
uses a new handle in the same process with SQLite query-only enabled.
The two last reads made zero writes and produced identical packets to
the first within each row.

| Change | First read | Warm | Reopened | Handle open on reopen | Peak RSS GiB | CUDA allocated / reserved MiB | Same packet as A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SQLite cache, CPU | 651.315 cold | 227.891 | 263.787 | 3.323 | 6.46 | — | yes |
| CUDA and binary projection | 18.162 cold | 4.534 | 4.671 | 1.780 | 3.90 | 1806 / 2146 | yes |
| First four views | 5.534 indexed | 4.834 | 5.017 | 1.943 | 3.74 | 1807 / 2042 | no |
| Joint window batching | 4.682 indexed | 4.030 | 4.302 | 1.867 | 3.75 | 1798 / 1874 | no |
| Token cache and tokenizer reuse | 19.304 cold | 3.628 | 3.707 | 0.011 | 3.61 | 1797 / 1984 | no |
| Shared query prefix | 5.072 indexed | 3.417 | 3.338 | 0.035 | 3.42 | 1798 / 1850 | no |

Before these changes, [the original P34 run](tests/results/fresh.jsonl.xz)
measured 625.962 s cold on this question, 409.382 s for the index and
166.756 s median for the other three warm queries in this history.
Across all histories, it recorded 561.136 s cold and 183.194 s warm
medians and 6.41 GiB peak RSS. Those were in-memory stores. A restart
discarded both vector matrices.

For the CPU row, 427.204 s of cold document work became 0.020 s on
reopen. Reranking alone took 262.102 s on reopen. CUDA before token
caching built the document matrices in 13.564 s. Enabling token caching
gave 15.633 s of cold preparation. The two CUDA builds matched byte for
byte on 1,846 vectors. The view cap alone did not improve the matched
wall time. Capping and later sharing the prefix each changed this packet.
These sequential timings include contention and cannot isolate small
effects. [Matched observations and phase logs](tests/results/matched.json.xz)
have SHA-256 `810c747782f14db409f2bbd67c005906459350b9368e69f6b215551c1871e308`.

## Delivery curve and timing conventions

The [precommitted protocol](CHECKS.md) is in `9844c6a5`. The
[tuning ledger](TUNING_LEDGER.md) counts every development setting.
No measurements use sealed data or tune the reader or judge.

Every setting used only raw turns or cached document features
created by this same wheel. No saved query vectors, candidates, ranks,
scores, judgments or answers entered retrieval. All settings covered
the same 14,282 turns and 19 environments. For each device and N,
a fresh process opened a separate SQLite file per environment. The
107 indexed queries were the first read after reopening each file
(19) plus the remaining queries on each handle (88). All indexed
reads encoded **zero** documents and left every file byte-identical.
These 107 indexed results determine the delivery counts.

Cold means the first question in a history with an empty feature cache
after literal ingest. All six CUDA settings and CPU full reranking
started from 19 empty stores each. On the shared CPU, by the seventh
history, the projected cost of all repetitions exceeded the time
available. Before the five CPU shortlist runs, `9d7a0fc6` and
`aa970b40` specified the matched option in the original protocol.
The target was every history within 20% of 100K tokens. To protect
all 107 indexed timings under heavy contention, each CPU shortlist
process first built CONVX066 independently. For the remaining 18,
it reopened copies of the closed CPU full-run stores. The package,
device, index and tokenizer hashes had to agree. Reopening a copy
still runs a fresh query.

At this checkpoint, CONVX066 is the first of the eight targeted
histories with an independent cold observation for every setting. Extra
cold starts are being measured separately. The indexed queries and
accuracy decision are complete. Only actual cold builds enter a cold
statistic.

Whenever both a cold and an indexed measurement exist, the packet,
chosen IDs, prompt count and rendered request digest must agree.
The matched group takes the intersection across all settings on both
devices. The measurement order depends on history length only.

Timing covers public `context` through the final rendered packet. It
excludes construction, ingestion and reader generation. Memory figures
use the highest process RSS and PyTorch peak allocated and reserved
VRAM for each setting. CUDA figures exclude the driver context and other processes. CPU
and CUDA overlapped on different cores of a shared workstation.
Other workloads varied throughout. Eight CPU threads were pinned
to CPUs 0, 2, …, 14. The recorded affinity of `[0]` is for the
OpenMP main thread after binding. The CUDA retrieval process ran on
CPUs 16–23. Compare the 88 warm queries with the old warm time.

Support counts exact gold turns across 406 question-turn pairs. Complete
requires every support turn. Both requires at least one gold turn from
each annotated thread. Exact means an identical literal A2 packet and
rendered request hash. Counts other than support are over 107 questions.
The scorer reconstitutes the literal text from the corpus for every row.
The recorded A2 baseline is 287/406 supports, 54 complete, 87 both and
107 exact by construction.

The four-view cap affected 105 of 107 questions, taking the number of
query encodes from 643 to 428 over the 107 indexed observations. The
CUDA runs each encoded 28,564 document views once on cold start and
zero on all later reads. Across N, each of the 19 histories produced
one byte-identical CUDA store, verified by SHA-256, SQLite integrity
and foreign-key checks, and comparison with the original source turns.

The N = 96 panel recorded 16,988 expanded candidates across the 107
unique questions. Of those, 10,272 went through both reranker views,
a 39.5% reduction in turns scored. Long turns can still need multiple
windows. All 2,359 admitted turns came from the scored prefix in this
panel. The fused tail remains available when shortlists are too small.

| Device | N | Support /406 | Recall | Complete | Both | A2 exact | Mean ID Jaccard | Eligible on device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CUDA | 16 | 249 | 61.33% | 37 | 70 | 0 | 0.464 | no |
| CUDA | 32 | 270 | 66.50% | 42 | 79 | 3 | 0.599 | no |
| CUDA | 48 | 279 | 68.72% | 50 | 82 | 8 | 0.713 | no |
| CUDA | 64 | 283 | 69.70% | 52 | 86 | 13 | 0.784 | no |
| CUDA | 96 | 289 | 71.18% | 57 | 87 | 28 | 0.857 | yes |
| CUDA | all | 290 | 71.43% | 56 | 87 | 32 | 0.878 | yes |
| CPU | 16 | 249 | 61.33% | 37 | 70 | 0 | 0.463 | no |
| CPU | 32 | 271 | 66.75% | 44 | 80 | 4 | 0.600 | no |
| CPU | 48 | 274 | 67.49% | 49 | 81 | 9 | 0.714 | no |
| CPU | 64 | 282 | 69.46% | 52 | 85 | 13 | 0.780 | no |
| CPU | 96 | 288 | 70.94% | 56 | 87 | 27 | 0.852 | yes |
| CPU | all | 289 | 71.18% | 55 | 87 | 31 | 0.880 | yes |

CUDA fit on this machine, so its curve determines the public candidate.
Full reranking delivered 290 supports and 56 complete sets. The
minimum complete count is 55. A 1 pp absolute difference allows 4
of 406 hits, giving the inclusive range 286–294. N = 96 was the
first setting to meet both conditions, with 289 hits and 57 complete
sets. Relative to full, its median warm time fell from 2.62 to 1.73 s.
Both-thread hits, agreement and latency did not enter that decision.

Independently, CPU full reranking delivered 289 supports and 55
complete sets, so the CPU cutoffs were 285–293 and at least 54.
The first qualifying CPU setting was **96** with 288 supports
and 56 complete sets. This diagnostic did not change the public
default. Only the automatic CUDA profile received the answer panel.

CPU and CUDA returned identical packets on 73, 49, 55, 70, 70, 62
of 107 questions respectively for N = 16, 32, 48, 64, 96, all.
Across all 19 full-run database pairs the source turns, lexical indexes,
term data, token features and vector source digests matched. The
embedding and ranking computations use different precision. Do not
assume the CUDA answer score transfers to CPU.

### Time and memory by setting

The table reports median and nearest-rank p95 in seconds. For
fewer than 20 observations p95 is the maximum. Matched cold uses
one history (CONVX066), so both entries report the same observation. Warm uses 88 requests, reopen 19 and
indexed all 107. The [CUDA](tests/results/cuda.json.xz) and
[CPU](tests/results/cpu.json.xz) archives record each observation.
The all-history cold counts and timings appear in the next table.

| Device | N | Matched cold median / p95 s | Warm median / p95 s | Reopen median / p95 s | Indexed median / p95 s | RSS GiB | CUDA alloc / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 16 | 16.61 / 16.61 | 0.50 / 0.57 | 0.57 / 0.76 | 0.51 / 0.66 | 3.78 | 1797.1 / 2042 |
| CUDA | 32 | 15.88 / 15.88 | 0.75 / 0.86 | 0.82 / 1.03 | 0.76 / 0.90 | 3.78 | 1798.5 / 2042 |
| CUDA | 48 | 15.43 / 15.43 | 1.02 / 1.28 | 1.10 / 1.42 | 1.04 / 1.34 | 3.79 | 1801.3 / 2044 |
| CUDA | 64 | 18.66 / 18.66 | 1.23 / 1.50 | 1.34 / 1.69 | 1.26 / 1.53 | 3.84 | 1802.9 / 2044 |
| CUDA | 96 | 26.47 / 26.47 | 1.73 / 2.23 | 1.80 / 2.30 | 1.76 / 2.23 | 3.83 | 1804.1 / 2044 |
| CUDA | all | 16.97 / 16.97 | 2.62 / 3.73 | 2.69 / 3.62 | 2.65 / 3.71 | 3.64 | 1804.6 / 2044 |
| CPU | 16 | 981.13 / 981.13 | 22.95 / 35.05 | 21.56 / 35.42 | 22.53 / 35.05 | 6.46 | — |
| CPU | 32 | 841.13 / 841.13 | 44.98 / 55.76 | 40.42 / 57.65 | 44.15 / 55.76 | 6.46 | — |
| CPU | 48 | 1056.85 / 1056.85 | 77.86 / 99.48 | 69.84 / 95.47 | 77.02 / 99.01 | 6.46 | — |
| CPU | 64 | 1487.02 / 1487.02 | 108.52 / 184.65 | 101.13 / 181.91 | 106.77 / 181.91 | 6.46 | — |
| CPU | 96 | 1113.60 / 1113.60 | 134.72 / 218.79 | 128.86 / 228.04 | 130.82 / 218.79 | 6.46 | — |
| CPU | all | 519.73 / 519.73 | 165.90 / 271.55 | 147.96 / 280.06 | 160.76 / 271.55 | 6.48 | — |

### Independent cold starts and total measured work

Cold n counts independent starts. Cold median and p95 use **all**
measured empty-cache queries for that setting, including the matched
sample. Add through Context are sums in seconds. Add covers only turns
actually ingested. Context covers all 107 indexed requests plus the
listed cold starts. Build includes both initial encoding and loading
stored features. Search includes query encoding and rank fusion.
Context also includes the snapshot, FTS queries, admission and
rendering, so it exceeds the sum of the three timed phases. Handle
open and add time are separate. The final column divides rerank time
by total context time over just the 107 indexed queries.

| Device | N | Cold n | Cold median / p95 | Add | Build | Search | Rerank | Context | Rerank share, indexed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 16 | 19 | 14.02 / 26.26 | 77.7 | 235.6 | 6.5 | 41.1 | 299.4 | 63.16% |
| CUDA | 32 | 19 | 14.50 / 28.85 | 78.8 | 240.8 | 6.4 | 71.7 | 335.9 | 74.71% |
| CUDA | 48 | 19 | 15.36 / 31.50 | 80.1 | 251.5 | 6.5 | 107.9 | 383.3 | 81.34% |
| CUDA | 64 | 19 | 15.50 / 36.39 | 79.2 | 251.1 | 6.4 | 135.6 | 410.2 | 84.70% |
| CUDA | 96 | 19 | 16.15 / 29.18 | 99.0 | 252.2 | 6.5 | 202.0 | 478.0 | 89.11% |
| CUDA | all | 19 | 16.71 / 29.16 | 92.8 | 243.6 | 6.9 | 333.8 | 602.9 | 92.71% |
| CPU | 16 | 1 | 981.13 / 981.13 | 44.6 | 959.6 | 95.6 | 2489.5 | 3558.1 | 95.77% |
| CPU | 32 | 1 | 841.13 / 841.13 | 5.4 | 805.0 | 103.2 | 4689.2 | 5612.1 | 97.57% |
| CPU | 48 | 1 | 1056.85 / 1056.85 | 13.3 | 1007.1 | 140.5 | 8262.6 | 9430.2 | 98.08% |
| CPU | 64 | 1 | 1487.02 / 1487.02 | 14.6 | 1369.0 | 175.2 | 12745.2 | 14313.7 | 98.45% |
| CPU | 96 | 1 | 1113.60 / 1113.60 | 9.8 | 1008.1 | 112.3 | 14398.8 | 15536.0 | 99.11% |
| CPU | all | 19 | 1062.05 / 2154.68 | 167.9 | 15762.9 | 112.2 | 21303.8 | 37195.5 | 99.40% |

At N = 96 the document cache eliminated all repeated document
encodes. Reranking still accounted for 99.11% of indexed
CPU wall time and 89.11% on CUDA. These measurements took place
under changing host load. The CPU timings, especially individual
cold starts, cannot isolate the effect of N.

### Matched 103,508-token history

Each main process starts with this same history. First open includes
asset verification and loading both retrieval models. The 923 `add`
calls include lexical indexing and durable commits. The build column
is a subset of cold `context`. Reopened is the same first question
on a new handle in the same process. The last column is the median
for three different queries. The file grows from 3.29 MiB to 12.91 MiB
on first read.

| Device | N | First open s | 923 adds s | Build s | Cold s | Reopened s | Other 3 warm median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 16 | 8.03 | 4.80 | 16.05 | 16.61 | 0.61 | 0.47 |
| CUDA | 32 | 8.29 | 4.84 | 15.15 | 15.88 | 0.77 | 0.70 |
| CUDA | 48 | 9.25 | 5.26 | 14.54 | 15.43 | 0.92 | 0.89 |
| CUDA | 64 | 10.31 | 5.52 | 17.21 | 18.66 | 1.41 | 1.26 |
| CUDA | 96 | 10.77 | 8.87 | 23.92 | 26.47 | 1.91 | 1.70 |
| CUDA | all | 10.26 | 5.26 | 14.43 | 16.97 | 2.59 | 2.52 |
| CPU | 16 | 26.30 | 44.56 | 957.60 | 981.13 | 25.70 | 20.58 |
| CPU | 32 | 12.19 | 5.36 | 803.75 | 841.13 | 37.93 | 35.17 |
| CPU | 48 | 29.27 | 13.30 | 1004.14 | 1056.85 | 54.30 | 58.62 |
| CPU | 64 | 24.21 | 14.60 | 1366.25 | 1487.02 | 101.13 | 113.88 |
| CPU | 96 | 12.76 | 9.79 | 1006.31 | 1113.60 | 98.84 | 105.63 |
| CPU | all | 3.92 | 4.54 | 443.88 | 519.73 | 94.17 | 92.10 |

An additional fresh process opened the existing N = 96 CUDA database
in 16.67 s and reproduced the cold packet in 3.26 s, with **zero**
document encodes and an unchanged file. The combined time was 19.93 s.
On a disposable copy, a new synthetic turn took 0.015 s to add. The
next query encoded only its two views, spending 0.184 s on feature
preparation and 1.72 s on the whole context. It included the new turn.

A new CPU process took 14.69 s to open the same history's CPU
store and 72.70 s to reproduce its packet (87.38 s total).
It too encoded **zero** documents and left the file unchanged. The
same append on another disposable copy took 0.015 s. Only two
new document views were encoded in 0.213 s of preparation and the
whole query took 70.42 s, including the new turn. See the
[restart records](tests/results/restart.json).

A separate disposable copy started with the CUDA features only.
Explicit CPU retrieval on this file took 874.77 s. It computed
1,846 CPU vectors with the model and made zero calls to the per-document
tokenizer. The resulting SQLite file had the original 1,846 token
rows and exactly the union of both independent vector sets (3,692
rows including the original CUDA vectors). A new CPU handle reproduced
the same CPU packet in 116.96 s with zero document encodes and
unchanged database bytes. This device change is separate from the
empty-store cold measurements.

## Reproduction from the repository root

The log uses the existing local vLLM Python environment and verified model
snapshots. All checkout imports below disable bytecode writes. Use a new
scratch directory. The path in `R` supplies only the pinned old data and
recorded outputs. The roots in `E`, `Z` and `Q` are existing local files.

```sh
set -euo pipefail
export P=$PWD/pkg R=$HOME/Codes/recursive_agentic_memory PY=$HOME/vllm_venv/bin/python
export T=$(mktemp -d) SOURCE_DATE_EPOCH=1797308004
export XDG_CACHE_HOME=$T/cache XDG_DATA_HOME=$T/data
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export E=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
export Z=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473
export Q=$HOME/models/Qwen3.5-9B
PYTHONPATH=$P/src "$PY" pkg/tools/link_assets.py "$E" "$Z" "$Q"
```

### Matched runs

The package at each commit ran `pkg/tests/measure.py` against the same
question. Run the commands in order. A scratch checkout via `git archive`
reproduces the successive source versions without changing the branch.
The previously linked assets are unchanged. Captured stdout and stderr
are the two inputs per setting to `changes.py`.

```sh
mkdir "$T/runs"
measure_revision() {
  local rev=$1 name=$2 db=$3 cores=$4
  shift 4
  mkdir "$T/$rev"
  git archive "$rev" pkg | tar -xC "$T/$rev"
  PYTHONPATH="$T/$rev/pkg/src" taskset -c "$cores" "$PY" "$T/$rev/pkg/tests/measure.py" \
    "$R" "$T/$db.sqlite" "$@" >"$T/runs/$name.jsonl" 2>"$T/runs/$name.log"
}
OMP_PROC_BIND=close OMP_PLACES=cores measure_revision 4c4f712f cache-cpu cpu-cache 0,2,4,6,8,10,12,14
measure_revision cd2e729b cache-gpu cache-gpu 16-23
measure_revision 4fbf9f1c cap-gpu cache-gpu 16-23 --reuse --options '{"device":"cuda"}'
measure_revision 7351f686 batch-gpu cache-gpu 16-23 --reuse --options '{"device":"cuda"}'
measure_revision 0cae2874 token-gpu token-gpu 16-23 --options '{"device":"cuda"}'
measure_revision 3e1e3247 prefix-gpu token-gpu 16-23 --reuse --options '{"device":"cuda"}'
python3 pkg/tests/changes.py "$T/runs" --archive "$T/matched.json.xz"
python3 pkg/tests/changes.py pkg/tests/results/matched.json.xz
```

### Installed curve

The actual wheel was built at `3e1e3247`. The SHA-256 was
`7da021b93184cdf4359e19a383f8f94f72018d5b481c52d8152e2d47ce969061`.
The later missing-table recovery and version metadata changes do not
alter ranking. The per-configuration raw records include package file
hashes, manifest, hardware, packet and render digests, chosen IDs,
encoder counts, storage size, per-phase timings and peaks.

```sh
mkdir -p "$T/source" "$T/curve"
git archive 3e1e3247 pkg | tar -xC "$T/source"
"$PY" -m pip wheel --no-build-isolation --no-deps --no-cache-dir --no-index "$T/source/pkg" -w "$T/curve"
"$PY" -m pip install --no-index --no-deps --target "$T/curve/install" "$T/curve"/memcompile-*.whl
export PYTHONPATH=$T/curve/install
# The CUDA and CPU loops ran in separate shell processes.
for n in all 16 32 48 64 96; do
  taskset -c 16-23 "$PY" "$P/tests/sweep.py" "$R" "$T/sweep-data" cuda "$n"
done
for n in all 16 32 48 64 96; do
  CUDA_VISIBLE_DEVICES="" OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0,2,4,6,8,10,12,14 \
    "$PY" "$P/tests/sweep.py" "$R" "$T/sweep-data" cpu "$n"
done
python3 pkg/tests/curve.py "$R" "$T/sweep-data" --devices cuda --archive "$T/cuda.json.xz"
python3 pkg/tests/curve.py "$R" "$T/sweep-data" --devices cpu --archive "$T/cpu.json.xz"
python3 pkg/tests/curve.py "$R" "$T/sweep-data" >"$T/direct-summary.json"
```

### Public wheel and blind comparison

The tested public wheel was built at `3e48bea7` with SHA-256
`eee9f0248f5f10a348474a633d4014a8244a36562e990dac94cf629f59fd3d43`.
This was a noneditable install. A clean rebuild
from the committed package with the same build environment is
byte-identical.

```sh
mkdir -p "$T/panel-source" "$T/panel-wheel"
git archive 3e48bea7 pkg | tar -xC "$T/panel-source"
"$PY" -m pip wheel --no-build-isolation --no-deps --no-cache-dir --no-index "$T/panel-source/pkg" -w "$T/panel-wheel"
"$PY" -m pip install --no-index --no-deps --target "$T/panel-wheel/install" "$T/panel-wheel"/memcompile-*.whl
export PYTHONPATH=$T/panel-wheel/install
EXPECTED=ad94feb66d59d88d2935125d6b5361427b8712bf6a85d6df40035ba8bbbf5f8f
taskset -c 16-23 "$PY" -B pkg/tests/panel.py "$R" "$T/panel" "$EXPECTED" "$T/panel-wheel"/memcompile-*.whl
export PYTHONPATH="$P/..:$P/../src:$T/panel-wheel/install"
export CUDA_VISIBLE_DEVICES=""
"$PY" -B pkg/tests/baseline.py "$R"
"$PY" -B pkg/tests/verify_replay.py "$R"
"$PY" -B pkg/tests/protocol_checks.py -v
```

The last three commands reconstruct the 196 recorded successes, render
321 known requests into 41 batches plus ping without sending them, and
exercise five offline decision, retry and accounting tests. The old
instrument imports come from the checkout. All scoring and audit
commands leave the locked trees untouched.

The one authorized live judge invocation used the following command.
It sends paid requests. The existing journal is the budget record.
Do not rerun it for offline verification.

```sh
"$PY" -B pkg/tests/verify_panel.py "$R" "$T/panel" "$T/cuda.json.xz" --execute --archive "$T/panel.json.xz"
```

### Offline reproduction of the two tables and the accuracy decision

Use the repository root and the old development files in `R`. The
following reads the archived logs without inference or network calls.
The panel contains development texts, references, generated answers,
provider records, raw judge messages and verdicts. Treat these as
sensitive development data. They are excluded from the wheel.

```sh
sha256sum -c pkg/tests/results/SHA256SUMS
python3 pkg/tests/curve.py "$R" pkg/tests/results
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$P/..:$P/../src:$T/panel-wheel/install" \
  "$PY" -B pkg/tests/verify_panel.py "$R" pkg/tests/results/panel.json.xz pkg/tests/results/cuda.json.xz
```

### Other checks and deliberate failures

For the original fit experiment `70418f59` still loaded the whole tied
vocabularies on CUDA. The probe tests batch sizes 1, 4 and 8 with both
models live and prints synchronized memory statistics. The following
extracts it for inspection. Running it again requires GPU headroom and
may reproduce the OOM. The allocator-limit check runs in its own process.

```sh
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$T/panel-wheel/install"
python3 -c 'import json,lzma,sys; sys.stdout.write(json.loads(lzma.open("pkg/tests/results/fit.json.xz").read())["probe.py"])' >"$T/probe.py"
mkdir "$T/70418f59"
git archive 70418f59 pkg | tar -xC "$T/70418f59"
PYTHONPATH="$T/70418f59/pkg/src" "$PY" "$T/probe.py" || echo "See probe error above"
PYTHONPATH="$T/cd2e729b/pkg/src" "$PY" "$T/cd2e729b/pkg/tests/device_checks.py" --limited
```

The temporary directory for `cd2e729b` comes from the matched runs.
The output was `Limited allocator cpu float32 6cea14b9… ('a:t0',)
remaining allocated bytes 0`. The pre-cache tokenizer and the
cached implementation were checked separately.

```sh
git show 7351f686:pkg/src/memcompile/models.py >"$T/old_models.py"
"$PY" pkg/tests/token_equivalence.py "$R" "$T/old_models.py"
"$PY" pkg/tests/inference_checks.py cuda
CUDA_VISIBLE_DEVICES="" "$PY" pkg/tests/inference_checks.py cpu
```

Token IDs matched for all 28,564 document embedding inputs and all
35,148 historical reranker windows. Against uncached, individually
scored synthetic sequences and the full tied output projection,
minimum last-state cosine was 0.999700 on CUDA and 0.99999958 on CPU.
Maximum absolute P(yes) differences were 0.000275365 and 0.0000000254.
These are sanity checks on 11 synthetic examples. They do not imply
identical packet selection on real questions.

The N = 96 installed wheel also repeated both inference checks and
automatic fallback. With four CPU threads the maximum discrepancy
was 0.0000000577. The CUDA discrepancy was unchanged. The 1.5% allocator
limit again returned the synthetic turn on CPU float32 with zero CUDA
bytes allocated after recovery.

```sh
export PYTHONPATH="$T/panel-wheel/install" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
CUDA_VISIBLE_DEVICES="" taskset -c 24-27 "$PY" -B pkg/tests/inference_checks.py cpu
taskset -c 24-27 "$PY" -B pkg/tests/device_checks.py --limited
taskset -c 16-23 "$PY" -B pkg/tests/inference_checks.py cuda
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
```

### Installed-wheel checks

These checks used the wheel above, a fresh bare venv and the existing
local environment for model-dependent checks. Set `PYTHONPATH` to the
installed package directory, and hide CUDA for the CPU-only commands.

```sh
export PYTHONPATH="$T/panel-wheel/install"
python3 pkg/tools/count_core_lines.py
taskset -c 24-27 python3 pkg/tests/install_wheel.py "$T/panel-wheel"/memcompile-*.whl
for check in local_checks device_checks cache_checks; do
  CUDA_VISIBLE_DEVICES="" taskset -c 24-27 "$PY" -B "pkg/tests/$check.py" -v
done
for check in replay_search replay_calls; do
  CUDA_VISIBLE_DEVICES="" taskset -c 24-27 "$PY" -B "pkg/tests/$check.py" "$R"
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 24-27 \
  "$PY" -B pkg/tests/local_smoke.py --retrieval-only
```

```text
1346 core lines (limit 2000)
memcompile 0.2.0.dev0, 24,742-byte wheel, six requirements only under the local extra
bare-lexical 52a1335f87cdbdd19ea71acc1ad4ab8e35c1b9e3c49fdc61212b0fcadd0ea86b Project Linden moved to Bergen.
install through quickstart: 0.610 s
19 bare tests, 7 local, 7 device and 9 cache tests OK
Exact searches, maxima, fusion and full orders: 107/107, 35148 windows
107 packets, 321 requests exact, 31 false rejections avoided, total 1121975, peak 3834, no writes
local-a2 dd22111ff0ec3b5fa6a79191482f361babf07d7cc336143f97287487c3255079 ('a:t0',) 100
Missing generation assets rejected
Unchanged SQLite bytes after indexed reopen
```

The install clock starts after venv creation and uses a local wheel
without indexes or pip caches. The machine already had Python and
SQLite. No clean-machine or release certification. The replay checks
use the original uncapped views with stored model outputs or ranked IDs
and responses. They verify behavior at the substitution boundaries.
The fresh curve and answer panel use no such substitutions.

The following used the closed development stores under the same
scratch root after the sweep and answer generation.

```sh
taskset -c 16-23 "$PY" -B pkg/tests/restart.py "$R" "$T/sweep-data/cuda-96"
CUDA_VISIBLE_DEVICES="" OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0,2,4,6,8,10,12,14 \
  "$PY" -B pkg/tests/restart.py "$R" "$T/sweep-data/cpu-96" "$T/sweep-data/cuda-96"
taskset -c 24-27 python3 pkg/tests/check_indexes.py "$R" "$T/sweep-data" --panel "$T/panel"
```

```text
cuda 114 closed stores verified, distinct files per history [1]
cuda 114 independent builds, 0 verified copies for indexed timing
Public answer panel 19 / 19 byte-identical to sweep
cpu 114 closed stores verified, distinct files per history [1]
cpu 24 independent builds, 90 verified copies for indexed timing
Identical CPU and CUDA turns, lexical indexes, document tokens and vector sources 19
```

## Remaining work

| Step | Open work |
| --- | --- |
| 5 | Opt-in multi-step reading, diagnostics, independent config verification and routing through the shared v3 instrument, admission and accounting. Freeze the reader and instrument in B. Compare tuning counts with the strongest control for B4. |
| 6 | MCP for Claude Code and Codex CLI, OpenAI-compatible proxy, Python SDK middleware and LangChain/LangGraph. Each still needs real harness tests, including overflow, error, streaming and capture checks. |
| 7 | Packaging transition, final migration review, license, release docs, CI and extras. Measure the advertised install profiles on a clean machine. No release or push. |
| 8 | C budget tiers, ablations, seeds and second split. Independent reproduction, review and freeze of the actual public default through D. |

<details>
<summary>Archived steps 0–4 through 221e30ca</summary>

This earlier report describes the pre-rename implementation only. Its
no-GPU and no-judge statements, old storage rules, commands and build
hashes apply to those steps. Earlier package and cache names are elided
below. Retrieve the original log with `git show 221e30ca:pkg/STATUS.md`.

Development evidence on branch `g1214-pkg`. No P gate is marked passed.
The locked trees and goal ledger are unchanged. No GPU, paid APIs, new
judging, sealed split, public final split or push. Steps 0–2 used no live
generation.

## Historical reference

Registered the checks in [CHECKS.md](CHECKS.md). Used detached worktrees
at the three commits below, separate Python 3.12.3 venv interpreters and
read-only scratch copies of the required data and recorded outputs from
`/home/ubuntu/Codes/recursive_agentic_memory`. The copies occupied their
original relative paths. SQLite indexes were read immutable. The historical
audit wrote its result outside each checkout. CUDA was hidden, Hugging Face
offline mode was enabled, bytecode writes were disabled and a temporary
Linux seccomp wrapper denied socket connects. Historical Python paths
started with the corresponding tree and its src directory, then the
existing vllm_venv site packages and, for plotting, memdb site packages.
These were reused installed libraries, without a fresh dependency install.
The CPU tests used cached embedding weights. The fixture export used saved
vectors, saved scores, local tokenizer and template, and recorded responses.

Historical library versions recorded with importlib.metadata were
NumPy 2.3.5, Jinja2 3.1.6, tokenizers 0.23.2, Transformers 5.17.0,
PyTorch 2.13.0, safetensors 0.8.0, Matplotlib 3.11.2, FastAPI 0.136.3,
httpx 0.28.1, Pydantic 2.13.5, Uvicorn 0.52.4 and OpenAI 3.13.0.
This records direct versions only. The bare wheel uses none of them.

Commands below show the Python invocations from each historical tree.
`P` is the absolute candidate pkg directory and `T` was temporary scratch.
Outputs are condensed.

```text
3f2c36fe
$ python -m unittest tests.test_frozen_instrument_v1 tests.test_instrument_v2
Ran 28 tests in 13.389s
OK
$ python -u tests/test_memos_infinite_contract.py
ALL CONTRACT TESTS PASSED!  (seven function tests)

308522c1
$ python -m unittest tests.test_stage1_v1_1_test
Ran 7 tests in 0.568s
OK
$ python -c 'from scripts import audit_stage1_v1_1_test as a; import os; a.AUDIT=a.OUT.__class__(os.environ["T"])/"audit.json"; print(a.run.d1()); a.audit()'
308522c1b0f4db4beba086f68de504e7b2923fe1
Verified 19 environments, 14282 atomic turns, 380/380 exact supports
Stage1_V1_1_B2a36 and S1_V1_1_DistractorTest_768 each had 321 rows.

73c5f024
$ python -m unittest tests.test_stage2 tests.test_stage2_test
Ran 17 tests in 22.348s
OK
$ python "$P/tools/export_a2.py"
Verified 19 environments, 14282 atomic turns, 380/380 exact supports
Replayed 107 searches and 321 calls, 3985528 bytes
```

The exporter verifies the Stage 2 D1 lock and complete manifest. It checks
the two index sets, retrieves all 107 search records, checks 35,148 window
scores and reconstructs the full A2 ordering. The historical one-shot
packer, ledger and audit accounting agree with the physical calls and
predictions for seeds 101, 202 and 303. Total charge was 1,121,975 tokens,
peak actual 3,834, deepest selected rank 93. See the
[fixture format](tests/fixtures/README.md) and
[SHA-256 manifest](tests/fixtures/manifest.json). Fixtures include the
candidate source union, ordered IDs, literal packet bytes, messages and
rendered hashes, options, counts and charges, plus synthetic edge cases.
This is A2-only replay. I did not run the full multi-arm Stage 2 audit,
regenerate embeddings or reranker scores for A2, or demonstrate new-wheel
A2 parity.

**Failures and recovery.** The first v1/v2 run had two missing replay
inputs. The first Stage 2 run had three errors from missing TRAIN-DEV
inputs and Matplotlib. I supplied the historical files and plotting
library in scratch and reran both suites. The initial product run stalled
under a filter that also blocked local socket sends. I stopped it, kept
connects blocked and reran all seven functions. The first export failed
with a missing arm in audit accounting. I passed the recorded arm and
reran the export. Appending whitespace to the scratch A2 calls log
then produced the expected AssertionError at the complete manifest check.
I restored the copy from the read-only source and checked its SHA-256.
A second full export then produced byte-identical fixture files. The archive
SHA-256 is `0290086cd6f3112e11bad830d0dcdec5ad5db634fedb99d2108fad44bcbbd1e9`.

## Candidate implementation at step 2

The pre-rename quickstart used version 0.2.0.dev0.
Memory binds one namespace and database. It exposes add, context and ask,
immutable results, resolved canonical JSON and a SHA-256 behavior digest.
The versioned SQLite file uses DELETE journaling, foreign keys, transactional
offset allocation and ID/key retries, BLOBs with SHA-256, a derived-feature
table, namespace-specific plain and contextual FTS5 tables and late
root/parent invalidation. Each read materializes ranked rows and the
snapshot under one transaction. The separate migration tool copies legacy
events into a new file with an event metadata map. It uses source IDs as
threads and reports missing ancestry and omitted spans, graph/KV and
derived features. Migration tests used synthetic events only.

Bare retrieval uses FTS5 BM25 or a separately hashed case-folded term
scan. The latter was exercised by forcing the capability probe off on an
FTS5-enabled SQLite build. The offline protocol counts every framed UTF-8
byte. It skips whole optional nonfits, rejects impossible input/output
budgets and returns a literal extract or explicit insufficiency. It makes
no model calls. At step 2 the only factory was bare. A local asset directory
(even incomplete), a supplied reader, multi-step reading and adapter
imports raised CapabilityError at that point. See steps 3–4 below.

## Installed-wheel checks at step 2

Ubuntu 24.04.4 LTS, Intel Core i7-14700KF, 32,659,136 KiB RAM reported,
Python 3.12.3, SQLite 3.45.1. Built with pip 26.2.1 and setuptools 80.10.2.
From the repository root, with socket connects denied and CUDA hidden,
the final run gave the following output.

```text
$ SOURCE_DATE_EPOCH=1797308004 ~/vllm_venv/bin/python -m pip wheel --no-build-isolation --no-deps --no-cache-dir --no-index pkg/ -w pkg/dist
Successfully built [prior name]
$ python3 pkg/tests/install_wheel.py pkg/dist/*.whl
[prior name]-0.2.0.dev0-py3-none-any.whl 40e6764c0012d48b372b0420d56bf0b0e6fd3a8e448512bf1acb2c5d27855fc7
Successfully installed [prior name]-0.2.0.dev0
UserWarning: No local assets. Using bare-lexical retrieval and extractive answers with UTF-8 byte budgets.
bare-lexical 6450ddaa3ce342b6161ed51b317f3c0be57a5835a0f46dcfce928d9f2fbe44b6 Project Linden moved to Bergen.
install through quickstart: 0.250 s
Ran 19 tests in 1.168s
OK
$ python3 pkg/tools/count_core_lines.py
389 core lines (limit 2000)
```

The harness creates a fresh temporary home outside the checkout and runs
`python3 -m venv venv`. With empty caches the monotonic timer starts
immediately before `venv/bin/python -m pip install --no-index --no-cache-dir WHEEL`
and ends after `venv/bin/python -I quickstart.py` asserts wheel origin,
zero declared dependencies, restart, literal fact, exact ID, budget,
profile and hash. The reported **0.250 seconds** excludes wheel build,
venv creation and the subsequent installed-wheel unittest discovery.
This measures the bare tier on an existing CPU host. No clean-machine
local-model timing was attempted.

The 19 tests cover replay integrity, edge cases, persistence, byte fidelity,
idempotency, rollback, concurrent writers, namespace and snapshot isolation,
missing FTS and index recovery, migration, immutable configuration and
results, explicit unsupported capabilities and exact budget boundaries.
Wheel inspection with `unzip -l pkg/dist/*.whl` showed six package files
plus four metadata files. The counter includes all shipped sources, JSON,
SQL, blanks and the adapter stub. In a scratch copy using a synthetic SQL
file, 2,000 lines exited 0 and 2,001 exited 1.

## Steps 3–4 · development only

Checks registered in `f637e004`. Retrieval in `fb7bcd83`, local binding,
charging and reader in `078b3633`, measurement in `838e7e05`. No gate
decision, release, historical-tree change, GPU, download, external API,
local server call, sealed data, judging or push. All historical reads used
the old 19-environment development split only.

- Optional `local` dependencies and offline asset linker. The local-v1
  marker must match the wheel manifest. SHA-256 checks cover the cached
  Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B snapshots and Qwen3.5-9B
  tokenizer, chat template and packaged system prompt. Local model load
  or inference failure raises a capability error. No fallback after selection.
- Reused the namespace-specific FTS5 tables. Materialized rows, both lexical
  rankings and expansion data in one snapshot before model work. Added
  query views, stable dense and lexical fusion, expansion, reranker character
  windows, raw and contextual maxima, fusion and the complete A2 priority.
  CPU float32, batch 8, explicit logged 384/256 feature prefixes, stable
  length grouping, last-token L2 pooling, little-endian float16 document
  storage widened on search. To honor zero writes even on cold reads,
  the vector cache lives on the handle, keyed by view, ID and document
  digest and bound to its encoder. Reopen costs a rebuild. The SQLite
  features table remains unused by reads. Original text is preserved.
- Shared greedy whole-turn packing, rank deduplication, eight-token
  prefilter, exact rendered admission after chronological sorting and
  backfill through the entire order. The local profile counts the
  generation prefix, disables thinking, and reserves 768 of at most
  4,096 tokens. Added immutable Request, Reader interface, supplied
  HTTPReader without retries or redirects, and lazy in-process CPU
  Qwen3.5-9B generation. Reader bfloat16 is a development choice pending
  B. The default local digest is
  `e02f0b94f73146e47bb233aab267f8102f7b79934f28e1f0e64e58ef4d7f179b`.
  A supplied reader changes the digest. One final render and reservation
  guard precedes dispatch. The trace holds messages, request, full rank,
  raw provider response and charges via the answer. Reject bad telemetry,
  preserve and charge length finishes. Empty retrieval makes zero calls.
  The bare profile still has zero mandatory dependencies and unchanged digest.

### Commands and results

Repository root unless noted. Same host and direct library versions as
steps 0–2. Existing vllm_venv with CUDA hidden, offline loading, no fresh
ML dependency install. T is local scratch. Output below omits pip progress,
timing noise from the build and the contents of long arrays.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export P=$PWD/pkg T=/tmp/p34 R=$HOME/Codes/recursive_agentic_memory PY=$HOME/vllm_venv/bin/python
export PYTHONPATH=$P/src XDG_CACHE_HOME=$T/cache
E=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
Z=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473
Q=$HOME/models/Qwen3.5-9B
```

For source runs, generated assets.json by streaming SHA-256 of the cached
files. Linked E, Z and Q as embedding, reranker and reader under
`$T/cache/[prior name]/local-v1` and copied assets.json to manifest.json.
This scratch setup preceded the file-selective link tool.

```text
$ $PY pkg/tests/replay_search.py $R 2>&1 | tee $T/replay1
NameError: name 'max_length' is not defined (Ranker initialization)
$ set -o pipefail
$ $PY pkg/tests/replay_search.py $R 2>&1 | tee $T/replay2
TypeError: 'Logger' object is not callable (IDF)
$ $PY pkg/tests/replay_search.py $R 2>&1 | tee $T/replay3
Exact searches, maxima, fusion and full orders: 107/107, 35148 windows
```

Fixed the missing self qualifier and a collision with math.log, respectively.
The first pipeline returned tee's zero status despite the traceback. Replay
hash-checked both original index manifests and SQLite files, loaded only
document vectors from them for ranking, rebuilt FTS and contextual bodies
from the raw corpus, then used recorded query vectors and window score
streams. It compared the full search dictionaries, counts, maxima, fused
values and every ordered ID. No new model inference in that comparison.

After search replay, launched the fresh run below. While it ran, built and
installed each candidate with these commands (the scratch build script).

```sh
SOURCE_DATE_EPOCH=1797308004 $PY -m pip wheel --no-build-isolation --no-deps --no-cache-dir --no-index pkg/ -w pkg/dist
$PY -m pip install --no-index --no-deps --upgrade --target "$T/install" pkg/dist/*.whl
```

Build 1 succeeded, installed 0.2.0.dev0, SHA-256
`b043e2324876a59194460d53288e040d29b1dde44fe52c654fb8646ed64f26d1`.
These commands ran in T with PYTHONPATH set to T/install.

```text
$ $PY $P/tests/replay_calls.py $R
107 packets, 321 requests exact, 31 false rejections avoided, total 1121975, peak 3834, no writes
$ $PY $P/tests/local_checks.py -v
Ran 7 tests in 10.151s, FAILED (failures=1)
test_exact_and_one_over: AssertionError: 3329 != 3328
$ $PY $P/tests/local_checks.py -v
Ran 7 tests in 10.297s, OK
```

The synthetic generator had a trailing space before repeated space-prefixed
tokens. Removed that space from both the base query and its independent
count. The first assertion had failed before invoking the runtime. The
tests use a handwritten rendered string and pinned tokenizer. They also
cover a mandatory 3,329-token frame, tight trajectory limits, invalid
reserves, mismatched rendering, Unicode, duplicate IDs, deep backfill,
missing or corrupt assets, no FTS, ties, invalid vectors, reranker overflow,
bad usage and an actual loopback HTTP POST and 503 with no retry.

Build 2 after optional dependency metadata, supplied-reader digest and
response checks succeeded with the same commands. Installed version
0.2.0.dev0, wheel SHA-256
`a808fde2124310a71064551686c0cf0716006cb0384fa153b1e47d866c0c9e20`.

```text
$ python3 pkg/tests/install_wheel.py pkg/dist/*.whl
Successfully installed [prior name]-0.2.0.dev0
UserWarning: No local assets. Using bare-lexical retrieval and extractive answers with UTF-8 byte budgets.
bare-lexical 6450ddaa3ce342b6161ed51b317f3c0be57a5835a0f46dcfce928d9f2fbe44b6 Project Linden moved to Bergen.
install through quickstart: 0.602 s
Ran 19 tests in 1.569s, OK
Copied 2 events. Used source IDs as threads. Parent ancestry unavailable. Skipped spans, graph/KV and derived features.
$ python3 pkg/tools/count_core_lines.py
1091 core lines (limit 2000)
$ cd $T
$ export PYTHONPATH=$T/install XDG_CACHE_HOME=$T/small
$ $PY $P/tools/link_assets.py "$E" "$Z" "$Q"
/tmp/p34/small/[prior name]/local-v1
$ taskset -c 16-23 $PY $P/tests/local_smoke.py --retrieval-only
local-a2 e02f0b94f73146e47bb233aab267f8102f7b79934f28e1f0e64e58ef4d7f179b ('a:t0',) 100
Missing generation assets rejected
Unchanged SQLite bytes
$ $PY $P/tests/local_checks.py -v
Ran 7 tests in 11.523s, OK
$ $PY $P/tests/replay_search.py $R
Exact searches, maxima, fusion and full orders: 107/107, 35148 windows
$ $PY $P/tests/replay_calls.py $R
107 packets, 321 requests exact, 31 false rejections avoided, total 1121975, peak 3834, no writes
```

Call replay replaced retrieval with the recorded full order and supplied
the hash-checked A2 physical responses from R. The installed packer,
renderer, ask and ledger ran normally with query-only SQLite. Seeds
101, 202 and 303. Checked actual messages and options, rendered hashes,
prompt counts, response IDs, reasons and reserved and actual totals.
Recomputed the historical estimator from message contents. It exceeded
the rendered count by 11 on each of the 107 prompts. As a separate
diagnostic, counted the provider's completion tokens minus re-encoding
each returned text with the pinned tokenizer.

```sh
$PY - <<'PY'
from collections import Counter
from tokenizers import Tokenizer
import json, os
tok = Tokenizer.from_file(os.path.expanduser('~/models/Qwen3.5-9B/tokenizer.json'))
rows = open(os.environ['R']+'/outputs/xbench_v2_1/stage2_formal/A2_OneShot/calls.jsonl')
print(Counter((c['choices'][0]['finish_reason'], c['usage']['completion_tokens'] -
               len(tok.encode(c['choices'][0]['message']['content'], add_special_tokens=False).ids))
              for c in [json.loads(s)['raw'] for s in rows]))
PY
# Counter({('stop', 1): 312, ('stop', 0): 3, ('stop', -1): 3, ('stop', 2): 2, ('stop', 3): 1})
```

Decoded text cannot recover exact generated IDs. The guard checks the
visible text against the output cap independently and charges provider
usage after validating strict integer counts, exact prompt, completion
bounds and total. A supplied reader must enforce the serialized request
and report actual usage. The loopback server tests transport only.

### Fresh CPU drift

Source-run environment from the start of this section. Started after
the exact 107-question replay, before adding dispatch. The ranking,
packing and default digest are the same as in the installed checks.
Private `_pack` exposes the full order alongside the context for this
diagnostic. No answer generation, historical index or score input.
Read raw histories and questions with pinned hashes, added public fields
in arrival order into one new in-memory SQLite store per environment,
then set query_only and checked total_changes. One retrieval per question,
independent of reader seed. Timing includes exact packet construction.
Cold includes computing both document matrices. Warm reuses them in
the same handle. Constructor and add times are separate. RSS is the
Linux process high-water mark, excluding any reader generation.
Shared host with other activity including wheel tests during inference.

```sh
export OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0,2,4,6,8,10,12,14 $PY pkg/tests/fresh.py $R > $T/fresh.jsonl 2>$T/fresh.log
```

Completed 107 rows, exit 0, no read writes. Stored the raw
[orders and packets](tests/results/fresh.jsonl.xz) (IDs only) and
[feature lengths and phase times](tests/results/fresh.log.xz) compressed
with xz. Recomputed with the same scorer on both the original output and
the archived copy, adding phase totals for the second invocation.

```text
$ sha256sum $T/fresh.*
0b739d05311659f9e6ffc283aab040e5cd254885590655b4ff11eda3b1863245  /tmp/p34/fresh.jsonl
a610cbbd990476d03d2bcf387a286dd7f2969d09da2520a48dd24ca5d897df3c  /tmp/p34/fresh.log
$ $PY pkg/tests/drift.py $R $T/fresh.jsonl
$ $PY pkg/tests/drift.py $R pkg/tests/results/fresh.{jsonl,log}.xz
Both runs (rounded)
e02f0b94f73146e47bb233aab267f8102f7b79934f28e1f0e64e58ef4d7f179b 107 questions
Spearman min .97501707 mean .99710555 median .99880431 p95 .99962682 max .99982386
overlap 16441 old_n 17008 new_n 17011 changed_order 107 changed_candidates 101
changed_packet 48 removed 75 added 106
support 406 old_hits 287 new_hits 291 lost 0 gained 4 changed_support 4
old_complete 54 new_complete 55 lost_complete 0 gained_complete 1
                  min      mean    median       p95       max
All s   107   131.945   258.677   189.070   625.962  1193.796
Cold s   19   245.643   573.375   561.136  1193.796  1193.796
Warm s   88   131.945   190.731   183.194   273.853   394.341
Load s 52.566 ingest s 2.988 elapsed s 27734.291 peak KiB 6720576
Archived timing log only
index s 7128.332
query s 56.803
rerank s 20481.579
```

Relative to historical CUDA bf16, CPU float32 gave high rank correlation
on common candidates (Spearman after restricting both lists to their
intersection and assigning consecutive ranks per question). This omits
candidate churn. Full order changed on every question, candidate sets
on 101/107, and chosen packet ID sets on **48/107**. Packet turnover is
summed across questions. Of 406 question-support pairs (380 distinct
environment-turn pairs), delivery went from **287 to 291**. Four questions
gained one support each, none lost one. Complete delivery rose from
**54 to 55**. These are descriptive development observations under one
CPU runtime and batching policy. They do not establish numerical parity,
isolate precision effects or measure answer accuracy. The 7 h 42 min
run peaked at 6.41 GiB. Reranking dominated elapsed time. This CPU path
has substantial latency even with cached documents.

### Separate in-process generation smoke

After timing retrieval, used build 2 in T with the full generation assets
for one synthetic question. No server or network requirement. This only
exercises the default read path. The retrieval RSS above does not measure
the 9B reader.

```text
$ cd $T
$ export PYTHONPATH=$T/install XDG_CACHE_HOME=$T/full
$ $PY $P/tools/link_assets.py "$E" "$Z" "$Q" --generation
/tmp/p34/full/[prior name]/local-v1
$ taskset -c 0,2,4,6,8,10,12,14 $PY $P/tests/local_smoke.py
local-a2 e02f0b94f73146e47bb233aab267f8102f7b79934f28e1f0e64e58ef4d7f179b ('a:t0',) 100
Transformers warnings (condensed): reference PyTorch implementations used for
causal_conv1d_fn, chunk_gated_delta_rule, causal_conv1d_update and
fused_recurrent_gated_delta_rule. Optional optimized kernels absent.
* Bergen stop (Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103),)
Unchanged SQLite bytes
```

</details>
