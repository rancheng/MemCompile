# G-2026-12-14 / P development checks, steps 0–2

Before changing the runtime, isolate the historical trees at 3f2c36fe,
308522c1 and 73c5f024. Run offline regressions including the seven product
functions and verify source pins. Use only the old development data.
No generation, judging, paid services or GPU. Fail replay on any missing,
duplicate or changed input or disagreement. Require exactly 107/107 saved
searches, complete A2 order and packets and 321/321 one-shot requests for
seeds 101, 202, 303. Reconcile charges with physical calls, validate hashes,
and test tampering. No tolerance on discrete decisions or counts.

For the separate candidate require lossless durable writes, scoped retries
and conflicts, rollback, snapshot and namespace isolation, deterministic
lexical retrieval with and without FTS5, exact UTF-8 framing and whole records,
and explicit errors on overflow or unavailable capabilities. Count physical
core lines including SQL, data and blanks (≤2,000). Time a noneditable bare
wheel install through the asserted restart example in a fresh CPU venv
(≤300 s, no caches or network). These are development checks only.
The local A2 profile, independent audit and real harnesses remain necessary
before release. No gate or ledger changes here.

## Steps 3–4

Use only the same 19 development environments. First require exact query
views, votes, candidates, seeds, both sets of window counts, fused scores
and full A2 orders for all 107 questions given stored document and query
vectors and window probabilities. Rebuild FTS and contextual text from
raw turns. Then run CPU float32 with an empty candidate database per
environment and no saved features or scores. Report per-question Spearman
correlation on common IDs (rerank each intersection), overlap, changes in
chosen ID sets, support hits and complete delivery, time including cold
builds and peak process RSS. No drift threshold or accuracy claim.
Require byte-identical packets, rendered hashes, messages and sampling
options, exact prompt counts and reconciled charges for all 321 recorded
calls through one-shot ask. Test independent exact boundaries including
the 31 estimator disagreements, invalid assets, corrupt telemetry, zero
dispatch on overflow and zero store writes during reads. No gate decision.

## Stage P performance and default selection · G-2026-12-14

Registered before the new development sweep. Only the old 107 questions
in 19 environments, 14,282 literal turns. No sealed or public final data.
Log every configuration and distinct development-question count in
TUNING_LEDGER.md. Report results without adjudicating gates or B4 fairness.

* Compare fresh retrieval to the recorded A2 packets after inference.
  Start with empty databases and the pinned local models. Persist both
  views by source and index hash. A read may populate derived caches only.
  Check cold, warm, reopen, incremental and late-ancestor cases, namespace
  and concurrent snapshot isolation, and count encoder work. Verify model
  residency and explicit CPU override, force a failed CUDA allocation,
  test attribution and check the original offline replay independently.
* Use CUDA bfloat16 when available and CPU float32 otherwise. Measure
  both separately. Keep the first four distinct query views including the
  original, and pool raw and contextual windows with the existing maxima,
  label probability, weights and priority. Batch across windows, preserve
  exact BPE boundaries and cap physical windows at 512. No generation in
  the delivery sweep. Rank the expanded candidate set by the existing
  pre-rerank fused priority, breaking ties by ID. Rerank its first N for
  N = 16, 32, 48, 64, 96, all. Keep the unscored remainder in fused order
  for whole-turn backfill. Same 3,328-token input cap throughout.
* Report per device and N the number of whole gold turns delivered
  (micro, 406 occurrences), all gold turns delivered, at least one gold
  turn from each of the two threads, and exact packet agreement (each
  over 107). Measure retrieval through rendering, separate load and add,
  cold including both document builds, warm with indexed documents, and
  peak process RSS and CUDA allocated/reserved memory. Use matched
  ~100K-token cold starts for each setting if a full set of independent
  cold builds is prohibitive. Identify all sample sizes, reused work and
  timing conditions. Compare individual optimizations on fixed inputs.
* The product default uses the automatic device curve (CUDA if it fits).
  Also report the CPU rule independently. Select the **smallest** N with
  complete delivery at least full minus one question and absolute micro
  recall difference at most 1 percentage point from full, using unrounded
  counts. Do not use time, both-thread hits or packet matches to select.
* Verify that choice with the installed public add/context/ask API on
  freshly ingested histories. Use Qwen/Qwen3.5-9B at 127.0.0.1:8023/v1,
  101/202/303, 0.1 temperature, 0.95 top-p, thinking off, 768 reserved,
  peak 4,096. Check context equality and charges. Use the Stage 2 blind
  v2.1 Opus protocol, shuffled batches of eight (last one), no dedup,
  one known-answer check, maximum 45 judge attempts including failures.
  Retain all attempts. Only retry missing or invalid batches unchanged.
* Reconstruct the 196/321 A2 verdicts from recorded batches. Pair by
  environment, question and seed. Follow the Stage 2 bootstrap with
  NumPy default_rng(20261213), 10,000 draws of 19 sorted environments with
  replacement, pooled counts retaining every question and seed. Report
  point difference in pp, linear 5th percentile one-sided 95% lower
  bound and 2.5/97.5 percentiles. If the point difference is strictly
  below −2 pp **and** the one-sided lower bound is strictly below −5 pp,
  move to the next larger N and label it unverified. No second paid panel.
  If all was tested, report any such loss with no larger N available.
  No conclusion from incomplete judgments or delivery alone.

### CPU timing execution note · 2026-12-15 14:45 UTC

The CUDA curve and paid accuracy decision are already recorded. No
selection, inference, hardware or grading rule changes. This specifies
the matched cold timing option above before the five shorter CPU runs.
During the CPU full run the projected cost of repeating every independent
build exceeded the available measurement time on this shared machine.

* Finish the full CPU reference with all 19 independent cold databases.
  In each CPU shortlist run, first measure independent cold starts on
  **all eight** histories within 20% of 100,000 reader tokens, measured
  by summing token counts of literal bodies. Include CONVX066 first.
  This set depends only on lengths. Report the same matched subset for
  every setting, including CUDA.
* For the other 11 histories use copies of the closed CPU reference
  stores. Check the package, device, index and tokenizer hashes. Reopen
  from disk and retrieve all 107 questions as usual. No query outputs,
  candidates or timings are reused. Verify zero document encodes and
  unchanged files on every indexed read.
* Use remaining time for additional empty-database cold measurements
  outside this band in increasing absolute distance from 100,000 tokens,
  covering the five CPU settings in turn. Compare with the prior indexed
  packet and check the resulting store. Report the actual number of
  independent cold reads separately. Never infer a cold time from
  cached work or count a copied store as a fresh build.

**Order of CPU timing work, 16:57 UTC.** The full run then took
1,474 and 1,066 seconds for document preparation alone on two of the
matched histories. Prioritize CONVX066 (103,508 tokens) and every
indexed question for all N before repeating the other seven matched
builds. For the first pass use the same verified copy procedure for
the other seven. Then run the remaining matched cold measurements in
order of distance from 100K before any outside the band. Compare on the
common measured histories only and show all sample sizes, including
any shortfall. This changes the order of work, with no change to the
device, retrieval, answer panel or decision rule.
