# Write-Time Memory, Equal-Embedder Factorial Attribution, and DOM Pilot Boundaries (Preregistered Study — 2026-12-11)

- **Branch / Base Commit**: `instrument-defects-2026-08` (preregistration locked at commit `65556e89` **prior** to test evaluation; see [PREREGISTRATION_WRITE_TIME_AND_FACTORIAL_2026-12-11.md](PREREGISTRATION_WRITE_TIME_AND_FACTORIAL_2026-12-11.md))
- **Model & Judge**: Local `Qwen/Qwen3.5-9B` (`vLLM :8023`, `temperature=0.0`, `enable_thinking=False`) with hard per-call budget enforcement (`<= 4,096` tokens except `FullContext_32K`), local `Qwen3-Embedding-0.6B` cached on disk, and **blind external Claude Opus judge** (`:8032`, randomized arm-blind batches; Track 3 uses mixed scoring: `27` unmodified official deterministic items + `21` blind Opus items).
- **Evidence Artifacts (All 8 Git-Tracked JSON Summaries)**:
  - [write_linker_summary.json](results_memos_infinite/write_linker_summary.json)
  - [xbench_track1_2b_opus.json](results_memos_infinite/xbench_track1_2b_opus.json)
  - [xbench_exact_oracle_and_pooled_addendum.json](results_memos_infinite/xbench_exact_oracle_and_pooled_addendum.json)
  - [locomo_track2a_heldout200_opus.json](results_memos_infinite/locomo_track2a_heldout200_opus.json)
  - [locomo_track2a_dev298_opus.json](results_memos_infinite/locomo_track2a_dev298_opus.json)
  - [phase2_track3_dom_opus.json](results_memos_infinite/phase2_track3_dom_opus.json)
  - [phase2_causal_window_48_repaired_summary.json](results_memos_infinite/phase2_causal_window_48_repaired_summary.json)
  - [astra_audit_reconciliation.json](results_memos_infinite/astra_audit_reconciliation.json)
- **Independent Audit Trail**: Initial draft audited by `gpt-6.2-astra` ([AUDIT_WRITE_TIME_AND_FACTORIAL_ASTRA_2026-12-11.md](AUDIT_WRITE_TIME_AND_FACTORIAL_ASTRA_2026-12-11.md), Rev1 **FAIL as written**, Rev2 **CONDITIONAL PASS** with the 3 final wording edits below applied; cluster bootstrap resamples clusters with replacement with equal probability and pools all questions from sampled clusters; exact Track 3 SQLite DB sizes are reported at rounded MB granularity in `phase2_track3_dom_opus.json`).

---

## 1. Strict Preregistered Scorecard (Locked Commit `65556e89`)

Updated 2026-12-12 against the criteria locked in `65556e89`.

- **Track 1a — PASS under observed configuration.** The raw XBench v3 2×2 scores (Lexical / Dense+FTS5) were 15/107 and 25/107 for OneShot, 36/107 and 43/107 for MR. Both preregistered mean-effect numerical gates are **SUPPORTED within this instrument / at observed costs**, with +7.94 pp for retrieval (19-environment lower bound +5.09 pp) and +18.22 pp for the MR pipeline (lower bound +11.83 pp).
- **Track 1b — PENDING.** Dense_MR scored 43/107 vs Dense_IRCoT 27/107 (+14.95 pp, p=0.00372, +20.78 pp on untouched77). Mean online costs were 15.6K vs 8.9K tokens. On 24/107 items MR exceeded IRCoT’s 18K cap. Equal-budget superiority and the standalone algorithmic contribution of MR remain **PENDING** an equal-budget rerun after packing and instrument freeze.
- **Track 1c — FAIL.** Exact Oracle scored 75/107 = 70.09% overall and 62/85 = 72.94% on `fully_packed`, below 80%. `ExactTurnBothSup` checks >=1 matching span per thread. It can miss required turns. For `all_turns_hit`, Dense OneShot retained 18/107 and converted 15/18 = 83.3%, Dense IRCoT retained 17/107 and converted 14/17 = 82.4%. These ID checks do not establish rendered text survival.
- **Track 2A — FAIL** on both the primary and chained replacement gates. LoCoMo now serves as a low-cost/non-inferiority regression benchmark.
- **Track 2B — FAIL** on the primary OneShot gate. Training used coarse block-level labels. The secondary MR comparison adds +2,483 online tokens on average via a post-hoc extra map/reduce pass.
- **Track 3 — FAIL** on both DOM superiority gates (10/48 vs 8/48 indexed and 15/48 RawGrep).

| Track / Sub-Gate | Locked Preregistered Criterion (`65556e89`) | Observed Empirical Outcome | Strict Preregistered Verdict | System Taxonomy |
|---|---|---|---|---|
| **Track 1a — 2×2 Factor Decomposition** (XBench v3, `n=107`, blind Opus `:8032`) | Report all 4 cells (`{Lexical, Dense+FTS5} × {OneShot, 2-Hop MR}`), simple effects, and mean within-factor gains with 19-env cluster CIs | All 4 simple effects `> +5 pp` with positive 1-sided 95% LBs: Dense+FTS5 `+9.35 pp` (OneShot, LB `+5.08`) & `+6.54 pp` (MR, LB `+0.96`); MR `+19.63 pp` (Lexical, LB `+13.45`) & `+16.82 pp` (Dense, LB `+8.00`). Equal-weight mean effects: Retrieval **`+7.94 pp`** (95% CI `[+4.59, +11.47]`, LB **`+5.09`**), MR **`+18.22 pp`** (95% CI `[+10.50, +24.79]`, LB **`+11.83`**). | **PASS under observed configuration** (numerical gates only) | Controlled systems factorial |
| **Track 1b — `Dense_MR_4K` vs `Dense_IRCoT_4K`** | Equal-embedder, equal-budget superiority (`>= +5 pp`, 1-sided 95% LB `> 0`) | Accuracy clears numerical gate: **`+14.95 pp`** (`40.19%` vs `25.23%`, `p=0.00372`, LB **`+8.04`**; Un77 **`+20.78 pp`**, `p=0.00086`, LB **`+13.41`**). **Budget caveat**: both respected the 4K per-call cap, but `Dense_MR_4K` spent `15,568.9` mean (`20,809` p95) online tokens vs `8,920.2` mean (`12,521` p95) for `Dense_IRCoT_4K` (`+74.5%` more online tokens). | **PENDING** (equal-budget rerun required) | Controlled systems factorial |
| **Track 1c — Oracle Adequacy & Per-Hop Attribution** | Exact gold-span oracle `>= 80%` (`>= 86/107`) + exact hop-1 & hop-2/edge new-hit per arm | Corrected `Oracle_GoldSpans_Exact_4K` (`380/380` markers matched, `107/107` both-thread exact, `85/107` fully packed) scored **`75/107 (70.09%)`** (`< 80%`). Exact-turn final-packet recall computed for all 10 arms (MR citation logs capped at `used[:16]`, making MR exact recall a lower bound); exact per-hop split (`hop1_exact_hit` vs `hop2_new_exact_hit`) not separately logged for MR map inputs. | **FAIL (Oracle adequacy `< 80%`); attribution PARTIAL** | Diagnostic ceiling |
| **Track 2A Gate 1 — Low-Budget Efficacy on `heldout200`** (LoCoMo, `n=199`, blind Opus `:8032`) | `WriteTime_MV_4K` beats **BOTH** `Dense_OneShot_4K` AND `Dense_IRCoT_4K` by `>= +5.0 pp` with 1-sided 95% cluster LB `> 0` on `heldout200` | On `heldout200` (`n=199`): vs `Dense_OneShot_4K` `+3.52 pp` (`p=0.311`, LB `0.00`); vs `Dense_IRCoT_4K` `+3.02 pp` (`p=0.345`, LB `−1.51`). *(Secondary analyses on same 10 convs: `dev298` `+6.38 pp`, `p=0.0145`, LB `+2.68` vs OneShot & `+6.38 pp`, `p=0.0110`, LB `+3.36` vs IRCoT; pooled `n=497` `+5.23 pp`, `p=0.0080`, LB `+2.21` vs OneShot & `+5.03 pp`, `p=0.0066`, LB `+1.81` vs IRCoT.)* | **FAIL on primary `heldout200`** *(positive on secondary `dev298` & pooled `n=497`)* | Prompted 9B write-time system |
| **Track 2A Gate 2 — Full-Context Replacement on `heldout200`** | Prerequisite: Gate 1 PASS; **additionally requires** non-inferiority vs `FullContext_32K` (`1sLB95 > -5.0 pp`) at `<= 25%` of `FullContext_32K` online query tokens | Standalone non-inferiority & token-share conditions **PASS on `heldout200`**: `+0.50 pp` (`70.35%` vs `69.85%`, `1sLB95 = -4.52 pp > -5.0 pp`), online query tokens **`11.62%`** (`2,524.2 / 21,730.9 <= 25%`), token crossover `Q* = 1.86` queries incl. `35,761.6` write tokens. However, because Gate 1 was a locked prerequisite (*"additionally requires"*), the **chained preregistered replacement gate fails**. | **Standalone non-inferiority & cost PASS; overall chained preregistered gate FAIL** | Prompted 9B write-time system |
| **Track 2B — Primary OneShot Trained Write Linker** (XBench v3, `50` train → `19` test envs) | `>= +5.0 pp` Opus acc (`1sLB95 > 0`) AND `>= +10.0 pp` exact packed both-thread recall vs **EACH** of `Dense_OneShot_4K` and `Dense_RandomEdges_OneShot_4K` | Vs `Dense_OneShot_4K`: acc `−7.48 pp` (`p=0.0768`, LB `−13.08`), exact recall `−7.48 pp` (`p=0.1153`, LB `−13.76`). Vs `Dense_RandomEdges_OneShot_4K`: acc **`+5.61 pp`** (`p=0.0703`, LB **`+1.30`** — clears acc gate), exact recall **`+8.41 pp`** (`p=0.0225`, LB **`+3.60`** — misses `+10 pp` recall bar). | **FAIL** (including joint criterion vs random edges alone) | Trained logistic scorer (`50` train envs) |
| **Track 2B — Secondary MR Coupling** (`Dense_TrainedWriteEdges_MR_4K` vs `Dense_MR_4K`) | Secondary analysis (no primary pass gate) | Exact packed both-thread recall rises **`+12.15 pp`** (`33.64% → 45.79%`, `p=0.00443`, LB **`+5.88`**) at `+2,483` extra mean online tokens (`18,052.0` vs `15,568.9`). Answer acc `+2.80 pp` (`42.99%` vs `40.19%`, `p=0.6291`, 95% CI `[−6.82, +12.61]`, LB `−5.26`; Un77 `42.86%` vs `38.96%`). | **Positive secondary recall result; end-to-end accuracy INCONCLUSIVE** | Trained logistic scorer + MR |
| **Track 3 — DOM-Cleaned Hybrid Index** (Repaired Phase 2 `n=48`; **mixed scoring**: `27` official deterministic + `21` blind Opus) | **Two separate superiority gates**: `>= +5.0 pp` (`>= 11/48`) & `1sLB95 > 0` vs `Arm_I_4K_2tools` (`8/48`), AND `>= +5.0 pp` (`>= 18/48`) & `1sLB95 > 0` vs `Arm_G_4K_2tools` (`15/48`) | `Arm_DOMClean_4K_2tools` scored **`10/48 (20.83%)`** (Det `7/27 = 25.93%`): **`+4.17 pp`** vs `Arm_I_4K_2tools` (`+3/−1, p=0.625`) and **`−10.42 pp`** vs `Arm_G_4K_2tools` (`+3/−8, p=0.227`). | **FAIL both superiority gates on point estimates** | Pilot negative result |

---

## 2. Track 1 & Track 2B — XBench v3 Factorial, IRCoT, Trained Logistic Linker, and Exact Oracle Ceiling

### 2.1 Split Reconciliation, Preregistration Deviations, and Addendum Disclosures
- **Train/Test Environment Reconciliation (63 → 50 Deviation Disclosed)**: The preregistration referenced 63 raw train-split conversations; only **50** of those 63 environments contain `>= 1` certified cross-thread question in `data/xbench/cross_thread_bench_v3_train.jsonl` (`153` certified question-level targets; `349,598` candidate pairs; `2,607` positive pair examples). All `50` certified train environments were used in Grouped 5-Fold CV (`train_envs` and the `19` test environments in `data/xbench/cross_thread_bench_v3_test.jsonl` have empty environment-ID intersection).
- **Linker Hyperparameter Deviation Disclosed**: Candidate pool sizes were fixed at `M_dense = 14` plus `M_lex = 6` strictly earlier cross-thread spans (giving `144/153 = 94.1%` question-level candidate pool coverage on train) rather than swept in CV; class-imbalance weight `pos_w` was added to the CV grid (`l2=5.0, pos_w=150.0, dmax=3, tau=0.25`), achieving **`93/153 (60.78%)`** out-of-fold question-level bridge recall at `mean_out_degree = 2.16`.
- **Historical MR drift.** `scripts/eval_phase3_xbench_v3_all107.py` ran `MemOS_v3_DenseMR_4K` (54/107) with `max_output_tokens=384, max_rounds=3`, unchanged at `1badcd4c` (43/107). Changes included 10 → 8 turns/block, `event_time` ordering (`thread:offset` → `arrival_idx:thread`) and CPU fp32 `max_length=512` → CUDA bf16 `max_length=384` for passage embeddings. Of the net losses, 9/11 were in `ab30` (22/30 → 13/30). `untouched77` moved 32/77 → 30/77 (−2.60 pp, p=0.8145).
- **Block-Granularity vs. Exact-Turn Oracle Catch**: In the initial run (`xbench_track1_2b_opus.json`), `turn_to_spans` mapped each `support_turn` to all spans of its parent multi-turn ingestion event, so `Oracle_GoldSpans_4K` packed `12–19` spans into 2,200 tokens and lacked both-thread exact support on **`71/107`** questions (`36/107` retained both threads; `24/107 = 22.43%` Opus accuracy). The addendum (`scripts/eval_xbench_exact_oracle_and_recall.py`, [xbench_exact_oracle_and_pooled_addendum.json](results_memos_infinite/xbench_exact_oracle_and_pooled_addendum.json)) matched **`380/380` (100.0%)** of support-turn markers verbatim (including decimal sub-turns), giving **`107/107` (100.0%)** both-thread exact support and **`85/107`** fully packed span sets, lifting `Oracle_GoldSpans_Exact_4K` to **`75/107 (70.09%)`** (`Un77 48/77 = 62.34%`). Note also that saved `used_span_ids` in MR JSONLs were truncated at `used[:16]`, so MR exact-turn recall below is a **lower bound** on spans processed by the mapper/reducer.

### 2.2 Complete 10-Arm Results on XBench v3 (`n=107`, Untouched `n=77`, Blind Opus `:8032`)

| Arm | All-107 Opus | Un77 Opus | Exact-Turn Both-Th Recall | Event-Block Both-Th Recall | New Th Reached | Peak Tok (max) | Mean Online Tok (p95) | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Lexical_OneShot_4K` | 15/107 (14.02%) | 8/77 (10.39%) | 19/107 (17.76%) | 26/107 (24.30%) | 0 | 2,751 | 2,415.9 (2,671) | 6.24 |
| `Dense_OneShot_4K` | 25/107 (23.36%) | 12/77 (15.58%) | 32/107 (29.91%) | 41/107 (38.32%) | 0 | 2,751 | 2,425.8 (2,653) | 6.58 |
| `Dense_RandomEdges_OneShot_4K` | 11/107 (10.28%) | 3/77 (3.90%) | 15/107 (14.02%) | 28/107 (26.17%) | 11 | 2,752 | 2,537.4 (2,721) | 6.54 |
| `Dense_TrainedWriteEdges_OneShot_4K` | 17/107 (15.89%) | 7/77 (9.09%) | 24/107 (22.43%) | 36/107 (33.64%) | 21 | 2,741 | 2,532.0 (2,721) | 6.46 |
| `Dense_IRCoT_4K` | 27/107 (25.23%) | 14/77 (18.18%) | 45/107 (42.06%) | 64/107 (59.81%) | 45 | 2,760 | 8,920.2 (12,521) | 16.67 |
| `Lexical_MR_4K` | 36/107 (33.64%) | 21/77 (27.27%) | 27/107 (25.23%)* | 43/107 (40.19%) | 40 | 3,207 | 14,958.3 (20,368) | 26.43 |
| `Dense_MR_4K` | 43/107 (40.19%) | 30/77 (38.96%) | 36/107 (33.64%)* | 46/107 (42.99%) | 41 | 3,207 | 15,568.9 (20,809) | 28.00 |
| `Dense_TrainedWriteEdges_MR_4K` | **46/107 (42.99%)** | **33/77 (42.86%)** | **49/107 (45.79%)* ** | **61/107 (57.01%)** | **51** | 3,535 | 18,052.0 (24,671) | 34.87 |
| *`Oracle_GoldSpans_4K` (block-trunc.)* | *24/107 (22.43%)* | *12/77 (15.58%)* | *36/107 (33.64%)* | *107/107 (100.0%)* | *0* | *2,744* | *2,529.4 (2,674)* | *6.39* |
| `Oracle_GoldSpans_Exact_4K` *(ceiling; 85/107 fully packed)* | **75/107 (70.09%)** | **48/77 (62.34%)** | **107/107 (100.0%)** | *(not separately exported)* | *(0 by design)* | 2,738 | 1,905.4 | 6.99 |

*\*MR exact-turn recall is evaluated over saved `used_span_ids[:16]` citations (lower bound on map inputs).*

### 2.3 Exact Paired Contrasts & Mean Factorial Effects (19-Env Cluster Bootstrap, 10,000 Resamples)

| Contrast | Metric / Slice | Diff (pp) | Wins / Losses | Exact McNemar `p` | 95% Env-Cluster CI | 1-Sided 95% LB |
|---|---|---:|---:|---:|---:|---:|
| **Track 1 — Factorial Simple & Mean Effects** | | | | | | |
| `Dense_OneShot` vs `Lexical_OneShot` (Dense+FTS5 effect, OneShot) | Acc / All-107 | +9.35 | +12 / −2 | 0.0129 | [+4.39, +15.15] | +5.08 |
| `Dense_MR` vs `Lexical_MR` (Dense+FTS5 effect, MR) | Acc / All-107 | +6.54 | +17 / −10 | 0.2478 | [0.00, +12.90] | +0.96 |
| **Mean Retrieval Effect** `0.5*((DO−LO)+(DM−LM))` | Acc / All-107 | **+7.94** | — | — | **[+4.59, +11.47]** | **+5.09** |
| `Lexical_MR` vs `Lexical_OneShot` (MR effect, Lexical) | Acc / All-107 | +19.63 | +25 / −4 | 0.00010 | [+12.50, +26.60] | +13.45 |
| `Dense_MR` vs `Dense_OneShot` (MR effect, Dense+FTS5) | Acc / All-107 | +16.82 | +27 / −9 | 0.00393 | [+6.12, +25.89] | +8.00 |
| **Mean Map-Reduce Effect** `0.5*((LM−LO)+(DM−DO))` | Acc / All-107 | **+18.22** | — | — | **[+10.50, +24.79]** | **+11.83** |
| `Dense_MR` vs `Dense_OneShot` | Acc / Un77 | +23.38 | +22 / −4 | 0.00053 | [+12.82, +32.89] | +14.47 |
| `Dense_IRCoT` vs `Dense_OneShot` | Acc / All-107 | +1.87 | +10 / −8 | 0.8145 | [−4.00, +7.69] | −3.03 |
| `Dense_MR` vs `Dense_IRCoT` *(observed cost: 15.6K vs 8.9K tok)* | Acc / All-107 | +14.95 | +22 / −6 | 0.00372 | [+6.72, +22.22] | +8.04 |
| `Dense_MR` vs `Dense_IRCoT` *(observed cost: 15.6K vs 8.9K tok)* | Acc / Un77 | +20.78 | +19 / −3 | 0.00086 | [+11.76, +29.58] | +13.41 |
| **Track 2B — Trained Logistic Write-Side Linker** | | | | | | |
| `TrainedWriteEdges_OneShot` vs `Dense_OneShot` *(primary)* | Acc / All-107 | −7.48 | +4 / −12 | 0.0768 | [−14.14, −1.03] | −13.08 |
| `TrainedWriteEdges_OneShot` vs `Dense_OneShot` *(primary recall)* | Exact Rec / All-107 | −7.48 | +6 / −14 | 0.1153 | [−15.00, −0.78] | −13.76 |
| `TrainedWriteEdges_OneShot` vs `RandomEdges_OneShot` *(primary)* | Acc / All-107 | +5.61 | +7 / −1 | 0.0703 | [+0.88, +10.83] | +1.30 |
| `TrainedWriteEdges_OneShot` vs `RandomEdges_OneShot` *(primary recall)* | Exact Rec / All-107 | +8.41 | +11 / −2 | 0.0225 | [+2.80, +14.46] | +3.60 |
| `TrainedWriteEdges_MR` vs `Dense_MR` *(secondary recall; +2,483 tok)* | Exact Rec / All-107 | **+12.15** | +16 / −3 | **0.00443** | **[+4.76, +20.37]** | **+5.88** |
| `TrainedWriteEdges_MR` vs `Dense_MR` *(secondary acc)* | Acc / All-107 | +2.80 | +10 / −7 | 0.6291 | [−6.82, +12.61] | −5.26 |
| Routing × Reader Interaction DiD `(TM−DM) − (TO−DO)` | Acc / All-107 | +10.28 | — | — | [−2.07, +23.64] | 0.00 |

*(Random-edge 5-seed retrieval-only sensitivity across seeds `{101, 102, 103, 104, 20261211}`: event-block packed both-thread recall ranges from `21.50%` to `28.97%`, below `TrainedWriteEdges` `33.64%` across all 5 seeds.)*

### 2.4 Joint Retrieval-to-Answer Conversion & Packet-Eviction Evidence (`astra_audit_reconciliation.json`)

| Arm | Exact-Both=1 & Opus=1 | Exact-Both=1 & Opus=0 | Exact-Both=0 & Opus=1 | Exact-Both=0 & Opus=0 | `Acc \| Exact-Both=1` | `Acc \| Exact-Both=0` |
|---|---:|---:|---:|---:|---:|---:|
| `Dense_OneShot_4K` | 24 | 8 | 1 | 74 | 75.00% | 1.33% |
| `Dense_TrainedWriteEdges_OneShot_4K` | 16 | 8 | 1 | 82 | 66.67% | 1.20% |
| `Dense_IRCoT_4K` | 24 | 21 | 3 | 59 | **53.33%** | 4.84% |
| `Dense_MR_4K` *(logged `used[:16]`)* | 22 | 14 | 21 | 50 | 61.11% | 29.58%* |
| `Dense_TrainedWriteEdges_MR_4K` *(logged `used[:16]`)* | 31 | 18 | 15 | 43 | 63.27% | 25.86%* |
| `Oracle_GoldSpans_Exact_4K` | 75 | 32 | 0 | 0 | **70.09%** | — |

*\*For MR arms, `Acc | Exact-Both=0` may partly reflect the 16-citation logging cap (`used_span_ids[:16]`) while the mapper processed additional chunks; joint counts alone do not identify why each individual answer was correct.*

- **Direct Eviction Linkage (Track 2B OneShot)**: Of the `12` questions where `Dense_TrainedWriteEdges_OneShot_4K` lost to `Dense_OneShot_4K`, **`8/12` (66.7%)** lost exact both-thread support that `Dense_OneShot_4K` had packed (`rd=1 → rt=0`). Conversely, of its `4` wins, **`3/4` (75.0%)** gained exact both-thread support via trained write edges (`rd=0 → rt=1`).
- **Trained Logistic Linker Weights & Runtime**: Top coefficients by absolute standardized magnitude are `dense_cos (+0.664)`, `recency (+0.557)`, `cos_x_ent (−0.534)`, `log_n_ent (+0.425)`, `idf_max (+0.286)`, `shared_speaker (+0.113)`. Applied question-blind to the 19 test environments in `2.39 s` total (`mean_test_out_degree = 2.032`, warm in-memory adjacency lookup microbenchmark `0.08 µs` p50 / `0.15 µs` p95).
- **Mechanistic Restraint**: Across the 2×2 factorial, both factors contribute substantially (`+7.94 pp` mean retrieval effect, `+18.22 pp` mean Map-Reduce effect; depending on path order, retrieval accounts for `36%` first or `25%` second of the `+26.17 pp` total gain). `Dense_IRCoT_4K` converts packed exact both-thread evidence at `53.33%` (`24/45`) vs `75.00%` (`24/32`) for `Dense_OneShot_4K` and `70.09%` (`75/107`) for `Oracle_GoldSpans_Exact_4K`; while consistent with distractor sensitivity, MR also spends `+74.5%` more online tokens (`15.6K` vs `8.9K`) and changes evidence processing, so the contrast describes observed accuracy only.

---

## 3. Track 2A — LoCoMo Prompted Question-Blind Write-Time Materialized Views (`WriteTime_MV_4K`)

### 3.1 Architecture & Write-Time Accounting
Each of the 10 LoCoMo conversations (`19–32` sessions, `49–101 kB` raw text) is ingested once chronologically without visibility into any question (`scripts/eval_locomo_track2a_mv.py`). A prompted `Qwen/Qwen3.5-9B` writer extracts atomic `ENTITY | TOPIC | RESOLVED_DATE | STATUS | FACT_SUMMARY` materialized view rows anchored to verbatim `span_id`s (`188–365` rows/conv; `1.97×–2.56×` source-to-view byte compression; mean one-time write cost **`35,761.6` LLM tokens/conv**, **`60.4 s`** mean LLM write wall time [`603.83 s / 10`], **`22.6 s`** mean `Qwen3-Embedding-0.6B` embed time). At query time, `WriteTime_MV_4K` executes 1 single bounded-input 4K call (`<= 2,722` peak tokens; `<= 32` retrieved MV rows + top-4 dereferenced verbatim spans). *(Note: bounding reader input does not by itself prove sublinear lookup I/O over the view table; lookup scans the 188–365 cached view embeddings per conversation in RAM.)*

### 3.2 Results Across Primary `heldout200` (`n=199`) and Secondary `dev298` (`n=298`) / Pooled (`n=497`)

**Shared-History Disclosure**: `heldout200` (`19–20` qs/conv) and `dev298` (`29–30` qs/conv) contain disjoint questions (`0` overlap) drawn from the **same 10 LoCoMo conversations** (`49–50` pooled qs/conv). Accordingly, `heldout200` is the **sole primary evaluation**; `dev298` and pooled `n=497` are reported strictly as informative secondary analyses resampled at the 10-conversation cluster level.

| Arm | **Primary `heldout200` (`n=199`)** | Secondary `dev298` (`n=298`) | Secondary Pooled (`n=497`) | Peak Tok (max) | Question-Weighted Mean Query Tok (`ho` p95 / `dev` p95) | Mean Wall (s) (`ho` / `dev`) |
|---|---:|---:|---:|---:|---:|---:|
| `Lexical_OneShot_4K` | 89/199 (44.72%) | 145/298 (48.66%) | 234/497 (47.08%) | 2,349 | 2,201 | 1.57 / 3.66 |
| `Dense_OneShot_4K` | 133/199 (66.83%) | 203/298 (68.12%) | 336/497 (67.61%) | 2,650 | 2,327 (2,390 / 2,385) | 1.90 / 1.87 |
| `Dense_IRCoT_4K` | 134/199 (67.34%) | 203/298 (68.12%) | 337/497 (67.81%) | 2,622 | 3,758 (4,394 / 4,395) | 2.93 / 2.92 |
| `MemOS_v3_FullScan_4K` | 134/199 (67.34%) | 213/298 (71.48%) | 347/497 (69.82%) | 3,953 | 43,371 | 37.70 / 38.56 |
| `FullContext_32K` | 139/199 (69.85%) | 213/298 (71.48%) | 352/497 (70.82%) | 25,862 | 21,766 | 1.40 / 14.27 |
| `WriteTime_MV_4K` | **140/199 (70.35%)** | **222/298 (74.50%)** | **362/497 (72.84%)** | **2,722** | **2,525** (2,617 / 2,620) | 2.12 / 2.10 |

**Descriptive Per-Category Accuracy (`heldout200` / `dev298`, % Blind Opus — not powered for causal attribution)**:
- `WriteTime_MV_4K`: Single-Hop `85.0% / 89.5%` (exceeds `FullScan` `75.7% / 82.7%`, below `FullContext` `88.8%` on `heldout200` and above `FullContext` `85.2%` on `dev298`), Temporal `69.0% / 62.9%` (vs `FullContext` `54.8% / 61.3%`; on `heldout200`, `29/42` vs `23/42` = `+14.3 pp`), Multi-Hop `48.6% / 51.9%` (vs `Dense_OneShot` `37.8% / 31.5%`), Open-Domain `15.4% / 50.0%`.

### 3.3 Paired Contrasts & Leave-One-Conversation-Out Sensitivity (10-Conv Cluster Bootstrap)

*(Note: exact McNemar `p` is question-level and does not model conversation clustering; cluster uncertainty is given by the 10-conversation bootstrap CIs and LOCO bounds.)*

| Contrast (`WriteTime_MV_4K` vs ...) | Split | Diff (pp) | Wins / Losses | Exact McNemar `p` | 95% Conv-Cluster CI | 1-Sided 95% LB | LOCO Range (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| vs `Lexical_OneShot_4K` | `heldout200` (`n=199`) | +25.63 | +63 / −12 | `1.69e-9` | [+19.00, +32.66] | +20.00 | — |
| vs `Lexical_OneShot_4K` | Secondary Pooled (`n=497`) | +25.75 | +156 / −28 | `9.69e-23` | [+19.96, +31.45] | +20.93 | — |
| vs `Dense_OneShot_4K` | **Primary `heldout200`** | +3.52 | +21 / −14 | 0.3105 | [−1.00, +8.00] | **0.00** *(FAIL)* | [+2.23, +4.47] |
| vs `Dense_OneShot_4K` | Secondary `dev298` | +6.38 | +37 / −18 | 0.0145 | [+2.01, +10.81] | +2.68 | — |
| vs `Dense_OneShot_4K` | Secondary Pooled (`n=497`) | +5.23 | +58 / −32 | 0.00805 | [+1.62, +8.82] | +2.21 | [+4.25, +6.47] |
| vs `Dense_IRCoT_4K` | **Primary `heldout200`** | +3.02 | +17 / −11 | 0.3449 | [−2.51, +8.50] | **−1.51** *(FAIL)* | — |
| vs `Dense_IRCoT_4K` | Secondary `dev298` | +6.38 | +35 / −16 | 0.0110 | [+2.71, +10.03] | +3.36 | — |
| vs `Dense_IRCoT_4K` | Secondary Pooled (`n=497`) | +5.03 | +52 / −27 | 0.00655 | [+1.21, +9.02] | +1.81 | — |
| vs `FullContext_32K` | **Primary `heldout200`** | +0.50 | +27 / −26 | 1.0000 | [−5.50, +7.00] | **−4.52** *(> −5.0)* | [−1.68, +1.68] |
| vs `FullContext_32K` | Secondary `dev298` | +3.02 | +35 / −26 | 0.3057 | [−3.02, +8.47] | −2.01 | — |
| vs `FullContext_32K` | Secondary Pooled (`n=497`) | +2.01 | +62 / −52 | 0.3994 | [−2.43, +6.43] | −1.81 *(non-inf., NS)* | [+0.67, +3.58] |
| vs `MemOS_v3_FullScan_4K` | **Primary `heldout200`** | +3.02 | +27 / −21 | 0.4709 | [−4.57, +11.50] | −3.54 | — |
| vs `MemOS_v3_FullScan_4K` | Secondary Pooled (`n=497`) | +3.02 | +68 / −53 | 0.2029 | [−1.01, +7.23] | −0.40 *(NS)* | — |

### 3.4 Token-Only Amortization & Break-Even Analysis ($C(Q) = W/Q + q$)

Using exact question-weighted pooled means ($W = 35,761.6$ write LLM tokens/conv, $q_{\text{MV}} = 2,525.16$, $q_{\text{FullCtx}} = 21,765.92$ [`21.8K`], $q_{\text{FullScan}} = 43,371.02$ [`43.4K` mean]): online query token shares are **`11.60%`** of `FullContext_32K` (`11.62%` on `heldout200`) and **`5.82%`** of `MemOS_v3_FullScan_4K`. *(These are LLM token crossovers; full hardware-cost accounting incorporating GPU/CPU time, embedding compute, and storage is not yet reconciled.)*

| Queries per History ($Q$) | `WriteTime_MV_4K` Amortized Tok/Q ($W/Q + q$) | `FullContext_32K` Mean Tok/Q | `MemOS_v3_FullScan_4K` Mean Tok/Q | Token Savings vs FullCtx / FullScan |
|---:|---:|---:|---:|---|
| $Q = 1$ | 38,287 | 21,766 | 43,371 | 0.57× (costlier) / 1.13× cheaper |
| At unrounded crossover ($Q^* \approx 1.86 \approx 1.9$) | 21,766 | 21,766 | 43,371 | 1.00× (crossover) / 1.99× cheaper |
| $Q = 2$ (integer crossover vs FullCtx) | 20,406 | 21,766 | 43,371 | 1.07× cheaper / 2.13× cheaper |
| $Q = 10$ | 6,101 | 21,766 | 43,371 | 3.57× cheaper / 7.11× cheaper |
| $Q = 50$ *(LoCoMo workload)* | 3,240 | 21,766 | 43,371 | 6.72× cheaper / 13.38× cheaper |
| $Q = 200$ *(long-lived agent)* | 2,704 | 21,766 | 43,371 | 8.05× cheaper / 16.04× cheaper |

- Unrounded token crossovers: **$Q^* = 1.86$** (integer threshold `2` queries) vs `FullContext_32K` and **$Q^* = 0.88$** (integer threshold `1` query) vs `MemOS_v3_FullScan_4K`.

---

## 4. Track 3 — DOM-Cleaned Hybrid Index Pilot (`n=48`, Mixed Scoring)

On the frozen repaired Phase 2 pilot (`n=48`; **mixed scoring**: `27` unmodified official deterministic items + `21` blind Opus `:8032` items), `scripts/eval_phase2_dom_track3.py` preserves raw `accessibility_tree` verbatim in immutable `raw_blobs` (`79,485,059 B` enterprise + `65,811,595 B` web) while indexing an ARIA-stripped leaf-text projection (`22.66 MB` enterprise [`3.51×`], `13.68 MB` web [`4.81×`]; resulting SQLite DB sizes `690.02 MB` enterprise vs prior `1,039,957,336 B`, `353.07 MB` web vs prior `466,702,368 B`). *(Note: raw archive preservation is lossless, while the searchable projection intentionally drops ARIA attributes and empty structural wrappers.)*

| Arm (Matched 2-Tool Set, Hard 4K, Mixed Scoring: 27 Det + 21 Blind Opus) | Total (`n=48`) | Deterministic (`n=27`) | Peak Tok (max) | Mean Bytes Inspected | Mean Retrieval (ms) | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `Arm_I_4K_2tools` (Raw FTS5, commit `f27091b8`) | 8/48 (16.67%) | 6/27 (22.22%) | 2,593 | 110,753.5 | 60.78 | 13.20 |
| `Arm_DOMClean_4K_2tools` (Track 3 ARIA-stripped projection) | 10/48 (20.83%) | 7/27 (25.93%) | 2,593 | 135,394.1 | 46.49 | 13.12 |
| `Arm_G_4K_2tools` (`RawGrep` regex baseline, commit `f27091b8`) | **15/48 (31.25%)** | **11/27 (40.74%)** | 2,699 | 51,223,227.3 | 428.44 | 14.12 |

- **Locked Superiority Gates (Both Fail on Point Estimates)**:
  - vs `Arm_I_4K_2tools` (locked bar `>= +5.0 pp` / `>= 11/48` + positive cluster LB): **`+4.17 pp`** (`+3/−1, p=0.625`) — **FAIL**.
  - vs `Arm_G_4K_2tools` (locked bar `>= +5.0 pp` / `>= 18/48` + positive cluster LB): **`−10.42 pp`** (`+3/−8, p=0.227`) — **FAIL**.
- **Scope of Negative Result**: Limited strictly to failure of both superiority gates on this `n=48` pilot; `p=0.227` at `n=48` does not by itself prove a universal DOM domain boundary or isolate loss of structural juxtaposition as the sole cause.

---

## 5. Honest Summary of What Is Established vs. Still Open

### Firmly Established by This Study
1. **XBench v3 2×2 Factor Decomposition (`n=107`, Blind Opus `:8032`)**: Both retrieval (`Dense+FTS5` vs `Lexical`, mean **`+7.94 pp`**, 19-env LB **`+5.09 pp`**) and 2-hop bounded Map-Reduce (`MR` vs `OneShot`, mean **`+18.22 pp`**, 19-env LB **`+11.83 pp`**) show gains at observed costs inside a hard 4K per-call cap. `Dense_MR_4K` beats equal-embedder `Dense_IRCoT_4K` by **`+14.95 pp`** (`p=0.00372`, Un77 **`+20.78 pp`**, `p=0.00086`) at observed online costs (`15.6K` vs `8.9K` tokens).
2. **LoCoMo Prompted Write-Time Materialized Views (`WriteTime_MV_4K`)**: Achieves standalone non-inferiority vs `FullContext_32K` on primary `heldout200` (`+0.50 pp`, `1sLB95 = -4.52 > -5.0`), `dev298` (`+3.02 pp`, `1sLB95 = -2.01`), and pooled `n=497` (`+2.01 pp`, `1sLB95 = -1.81`, positive under every leave-one-conversation-out drop) using only **`11.6%`** of `FullContext_32K`'s online query tokens (`2,525` vs `21,766` tok, token crossover `Q* = 1.86` queries incl. `35.8K` write tokens) — while **missing** the locked primary `heldout200` `+5.0 pp` low-budget superiority gate (`+3.52 pp` vs `Dense_OneShot`, `+3.02 pp` vs `Dense_IRCoT`; both pass on secondary `dev298` `+6.38 pp` and pooled `n=497` `+5.23 / +5.03 pp`).
3. **Trained Logistic Cross-Thread Linker (`50` Train → `19` Unseen Test Envs)**: Fails the locked OneShot gate (`−7.48 pp` vs `Dense_OneShot`, with `8/12` losses linked directly to exact-turn eviction in the 2,200-token packet), beats degree-matched random edges on accuracy (`+5.61 pp`, LB `+1.30`) and exact recall (`+8.41 pp`, `p=0.0225`, below `+10 pp` bar), and delivers a statistically significant **`+12.15 pp`** (`p=0.00443`, LB `+5.88`) exact-turn recall gain under Map-Reduce (`46/107 = 42.99%`, accuracy `+2.80 pp` inconclusive at `n=107`).
4. **Track 3 DOM Pilot (`n=48`)**: Fails both locked superiority gates (`10/48` vs `8/48` FTS5 and `15/48` `RawGrep`).

### Explicitly Open / Not Yet Claimed
- Equal realized total-token comparison between `Dense_MR_4K` and `Dense_IRCoT_4K` (requiring an equal-token budget cap on MR or higher budget on IRCoT).
- An independent new-conversation LoCoMo/LongMemEval test set to confirm `WriteTime_MV_4K`'s `+5 pp` low-budget gain without shared-conversation reuse, plus full GPU/CPU/storage hardware-cost break-even accounting.
- Weight-trained write-time extractors (beyond prompted 9B MV and Track 2B's logistic scorer), external memory-system matrix (`Mem0`, `Zep`, `Letta/MemGPT`, `A-Mem`, `LangMem`), and real-history 1M-token QA.
