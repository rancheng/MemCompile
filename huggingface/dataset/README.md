---
license: other
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
tags:
  - agent-memory
  - long-context
  - retrieval
  - reranking
  - multi-hop
  - synthetic-benchmark
  - evaluation
  - reproducibility
pretty_name: MemCompile & Recursive Agentic Memory Complete Benchmark & Audit Suite
configs:
  - config_name: xbench_l_v1
    data_files:
      - split: dev
        path: xbench_l_dev/v1/questions.jsonl
  - config_name: xbench_l_v2
    data_files:
      - split: dev
        path: xbench_l_dev/v2/questions.jsonl
  - config_name: xbench_l_v2_reviews
    data_files:
      - split: reviewer_a
        path: xbench_l_dev/v2/independent_review/review_A.jsonl
      - split: reviewer_b
        path: xbench_l_dev/v2/independent_review/review_B.jsonl
  - config_name: xbench_l_v3
    data_files:
      - split: dev
        path: xbench_l_dev/v3/questions.jsonl
  - config_name: xbench_l_v3_corpus
    data_files:
      - split: dev
        path: xbench_l_dev/v3/corpus.jsonl
  - config_name: xbench_l_v4_bridge_pilot
    data_files:
      - split: dev
        path: xbench_l_dev/v4_pilot/B/questions.jsonl
  - config_name: xbench_l_pilot
    data_files:
      - split: dev
        path: xbench_l_pilot/questions.jsonl
  - config_name: xbench_v3_train
    data_files:
      - split: train
        path: xbench_v3/cross_thread_bench_v3_train.jsonl
  - config_name: xbench_v3_test
    data_files:
      - split: test
        path: xbench_v3/cross_thread_bench_v3_test.jsonl
  - config_name: xbench_v3_blind_review
    data_files:
      - split: test
        path: xbench_v3_audits/independent_review_old/review.jsonl
  - config_name: rsyn_world_v2
    data_files:
      - split: full
        path: rsyn_synth/world_v2/bench.jsonl
      - split: e3r_test
        path: rsyn_synth/world_v2/e3r_test.jsonl
      - split: e3r_test_m2
        path: rsyn_synth/world_v2/e3r_test_m2.jsonl
  - config_name: rsyn_world_v2_corpus
    data_files:
      - split: full
        path: rsyn_synth/world_v2/corpus.jsonl
  - config_name: recenv_v3
    data_files:
      - split: train
        path: synthetic_recenv/recenv_v3/train.jsonl
      - split: test
        path: synthetic_recenv/recenv_v3/test.jsonl
  - config_name: recenv_cur
    data_files:
      - split: train
        path: synthetic_recenv/recenv_cur/train.jsonl
      - split: test
        path: synthetic_recenv/recenv_cur/test.jsonl
  - config_name: recenv_nat
    data_files:
      - split: train
        path: synthetic_recenv/recenv_nat/train.jsonl
      - split: test
        path: synthetic_recenv/recenv_nat/test.jsonl
  - config_name: agg_bench_v13_full
    data_files:
      - split: full
        path: conv_and_agg_qa/agg_bench_v13.jsonl
  - config_name: agg_bench_v13_test_repaired
    data_files:
      - split: test
        path: conv_and_agg_qa/agg_bench_v13_test_repaired.jsonl
  - config_name: conv_bench_v8
    data_files:
      - split: certified
        path: conv_and_agg_qa/conv_bench_v8_certified.jsonl
  - config_name: lme_v2_locked302
    data_files:
      - split: test
        path: longmemeval_v2/per_item/locked302_per_item.csv
---

# MemCompile & Recursive Agentic Memory

## Benchmark data, independent reviews, and reproducibility archives

Companion dataset for the NeurIPS 2026 preprint **When Does Agent Memory Help? Lossless Compilation, Equal-Budget Attribution, and Empirical Limits of Write-Time Memory**.

**Ran Cheng** (McGill University) and **Yang Jin** (Northwestern University)

[Code and evaluation harness](https://github.com/rancheng/MemCompile) · [Dataset files](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main) · [SHA-256 manifest](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/blob/main/SHA256SUMS)

This repository collects the benchmark constructions, evaluation records, independent reviews, and diagnostic analyses underlying our study of agent memory. It also preserves earlier experiments on recursive memory, including intermediate benchmark versions and the evidence that motivated their revision.

The release contains **217 data files**, together with `README.md` and `SHA256SUMS`, totaling approximately **127 MB** across nine directories. Nineteen Hugging Face configurations expose the principal question sets, synthetic environments, review records, and per-item results. The remaining files are available directly from the repository.

The scope of the evidence differs across components. XBench-L provides licensed-source development data. XBench v3 records an earlier cross-thread evaluation and its subsequent audits. R-Syn provides controlled synthetic instances in which the required relational joins are specified by construction. The LongMemEval and timing archives support reanalysis of reported measurements. We distinguish these uses throughout the card.

## Research questions

The accompanying work studies three related questions.

1. **Lossless compilation.** How much of the cost of preparing a long interaction history for retrieval can be reduced while preserving the information available to the reader?
2. **Equal-budget attribution.** When a memory system improves downstream accuracy, how much of the difference remains after accounting for retrieval, reranking, evidence selection, and reader budgets?
3. **Write-time memory.** Under which task constructions does processing or organizing information at write time provide an advantage over retaining the history and processing it at query time?

The benchmark audits address a prerequisite for the third question. Evidence distributed across multiple conversations need not require a relational join. A question may be answerable by separately retrieving two facts and combining their answers. We therefore release the reviews, construction funnels, rejected candidates, and gold-evidence diagnoses alongside the benchmark questions.

## Release at a glance

| Component | Released scale | Interpretation |
|---|---:|---|
| XBench-L initial pilot | 72 documents, 29 questions | Licensed-source pilot |
| XBench-L v1 | 60 environments, 35,720 turns, 2,852 documents, 217 questions | Development build and gold-evidence diagnosis |
| XBench-L v2 | 55 questions, 110 independent review records | 54/55 classified as conjunctions of independent lookups |
| XBench-L v3 | 40 environments, 1,925 documents, 2 questions | Construction yield and feasibility evidence |
| XBench-L v4 Track B | 15 candidates, 1 question | Entity-bridged pilot |
| XBench v3 | 153 train, 107 test, 84 environments | Historical cross-thread QA annotations and split records |
| XBench v3 blind audit | 30 questions | 17 conjunctions, 12 comparisons, 0 bridges, 1 other |
| R-Syn v2 | 9 worlds, 492 questions | Synthetic relational multi-hop evaluation |
| R-Syn E3R | 403 test, 253 M2 test records | Designated evaluation subsets |
| RecEnv v3 / Cur / Nat | 400/60, 1,200/180, 368/91 train/test | Synthetic recursive-memory environments |
| Aggregation / conversation QA | 887 full, 231 repaired test, 575 certified | Historical annotations and identifiers |
| LongMemEval V2 | 302 locked items, 6,642 per-item rows | Evaluation and reanalysis archive |
| MemCompile v0.2.0.dev0 | 103,508-token history | Warm median of 1.73 s on CUDA and 134.72 s on CPU in the archived timing experiment |

Counts refer to records in the indicated files or to the units explicitly named. Versions, evaluation subsets, reviews, and repeated measurements overlap. Their counts should not be summed to estimate the number of independent evaluation examples.

## Quick start

Install the Python dependencies with `pip install datasets huggingface_hub`.

### Load licensed-source development questions

```python
from datasets import load_dataset

xbench_l = load_dataset(
    "rancheng222/memcompile-eval-data",
    "xbench_l_v1",
    split="dev",
)

print(len(xbench_l))  # 217
print(xbench_l.column_names)
print(xbench_l[0])
```

### Load the independent reviews

```python
from datasets import load_dataset

reviews = load_dataset(
    "rancheng222/memcompile-eval-data",
    "xbench_l_v2_reviews",
)

print(len(reviews["reviewer_a"]))  # 55
print(len(reviews["reviewer_b"]))  # 55
```

### Load synthetic relational questions and worlds

```python
from datasets import load_dataset

questions = load_dataset(
    "rancheng222/memcompile-eval-data",
    "rsyn_world_v2",
)
worlds = load_dataset(
    "rancheng222/memcompile-eval-data",
    "rsyn_world_v2_corpus",
    split="full",
)

print(len(worlds))                    # 9
print(len(questions["full"]))         # 492
print(len(questions["e3r_test"]))     # 403
print(len(questions["e3r_test_m2"]))  # 253
```

### Load recursive-memory environments

```python
from datasets import load_dataset

recenv = load_dataset(
    "rancheng222/memcompile-eval-data",
    "recenv_v3",
)

print(len(recenv["train"]))  # 400
print(len(recenv["test"]))   # 60
```

### Load the Locked-302 evaluation records

```python
from datasets import load_dataset

results = load_dataset(
    "rancheng222/memcompile-eval-data",
    "lme_v2_locked302",
    split="test",
)

print(len(results))  # 6642 per-item result rows
print(results.column_names)
```

The 6,642 rows contain repeated evaluation records for the locked set. The corresponding analysis files specify the units and comparisons used in the paper.

### Download auxiliary files or the complete archive

The configurations expose selected tabular files. Use `huggingface_hub` to retrieve corpora, manifests, preregistrations, reports, and other supporting artifacts in their original directory structure.

```python
from huggingface_hub import hf_hub_download, snapshot_download

repo_id = "rancheng222/memcompile-eval-data"

corpus_path = hf_hub_download(
    repo_id=repo_id,
    repo_type="dataset",
    filename="xbench_l_dev/v1/corpus.jsonl",
)

archive_path = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir="memcompile-eval-data",
)
```

For a reproducible experiment, record the dataset commit and pass its identifier through the `revision` argument to `load_dataset`, `hf_hub_download`, or `snapshot_download`. Record the corresponding code revision separately.

## Hugging Face configurations

| Configuration | Split(s) | Records | Contents |
|---|---|---:|---|
| `xbench_l_v1` | `dev` | 217 | XBench-L v1 questions |
| `xbench_l_v2` | `dev` | 55 | XBench-L v2 questions |
| `xbench_l_v2_reviews` | `reviewer_a`, `reviewer_b` | 55 / 55 | Independent review records |
| `xbench_l_v3` | `dev` | 2 | XBench-L v3 questions |
| `xbench_l_v3_corpus` | `dev` | 40 | XBench-L v3 environments |
| `xbench_l_v4_bridge_pilot` | `dev` | 1 | Track B entity-bridged pilot |
| `xbench_l_pilot` | `dev` | 29 | Initial licensed-source pilot questions |
| `xbench_v3_train` | `train` | 153 | Historical cross-thread training questions |
| `xbench_v3_test` | `test` | 107 | Historical cross-thread test questions |
| `xbench_v3_blind_review` | `test` | 30 | Blind review of historical questions |
| `rsyn_world_v2` | `full`, `e3r_test`, `e3r_test_m2` | 492 / 403 / 253 | Synthetic relational questions and evaluation subsets |
| `rsyn_world_v2_corpus` | `full` | 9 | Synthetic relational worlds |
| `recenv_v3` | `train`, `test` | 400 / 60 | Recursive-memory environments |
| `recenv_cur` | `train`, `test` | 1,200 / 180 | Curriculum environments |
| `recenv_nat` | `train`, `test` | 368 / 91 | Synthetic naturalistic environments |
| `agg_bench_v13_full` | `full` | 887 | Aggregation QA annotations |
| `agg_bench_v13_test_repaired` | `test` | 231 | Repaired aggregation test annotations |
| `conv_bench_v8` | `certified` | 575 | Certified conversation QA annotations |
| `lme_v2_locked302` | `test` | 6,642 | Locked-302 per-item evaluation records |

## Data organization and provenance

### 1. `xbench_l_dev/` — Licensed-source XBench-L development builds

**Approximately 49 MB.** These builds use Stack Exchange material under CC BY-SA 4.0 and Discourse sources with identified redistribution licenses. Speaker identifiers are pseudonymized. The private speaker-to-handle mapping is excluded.

XBench-L was developed to examine whether naturally occurring discussions can support questions requiring information distributed across threads, while retaining a redistributable evidence corpus. The successive versions document changes to the construction procedure and the resulting question yield.

#### `v1/` — Initial development build

The corpus contains **60 environments, 35,720 turns, and 2,852 documents**. Of these documents, 1,748 are from Stack Exchange and 1,104 are from Discourse instances across 35 hosts.

| Source | Document license | Documents |
|---|---|---:|
| Stack Exchange | CC BY-SA 4.0 | 1,748 |
| Discourse | CC BY-NC-SA 3.0 | 756 |
| Discourse | CC BY-SA 4.0 | 128 |
| Discourse | MIT OR Apache-2.0 | 128 |
| Discourse | CC BY-NC-SA 4.0 | 75 |
| Discourse | Swift license | 17 |
| **Total** | | **2,852** |

The development build includes the following records.

| File | Contents |
|---|---|
| `corpus.jsonl` | Licensed-source environments and their discussion histories |
| `questions.jsonl` | 217 questions |
| `bench.jsonl` | 217 benchmark records |
| `scores.jsonl` | 868 scoring records |
| `pairs.jsonl`, `rejects.jsonl` | Candidate pairs and rejected constructions |
| `measurements.json`, `split.json`, `audit.json` | Measurements, split information, and construction audit |
| `checksums.sha256` | Build-level integrity manifest |

The question and benchmark files represent corresponding views of the same development set. The scoring records are associated measurements.

#### `v2/` — Independent review of question structure

Version 2 contains 55 questions and 55 benchmark records. Two independent, blinded reviews cover all 55 questions.

| File | Contents |
|---|---|
| `questions.jsonl`, `bench.jsonl` | Questions and benchmark records |
| `answers.jsonl`, `grades.jsonl`, `extracted.jsonl` | Answers, grades, and extracted records |
| `matched_v1.jsonl`, `matched_v2.jsonl` | Matched records for cross-version analysis |
| `audit.json`, `all_review_summary.json`, `funnel.json` | Audit, review summary, and construction funnel |
| `independent_review/review_A.jsonl` | 55 review records from reviewer A |
| `independent_review/review_B.jsonl` | 55 review records from reviewer B |

The double-blind review found that **54 of 55 questions were conjunctions of independent lookups**. The reviewers identified 12 and 15 defective items, respectively, with reported agreement of κ = 0.76 on defect judgments.

This result limits the interpretation of performance on this construction. A system can recover evidence from several threads without using one retrieved fact to determine which fact to retrieve next. The independent records are included to permit alternative analyses of question structure and quality.

#### `v3/` — Revised construction and yield

Version 3 contains 40 environments with 1,925 licensed documents. The released construction produced two questions and two benchmark records.

- `corpus.jsonl`, `environments.jsonl` contain the corpus and environment records.
- `questions.jsonl`, `bench.jsonl`, `answers.jsonl`, `grades.jsonl`, and `review_packet.jsonl` contain the resulting questions and evaluation materials.
- `measurements.json`, `audit.json`, `funnel.json`, and `projections.json` document the construction process and its yield.
- `manifest.sha256` records build-level checksums.

The small yield is itself a result of the construction experiment. Two questions are insufficient for estimating comparative system accuracy with useful precision.

#### `v4_pilot/` — Entity-bridged and fresh-source pilots

Track B explores entity-bridged questions. `B/candidates.jsonl` contains 15 candidates, `B/questions.jsonl` contains one resulting question, and `B/status.json` records the pilot status.

Track M is represented by `M/fresh_status.json` and `M/fresh_sample.json`.

These files document feasibility and candidate selection. The single Track B question should be treated as an illustrative pilot instance.

#### `diagnosis/` — A4 gold-evidence diagnosis

The A4 archive examines failure modes when the relevant evidence is supplied. It includes outcomes for all 217 v1 development questions and supporting analyses of answer quality, grading, and question formulation.

- `dev_outcomes.jsonl` contains 217 development outcomes.
- `strong_answers.jsonl` and `strong_grades.jsonl` preserve the corresponding answer and grading records.
- `reviews.jsonl` and `rewrites.jsonl` preserve diagnostic reviews and question rewrites.
- `causes.json`, `summary.json`, `tables.json`, `comparison.json`, and `contrasts.json` contain the aggregate analyses.

Gold-evidence evaluation helps separate difficulty in locating evidence from difficulty in interpreting the evidence or evaluating the answer. Its conclusions remain conditional on the evidence labels, reader, and grading procedure.

### 2. `xbench_l_pilot/` — Initial licensed-source pilot

**Approximately 1.1 MB.** The initial pilot contains 72 licensed documents and 29 questions.

`corpus.jsonl` contains the source material. `questions.jsonl` and `bench.jsonl` each contain 29 records. `grades.jsonl`, `measurements.json`, `split.json`, and `checksums.sha256` preserve the evaluation, split, and integrity records.

This pilot predates the larger XBench-L development builds and is retained for comparison with the subsequent construction procedures.

### 3. `xbench_v3/` — Historical cross-thread QA

**Approximately 4.8 MB.** This directory contains authored questions, answers, turn and document identifiers, certification records, split manifests, and hand-read notes. **It contains no raw Hacker News, Lobsters, or unlicensed Discourse corpus text.**

| File or group | Contents |
|---|---|
| `cross_thread_bench_v3_train.jsonl` | 153 training questions |
| `cross_thread_bench_v3_test.jsonl` | 107 test questions |
| `cross_thread_bench_v2.jsonl` | Earlier cross-thread benchmark |
| `bw1_oracle_bench.jsonl` | 187 oracle benchmark records |
| `e1_hard91.jsonl` | 91 records in the designated hard subset |
| `xt1_slice_v1.jsonl`, `xt1b_slice_v2.jsonl` | Historical evaluation slices |
| `all84_envs.json`, `train63_envs.json`, `test21_envs.json` | Environment manifests for the full, training, and test sets |
| `V3_TEST_FROZEN.sha1`, `V3_DECLARATION.sha1` | Historical freeze and declaration checksums |
| `HAND_READ_30.md`, `HAND_READ_V3_30.md` | Hand-read inspection notes |

The v3 split assigns 63 environments to training and 21 to testing. The manifests and identifiers permit inspection of the split and question annotations. Reproducing retrieval against the original histories requires separately obtained source data and the corresponding preprocessing procedure.

XBench v3 and XBench-L v3 are distinct constructions. Their version numbers are local to their respective benchmark families.

### 4. `xbench_v3_audits/` — Historical evaluation and claim audits

**Approximately 1.5 MB.** The audit archive preserves staged analyses, evaluation summaries, independent reviews, implementation preflights, and the reports used to delimit the empirical claims.

#### Staged analyses

The Stage 0, Stage 1, and Stage 2 records include `stage0_summary.json`, `stage1_v1_1_it16_summary.json`, `stage1_v1_1_it16_audit.json`, `stage2_summary.json`, `stage2_audit.json`, and associated SHA-256 manifests.

#### Evaluation summaries

`results_memos_infinite/` contains 21 JSON and Markdown summaries dated December 10–11. They cover Tracks 1, 2A, 2B, and 3, LoCoMo evaluation records, Phases 1–4, and the 1M/10M release gate.

These files preserve the results and decisions recorded at the corresponding experimental stages. Some analyses precede later audits and revisions. Their inclusion documents the experimental history and does not imply that every preliminary interpretation was retained in the preprint.

#### Blind review of historical XBench v3

`independent_review_old/review.jsonl` contains a blind audit of 30 questions.

| Reviewed question structure | Count |
|---|---:|
| Conjunction | 17 |
| Comparison | 12 |
| Bridge | 0 |
| Other | 1 |
| **Total** | **30** |

No bridge question was identified in this sample. This observation concerns the 30 reviewed items. It does not establish a zero prevalence of bridge questions in the entire benchmark.

#### Mem0 B3 preflight

`mem0_b3_preflight/` records a fixed prompt-token lower bound of at least 945.7 million tokens for the proposed evaluation and a gateway HTTP 404 associated with `gpt-5` deprecation. The preflight documents a cost and execution constraint. It supplies no completed accuracy comparison for that run.

#### Formal reports

- `FINAL_CLAIM_G20261213.md`
- `REPORT_G20261213_STAGE2.md`
- `REPORT_WRITE_TIME_AND_FACTORIAL_2026-12-11.md`

These reports provide context for the staged comparisons, attribution analyses, and scope of the resulting claims.

### 5. `rsyn_synth/` — Synthetic relational memory worlds

**Approximately 20 MB. Fully synthetic. MIT license.**

R-Syn constructs multi-hop questions over synthetic relational worlds. Cross-unit joins are lexically unpinned by construction. The question does not directly provide all of the lexical identifiers needed to locate the supporting units. The intended dependency follows from the generated relations.

This construction permits controlled evaluation of relational retrieval under a known world structure. It also introduces a distributional assumption. The generated relations, question forms, and evidence dependencies may differ from those encountered in naturally occurring interaction histories.

#### `world_v2/`

| File | Contents |
|---|---|
| `corpus.jsonl` | 9 synthetic worlds |
| `bench.jsonl` | 492 multi-hop questions |
| `e3r_test.jsonl` | 403 E3R test records |
| `e3r_test_m2.jsonl` | 253 records in the M2 test subset |
| `e3r_probes_train.jsonl`, `e3r_probes_dev.jsonl` | Training and development probes |
| `H.jsonl`, `H_inbound.json` | Auxiliary relational records |
| `world.json`, `manifest.json`, `measure_v2.json` | World specification, manifest, and measurements |

The full benchmark and designated evaluation subsets overlap. Use the split specification when reconstructing a reported experiment.

#### `world_v1/`

The earlier generated worlds are retained in `corpus.jsonl`, `bench.jsonl`, `H.jsonl`, `world.json`, and `manifest.json`.

#### Design and inspection records

- `PREREGISTRATION.md` records the experimental design.
- `SPLIT_rsyn_v2.json` specifies the v2 split.
- `HAND_READ_22.md` and `HAND_READ_v2_test20.md` preserve manual inspection notes.
- `MEASURED_n1.md` preserves the corresponding measurement record.

World specifications and auxiliary relation files expose privileged information about the construction. When evaluating retrieval from the released corpus, keep these files out of the model input unless the experimental condition explicitly grants access to them.

### 6. `synthetic_recenv/` — Synthetic recursive-memory environments

**Approximately 48 MB. Fully synthetic. MIT license.**

These suites support experiments on recursive organization and retrieval of information from generated histories. They preserve multiple environment designs and difficulty settings.

| Directory | Train | Test | Additional material |
|---|---:|---:|---|
| `recenv_v3/` | 400 | 60 | `DATASHEET.md` |
| `recenv_cur/` | 1,200 | 180 | Curriculum variants `recenv_cur_easy`, `recenv_cur_med`, `recenv_cur_hard` |
| `recenv_nat/` | 368 | 91 | Synthetic naturalistic environments |

Each principal suite exposes `train.jsonl` and `test.jsonl`. The additional directories `d4_synth/`, `d5_synth/`, `c1_synth/`, and `c2r_synth/` preserve supporting preregistrations, needle constructions, and synthetic worlds.

The naturalistic suite remains synthetic. Its name describes the environment design and does not indicate collection from human participants or deployed agents.

### 7. `conv_and_agg_qa/` — Historical conversation and aggregation QA

**Approximately 2.3 MB.** This directory contains authored QA annotations and identifiers only. Raw Hacker News and Lobsters histories are excluded.

| File | Records | Contents |
|---|---:|---|
| `agg_bench_v13.jsonl` | 887 | Full aggregation benchmark annotations |
| `agg_bench_v13_test_repaired.jsonl` | 231 | Repaired test annotations with validated member lists |
| `conv_bench_v8_certified.jsonl` | 575 | Certified conversation QA annotations |

For analyses of the repaired aggregation test set, use the validated member lists in `agg_bench_v13_test_repaired.jsonl`. The full historical file is retained to document the earlier construction.

The annotations support inspection and comparison of question formulations and evaluation units. End-to-end retrieval requires access to the separately sourced histories referenced by their identifiers.

### 8. `longmemeval_v2/` — Locked-302 and official-protocol reproducibility bundle

**Approximately 1.6 MB.** This directory preserves the LongMemEval V2 analysis artifacts for the locked evaluation and the official-protocol comparison.

| File or group | Contents |
|---|---|
| `FINAL_422_ANALYSIS.json` | Analysis for the 422-item evaluation |
| `FINAL_LOCKED_302_ANALYSIS.json` | Analysis for the locked 302-item evaluation |
| `per_item/locked302_per_item.csv` | 6,642 per-item result rows |
| `packet_recall.csv` | Evidence-packet recall measurements |
| `archive_stats.json` | Archive statistics |
| `official_summary.json` | Official-protocol summary |
| `splits/` | Evaluation split records |
| `PREREGISTRATION_V6*.json` | Preregistration records |
| `FROZEN_CODE_*.sha256` | Frozen-code checksums |

The locked and official-protocol analyses should be interpreted under their respective item-selection and evaluation procedures. When reporting a comparison, identify the item set, evaluation protocol, and aggregation method. Repeated observations on the same item must be accounted for in statistical analyses.

The original LongMemEval download is excluded. Obtain the underlying benchmark from its authors when rerunning the evaluation.

### 9. `memcompile_v02_timings/` — Standalone compiler measurements

**Approximately 220 KB.** This directory preserves timing, VRAM, restart, and SHA-256 archives for standalone `memcompile` version `0.2.0.dev0`.

| Measurement | Archived value |
|---|---:|
| History length | 103,508 tokens |
| CUDA warm median | 1.73 s |
| CPU warm median | 134.72 s |

These measurements describe the archived execution conditions. They concern standalone compilation and do not determine end-to-end question-answering latency, retrieval quality, or downstream accuracy. Hardware, software versions, initialization state, and workload affect the timings.

Raw Hacker News text panels are excluded from the timing archive.

## File formats and evaluation units

The release retains the native formats of the experiments. A single normalized schema would obscure distinctions among environments, questions, evidence references, reviews, and repeated measurements.

| Format | Typical contents |
|---|---|
| JSONL | Environments, questions, benchmark records, predictions, grades, reviews, and candidate records |
| JSON | Split definitions, manifests, measurements, summaries, and preregistrations |
| CSV | Per-item evaluation results and recall measurements |
| Markdown | Design documents, hand-read notes, diagnoses, and formal reports |
| SHA-256 / SHA-1 manifests | Release integrity and historical experiment-freeze records |

A corpus row can contain an entire environment or generated world. A question row represents a benchmark instance. A review or result row represents a judgment or measurement associated with an instance. Inspect the relevant configuration's `column_names` and `features` before constructing a loader.

```python
from datasets import load_dataset

benchmark = load_dataset(
    "rancheng222/memcompile-eval-data",
    "xbench_v3_test",
    split="test",
)

print(benchmark.features)
print(benchmark[0])
```

Use the identifiers and manifests supplied with each construction to associate records. Preserve version-specific identifiers when joining questions, histories, and results. Row order alone is insufficient evidence of correspondence across different files or benchmark versions.

## Evaluation and interpretation

### Cross-thread evidence and relational dependence

We distinguish three question structures when interpreting the cross-thread audits.

- **Conjunction.** The component facts can be retrieved independently from the question, and the answer combines those facts.
- **Comparison.** The component facts can be retrieved separately and are then compared.
- **Bridge.** Information recovered from one evidence unit is needed to identify or resolve another relevant unit.

All three structures can involve multiple documents. They place different demands on retrieval. A benchmark containing many conjunctions can measure evidence coverage and answer composition while providing limited evidence about the ability to follow relational dependencies.

The XBench-L v2 and historical XBench v3 reviews make this distinction empirically consequential. R-Syn provides a complementary controlled setting in which the required joins follow from the construction. Success on R-Syn alone cannot establish the prevalence or practical importance of those dependencies in natural histories.

### Equal-budget comparisons

For comparisons of memory systems, report the resources available to each method at both write time and query time. Relevant quantities include the retained history, preprocessing calls and tokens, retrieval and reranking work, evidence supplied to the reader, reader configuration, and evaluation procedure.

A comparison that changes several of these quantities simultaneously estimates the effect of the combined system. Attributing a difference specifically to write-time processing requires a comparison that isolates that intervention. The staged audits and factorial reports are included to support inspection of these distinctions.

### Development data and held-out evaluation

All XBench-L configurations are designated `dev`. The successive builds, diagnostic reviews, and rewritten questions were used to investigate benchmark construction. They should be reported as development evidence.

For historical XBench v3, R-Syn, RecEnv, and LongMemEval analyses, retain the published split and subset definitions when reproducing the corresponding experiments. The public release includes answers, evaluations, and audit materials. Researchers using these files for method development should disclose that exposure when reporting subsequent performance.

### Suggested reproducibility procedure

1. Pin the dataset and [code repository](https://github.com/rancheng/MemCompile) revisions.
2. Select the benchmark family, version, split, and evaluation protocol before inspecting system outcomes.
3. Verify the downloaded files against the release manifest and consult the applicable build-level manifests.
4. Separate model-visible histories and questions from answer keys, privileged world specifications, review records, and diagnostic outputs.
5. Reconstruct the comparison using the corresponding preregistration, split manifest, and evaluation configuration.
6. Report the number of distinct evaluation items, the treatment of repeated measurements, resource budgets, and any departures from the archived protocol.

## Integrity and versioning

The root [`SHA256SUMS`](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/blob/main/SHA256SUMS) provides the release-wide cryptographic manifest. Individual build directories also retain experiment-specific checksums and freeze records.

The following example verifies the entries in the root SHA-256 manifest after downloading the complete archive.

```python
from hashlib import sha256
from pathlib import Path

root = Path("memcompile-eval-data")
verified = 0

for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    expected, filename = line.split(maxsplit=1)
    path = root / filename.removeprefix("*")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected.lower():
        raise ValueError(f"Checksum mismatch for {path}")
    verified += 1

print(f"Verified {verified} manifest entries.")
```

Historical SHA-1 declaration files are retained as records of the original experiment freezes. Use the root SHA-256 manifest for release integrity checks.

## Redistribution boundaries and explicit exclusions

This release distinguishes source material with identified redistribution permissions from authored annotations and derived evaluation artifacts.

The following materials are explicitly excluded.

- **Unlicensed third-party corpus text.** Raw Hacker News, Lobsters, and unlicensed Discourse dumps, including `conv_corpus_v5_spk.jsonl` and `conv_corpus_v4*`, are omitted. The corresponding historical QA releases contain authored annotations and identifiers.
- **Third-party benchmark downloads.** Raw LoCoMo, LongMemEval, and MuSiQue downloads are omitted. Obtain these benchmarks from their original authors under their respective terms. The released summaries, split records, and measurements document our experiments on them.
- **Private identity mappings.** `private/DO_NOT_RELEASE_authors.jsonl` and other private speaker-handle mapping tables are excluded.
- **Raw text in timing panels.** The standalone compiler timing archive omits raw Hacker News text panels.

These exclusions affect the extent of reproducibility. The synthetic suites and released licensed-source corpora support experiments directly from the distributed data. Historical evaluations that depend on excluded histories require independent access to the relevant sources. The associated annotations, summaries, and audits remain available for inspection and reanalysis.

## Licensing

The repository uses `license: other` because the release contains materials governed by different licenses.

### Author-created materials

Our synthetic datasets, authored annotations, and audit records are released under the [MIT License](https://opensource.org/license/mit), to the extent of the authors' rights in those materials. This includes the synthetic R-Syn and RecEnv suites and the author-created evaluation and diagnostic records.

The MIT license for these contributions does not extend to third-party source text or separately obtained benchmarks.

### Licensed-source forum material

Forum excerpts in `xbench_l_dev/` and `xbench_l_pilot/` retain their applicable per-document licenses.

| License | Application |
|---|---|
| [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Stack Exchange and applicable Discourse documents |
| [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) | Applicable Discourse documents |
| [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | Applicable Discourse documents |
| [MIT](https://opensource.org/license/mit) OR [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Applicable dual-licensed Discourse documents |
| Swift license | Applicable Discourse documents under the source-specific Swift license |

**Non-commercial material is present.** Documents distributed under CC BY-NC-SA 3.0 or 4.0 are subject to the corresponding non-commercial restrictions. The XBench-L v1 corpus includes 756 documents under CC BY-NC-SA 3.0 and 75 under CC BY-NC-SA 4.0.

Users should retain the applicable attribution, provenance, license, and notice information and observe the share-alike and non-commercial conditions where they apply. Review the document-level terms before redistributing excerpts, adapting the corpora, or using them in a commercial setting. The repository as a whole should not be treated as uniformly MIT-licensed or uniformly cleared for commercial use.

## Privacy, pseudonymization, and takedown requests

The licensed-source collections contain material originally posted to public discussion forums. Speaker identifiers are pseudonymized, and the private tables mapping pseudonyms to original handles are withheld.

Pseudonymization reduces direct exposure of speaker identities. It does not guarantee anonymity. Verbatim excerpts, contextual details, and publicly searchable discussions may permit identification of an author. Users should account for this possibility when processing or publishing examples and should avoid attempts to recover speaker identities.

For privacy concerns, GDPR-related requests, corrections to attribution or licensing, or requests to remove material, contact **[ran.cheng2@mail.mcgill.ca](mailto:ran.cheng2@mail.mcgill.ca)**. Where possible, include the affected dataset path, document or turn identifier, and original source URL so that the relevant record can be located. Please avoid sending unnecessary personal information.

## Limitations

- **Construction validity.** Cross-thread coverage does not establish relational dependence. The independent reviews identify substantial limitations in the historical question constructions.
- **Small development samples.** The two XBench-L v3 questions and single v4 Track B question document construction yield. They cannot support precise estimates of comparative accuracy.
- **Synthetic transfer.** R-Syn and RecEnv permit controlled experiments under generated distributions. The frequency and structure of comparable dependencies in deployed agent histories remain empirical questions.
- **Source selection.** Licensing and redistribution constraints affect which communities and discussions appear in XBench-L. The resulting corpus is a selected sample of public English-language discussions.
- **Annotation and grading uncertainty.** Independent reviewers can disagree, and a question can remain difficult or ambiguous even when gold evidence is supplied. The released diagnoses permit inspection of these cases.
- **Historical reproducibility.** Excluded corpora, external model availability, endpoint changes, and experimental costs can prevent exact reruns. The archive distinguishes completed measurements from feasibility estimates and preflight failures.
- **Public evaluation data.** Answers, reviews, and derived measurements are public. Exposure to these records can compromise the independence of subsequent evaluations.
- **Scope of inference.** The reported experiments constrain claims about the evaluated tasks, systems, and budgets. They do not establish a general advantage or a general absence of benefit for write-time memory.

## Citation

If you use these datasets, benchmark constructions, or audit records, please cite the accompanying preprint and identify the dataset revision and configurations used. When using third-party sources or benchmarks, also cite the original authors and retain the applicable attribution notices.

```bibtex
@unpublished{chengjin2026memory,
  title  = {When Does Agent Memory Help? Lossless Compilation,
            Equal-Budget Attribution, and Empirical Limits of
            Write-Time Memory},
  author = {Cheng, Ran and Jin, Yang},
  year   = {2026},
  note   = {NeurIPS 2026 preprint},
  url    = {https://github.com/rancheng/MemCompile}
}
```

```bibtex
@misc{chengjin2026memcompiledata,
  title        = {{MemCompile} and Recursive Agentic Memory:
                  Benchmark Data, Independent Reviews, and
                  Reproducibility Archives},
  author       = {Cheng, Ran and Jin, Yang},
  year         = {2026},
  howpublished = {Hugging Face Datasets},
  url          = {https://huggingface.co/datasets/rancheng222/memcompile-eval-data}
}
```

## Authors and contact

- **Ran Cheng**, McGill University
- **Yang Jin**, Northwestern University

For questions about the data, reproduction of the experiments, licensing, or removal requests, contact [ran.cheng2@mail.mcgill.ca](mailto:ran.cheng2@mail.mcgill.ca). Implementation and evaluation code are maintained in [rancheng/MemCompile](https://github.com/rancheng/MemCompile).
