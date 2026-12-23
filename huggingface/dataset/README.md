---
license: other
task_categories: [question-answering, text-retrieval]
language: [en]
tags: [agent-memory, long-context, retrieval, reranking, evaluation, benchmark, reproducibility]
pretty_name: MemCompile Evaluation Data, Audit Manifests, and XBench-L Dev
---

# MemCompile Evaluation Data, Audit Manifests, and XBench-L Dev

Companion dataset for **[When Does Agent Memory Help? Lossless Compilation, Equal-Budget Attribution, and Empirical Limits of Write-Time Memory](https://github.com/rancheng/memcompile/blob/main/paper/main.pdf)**

[Ran Cheng](mailto:ran.cheng2@mail.mcgill.ca) · McGill University  
[Yang Jin](mailto:y-jin2009@nlaw.northwestern.edu) · Northwestern University

[Code and paper](https://github.com/rancheng/memcompile) · [Reproducibility suites](https://github.com/rancheng/memcompile/tree/main/benchmarks) · [Files](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main) · [Community](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/discussions)

## Dataset description

This repository contains evaluation records, preregistrations, split definitions, audit manifests, independent reviews, licensed development corpora, and timing measurements for a study of agent memory over long conversation histories.

The release supports inspection of reported results, analysis of retrieval and evidence-selection failures, and further work on benchmark construction. It contains several distinct evaluation populations and file formats. Each experiment should be interpreted using its own split, protocol, and denominator.

**The dataset has mixed licensing.** Our evaluation records and annotations are released under the MIT License. Forum excerpts retain their original per-document licenses, including non-commercial and share-alike conditions. See [Licensing and takedown](#licensing-and-takedown) before reusing the corpus.

Raw Hacker News, Lobsters, and other unlicensed forum texts are excluded. The XBench v3 release contains metadata, summaries, and audit manifests only. The XBench-L development corpus is a separate collection drawn from licensed sources.

## Contents

| Directory | Purpose | Scope |
| --- | --- | --- |
| [`longmemeval_v2/`](longmemeval_v2/) | Reader-capacity and navigation comparisons | Analyses of 422 questions, Locked-302 records, and official-protocol results. |
| [`xbench_v3_audits/`](xbench_v3_audits/) | Equal-budget attribution, write-time memory, and preflight audits | Summary records, manifests, independent structural review, and reports. No raw forum corpus. |
| [`xbench_l_dev/`](xbench_l_dev/) | Licensed-source benchmark development | Four construction iterations, including questions, reviews, construction funnels, and licensed corpus excerpts. |
| [`memcompile_v02_timings/`](memcompile_v02_timings/) | Library development and performance measurements | Timing, identifier, and hash records. Raw Hacker News panels are excluded. |
| [`SHA256SUMS`](SHA256SUMS) | Release integrity | Top-level SHA-256 manifest covering the dataset files. |

## Directory structure

### LongMemEval-V2

```text
longmemeval_v2/
├── FINAL_422_ANALYSIS.json
├── FINAL_LOCKED_302_ANALYSIS.json
├── verifier_2x2_replay.json
├── PREREGISTRATION_V6.json
├── PREREGISTRATION_V6_FRONTIER.json
├── FROZEN_CODE_V21.sha256
├── FROZEN_CODE_V5.sha256
├── FROZEN_CODE_V6.sha256
├── splits/
│   ├── enterprise_dev60.json
│   ├── web_dev60.json
│   ├── enterprise_locked.json
│   ├── web_locked.json
│   ├── enterprise_pilot20.json
│   ├── web_pilot20.json
│   └── manifest.json
├── per_item/
│   ├── locked302_per_item.csv
│   ├── packet_recall.csv
│   └── archive_stats.json
└── official/
    ├── official_summary.json
    └── PREREGISTRATION_V6_OFFICIAL.json
```

The analysis files distinguish the full 422-question study from the locked 302-question evaluation. The official protocol has its own preregistration and summary. The split files distinguish development, locked, and pilot selections for the enterprise and web archives. Per-item results and packet recall support analysis of the relationship between evidence availability and answer accuracy.

The corresponding implementation is in [`benchmarks/longmemeval_v2/`](https://github.com/rancheng/memcompile/tree/main/benchmarks/longmemeval_v2).

### XBench v3 audits

```text
xbench_v3_audits/
├── stage0_summary.json
├── stage1_v1_1_it16_summary.json
├── stage1_v1_1_it16_audit.json
├── stage2_summary.json
├── stage2_audit.json
├── results_memos_infinite/
│   └── [21 audited JSON and Markdown summaries]
├── independent_review_old/
│   └── review.jsonl
├── mem0_b3_preflight/
│   ├── summary.json
│   ├── completion_probe.json
│   ├── cpu_measurement.json
│   ├── published_audit.jsonl
│   └── preflight.jsonl
└── reports/
    ├── FINAL_CLAIM_G20261213.md
    ├── REPORT_G20261213_STAGE2.md
    └── REPORT_WRITE_TIME_AND_FACTORIAL_2026-12-11.md
```

[`results_memos_infinite/`](xbench_v3_audits/results_memos_infinite/) contains all 21 audited December 10–11 JSON and Markdown summaries covering Track 1, Tracks 2A and 2B, Track 3, LoCoMo, Phases 1–4, the 1M/10M release gate, and the Astra audit reconciliation.

`independent_review_old/review.jsonl` contains a blind structural classification of 30 original XBench v3 questions. The Mem0 B3 directory records a preflight that stopped before question evaluation.

This directory contains **metadata, summaries, and audit manifests only**. It cannot independently regenerate the excluded source histories. Related reports and reproducibility materials are in [`benchmarks/december_audits/`](https://github.com/rancheng/memcompile/tree/main/benchmarks/december_audits).

### XBench-L development data

```text
xbench_l_dev/
├── v1/
│   ├── corpus.jsonl
│   ├── questions.jsonl
│   ├── bench.jsonl
│   ├── scores.jsonl
│   ├── measurements.json
│   ├── split.json
│   ├── audit.json
│   └── checksums.sha256
├── v2/
│   ├── questions.jsonl
│   ├── bench.jsonl
│   ├── grades.jsonl
│   ├── audit.json
│   ├── all_review_summary.json
│   ├── funnel.json
│   └── independent_review/
│       ├── review_A.jsonl
│       └── review_B.jsonl
├── v3/
│   ├── corpus.jsonl
│   ├── questions.jsonl
│   ├── bench.jsonl
│   ├── grades.jsonl
│   ├── review_packet.jsonl
│   ├── measurements.json
│   ├── audit.json
│   ├── funnel.json
│   ├── projections.json
│   └── manifest.sha256
└── v4_pilot/
    ├── B/
    │   ├── questions.jsonl
    │   └── status.json
    └── M/
        └── fresh_status.json
```

| Version | Released records | Interpretation |
| --- | --- | --- |
| v1 | 60 environments, 35,720 turns, 2,852 documents, 217 question records, 217 benchmark records, and 868 score records | Initial licensed-source development collection. |
| v2 | 55 question records, 55 benchmark records, and two independent reviews of 55 items each | Structural and answer-key audit. Defective items are retained for analysis. |
| v3 | 40 environments, 2 question records, 2 benchmark records, and 2 review-packet records | Construction under stricter cross-thread relation and anti-leakage requirements. |
| v4 pilot | 1 Track B question, Track B status, and Track M status | Partial pilot records from a paused construction effort. |

The versions document successive construction and review procedures. Combining their questions into a single test split would obscure differences in selection criteria, quality, and intended use.

The construction, audit, and evaluation pipelines are available in [`xbench_l/`](https://github.com/rancheng/memcompile/tree/main/xbench_l).

### Library timing records

```text
memcompile_v02_timings/
├── SHA256SUMS
├── fit.json.xz
├── matched.json.xz
├── restart.json
├── cuda.json.xz
└── cpu.json.xz
```

These files contain timing, identifier, and hash records for the v0.2.0.dev0 library. Compressed JSON files use XZ compression. The raw Hacker News text panels used in the development measurements are excluded.

The repository root also contains [`SHA256SUMS`](SHA256SUMS), the release-wide integrity manifest.

## Reading and verifying the records

The release consists of JSON, JSON Lines, CSV, Markdown, compressed JSON, and checksum files. Select the files needed for a particular analysis. For example, the following reads the locked per-item table and its associated analysis after downloading the repository.

```python
import csv
import json
from pathlib import Path

root = Path('longmemeval_v2')
analysis = json.loads(
    (root / 'FINAL_LOCKED_302_ANALYSIS.json').read_text(encoding='utf-8')
)
with (root / 'per_item' / 'locked302_per_item.csv').open(
    encoding='utf-8', newline=''
) as source:
    rows = list(csv.DictReader(source))

print(len(rows))
print(rows[0].keys())
```

The compressed timing records can be read with the Python standard library.

```python
import json
import lzma

with lzma.open(
    'memcompile_v02_timings/cuda.json.xz', 'rt', encoding='utf-8'
) as source:
    cuda_records = json.load(source)
```

To verify a complete local download against the top-level manifest, run the following from the dataset root on a system with `sha256sum`.

```bash
sha256sum -c SHA256SUMS
```

The frozen-code manifests identify experimental code snapshots. File-integrity verification establishes agreement with recorded hashes. It cannot recover excluded texts, restore a retired model endpoint, or establish that an answer key is correct.

## Summary of reported findings

### Reader capacity and archive navigation

On LongMemEval-V2 Locked-302, the frontier reader `gpt-6.2-sol` answered **262/302 questions correctly (86.8%)** through raw archive navigation. Retrieval scored 55.6% and prose memory scored 49.3%. Neither memory condition improved on navigation for this reader.

Raw navigation with `Qwen3-4B` reached 21.2%. On answerable held-out questions, `MemCompile` increased accuracy from 37.6% for `RAG+CoT` to **50.0%**, a difference of +12.4 percentage points (pp), with a 95% confidence interval of [4.8, 20.0] pp. The deterministic-only store reached 49.0%. Prompt use was 5,269 tokens for `MemCompile` and 11,930 for `RAG+CoT`.

Under the separate official LongMemEval-V2 protocol, a 9B thinking reader scored 45.5% with one-call `MemCompile` on 451 questions. Multi-step navigating agents scored 58.6%–74.9% in published comparisons and 84.3%–88.7% under equal-controller evaluation.

The held-out-331 comparison of multi-step V9 with official AgentRunbook-C remained unresolved. V9 answered 286 questions correctly against 276 on Small (p = 0.099) and 279 against 268 on Medium (p = 0.135). These results do not establish superiority for V9.

### Equal-budget attribution

XBench v3 used `Qwen3.5-9B`, 107 questions evaluated with three seeds, and a strict 4,096-token ceiling per call. Blind grading used `claude-opus-5-5` and Instrument v2.1.

| Single-call condition | Correct | Accuracy | Tokens |
| --- | ---: | ---: | ---: |
| `Dense_OneShot` | 100/321 | 31.15% | 3,489 |
| `A2_OneShot` | 196/321 | 61.06% | 3,495 |
| `ExactOracle` | 272/321 | 84.74% | 892 |

Adding `Qwen3-Reranker-0.6B` and whole-turn packing produced a **29.91 pp improvement in a single call**. The two changes were evaluated together. The oracle condition had privileged access to evidence.

`MemOS_Stage2` failed all three preregistered superiority gates against the strongest matched-frontend control at each total budget.

| Budget | `MemOS_Stage2` | Control | Control accuracy | Paired Δ | 95% lower bound | Gate |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 8K | 62.31% | `A2_OneShot` | 61.06% | +1.25 pp | −2.36 pp | Fail |
| 12K | 69.16% | `Chunked_MapReduce_A2_12K` | 63.86% | +5.30 pp | −1.49 pp | Fail |
| 16K | 66.04% | `Chunked_MapReduce_A2_16K` | 66.67% | −0.62 pp | −5.71 pp | Fail |

At 8K, the standard deviation was 3.54 pp, above the 3.0 pp threshold. At 12K, the paired 95% confidence interval was [−2.87, +13.12] pp. Increasing the budget from 12K to 16K reduced accuracy by 3.12 pp. The positive point estimates at 8K and 12K do not establish a reliable gain from multi-step reading.

### Write-time memory

Five audited approaches exposed different limitations.

1. **Consolidated prose and clues.** `VIS-1` gained 0.3 pp, `V12` lost 9.3 pp, and `ELICIT-3` lost 8.0 pp in binary accuracy and 0.037 F1. Raw passage count declined from 33 to 17, and `subtree` uptake declined from 0.80 to 0.33.
2. **Cross-thread relation links.** `L0` oracle pointers gained 0.0 pp. `L1` oracle pointers with text gained 13.2 pp. The six pooled question-blind frontier cells lost 1.1 pp. `AW1` missed 76% of gold pairs.
3. **Prompted materialized views, Track 2A.** On LoCoMo `heldout200`, 199 items were evaluated. Accuracy reached 70.35% using 11.62% of FullContext online tokens. Standalone non-inferiority against FullContext (69.85%) passed. Primary superiority against `Dense_OneShot` (66.83%) and `IRCoT` (67.34%) failed.
4. **Trained logistic write-edge linker, Track 2B.** OneShot accuracy fell from 23.36% to 15.89% (−7.48 pp). Exact-turn eviction from the 2.2K packet accounted for 8 of 12 losses. MapReduce recall increased by 12.15 pp at an additional 2,483 tokens. The accuracy difference was +2.80 pp (p = 0.629).
5. **DOM-cleaned hybrid index, Track 3.** The system answered 10/48 questions correctly (20.83%) and failed both superiority gates.

The records distinguish evidence displacement, missed links, and additional retrieval cost from answer accuracy. The findings are specific to the tested representations and budgets. In particular, a successful standalone non-inferiority comparison does not establish superiority over competing retrieval methods.

### Structural validity and construction yield

Independent double-blind review of XBench-L v2 unanimously classified **54/55 items** as `conjunction_only`. These items combined independent lookups. Reviewer defect rates ranged from 21.8% to 27.3%, with κ = 0.76. A 9B reader passed 51/51 gold trials on 17 defective items. High gold-conditioned scores can therefore conceal defects in the evaluation keys.

The 30-item independent review of original XBench v3 yielded the following structure counts.

| Classification | Items |
| --- | ---: |
| Conjunction | 17 |
| Comparison | 12 |
| Bridge | 0 |
| Other | 1 |

For 21/30 questions, evidence was directly retrievable from the stem. No item was classified as non-retrievable. These observations support interpreting the evaluated task as multi-evidence retrieval. They provide little evidence for claims about genuine bridge reasoning.

Stricter cross-thread relation and anti-leakage requirements produced a low construction yield. XBench-L v3 used 4,597 paid calls costing $296.80 across 40 environments and 380 pairs to certify two questions. The v4 Track B pilot certified one of 15 candidates across two environments before it was paused.

The certified samples are too small to support stable comparative estimates. The construction funnels and review records are included to make this limitation inspectable.

### Mem0 OSS preflight

The official LongMemEval-S preflight estimated at least approximately 945.7 million fixed prompt tokens for a single ingestion pass over 124,333 turn pairs with a 7,606-token prompt. The gateway returned HTTP 404 for the deprecated `gpt-5` endpoint. The run stopped at 0/500 questions.

The preflight records document the projected cost and execution failure. They contain no completed Mem0 accuracy evaluation.

### Library development and timing

The [v0.2.0.dev0 library](https://github.com/rancheng/memcompile/tree/main/src/memcompile) stores conversation turns verbatim in SQLite and compiles bounded contexts. Its development measurement used 107 former XBench v3 questions, three seeds, `Qwen3.5-9B`, CUDA bfloat16, and a reranking shortlist of 96.

The library achieved 200/321 (62.31%) against the recorded `A2_OneShot` result of 196/321 (61.06%). The paired difference was +1.25 pp, with a 95% confidence interval of [−6.11, +8.92] pp. This is a separate development measurement from the Stage 2 comparison.

| Measurement on a 103,508-token history | CUDA, RTX 3090 | CPU, 8 threads |
| --- | ---: | ---: |
| Cold build | 16.2–26.5 s | 1,113.6 s |
| Warm retrieval median, 107 indexed queries | 1.73 s | 134.72 s |
| `ask` median | 8.55 s | — |
| Reranking share of indexed time | 89.1% | 99.1% |

The CUDA configuration used approximately 1.8 GB of VRAM. Reranking remains a substantial deployment bottleneck, particularly on CPU.

## Intended use and limitations

The records support reproducibility studies, paired result analysis, retrieval diagnostics, audit of benchmark questions, and research on licensed-source benchmark construction.

- **Evaluation populations differ.** The full, locked, answerable, official, development, and pilot populations have distinct denominators. Results should retain those distinctions.
- **Repeated trials share questions.** The 321 XBench observations come from 107 questions and three seeds. Treating all observations as independently sampled questions would misrepresent the design.
- **Some inputs cannot be redistributed.** The public summaries and hashes permit result-level inspection, while complete regeneration of historical XBench experiments requires access to the excluded inputs and original execution conditions.
- **Question quality varies.** XBench-L v2 contains documented defects. Its review records are part of the release so that those defects can be studied explicitly.
- **Construction yield is limited.** The v3 and v4 pilot records do not provide a sufficiently large certified bridge benchmark for reliable model ranking.
- **Model availability changes.** Historical API configurations may no longer be executable. The Mem0 preflight records one such failure.
- **Online token use is only one cost measure.** Comparisons of online reading cost should be interpreted alongside ingestion, indexing, write-time processing, and reranking costs where available.

## Licensing and takedown

### Evaluation records and annotations

Our own evaluation records, audit JSONs, split manifests, and benchmark question and review annotations are released under the **MIT License**. This grant covers our contributions. Third-party source excerpts retain their original licenses.

### Licensed forum excerpts

The XBench-L v1 corpus contains 2,852 documents from Stack Exchange and licensed Discourse forums. It comprises 35,720 turns across 60 environments.

| Source | Documents | Recorded license information |
| --- | ---: | --- |
| Stack Exchange | 1,748 | CC BY-SA 4.0 |
| Licensed Discourse forums | 1,104 | Per-document licenses across 35 hosts |

The reported Discourse license breakdown includes the following categories.

| License | Documents |
| --- | ---: |
| CC BY-NC-SA 3.0 | 756 |
| CC BY-SA 4.0 | 128 |
| MIT OR Apache-2.0 | 128 |
| CC BY-NC-SA 4.0 | 75 |
| Swift license | 17 |

Together these five categories account for all 1,104 Discourse documents (combined with 1,748 CC BY-SA 4.0 Stack Exchange documents for 2,852 documents total).

Each forum excerpt in `xbench_l_dev/*/corpus.jsonl` remains under its original public license. Document metadata preserves the following fields.

| Field | Meaning |
| --- | --- |
| `meta.docs[*].url` | Original source URL. |
| `meta.docs[*].license` | Applicable source license. |
| `meta.docs[*].changes` | Explicit notice of modifications to the source material. |

The predominant licenses are CC BY-SA 4.0 and CC BY-NC-SA 3.0/4.0. Retain the applicable attribution and modification notices and observe the original share-alike and other license conditions. **Non-commercial research use applies wherever CC BY-NC-SA content is included.** The dataset-wide `license: other` designation reflects these mixed terms. It does not grant a uniform license over the underlying text.

### Privacy and removal requests

Speaker handles were replaced with stable pseudonyms such as `User001`, and mentions were replaced with `[mention]`. The private mapping file `private/DO_NOT_RELEASE_authors.jsonl` is strictly excluded from the public release.

Pseudonymization does not guarantee anonymity. Verbatim excerpts may contain identifying details and may still constitute personal data under the GDPR. Original source URLs may also permit identification.

For a correction or prompt removal request, contact [ran.cheng2@mail.mcgill.ca](mailto:ran.cheng2@mail.mcgill.ca) or use the [Hugging Face Community tab](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/discussions). Please identify the relevant source URL or dataset record where possible. Email is preferable for requests containing personal information.

## Citation

If you use these records, please cite the accompanying paper and identify the dataset revision, evaluation protocol, and split used in your analysis.

> Ran Cheng and Yang Jin. *When Does Agent Memory Help? Lossless Compilation, Equal-Budget Attribution, and Empirical Limits of Write-Time Memory.* [Paper](https://github.com/rancheng/memcompile/blob/main/paper/main.pdf).

[Machine-readable citation metadata](https://github.com/rancheng/memcompile/blob/main/CITATION.cff) · [Code repository](https://github.com/rancheng/memcompile) · [Dataset repository](https://huggingface.co/datasets/rancheng222/memcompile-eval-data)
