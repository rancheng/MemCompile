# memcompile

**When Does Agent Memory Help? Lossless Compilation, Equal-Budget Attribution, and Empirical Limits of Write-Time Memory**

[Ran Cheng](mailto:ran.cheng2@mail.mcgill.ca) · McGill University  
[Yang Jin](mailto:y-jin2009@nlaw.northwestern.edu) · Northwestern University

[Paper (PDF)](paper/main.pdf) · [LaTeX source](paper/) · [Evaluation data and audit manifests](https://huggingface.co/datasets/rancheng222/memcompile-eval-data) · [Citation](CITATION.cff)

`memcompile` is a small Python library for storing conversation histories verbatim and compiling query-specific evidence into a bounded reader context. This repository also contains the paper, experimental implementations, preregistrations, and reproducibility materials for a study of when external memory improves question answering over long histories.

The results depend substantially on reader capacity, the retrieval frontend, and the evaluation protocol. A frontier reader performed best by navigating the original archive. A smaller reader benefited from compiled evidence. Under matched inference budgets, much of the observed improvement came from reranking and whole-turn packing in a single call. Multi-step reading failed all three preregistered superiority gates, and five investigations of write-time memory exposed limitations in evidence selection, representation, or evaluation.

## Release status

The `main` branch contains **v0.2.0.dev0**, the updated paper, and the reproducibility suites. The earlier v0.1.0 implementation is preserved on [archive/v0.1.0](https://github.com/rancheng/memcompile/tree/archive/v0.1.0).

The development library and the experimental systems in the paper have distinct evaluation records. In particular, the library's development measurement is separate from the preregistered comparison of multi-step reading against matched controls.

## Installation

Python 3.10 or later and SQLite with FTS5 support are required. From a checkout of this repository, install the lexical tier with

```bash
python -m pip install -e .
```

The lexical tier uses the Python standard library and SQLite, with no mandatory third-party Python dependencies.

For local embedding and reranking, install the optional dependencies with

```bash
python -m pip install -e '.[local]'
```

The `local` extra adds PyTorch, Transformers, Tokenizers, Safetensors, NumPy, and Jinja2. The local retrieval configuration uses `Qwen3-Embedding-0.6B` and `Qwen3-Reranker-0.6B`, with a default reranking shortlist of 96 candidates. Model execution has substantial hardware and latency costs, particularly on CPU.

## Using the library

```python
from memcompile import Memory

mem = Memory('history.sqlite')

mem.add(
    'The project review has moved to Thursday at 14:00.',
    thread='project',
    role='user',
    metadata={'source': 'meeting-notes'},
)

query = 'When is the project review?'
context = mem.context(query, budget_tokens=3328)
print(context)
```

The three primary operations on `Memory(path)` are

| Operation | Purpose |
| --- | --- |
| `mem.add(text, *, thread=..., role=..., metadata=...)` | Persist a turn with its thread, role, and metadata. |
| `mem.context(query, budget_tokens=3328)` | Select and pack evidence under a strict token budget. |
| `mem.ask(query, reader=HTTPReader(...))` | Compile evidence and submit the question to a configured HTTP reader. |

The core implementation comprises 1,346 lines of Python under [`src/memcompile/`](src/memcompile/). A single SQLite file stores verbatim turns, the FTS5 BM25 index, float16 embeddings, and token caches.

**Lossless storage** means that the original turns remain available for subsequent retrieval. A bounded context necessarily selects a subset of the archive and may omit answer-bearing evidence. The compiler raises an error when a requested budget is impossible to satisfy instead of silently truncating the output. A valid token budget does not guarantee sufficient evidence or a correct answer.

## Development measurements

On 107 questions from the former XBench v3 development set, evaluated with three seeds and a `Qwen3.5-9B` reader, the v0.2.0.dev0 configuration used CUDA bfloat16 and a reranking shortlist of 96.

| System | Correct | Accuracy |
| --- | ---: | ---: |
| Recorded `A2_OneShot` | 196/321 | 61.06% |
| `memcompile` v0.2.0.dev0 | 200/321 | 62.31% |

The paired difference was +1.25 percentage points (pp), with a 95% confidence interval of [−6.11, +8.92] pp. This development comparison does not establish superiority over the recorded baseline.

### Retrieval and reader latency

Measurements used a 103,508-token history and 107 indexed queries.

| Measurement | CUDA, RTX 3090 | CPU, 8 threads |
| --- | ---: | ---: |
| Cold index build | 16.2–26.5 s | 1,113.6 s |
| Warm retrieval, median | 1.73 s | 134.72 s |
| `ask`, median | 8.55 s | — |
| Reranking share of indexed time | 89.1% | 99.1% |

The CUDA configuration used approximately 1.8 GB of VRAM. Reranking remains an open deployment bottleneck. In particular, the measured CPU configuration required more than two minutes per median warm retrieval. These measurements describe the tested history, hardware, and retrieval configuration. The `ask` measurement also includes reader execution.

Timing records are available in [memcompile_v02_timings](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main/memcompile_v02_timings). The original Hacker News text panels are excluded from the public release.

## Findings

### 1. Reader capacity changes the value of memory

The LongMemEval-V2 study contains 422 questions, including a locked evaluation set of 302. Results below retain the evaluation populations used in the paper.

| Reader | Method | Accuracy |
| --- | --- | ---: |
| `gpt-6.2-sol` | Raw archive navigation | **86.8% (262/302)** |
| `gpt-6.2-sol` | Retrieval | 55.6% |
| `gpt-6.2-sol` | Prose memory | 49.3% |
| `Qwen3-4B` | Raw archive navigation | 21.2% |
| `Qwen3-4B` | `RAG+CoT`, answerable held-out | 37.6% |
| `Qwen3-4B` | Deterministic-only store, answerable held-out | 49.0% |
| `Qwen3-4B` | `MemCompile`, answerable held-out | **50.0%** |

For the frontier reader, neither retrieval nor prose memory improved on raw navigation. For the 4B reader, `MemCompile` improved answerable held-out accuracy over `RAG+CoT` by 12.4 pp, with a 95% confidence interval of [4.8, 20.0] pp. It used 5,269 prompt tokens against 11,930 for `RAG+CoT`. The deterministic-only store already reached 49.0%.

The **official LongMemEval-V2 protocol** gives a separate comparison. With a 9B thinking reader and 451 questions, one-call `MemCompile` scored 45.5%. Multi-step navigating agents scored 58.6%–74.9% in published results and 84.3%–88.7% under the equal-controller comparison.

On the held-out 331 questions, the comparison between multi-step V9 and the official AgentRunbook-C remained unresolved.

| Archive size | V9 correct | AgentRunbook-C correct | p-value |
| --- | ---: | ---: | ---: |
| Small | 286 | 276 | 0.099 |
| Medium | 279 | 268 | 0.135 |

The locked and official protocols differ in population and execution conditions. Their scores should be interpreted within each protocol.

### 2. Equal-budget attribution

The XBench v3 experiment used `Qwen3.5-9B`, 107 questions, three seeds, and a strict 4,096-token ceiling per call. Grading used blind `claude-opus-5-5` evaluation under Instrument v2.1. The 321 observations comprise repeated evaluations of 107 questions.

| Method | Correct | Accuracy | Tokens |
| --- | ---: | ---: | ---: |
| `Dense_OneShot` | 100/321 | 31.15% | 3,489 |
| `A2_OneShot` | 196/321 | 61.06% | 3,495 |
| `ExactOracle` | 272/321 | 84.74% | 892 |

Adding `Qwen3-Reranker-0.6B` and whole-turn packing to the embedding frontend improved accuracy by **29.91 pp in a single call**, at nearly identical token use. This comparison measures the combined frontend change. It does not isolate the individual contribution of reranking from packing. `ExactOracle` is an oracle reference with privileged evidence access.

We then compared `MemOS_Stage2` with the strongest matched-frontend control at each total budget. The per-call ceiling remained 4,096 tokens.

| Total budget | `MemOS_Stage2` | Matched control | Control accuracy | Paired Δ | 95% lower bound | Gate |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 8K | 62.31% | `A2_OneShot` | 61.06% | +1.25 pp | −2.36 pp | Fail |
| 12K | 69.16% | `Chunked_MapReduce_A2_12K` | 63.86% | +5.30 pp | −1.49 pp | Fail |
| 16K | 66.04% | `Chunked_MapReduce_A2_16K` | 66.67% | −0.62 pp | −5.71 pp | Fail |

**Multi-step reading failed all three preregistered superiority gates.** At 8K, the observed standard deviation of 3.54 pp also exceeded the 3.0 pp threshold. At 12K, the paired 95% confidence interval was [−2.87, +13.12] pp. Increasing the budget from 12K to 16K reduced `MemOS_Stage2` accuracy by 3.12 pp.

The results leave uncertainty about the size of a possible multi-step benefit. They do not establish a reliable advantage over the matched controls.

### 3. Five investigations of write-time memory

The write-time experiments tested several ways of converting an archive into reusable representations. Their evaluation populations and controls differ.

| Approach | Audited result |
| --- | --- |
| Consolidated prose and clues | `VIS-1` gained 0.3 pp. `V12` lost 9.3 pp. `ELICIT-3` lost 8.0 pp in binary accuracy and 0.037 F1. The number of raw passages fell from 33 to 17, and `subtree` uptake fell from 0.80 to 0.33. |
| Cross-thread relation links | `L0` oracle pointers gained 0.0 pp. `L1` oracle pointers with text gained 13.2 pp. Six pooled question-blind frontier cells lost 1.1 pp. `AW1` missed 76% of gold pairs. |
| Prompted materialized views, Track 2A | On LoCoMo `heldout200` (199 evaluated), accuracy was 70.35% at 11.62% of FullContext online tokens. The standalone non-inferiority comparison against FullContext (69.85%) passed. The primary superiority comparisons against `Dense_OneShot` (66.83%) and `IRCoT` (67.34%) failed. |
| Trained logistic write-edge linker, Track 2B | OneShot accuracy fell from 23.36% to 15.89% (−7.48 pp). Exact-turn eviction from the 2.2K packet accounted for 8 of 12 losses. MapReduce recall rose by 12.15 pp at an additional 2,483 tokens. Accuracy rose by 2.80 pp (p = 0.629). |
| DOM-cleaned hybrid index, Track 3 | Accuracy was 20.83% (10/48). Both superiority gates failed. |

These studies identify several ways in which a write-time representation can fail. Derived material can displace decisive raw evidence, predicted links can miss the relevant pair, and improved recall can consume additional tokens without producing a reliable accuracy gain. The oracle and non-inferiority results also identify narrower settings in which a representation may be useful. The experiments do not establish that all write-time memory is ineffective.

### 4. Multi-evidence retrieval and evaluation fragility

Independent double-blind review of XBench-L v2 found that **54 of 55 questions** were unanimously classified as `conjunction_only`. The questions required independent lookups whose answers could be combined directly. Reviewer defect rates were 21.8%–27.3%, with κ = 0.76. A 9B reader nevertheless passed all 51 gold trials on 17 defective items. High gold-conditioned accuracy can conceal defective answer keys.

A separate blind audit of 30 original XBench v3 questions found 17 conjunctions, 12 comparisons, zero bridges, and one other item. Evidence was directly retrievable from the question stem for 21 of 30 items. None of the 30 was classified as non-retrievable. We therefore interpret these experiments primarily as tests of **multi-evidence retrieval**. They provide limited evidence about reasoning that requires an intermediate discovery to locate subsequent evidence.

Enforcing cross-thread relations and anti-leakage criteria sharply reduced construction yield on natural forums.

| Construction run | Scope | Certified questions |
| --- | --- | ---: |
| XBench-L v3 | 40 environments, 380 pairs, 4,597 paid calls, $296.80 | 2 |
| XBench-L v4 Track B bridge pilot | 2 environments, 15 candidates before pause | 1 |

The released XBench-L versions are development and audit artifacts. The small number of certified bridge questions precludes a stable estimate of bridge-task performance.

### 5. Mem0 OSS preflight

The official LongMemEval-S preflight for Mem0 OSS identified a fixed prompt cost of at least approximately 945.7 million tokens for one ingestion pass over 124,333 turn pairs with a 7,606-token prompt. The gateway returned HTTP 404 for the deprecated `gpt-5` endpoint. Evaluation stopped at 0/500 questions.

The release contains the preflight measurements and failure records. No Mem0 accuracy estimate was obtained.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/memcompile/`](src/memcompile/) | v0.2.0.dev0 core library. |
| [`tests/`](tests/) and [`tools/`](tools/) | Unit, contract, device, cache, and protocol tests and supporting tools. Raw Hacker News development texts are excluded. |
| [`paper/`](paper/) | `main.tex`, `sections/*.tex`, `figures/`, `references.bib`, compiled [`main.pdf`](paper/main.pdf), and [`arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz). |
| [`benchmarks/longmemeval_v2/`](benchmarks/longmemeval_v2/) | Locked-302 and official-protocol reproducibility code, splits, and per-item results. |
| [`benchmarks/december_audits/`](benchmarks/december_audits/) | Audited JSON summaries, SHA-256 manifests, and reports for XBench v3 Stages 0–2, write-time Tracks 2A, 2B, and 3, and the Mem0 B3 preflight. |
| [`xbench_l/`](xbench_l/) | Licensed-source XBench-L v1–v4 construction, audit, and evaluation pipelines. |
| [`huggingface/`](huggingface/) | Dataset card mirror and Space demonstration files. |

## Reproducibility and scope of the release

The companion [Hugging Face dataset](https://huggingface.co/datasets/rancheng222/memcompile-eval-data) contains the analysis records, split manifests, per-item measurements, licensed development corpora, independent reviews, timing records, and checksums.

| Research question | Code and reports | Companion records |
| --- | --- | --- |
| Reader capacity and archive navigation | [LongMemEval-V2](benchmarks/longmemeval_v2/) | [Analyses, splits, and per-item results](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main/longmemeval_v2) |
| Equal-budget attribution and write-time memory | [December audits](benchmarks/december_audits/) | [Summaries and audit manifests](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main/xbench_v3_audits) |
| Question construction and structural validity | [XBench-L pipelines](xbench_l/) | [Licensed development data and reviews](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main/xbench_l_dev) |
| Library fit, restart, and timing | [Core library](src/memcompile/) and [tools](tools/) | [Timing and hash records](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/tree/main/memcompile_v02_timings) |

For a result-level audit, begin with the relevant preregistration, frozen-code manifest, split definition, and analysis record. Retain the original evaluation denominator, control, and budget when recomputing a comparison. The dataset's top-level `SHA256SUMS` supports file-integrity verification.

The public artifacts support inspection of the reported analyses. End-to-end regeneration depends on source-data rights, model availability, and the original execution conditions. Raw Hacker News, Lobsters, and other unlicensed forum texts are excluded. Some historical API endpoints are no longer available. A hash or summary cannot reconstruct an excluded input.

## Data licensing, privacy, and removal requests

Our evaluation records, audit JSONs, split manifests, and benchmark question and review annotations in the companion dataset are released under the MIT License. Forum excerpts in `xbench_l_dev/*/corpus.jsonl` retain their original per-document licenses, recorded in `meta.docs[*].license`, with source URLs and explicit modification notices. Non-commercial research use applies wherever CC BY-NC-SA content is included. The MIT grant for our records does not extend to third-party excerpts.

Speaker handles were replaced with stable pseudonyms. Verbatim excerpts may still contain personal data under the GDPR. The private author mapping is excluded. For prompt removal requests, contact [Ran Cheng](mailto:ran.cheng2@mail.mcgill.ca) or use the [dataset Community tab](https://huggingface.co/datasets/rancheng222/memcompile-eval-data/discussions). The [dataset card](https://huggingface.co/datasets/rancheng222/memcompile-eval-data) gives the source inventory and license boundaries.

## Citation

If you use the library, experimental results, or evaluation materials, please cite the accompanying paper and identify the release and protocol used.

> Ran Cheng and Yang Jin. *When Does Agent Memory Help? Lossless Compilation, Equal-Budget Attribution, and Empirical Limits of Write-Time Memory.* [Paper](https://github.com/rancheng/memcompile/blob/main/paper/main.pdf).

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).
