---
license: mit
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
tags:
  - agent-memory
  - longmemeval
  - retrieval
  - lossless-compilation
  - reproducibility
pretty_name: MemCompile LongMemEval-V2 Confirmatory Results & Splits
---

# MemCompile — LongMemEval-V2 Locked-302 Confirmatory Results & Frozen Manifests

Official reproducibility dataset accompanying *"When Does Agent Memory Help? Lossless Write-Time Compilation and an Empirical Capacity--Memory Crossover"* by **Ran Cheng** (McGill University) and **Yang Jin** (Northwestern University).

## Contents
- `FINAL_422_ANALYSIS.json`: Frozen frontier (`gpt-6.2-sol`, 4,220 runs) paired McNemar evaluation on `Locked-302` (`137` Enterprise + `165` Web).
- `FINAL_LOCKED_302_ANALYSIS.json`: Frozen open-weight (`Qwen/Qwen3-4B-Instruct-2507`) paired McNemar evaluation across 7 regimes (`raw_agent_v3_ctrl`, `v2_prose_recursive`, `hybrid_rerank_raw`, `hybrid_rerank_cot`, `v6_atomic_1call`, `v6_full_1call`, `v6_full_verify`).
- `verifier_2x2_replay.json`: $2\times 2$ controlled causal replay demonstrating verifier prose toxicity (`obs=1,chk=0: 5/5` vs `obs=1,chk=1: 2/5`).
- `PREREGISTRATION_V6.json`: Pre-registered split hash, primary endpoints, and frozen benchmark rules.
- `FROZEN_CODE_{V21,V5,V6}.sha256`: Cryptographic SHA-256 checksums for all 15 frozen benchmark modules.
- `splits/`: Exact deterministic `Dev-60` / `Locked-302` question-ID split manifests.

## Key Verified Headlines (`Locked-302`)
| Backbone | Best Memory / Baseline | Zero-Judge DET (`n=210`) | All (`n=302`) | Prompt Tokens |
| :--- | :--- | :---: | :---: | :---: |
| `gpt-6.2-sol` (Frontier) | `raw_agent_no_memory` | — | **86.8%** (262/302) | — |
| `gpt-6.2-sol` (Frontier) | `ram_recursive_no_verifier` | — | 86.1% (260/302) | — |
| `Qwen3-4B-Instruct-2507` | `hybrid_rerank_cot` (RAG) | 37.6% (79/210) | 42.7% (129/302) | 11,930 |
| `Qwen3-4B-Instruct-2507` | **`MemCompile 1-call`** | **50.0% (105/210)** | **51.0% (154/302)** | **5,269** |
| `Qwen3-4B-Instruct-2507` | **`MemCompile + Verify`** | 49.5% (104/210) | **52.3% (158/302)** | 10,151 |
