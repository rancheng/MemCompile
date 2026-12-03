# LongMemEval-V2 Locked-302 Reproducibility Suite

This directory packages the exact frozen analysis outputs, pre-registration manifest, deterministic split IDs, and SHA-256 code checksums backing *"When Does Agent Memory Help? Lossless Write-Time Compilation and an Empirical Capacity--Memory Crossover"* (Ran Cheng & Yang Jin, 2026).

## Instant Offline Verification
Reproduce every headline table in the paper and assert exact counts (`105/210 DET`, `154/302 ALL` for `v6_full_1call`; `104/210 DET`, `158/302 ALL` for `v6_full_verify`; `262/302` for frontier `raw_agent_no_memory`; `5/5` vs `2/5` vs `0/5` for the $2\times 2$ verifier prose replay):

```bash
python benchmarks/longmemeval_v2/tables.py --all --check
```

## Included Artifacts
- `FINAL_LOCKED_302_ANALYSIS.json`: Paired McNemar evaluation on `Qwen/Qwen3-4B-Instruct-2507` across all 7 regimes (`n=302` Locked, `n=210` zero-judge `DET`).
- `FINAL_422_ANALYSIS.json`: Frozen frontier (`gpt-6.2-sol`, 4,220 runs) evaluation across 10 regimes.
- `verifier_2x2_replay.json`: $2\times 2$ causal replay proving verifier prose toxicity.
- `PREREGISTRATION_V6.json`: Pre-registered hypotheses, endpoints, and split SHA-256 hashes.
- `FROZEN_CODE_{V21,V5,V6}.sha256`: Cryptographic hashes of the 15 frozen evaluation files.
- `splits/`: Exact deterministic `Dev-60` and `Locked-302` question-ID manifests.
