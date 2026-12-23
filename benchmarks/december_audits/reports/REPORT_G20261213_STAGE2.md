# G-2026-12-13 / G2.1–G2.3 · Formal Stage 2

**FAIL → 触发停止条件 S2**

[D1](PREREGISTRATION_G20261213_STAGE2.md) `73c5f02492f6262d23b1b13567ea24f7675b05bc` · GOALS v1.1 · Instrument v2.1

Qwen/Qwen3.5-9B on XBench v3 TEST, 107 questions in 19 environments, seeds 101/202/303. This split was used during earlier stages. These comparisons apply only to the frozen reader, methods and caps below. LME-V2 final remains untouched.

## Primary comparisons

| Gate | Cap | Strongest control | MemOS minus control (pp) | 95% CI | One-sided 95% LB | Failed checks | Result |
|---|---:|---|---:|---:|---:|---|---|
| G2.1 | 8000 | A2_OneShot | +1.246106 | [-2.985075, +6.439394] | -2.357051 | margin, positive_lb, G0_1 | **FAIL** |
| G2.2 | 12000 | Chunked_MapReduce_A2_12K | +5.295950 | [-2.867814, +13.115168] | -1.488317 | positive_lb | **FAIL** |
| G2.3 | 16000 | Chunked_MapReduce_A2_16K | -0.623053 | [-6.734007, +5.448718] | -5.705706 | margin, positive_lb | **FAIL** |

S2 applies. Stop before Stages 3 and 4 and withdraw superiority claims. The prescribed fallback is “与最强基线持平、峰值窗口小 N 倍”. A failed superiority gate does not establish equivalence. The shared 4,096-token reservation ceiling supplies no evidence of a smaller window. See measured peaks below.

The winner is fixed by pooled count, breaking ties by the smallest lower bound. PASS requires a gain ≥5 pp, LB >0, MemOS sample SD ≤3 pp, both truncation rates ≤2%, its maximum within cap, reserved peak ≤4,096 and mean spend ≤105% of pooled multi-step controls. Decisions use unrounded values. Bounds are per comparison, without family-wise correction.

![Realized online cost and accuracy](FIG_G20261213_STAGE2_COST_ACCURACY.svg) · [PNG](FIG_G20261213_STAGE2_COST_ACCURACY.png)

## Accuracy and usage

| Arm | Correct /321 | % | Correct per seed /107 | SD pp | Mean | p95 | Max | Peak actual / reserved | Final length /321 | All length / calls |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Dense_OneShot | 100 | 31.1526 | 35/34/31 | 1.945482 | 3489.236760 | 3657 | 3827 | 3827 / 4096 | 0 | 0/321 |
| A2_OneShot | 196 | 61.0592 | 68/64/64 | 2.158319 | 3495.249221 | 3643 | 3834 | 3834 / 4096 | 0 | 0/321 |
| Repaired_IRCoT_A2_8K | 189 | 58.8785 | 67/64/58 | 4.282781 | 6884.096573 | 7041 | 7276 | 3868 / 4096 | 0 | 0/642 |
| Chunked_MapReduce_A2_8K | 186 | 57.9439 | 66/59/61 | 3.369674 | 6897.965732 | 7039 | 7238 | 3764 / 4096 | 0 | 0/642 |
| MemOS_Stage2_8K | 200 | 62.3053 | 64/71/65 | 3.538261 | 6777.959502 | 7389 | 7741 | 3904 / 4095 | 0 | 0/4902 |
| Repaired_IRCoT_A2_12K | 193 | 60.1246 | 72/62/59 | 6.361551 | 10937.084112 | 11223 | 11380 | 3780 / 4096 | 0 | 1/1263 |
| Chunked_MapReduce_A2_12K | 205 | 63.8629 | 65/70/70 | 2.697898 | 11072.825545 | 11268 | 11461 | 3841 / 4096 | 0 | 2/1284 |
| MemOS_Stage2_12K | 222 | 69.1589 | 76/73/73 | 1.618739 | 11088.532710 | 11420 | 11621 | 3890 / 4096 | 0 | 0/9765 |
| Repaired_IRCoT_A2_16K | 191 | 59.5016 | 66/64/61 | 2.351973 | 14620.538941 | 15235 | 15600 | 3793 / 4096 | 0 | 1/1548 |
| Chunked_MapReduce_A2_16K | 214 | 66.6667 | 73/69/72 | 1.945482 | 15053.052960 | 15244 | 15395 | 3791 / 4096 | 0 | 0/1605 |
| MemOS_Stage2_16K | 212 | 66.0436 | 69/72/71 | 1.427594 | 15137.274143 | 15442 | 15583 | 3828 / 4096 | 0 | 0/14646 |
| V2_ExactOracle_768 | 272 | 84.7352 | 92/90/90 | 1.079159 | 892.056075 | 1612 | 1839 | 1839 / 2325 | 0 | 0/321 |

Each seed pays every prompt and completion, including split or discarded scores. Retrieval and external grading are outside online reader usage. The Oracle is the SHA-256 verified Stage 0 reference. Its gold evidence is unavailable to the fresh methods.

| Tier | MemOS | IRCoT | Map-Reduce | Pooled controls | MemOS / pooled |
|---:|---:|---:|---:|---:|---:|
| 8000 | 6777.959502 | 6884.096573 | 6897.965732 | 6891.031153 | 98.3591% |
| 12000 | 11088.532710 | 10937.084112 | 11072.825545 | 11004.954829 | 100.7595% |
| 16000 | 15137.274143 | 14620.538941 | 15053.052960 | 14836.795950 | 102.0252% |

## Final literal delivery

Each hop counts at least one full gold turn from the corresponding thread in benchmark order. Notes, score hints and fragments earn no credit. The first four columns count rows out of 321. Recall pools support occurrences.

| Arm | Hop 1 | Hop 2 | Both threads | Complete | Supports /1,218 | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Dense_OneShot | 207 | 213 | 126 | 63 | 630 | 51.7241% |
| A2_OneShot | 291 | 282 | 261 | 162 | 861 | 70.6897% |
| Repaired_IRCoT_A2_8K | 286 | 284 | 256 | 165 | 858 | 70.4433% |
| Chunked_MapReduce_A2_8K | 291 | 279 | 258 | 162 | 852 | 69.9507% |
| MemOS_Stage2_8K | 288 | 285 | 261 | 165 | 867 | 71.1823% |
| Repaired_IRCoT_A2_12K | 287 | 284 | 257 | 165 | 861 | 70.6897% |
| Chunked_MapReduce_A2_12K | 288 | 280 | 256 | 159 | 837 | 68.7192% |
| MemOS_Stage2_12K | 300 | 294 | 279 | 177 | 927 | 76.1084% |
| Repaired_IRCoT_A2_16K | 287 | 283 | 257 | 168 | 858 | 70.4433% |
| Chunked_MapReduce_A2_16K | 281 | 279 | 249 | 158 | 830 | 68.1445% |
| MemOS_Stage2_16K | 306 | 294 | 282 | 174 | 933 | 76.6010% |
| V2_ExactOracle_768 | 321 | 321 | 321 | 321 | 1218 | 100.0000% |

## Union across literal calls

Each hop counts at least one full gold turn from the corresponding thread in benchmark order. Notes, score hints and fragments earn no credit. The first four columns count rows out of 321. Recall pools support occurrences.

| Arm | Hop 1 | Hop 2 | Both threads | Complete | Supports /1,218 | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Dense_OneShot | 207 | 213 | 126 | 63 | 630 | 51.7241% |
| A2_OneShot | 291 | 282 | 261 | 162 | 861 | 70.6897% |
| Repaired_IRCoT_A2_8K | 296 | 286 | 268 | 171 | 888 | 72.9064% |
| Chunked_MapReduce_A2_8K | 291 | 282 | 261 | 162 | 861 | 70.6897% |
| MemOS_Stage2_8K | 288 | 285 | 261 | 165 | 867 | 71.1823% |
| Repaired_IRCoT_A2_12K | 298 | 288 | 272 | 174 | 897 | 73.6453% |
| Chunked_MapReduce_A2_12K | 309 | 300 | 294 | 193 | 965 | 79.2282% |
| MemOS_Stage2_12K | 300 | 294 | 279 | 177 | 927 | 76.1084% |
| Repaired_IRCoT_A2_16K | 298 | 288 | 271 | 177 | 897 | 73.6453% |
| Chunked_MapReduce_A2_16K | 312 | 306 | 303 | 237 | 1047 | 85.9606% |
| MemOS_Stage2_16K | 306 | 294 | 282 | 174 | 933 | 76.6010% |
| V2_ExactOracle_768 | 321 | 321 | 321 | 321 | 1218 | 100.0000% |

## Paired differences in percentage points

10,000 draws of 19 whole environments with replacement using NumPy default_rng(20261213). Every draw keeps arms, questions and seeds paired and uses pooled correct and row counts. Intervals use percentiles 2.5 and 97.5. The lower bound uses percentile 5. Reselecting the strongest control within each draw is a sensitivity analysis only.

| Cap | MemOS minus | Δ | 95% CI | One-sided 95% LB |
|---:|---|---:|---:|---:|
| 8000 | Dense_OneShot | +31.152648 | [+20.921812, +41.905253] | +22.493062 |
| 8000 | A2_OneShot | +1.246106 | [-2.985075, +6.439394] | -2.357051 |
| 8000 | Repaired_IRCoT_A2_8K | +3.426791 | [-1.869159, +8.943278] | -0.980392 |
| 8000 | Chunked_MapReduce_A2_8K | +4.361371 | [-1.437094, +9.756760] | -0.555556 |
| 8000 | Reselected | +1.246106 | [-3.333333, +5.505861] | -2.721088 |
| 12000 | Dense_OneShot | +38.006231 | [+27.946128, +49.081437] | +29.544975 |
| 12000 | A2_OneShot | +8.099688 | [+2.564103, +13.919789] | +3.459119 |
| 12000 | Repaired_IRCoT_A2_12K | +9.034268 | [+3.525641, +15.808713] | +4.379439 |
| 12000 | Chunked_MapReduce_A2_12K | +5.295950 | [-2.867814, +13.115168] | -1.488317 |
| 12000 | Reselected | +5.295950 | [-2.867814, +11.228166] | -1.488317 |
| 16000 | Dense_OneShot | +34.890966 | [+25.000000, +45.565749] | +26.566220 |
| 16000 | A2_OneShot | +4.984424 | [+0.000000, +10.784314] | +0.653595 |
| 16000 | Repaired_IRCoT_A2_16K | +6.542056 | [+0.641026, +13.475377] | +1.602564 |
| 16000 | Chunked_MapReduce_A2_16K | -0.623053 | [-6.734007, +5.448718] | -5.705706 |
| 16000 | Reselected | -0.623053 | [-6.734007, +5.397232] | -5.705706 |

## D5 provenance

3,531 fresh trajectories consumed 18,039 physical reader calls (28,875,543 tokens). The blind claude-opus-5-5 ping took 1 attempt(s). 3,531 verdicts came from 442 batches, 455 attempts and 13 rejections.

Raw requests, responses, trajectories and judge attempts are under `outputs/xbench_v2_1/stage2_formal/`. The [audit](../instruments/xbench_v2_1/results/stage2_audit.json) records file hashes, batch digests and physical usage. The [summary](../instruments/xbench_v2_1/results/stage2_summary.json) contains charged counts and full-precision estimates. Reproduce offline with the D1 environment and `python -m scripts.audit_stage2_test` followed by `python -m scripts.report_stage2_test`.
