# G-2026-12-13 / G2.1–G2.3 · Final Claim

**2026-12-14 · CLOSED · Stage 2 FAIL → S2。** [目标与门限](GOALS.md) v1.1 的主张未获证实。三档均未通过最强对照检验。12K 的点估计为 +5.30 pp，超过 +5.0 pp 门限，但单侧 95% 下界为 **-1.49 pp**。

[阶段 2 预注册](PREREGISTRATION_G20261213_STAGE2.md) · [正式报告](REPORT_G20261213_STAGE2.md) · 成本与准确率图 [PNG](FIG_G20261213_STAGE2_COST_ACCURACY.png) / [SVG](FIG_G20261213_STAGE2_COST_ACCURACY.svg)

## 主门限失败与未证实的主张（D4、D6）

仪器 v2.1，`Qwen/Qwen3.5-9B`，单次调用含预留输出硬上限 4,096 token。XBench v3 TEST 每臂 107 题 × 3 个种子（101、202、303）= 321 行，外部 Opus（`claude-opus-5-5`，`:8032`）盲评。该划分在早期阶段已用于开发，结论仅限于此次冻结配置和划分。

| 门限 | 当档最强对照（准确率） | MemOS 减对照 | 双侧 95% CI（pp） | 单侧 95% 下界 | 未通过的条件 |
|---|---|---:|---:|---:|---|
| **G2.1 (8K) FAIL** | `A2_OneShot`（61.06%） | +1.25 pp | [-2.99, +6.44] | -2.36 pp ≤ 0 | 差值 < 5.0 pp，下界 ≤ 0，SD 3.54 pp > 3.0 pp |
| **G2.2 (12K) FAIL** | `Chunked_MapReduce_A2_12K`（63.86%） | **+5.30 pp** | [-2.87, +13.12] | **-1.49 pp ≤ 0** | 仅下界未过零 |
| **G2.3 (16K) FAIL** | `Chunked_MapReduce_A2_16K`（66.67%） | **-0.62 pp** | [-6.73, +5.45] | -5.71 pp ≤ 0 | 差值 < 5.0 pp，下界 ≤ 0 |

**S2 已触发。** 不主张优于同前端 `Chunked_MapReduce_A2`，也未证实统计等效或峰值窗口缩小 N 倍。所有阶段 2 臂共享 4,096 token 峰值上限。阶段 3、4 均未进入，未使用 LME-V2 官方 `final` 划分，公开基准与训练写入器的优势均未检验。

每档以四个对照中合计答对最多者为固定主对照。通过须同时满足差值 ≥ 5.0 pp、单侧下界 > 0、种子样本 SD ≤ 3.0 pp、最终与全部调用截断率各 ≤ 2% 及预算检查。按 19 个环境整群配对 bootstrap（种子 20261213，10,000 次），同一环境的题目、种子与各臂一起重采样。双侧区间取第 2.5、97.5 百分位，单侧下界取第 5 百分位。判定使用未舍入值，各比较单独计算，未校正多重比较。

## 最终主张（§6）仅限下列次要比较

| 主臂 | 准确率 | 平均在线 token | 种子样本 SD | 全部计费调用截断 | 相对多步对照合并均耗 |
|---|---:|---:|---:|---:|---:|
| `MemOS_Stage2_12K` | 222/321 = 69.16% | 11,089 | 1.62 pp | 0/9,765 | 100.76% |
| `MemOS_Stage2_16K` | 212/321 = 66.04% | 15,137 | 1.43 pp | 0/14,646 | 102.03% |
| `MemOS_Stage2_8K` | 200/321 = 62.31% | 6,778 | 3.54 pp | 0/4,902 | 98.36% |

8K、12K、16K 分别为每题每种子 8,000、12,000、16,000 token 总上限。在线计费包括全部 9B 输入与输出，含中间评分，不含检索、前端重排和外部裁判。三档均通过实耗检查（≤ 两个同档多步对照合并均耗的 105%）。单次对照只参加准确率比较，实际消耗更低。`Dense_OneShot` 仅用同一嵌入器，A2 对照共用嵌入与重排前端。精确 Oracle 为 272/321（84.74%），只作上限参照。

下列差值的单侧 95% 下界均大于零。区间为双侧 95% CI，单位为 pp。**16K 对 A2_OneShot 仅单侧下界为正，双侧区间包含零。** 8K 对 Dense 的差值不改变该档 SD 超限的判定。8K 对 `Repaired_IRCoT_A2_8K` 和 `Chunked_MapReduce_A2_8K` 的下界分别为 -0.98 和 -0.56 pp，均未过零。

| §6 主张（含 D4 划分） | 对照准确率 | 单侧 95% 下界 |
|---|---:|---:|
| 在〔Qwen/Qwen3.5-9B〕〔12K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`Dense_OneShot`〕+38.01 pp，区间〔+27.95, +49.08〕 | 31.15% | +29.54 pp |
| 在〔Qwen/Qwen3.5-9B〕〔12K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`A2_OneShot`〕+8.10 pp，区间〔+2.56, +13.92〕 | 61.06% | +3.46 pp |
| 在〔Qwen/Qwen3.5-9B〕〔12K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`Repaired_IRCoT_A2_12K`〕+9.03 pp，区间〔+3.53, +15.81〕 | 60.12% | +4.38 pp |
| 在〔Qwen/Qwen3.5-9B〕〔16K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`Dense_OneShot`〕+34.89 pp，区间〔+25.00, +45.57〕 | 31.15% | +26.57 pp |
| 在〔Qwen/Qwen3.5-9B〕〔16K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`A2_OneShot`〕+4.98 pp，区间〔0.00, +10.78〕 | 61.06% | +0.65 pp |
| 在〔Qwen/Qwen3.5-9B〕〔16K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`Repaired_IRCoT_A2_16K`〕+6.54 pp，区间〔+0.64, +13.48〕 | 59.50% | +1.60 pp |
| 在〔Qwen/Qwen3.5-9B〕〔8K 总预算，单次 ≤ 4,096 token〕〔XBench v3〕〔TEST〕下，领先〔`Dense_OneShot`〕+31.15 pp，区间〔+20.92, +41.91〕 | 31.15% | +22.49 pp |

## 逐阶段结论

| 阶段 | 门限 | 结果 | 决定依据 |
|---|---|---|---|
| Stage 0 v2.1 | G0.1、G0.2 | **PASS** | v2 两项 FAIL 后三臂重跑。样本 SD 1.08 / 1.62 / 2.47 pp，最终截断 0/963，全调用截断 0/2,582 |
| Stage 1 v1.1 It16 | G1.1、G1.2、G1.3 | **PASS** | 16K 主臂全齐 177/321（55.14%），支持轮次召回 930/1,218（76.35%），干扰下降 7.48 pp，准确率 202/321（62.93%） |
| Stage 1 v1.1 It16 自检 | G0.1、G0.2 | **PASS** | 主臂 / 干扰臂 SD 1.95 / 1.08 pp，最终及全调用均无截断。五项通过后进入阶段 2，阶段 1 比较仍按 D3 记为观察 |
| Stage 2 | G2.1、G2.2、G2.3 | **FAIL → S2** | 8K、12K、16K 单侧下界均 ≤ 0，停止于阶段 2 |
| Stage 3 | G3.1、G3.2 | **NOT ENTERED** | 未在 LME-V2 官方 `final` 上对比 `AgentRunbook-C` 的本地 9B 与强读者轨道 |
| Stage 4 | G4.1、G4.2 | **NOT ENTERED** | 未评测训练写入器及同预算查询时对照 |

## 正式评测索引（D1、D5、D6）

[GOALS.md](GOALS.md) §7–§8 保留历次判定。v1.1 仅修订 G1.1。下表列出全部已提交的正式预注册与报告，提交号分别对应预注册和结果。早期没有独立 audit JSON 的轮次，D5 复核见报告。

| 阶段 | 未通过的门限 | 预注册 | 结果报告 | JSON |
|---|---|---|---|---|
| 0 v2 | G0.1、G0.2 | [`48326aba`](PREREGISTRATION_G20261213_STAGE0.md) | [`658f59a4`](REPORT_G20261213_STAGE0_V2.md) | [summary](../instruments/xbench_v2/results/stage0_summary.json) |
| 0 v2.1 | 无 | [`658f59a4`](PREREGISTRATION_G20261213_STAGE0_V2_1.md) | [`ddef28c5`](REPORT_G20261213_STAGE0_V2_1.md) | [summary](../instruments/xbench_v2_1/results/stage0_summary.json) |
| 1 It1 | G1.1–G1.3 | [`ddef28c5`](PREREGISTRATION_G20261213_STAGE1_IT1.md) | [`82439a0c`](REPORT_G20261213_STAGE1_IT1.md) | [summary](../instruments/xbench_v2_1/results/stage1_it1_summary.json) |
| 1 It2 | G1.1–G1.3 | [`82439a0c`](PREREGISTRATION_G20261213_STAGE1_IT2.md) | [`a6e2132f`](REPORT_G20261213_STAGE1_IT2.md) | [summary](../instruments/xbench_v2_1/results/stage1_it2_summary.json) |
| 1 It3 | G1.1、G0.1 | [`a6e2132f`](PREREGISTRATION_G20261213_STAGE1_IT3.md) | [`b727b84a`](REPORT_G20261213_STAGE1_IT3.md) | [summary](../instruments/xbench_v2_1/results/stage1_it3_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_it3_audit.json) |
| 1 v1.1 | G1.1 | [`308522c1`](PREREGISTRATION_G20261213_STAGE1_V1_1.md) | [`6c104e86`](REPORT_G20261213_STAGE1_V1_1.md) | [summary](../instruments/xbench_v2_1/results/stage1_v1_1_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_v1_1_audit.json) |
| 1 v1.1 It4 | G1.2、G1.3 | [`8dd761b1`](PREREGISTRATION_G20261213_STAGE1_V1_1_IT4.md) | [`827e0b85`](REPORT_G20261213_STAGE1_V1_1_IT4.md) | [summary](../instruments/xbench_v2_1/results/stage1_v1_1_it4_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_v1_1_it4_audit.json) |
| 1 v1.1 It7 | G1.1 | [`6b5eb101`](PREREGISTRATION_G20261213_STAGE1_V1_1_IT7.md) | [`41e259f0`](REPORT_G20261213_STAGE1_V1_1_IT7.md) | [summary](../instruments/xbench_v2_1/results/stage1_v1_1_it7_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_v1_1_it7_audit.json) |
| 1 v1.1 It14 | G1.1、G0.1 | [`11436e84`](PREREGISTRATION_G20261213_STAGE1_V1_1_IT14.md) | [`c62b528b`](REPORT_G20261213_STAGE1_V1_1_IT14.md) | [summary](../instruments/xbench_v2_1/results/stage1_v1_1_it14_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_v1_1_it14_audit.json) |
| 1 v1.1 It16 | 无 | [`97df4702`](PREREGISTRATION_G20261213_STAGE1_V1_1_IT16.md) | [`cf1e4af2`](REPORT_G20261213_STAGE1_V1_1_IT16.md) | [summary](../instruments/xbench_v2_1/results/stage1_v1_1_it16_summary.json) · [audit](../instruments/xbench_v2_1/results/stage1_v1_1_it16_audit.json) |
| 2 | G2.1–G2.3 | [`73c5f024`](PREREGISTRATION_G20261213_STAGE2.md) | [`8107a4ab`](REPORT_G20261213_STAGE2.md) | [summary](../instruments/xbench_v2_1/results/stage2_summary.json) · [audit](../instruments/xbench_v2_1/results/stage2_audit.json) |

[It16 配置](DIAGNOSTICS_G20261213_STAGE1_V1_1_IT16.md) `bf0550dac086b9eccca770511af9b13533218075` 和[阶段 2 TRAIN-DEV 校准](DIAGNOSTICS_G20261213_STAGE2_DEV_CALIBRATION.md) `b19d2fbdeba07b1d727385c86ceac12899eba384` 均属训练阶段的探索记录。

<details>
<summary>完整提交号（阶段、D1、结果）</summary>

```text
0 v2           48326abafae9acfffe5add44e575c1ea38500b47  658f59a4b667e27743f096edccd27371c9755922
0 v2.1         658f59a4b667e27743f096edccd27371c9755922  ddef28c551da2fd89795f3b2658c0187535d4d69
1 It1          ddef28c551da2fd89795f3b2658c0187535d4d69  82439a0c176fb66c673c7ff1f1e5a617e88bcee3
1 It2          82439a0c176fb66c673c7ff1f1e5a617e88bcee3  a6e2132f76b41d24ad35b76dd6e55d63bccb30c0
1 It3          a6e2132f76b41d24ad35b76dd6e55d63bccb30c0  b727b84a7485235b4f313ea4622e426d759f6ad1
1 v1.1         308522c1b0f4db4beba086f68de504e7b2923fe1  6c104e86567e94cb0f2e672c29885b147acf7bf8
1 v1.1 It4     8dd761b10485013387d2a783a77096044fac20b8  827e0b8567d0b12d390582028bab03833467c452
1 v1.1 It7     6b5eb1017786a324824f8be0524a4d652e0f8c42  41e259f07e7105bad4f4e8c22eed9280ea3ff602
1 v1.1 It14    11436e84c44c02154f5da7623e981b4a4650693d  c62b528b7781f2c3d213449cc0bd8a4811743307
1 v1.1 It16    97df4702c0f0a3b9cb7dc1ce3e811a8a0f8a83ca  cf1e4af2a44d01bfaf197ca895849de10a0e4699
2              73c5f02492f6262d23b1b13567ea24f7675b05bc  8107a4ab0562f1ab06948f70929bfa024bb307c6
```

</details>

## D5 原始记录与校验

阶段 2 的[离线重算脚本](../../scripts/audit_stage2_test.py) 从 `outputs/xbench_v2_1/stage2_formal/` 重建 3,531 条轨迹、18,039 次实际读者调用、盲评和配对区间。[审计清单](../instruments/xbench_v2_1/results/stage2_audit.json) 的 `inputs` 与 `raw_sha256` 分别列出 28 个输入和 467 个原始文件的散列。裁判在 455 次尝试中接受 442 批，拒绝 13 次，原样重试详见 [§8](GOALS.md)。[汇总](../instruments/xbench_v2_1/results/stage2_summary.json) 保留未舍入的结果。

原始记录位于本地 `outputs/`。阶段 0 见 `xbench_v2/stage0/` 和 `xbench_v2_1/stage0/`，阶段 1 见 `xbench_stage1_*/` 和 `xbench_v2_1/stage1_v1_1_it16/`。按[阶段 2 预注册](PREREGISTRATION_G20261213_STAGE2.md#execution)设置环境，离线复核仅需运行 `scripts.audit_stage2_test` 与 `scripts.report_stage2_test`，无需重新推理或判分。

复现报告与图时使用 Matplotlib 3.11.2。报告和 PNG 与归档逐字节一致，SVG 只需去除行尾空格即可与归档一致。下表按归档文件计算散列。

| 阶段 2 校验项 | SHA-256 |
|---|---|
| 仪器 v2.1 ID | `0178ce36ec0b6f649b3a0de7aa08cff8a27113cf6372e58cf3561301a2de18d2` |
| 预注册文件 | `06d4f1cdf66d1dc77cda1e7445a72fafe7b69443aaf6027ff9af260b62e44eb1` |
| stage2_audit.json | `986c0dbd24d6f7e830fd5793651c23788d41cd969eae1cd91a4d7f74daa9034f` |
| stage2_summary.json 文件 | `ea2d126abfe5339dd1dafa9360d91a7ec8da0f971d26607f6a630aef06924386` |
| 审计内 summary_digest（对象散列） | `6e29de874fed2b3b1673bb7f88233ad0fba5e44e1dd7a6bb15b7a3a70177f11a` |
| REPORT_G20261213_STAGE2.md | `6d132b371a2ac654749ffb0f5d70113f1689e7d47ec5664b6186d65845650c6c` |
| FIG_G20261213_STAGE2_COST_ACCURACY.svg | `d1dd0a8f6082255c1c742a8cbdc92dff364304e442bb0a17720f64df8005e74f` |
| FIG_G20261213_STAGE2_COST_ACCURACY.png | `7d7f8c7e0246ab335531bff9a2c12b84b40a4694d8464a1c8085a0c45703f516` |
| stage2_formal/transport/verification.json | `b2e0096dac283ee9ea32fb637c01cdade2fa74d5160ef63e400d9adcd140d5ab` |

<details>
<summary>阶段 0–1 汇总与审计文件 SHA-256（相对 experiments/instruments/）</summary>

```text
f52d06f640ee566d44367fb17d1a9f9e4918570e9f0f7692cf08a6818e81bc29  xbench_v2/results/stage0_summary.json
c3b08a4d44295021183659c103d61d69f768da6d227a485fc6cddec597af3e52  xbench_v2_1/results/stage0_summary.json
5b6c7b5c7fbce2cfc3ec13f3383f48fcdac07f556bad6012f4c4e73aabd1a9cf  xbench_v2_1/results/stage1_it1_summary.json
294eadfb0b96c7ed7b71fe5bd2da583dcc79be5d764caa0e5eb64ad9bbed5776  xbench_v2_1/results/stage1_it2_summary.json
11445b552f36c844597fbd32329853e0ff24a2c659c64e23053000d7be295f90  xbench_v2_1/results/stage1_it3_summary.json
d1a8ad384d0206b8929477ce9d28bb095c477fe6d74c5b251565493acb68032b  xbench_v2_1/results/stage1_it3_audit.json
677ed3e44f0de47d0aeafe8a07e952d0d0b7deb0d0b34f426a0dfd35d7431df9  xbench_v2_1/results/stage1_v1_1_summary.json
03eac2587c1699cf15d9516b96363aa8a181a5c67e8d3855bcdd840497c0ef3c  xbench_v2_1/results/stage1_v1_1_audit.json
d4cac80ccaa82c078ff59813a0902549a8184efdcf0a49f258581595607a0449  xbench_v2_1/results/stage1_v1_1_it4_summary.json
b3267030ecde96f4a4e8d7843cd24233bc328446835fdee66e0523434294d845  xbench_v2_1/results/stage1_v1_1_it4_audit.json
408828173fb5ada592fa187bf374eb3e4783ed1394e1b80997b19c71405eb3c3  xbench_v2_1/results/stage1_v1_1_it7_summary.json
68df0acec46a327c1c420840c6d8574764ef133f135ddaf7b225f8f81c063f09  xbench_v2_1/results/stage1_v1_1_it7_audit.json
8ca00f4a7743dfabc88ca70ed0939ffa2cc5b04cb979ded4a1c33d8c7770b830  xbench_v2_1/results/stage1_v1_1_it14_summary.json
2d90c8faa7318399507a855673e15e08f3315cb5b5c3295c1d89c972c87f35fc  xbench_v2_1/results/stage1_v1_1_it14_audit.json
21664f6f24f2d4b890fe3214ca9b2e0ff6c3660ea9dce2ca1af7f87bb8c22283  xbench_v2_1/results/stage1_v1_1_it16_summary.json
0898d04757145a86000182913c5e2b417fa2ef95eff15fcca0ade1b27a527b08  xbench_v2_1/results/stage1_v1_1_it16_audit.json
```

</details>
