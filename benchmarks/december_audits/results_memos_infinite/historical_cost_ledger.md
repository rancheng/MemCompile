# Phase 2 Historical End-to-End Cost, Token, and Resource Ledger (8 Arms × 451 = 3,608 Runs)

| Arm | Tier | Controller | Isolation | All-451 | HO-331 | Ctrl Input Tok (Uncached / Cached) | Ctrl Out | Turns | Wall s (p95) | Ctrl API $/q | Reader Prompt (p95) | Reader Comp | Trunc |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| V8.1_sol_small | Small (100) | gpt-6.2-sol (low) | sandbox_json_5turn | 369/451 (81.8%) | 272/331 (82.2%) | unobserved | unobserved | 3.8 | 85.2 (141.8) | unavail. | 2,626 (5,838) | 2,759 | 0 |
| ARBC_sol_low_small | Small (100) | gpt-6.2-sol (low) | free_shell_bypass | 380/451 (84.3%) | 276/331 (83.4%) | 197,449 (21,146 / 176,302) | 724 | unobserved | 34.3 (47.0) | unavail. | 4,984 (8,603) | 1,737 | 274 |
| ARBC_sol_xhigh_small | Small (100) | gpt-6.2-sol (xhigh) | free_shell_bypass | 385/451 (85.4%) | 278/331 (84.0%) | 255,789 (28,032 / 227,758) | 1,351 | unobserved | 46.0 (70.8) | unavail. | 4,899 (8,545) | 1,823 | 278 |
| V9_sol_low_small | Small (100) | gpt-6.2-sol (low) | free_shell_bypass+index | 400/451 (88.7%) | 286/331 (86.4%) | 233,813 (22,910 / 210,904) | 1,060 | unobserved | 42.1 (64.3) | unavail. | 628 (1,421) | 2,869 | 0 |
| ARBC_sonnet_small | Small (100) | claude-sonnet-5-5 | free_shell_bypass | 377/451 (83.6%) | 275/331 (83.1%) | 288,400 (cr 23,162 / rd 265,218) | 1,956 | 9.8 | 27.2 (52.9) | $0.1388 | 5,320 (8,583) | 1,625 | 330 |
| V9_sonnet_small | Small (100) | claude-sonnet-5-5 | free_shell_bypass+index | 384/451 (85.1%) | 280/331 (84.6%) | 323,393 (cr 23,101 / rd 300,271) | 2,140 | 11.2 | 28.2 (62.5) | $0.1439 | 575 (1,393) | 2,821 | 0 |
| ARBC_sonnet_medium | Medium (500/q) | claude-sonnet-5-5 | free_shell_bypass | 363/451 (80.5%) | 272/331 (82.2%) | 338,167 (cr 25,017 / rd 313,129) | 2,164 | 10.9 | 29.5 (57.0) | $0.1531 | 5,090 (8,451) | 2,036 | 309 |
| V9_sonnet_medium | Medium (500/q) | claude-sonnet-5-5 | free_shell_bypass+index | 369/451 (81.8%) | 272/331 (82.2%) | 356,360 (cr 24,212 / rd 332,125) | 2,240 | 12.0 | 32.2 (70.9) | $0.1525 | 570 (1,399) | 2,863 | 0 |

## Amortized End-to-End Cost C_e2e(Q) (Sonnet Arms with Observed API Billing + Disclosed Hardware Rate)

| Arm | Ingest s | Index MB | Marginal API $/q | C_e2e(Q=1) | C_e2e(Q=10) | C_e2e(Q=100) | C_e2e(Q=451) | C_e2e(Q=1000) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARBC_sonnet_small | 5.0 | 0 | $0.1388 | $0.1425 | $0.1423 | $0.1423 | $0.1423 | $0.1423 |
| V9_sonnet_small | 12.0 | 290 | $0.1439 | $0.1500 | $0.1497 | $0.1496 | $0.1496 | $0.1496 |
| ARBC_sonnet_medium | 22.0 | 0 | $0.1531 | $0.1581 | $0.1575 | $0.1574 | $0.1574 | $0.1574 |
| V9_sonnet_medium | 67.0 | 1980 | $0.1525 | $0.1602 | $0.1585 | $0.1583 | $0.1583 | $0.1583 |
