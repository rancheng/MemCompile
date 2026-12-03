#!/usr/bin/env python3
"""Offline paper table reproducer and frozen-metric verifier for LongMemEval-V2 Locked-302.

Usage:
    python benchmarks/longmemeval_v2/tables.py --all --check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

DIR = Path(__file__).resolve().parent

EXPECTED_QWEN3_4B: Dict[str, Tuple[int, int, int, int]] = {
    # arm -> (det_ok, det_n, all_ok, all_n)
    "raw_agent_v3_ctrl": (63, 210, 64, 302),
    "v2_prose_recursive": (69, 210, 79, 302),
    "hybrid_rerank_raw": (73, 210, 81, 302),
    "hybrid_rerank_cot": (79, 210, 129, 302),
    "v6_atomic_1call": (103, 210, 142, 302),
    "v6_full_1call": (105, 210, 154, 302),
    "v6_full_verify": (104, 210, 158, 302),
}

EXPECTED_FRONTIER: Dict[str, Tuple[int, int]] = {
    "no_retrieval": (88, 302),
    "bm25_raw": (133, 302),
    "ram_flat_consolidated": (149, 302),
    "hybrid_rerank_raw": (168, 302),
    "dense_ircot_raw": (171, 302),
    "ram_recursive_full": (245, 302),
    "ram_one_pass": (255, 302),
    "ram_one_pass_no_verifier": (260, 302),
    "ram_recursive_no_verifier": (260, 302),
    "raw_agent_no_memory": (262, 302),
}

EXPECTED_REPLAY: Dict[str, int] = {
    "obs1_chk0": 5,
    "obs0_chk0": 3,
    "obs1_chk1": 2,
    "obs0_chk1": 0,
}


def render_qwen_table(d6: dict, check: bool) -> str:
    comb = d6["combined_locked_n302"]
    ent = d6["enterprise_locked_n137"]
    web = d6["web_locked_n165"]
    lines = [
        "## Table 1: Open-Weight Qwen3-4B-Instruct-2507 (Locked-302)",
        "| Regime | Zero-Judge DET (n=210) | All (n=302) | Enterprise (n=137) | Web (n=165) | Avg Prompt Toks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, exp in EXPECTED_QWEN3_4B.items():
        row = comb[arm]
        got = (int(row["det_ok"]), int(row["det_n"]), int(row["all_ok"]), int(row["n"]))
        if check:
            assert got == exp, f"Mismatch for {arm}: got {got}, expected {exp}"
        er = ent[arm]
        wr = web[arm]
        lines.append(
            f"| `{arm}` | {100*row['det_acc']:.1f}% ({row['det_ok']}/{row['det_n']}) | "
            f"{100*row['all_acc']:.1f}% ({row['all_ok']}/{row['n']}) | "
            f"{100*er['all_acc']:.1f}% ({er['all_ok']}/{er['n']}) | "
            f"{100*wr['all_acc']:.1f}% ({wr['all_ok']}/{wr['n']}) | "
            f"{row['avg_prompt_tokens']:,.0f} |"
        )
    return "\n".join(lines)


def render_frontier_table(d2: dict, check: bool) -> str:
    arms = d2["slices"]["pooled_locked"]["arms"]
    lines = [
        "## Table 2: Frontier gpt-6.2-sol (Locked-302, 4,220 Frozen Runs)",
        "| Regime | All Accuracy (n=302) | Zero-Judge DET (n=210) |",
        "| :--- | :---: | :---: |",
    ]
    for arm, exp in EXPECTED_FRONTIER.items():
        row = arms[arm]
        got = (int(row["correct"]), int(row["n"]))
        if check:
            assert got == exp, f"Frontier mismatch for {arm}: got {got}, expected {exp}"
        lines.append(
            f"| `{arm}` | {100*row['acc']:.1f}% ({row['correct']}/{row['n']}) | "
            f"{100*row['det_acc']:.1f}% ({row['det_ok']}/{row['det_n']}) |"
        )
    return "\n".join(lines)


def render_replay_table(replay: list, check: bool) -> str:
    counts = {cell: sum(1 for r in replay if r["cells"][cell]["correct"]) for cell in EXPECTED_REPLAY}
    if check:
        assert len(replay) == 5 and counts == EXPECTED_REPLAY, f"Replay mismatch: {counts}"
    lines = [
        "## Table 3: 2x2 Controlled Causal Replay of Verifier Prose Toxicity (n=5)",
        "| Condition | Correct / 5 |",
        "| :--- | :---: |",
        f"| `obs=1, chk=0` (Raw evidence, no verifier notes) | {counts['obs1_chk0']}/5 |",
        f"| `obs=0, chk=0` (No evidence, no verifier notes) | {counts['obs0_chk0']}/5 |",
        f"| `obs=1, chk=1` (Raw evidence + verifier notes) | {counts['obs1_chk1']}/5 |",
        f"| `obs=0, chk=1` (Verifier notes only) | {counts['obs0_chk1']}/5 |",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce and verify LongMemEval-V2 paper tables offline.")
    parser.add_argument("--all", action="store_true", help="Print all tables")
    parser.add_argument("--check", action="store_true", help="Assert exact agreement with paper headline counts")
    args = parser.parse_args()

    d6 = json.loads((DIR / "FINAL_LOCKED_302_ANALYSIS.json").read_text(encoding="utf-8"))
    d2 = json.loads((DIR / "FINAL_422_ANALYSIS.json").read_text(encoding="utf-8"))
    rep = json.loads((DIR / "verifier_2x2_replay.json").read_text(encoding="utf-8"))

    print(render_qwen_table(d6, check=args.check))
    print()
    print(render_frontier_table(d2, check=args.check))
    print()
    print(render_replay_table(rep, check=args.check))
    if args.check:
        print("\n[CHECK PASSED] All Locked-302 Qwen3-4B, Frontier gpt-6.2-sol, and 2x2 Causal Replay assertions verified 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
