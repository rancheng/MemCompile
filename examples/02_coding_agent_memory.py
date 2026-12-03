#!/usr/bin/env python3
"""Example 2: Coding Agent Debugging Memory & Pass/Fail SOP Consolidation.

Demonstrates:
  1. Compiling failing + passing pytest/terminal runs with TerminalLogAdapter.
  2. Preserving meaningful Python indentation & distinguishing removal-only diffs.
  3. Recovering exact failing assertion line via witness resolution.
  4. Consolidating a witnessed debugging SOP offline (or via --llm for 2-pass LLM synthesis).
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from memcompile import AgentEpisode, AgentStep, MemCompileStore, OpenAICompatibleLLM, compile_lossless


def build_coding_episodes() -> list[AgentEpisode]:
    repeated_runner = "\n".join(
        f"tests/test_billing.py::test_case_{i:02d} PASSED" for i in range(1, 25)
    )
    failing_log = (
        "============================= test session starts ==============================\n"
        f"{repeated_runner}\n"
        "tests/test_billing.py::test_proration_rounding FAILED\n"
        "def compute_proration(cents, days):\n"
        "    if days <= 0:\n"
        "        return 0\n"
        "        return round(cents * days / 30)\n"
        "E   AssertionError: expected 1667 cents for 10/30 days, got 0 (unreachable return)\n"
        "FAILED tests/test_billing.py::test_proration_rounding - AssertionError\n"
    )
    # Patch removes the stray indented guard line; warning banner shifts line numbers.
    passing_log = (
        "WARNING: pytest-cache cleared\n"
        "============================= test session starts ==============================\n"
        f"{repeated_runner}\n"
        "tests/test_billing.py::test_proration_rounding PASSED\n"
        "def compute_proration(cents, days):\n"
        "    if days <= 0:\n"
        "        return 0\n"
        "    return round(cents * days / 30)\n"
        "25 passed in 0.42s\n"
    )
    return [
        AgentEpisode(
            episode_id="ci_fail_101",
            goal="Fix billing proration rounding test",
            outcome="failure",
            steps=[
                AgentStep(
                    step_id="t1",
                    scope="tests/test_billing.py",
                    observation=failing_log,
                    action="edit(billing/proration.py, dedent_return=True)",
                ),
            ],
        ),
        AgentEpisode(
            episode_id="ci_pass_102",
            goal="Fix billing proration rounding test",
            outcome="success",
            steps=[
                AgentStep(
                    step_id="t1",
                    scope="tests/test_billing.py",
                    observation=failing_log,
                    action="edit(billing/proration.py, dedent_return=True)",
                ),
                AgentStep(
                    step_id="t2",
                    scope="tests/test_billing.py",
                    observation=passing_log,
                    action="git_commit('Fix unreachable return indentation in compute_proration')",
                ),
            ],
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="MemCompile Example 2: Coding Agent Memory")
    parser.add_argument("--llm", action="store_true", help="Enable optional 2-pass LLM SOP synthesis")
    args = parser.parse_args()

    episodes = build_coding_episodes()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "coding_agent.sqlite"
        store = compile_lossless(episodes, adapter="terminal", path=db, extractive_playbooks=True)
        if args.llm:
            llm = OpenAICompatibleLLM(
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key=os.environ.get("OPENAI_API_KEY", ""),
                model=os.environ.get("MEMCOMPILE_MODEL", "gpt-4o-mini"),
            )
            store = store.enrich(llm=llm, anchors=True, playbooks=True, save_path=db)

        reopened = MemCompileStore.open(db)
        audit = reopened.audit_coverage()
        assert audit.passed and audit.missing_lines == 0 and audit.missing_pairs == 0, audit
        print(
            f"[AUDIT]    PASSED (adapter={reopened.adapter_name}, lines={audit.total_source_lines}, "
            f"pairs={audit.total_source_pairs}, missing=0)"
        )

        # Recover exact failing assertion via archive grep + byte-range resolve
        g = reopened.grep_archive("expected 1667 cents")
        assert g.status == "FOUND" and g.matches
        witness = g.matches[0].witness
        assert reopened.resolve(witness) == "expected 1667 cents"
        print(f"[ASSERT]   Resolved verbatim witness: {reopened.resolve(witness)!r} @ {witness.episode_id}:{witness.step_id}")

        # Show compiled diff + witnessed debugging SOP
        diffs = [u for u in reopened.units if u.kind == "diff_unit"]
        sops = [u for u in reopened.units if u.kind == "sop_unit"] or [u for u in reopened.units if u.kind == "playbook_unit"]
        assert diffs and sops
        print(f"[DIFF]     {diffs[0].body.splitlines()[0]} | {diffs[0].body.splitlines()[1]}")
        print(f"[SOP]      {sops[0].unit_id} ({sops[0].kind}):")
        for line in sops[0].body.splitlines()[:8]:
            print(f"           {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
