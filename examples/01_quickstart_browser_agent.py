#!/usr/bin/env python3
"""Example 1: Plug-and-play Browser Agent Memory (zero LLM, zero external deps).

Demonstrates:
  1. Lossless Bigram-Complete compilation across repeated browser visits with a banner shift
     and a deep approval field located past character 6,000.
  2. Independent executable coverage audit (Theorem 1: 0 missing lines, 0 missing pairs).
  3. 4-channel stratified retrieval (schema, action->change diff, sibling-between).
  4. Exact archive grep + verbatim byte-range witness resolution.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from memcompile import AgentEpisode, AgentStep, MemCompileReader, MemCompileStore, compile_lossless
from memcompile.cli import load_episodes


def build_demo_episodes() -> list[AgentEpisode]:
    padding = "\n".join(
        f"[4{i:02d}] row 'Audit Log Entry #{i:03d} - Routine telemetry checkpoint verified at UTC 08:{i % 60:02d}'"
        for i in range(1, 85)
    )
    deep_block = (
        "[901] heading 'Enterprise Procurement Approval'\n"
        "[902] textbox 'Purchase Order ID' value='PO-2026-4418'\n"
        "[903] combobox 'Approval Tier' value='VP-Finance'\n"
        "[904] button 'Save Draft'\n"
        "[905] button 'Escalate to Legal'\n"
        "[906] button 'Approve & Release Funds'\n"
        "[907] StaticText 'Policy Reference: FIN-POL-8842 (dual-signature required above $50,000)'"
    )
    visit_1_ax = (
        "RootWebArea 'Procurement Portal - PO-2026-4418'\n"
        "[10] banner 'Global Navigation'\n"
        "[11] link 'Dashboard'\n"
        "[12] link 'Approvals'\n"
        f"{padding}\n"
        f"{deep_block}\n"
    )
    # Visit 2 shifts ALL line indices because a maintenance banner is inserted at the top,
    # and the status transitions after clicking 'Escalate to Legal'.
    visit_2_ax = (
        "RootWebArea 'Procurement Portal - PO-2026-4418'\n"
        "[09] alert 'Scheduled Maintenance: Saturday 02:00 UTC'\n"
        "[10] banner 'Global Navigation'\n"
        "[11] link 'Dashboard'\n"
        "[12] link 'Approvals'\n"
        f"{padding}\n"
        f"{deep_block}\n"
        "[908] status 'Escalation Ticket Created: LEG-9031 (Assigned to Corporate Counsel)'\n"
    )
    return [
        AgentEpisode(
            episode_id="browser_ep_01",
            goal="Review PO-2026-4418 and escalate high-value order to Legal",
            outcome="success",
            steps=[
                AgentStep(
                    step_id="s1",
                    scope="/procurement/po/4418",
                    observation={"url": "https://erp.internal/procurement/po/4418", "axtree": visit_1_ax},
                    action="click([905] 'Escalate to Legal')",
                    thought="Amount exceeds $50k dual-signature policy; escalate to legal.",
                ),
                AgentStep(
                    step_id="s2",
                    scope="/procurement/po/4418",
                    observation={"url": "https://erp.internal/procurement/po/4418", "axtree": visit_2_ax},
                    action="stop(ticket='LEG-9031')",
                ),
            ],
        )
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="MemCompile Quickstart: Browser Agent Memory")
    parser.add_argument("--input", help="Optional path to custom episodes .json or .jsonl")
    args = parser.parse_args()

    episodes = load_episodes(args.input) if args.input else build_demo_episodes()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "browser_memory.sqlite"
        compile_lossless(episodes, adapter="browser", path=db_path, extractive_playbooks=True)
        store = MemCompileStore.open(db_path)

        # 1. Executable Theorem 1 verification
        audit = store.audit_coverage()
        assert audit.passed and audit.missing_lines == 0 and audit.missing_pairs == 0, audit
        print(
            f"[COMPILE] raw_windows={store.stats['raw_windows_before_dedup']} -> retained_obs={store.stats['obs_units']} "
            f"| total_units={len(store.units)} | archive={store.stats['archive_bytes']}B "
            f"| compiled={store.stats['compiled_evidence_bytes']}B ({store.stats['compression_pct']}%)"
        )
        print(
            f"[AUDIT]   Theorem 1 PASSED: checked={audit.scopes_checked} scope(s), "
            f"lines={audit.total_source_lines}, pairs={audit.total_source_pairs}, "
            f"missing_lines={audit.missing_lines}, missing_pairs={audit.missing_pairs}"
        )

        # 2. Offline 4-channel stratified retrieval (including sibling-between!)
        reader = MemCompileReader(store)
        pkt = reader.retrieve("Which button is between 'Save Draft' and 'Approve & Release Funds'?")
        print(f"[SEARCH]  top_hits={[f'{h.channel}:{h.unit.kind}' for h in pkt.hits[:4]]}")
        print(f"[BETWEEN] {pkt.between_spans[0]['verbatim_span'] if pkt.between_spans else 'none'}")

        # 3. Exact archive grep + verbatim byte-range witness resolution
        grep = store.grep_archive("FIN-POL-8842")
        assert grep.status == "FOUND" and grep.matches
        witness = grep.matches[0].witness
        resolved = store.resolve(witness)
        assert resolved == "FIN-POL-8842"
        print(f"[WITNESS] {witness.to_dict()} -> verbatim={resolved!r}")

        # 4. Global absence proof on a false premise
        absent = store.grep_archive("AUTO_APPROVE_BYPASS")
        assert absent.status == "ABSENT_IN_ENTIRE_ARCHIVE"
        print(f"[ABSENCE] 'AUTO_APPROVE_BYPASS' -> {absent.status} (scanned {absent.total_archive_steps} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
