"""Unit tests for MemCompile-V6 (Lossless Full-Archive Atomic Compilation & Verify-and-Prune Reader)."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from ram_vnext.llm import LLMResponse, TokenLedger
from ram_vnext.v2_bench import V2Question, V2State, V2Trajectory
from ram_vnext.v2_ram import V2Archive
from ram_vnext.v3_compiler import V3DeterministicIndex
from ram_vnext.v4_memory import V4CompiledIndex
from ram_vnext.v5_arwc import ARWCMemoryGraph
from ram_vnext.v6_memcompile import (
    V6AtomicMemoryStore,
    V6VerifyPruneReader,
    _denoise_state_lines,
    extract_operands_v6,
)


class _StubLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self._lock = threading.RLock()
        self.ledger = TokenLedger()

    def call(self, system: str, user: str, **kwargs):
        self.calls.append({"system": system, "user": user})
        raw = self._responses.pop(0)
        parsed = json.loads(raw) if kwargs.get("want_json") else None
        resp = LLMResponse(text=raw, parsed=parsed, ok=True, prompt_tokens=100, completion_tokens=50, wall_s=0.01)
        self.ledger.record(resp)
        return resp


def _make_long_state_axtree(*, extra_line: str = "") -> str:
    lines = ["[1] RootWebArea 'Catalog Item Form' focused=true"]
    # Large navigation chrome block (20 lines) that should be stripped
    lines.append("\t[2] navigation 'Main Navigation'")
    for i in range(18):
        lines.append(f"\t\t[n{i}] link 'Nav Item {i}' clickable visible")
    # Main content with > 8,000 chars BEFORE the target section (past v2 raw_index 6,000-char cutoff!)
    lines.append("\t[100] main 'Content'")
    lines.append("\t\t[101] tablist ''")
    lines.append("\t\t\t[102] tab 'General' clickable")
    lines.append("\t\t\t[103] tab 'Pricing' clickable")
    lines.append("\t\t\t[104] tab 'Approvals' clickable")
    lines.append("\t\t[110] table 'Hardware Grid'")
    lines.append("\t\t\t[111] columnheader 'Model Name'")
    lines.append("\t\t\t[112] columnheader 'Unit Cost'")
    lines.append("\t\t\t[113] columnheader 'Stock Status'")
    # Empty wrappers + long padding to push deep content well past char 6,000
    for i in range(120):
        lines.append(f"\t\t[w{i}] generic '' clickable visible")
        lines.append(f"\t\t[r{i}] StaticText 'Standard specification padding row number {i:03d} with standard enterprise details'")
    lines.append("\t\t[900] heading 'Optional Upgrades'")
    lines.append("\t\t[901] textbox 'Upgrade Notes' required=true")
    lines.append("\t\t[902] StaticText 'Dell XPS 15 Dock Upgrade +$300.00'")
    if extra_line:
        lines.append(f"\t\t[950] {extra_line}")
    return "\n".join(lines)


def _make_test_archive() -> V2Archive:
    ax0 = _make_long_state_axtree()
    assert len(ax0) > 10_000, f"Expected >10k chars, got {len(ax0)}"
    ax1 = _make_long_state_axtree(extra_line="StaticText 'Confirmation: Upgrade tier saved successfully'")

    t1 = V2Trajectory(
        traj_id="traj_1",
        domain="enterprise",
        environment="servicenow",
        goal="Configure Dell XPS 15 Dock Upgrade on catalog item",
        outcome="success",
        start_url="https://example.test/catalog/item",
        states=[
            V2State("traj_1", 0, 0, "https://example.test/catalog/item", "/catalog/item", "click('Save Upgrade')", "Saving upgrade", ax0, []),
            V2State("traj_1", 1, 1, "https://example.test/catalog/item", "/catalog/item", "", "Done", ax1, []),
        ],
    )
    # Second trajectory visiting identical state 0 to test cross-trajectory deduplication
    t2 = V2Trajectory(
        traj_id="traj_2",
        domain="enterprise",
        environment="servicenow",
        goal="Inspect catalog item pricing",
        outcome="success",
        start_url="https://example.test/catalog/item",
        states=[
            V2State("traj_2", 0, 0, "https://example.test/catalog/item", "/catalog/item", "", "Viewing", ax0, []),
        ],
    )
    return V2Archive([t1, t2], use_dense=False, use_reranker=False)


class TestV6MemCompile(unittest.TestCase):
    def test_denoise_preserves_content_past_6000_chars_and_strips_chrome(self):
        ax = _make_long_state_axtree()
        cleaned = _denoise_state_lines(ax, skip_chrome=True)
        joined = "\n".join(x[2] for x in cleaned)
        # Nav chrome and empty generic wrappers stripped
        self.assertNotIn("Nav Item 5", joined)
        self.assertNotIn("generic ''", joined)
        # Deep content past char 6,000 preserved with exact original line numbers
        self.assertIn("Dell XPS 15 Dock Upgrade +$300.00", joined)
        self.assertIn("Optional Upgrades", joined)

    def test_extract_operands_v6(self):
        self.assertEqual(
            extract_operands_v6("Across the three tables (Orders, Products, and Pages), which columns overlap?"),
            ["Orders", "Products", "Pages"],
        )
        self.assertEqual(
            extract_operands_v6("When comparing `Standard Laptop` and `Developer Laptop (Mac)`, what differs?"),
            ["Standard Laptop", "Developer Laptop (Mac)"],
        )

    def test_store_build_dedup_diff_schema_arwc_and_roundtrip(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        arwc = ARWCMemoryGraph(
            archive_fingerprint=archive.fingerprint,
            nodes=[
                {
                    "node_id": "d0_skip",
                    "depth": 0,
                    "kind": "episode_card",
                    "title": "Depth 0 should be skipped",
                    "claim": "Depth 0 claim",
                    "routes": ["/catalog/item"],
                    "witnesses": [{"traj_id": "traj_1", "state_index": 0}],
                },
                {
                    "node_id": "d1_keep",
                    "depth": 1,
                    "kind": "invariant",
                    "title": "Upgrade confirmation banner",
                    "claim": "Clicking Save Upgrade displays 'Confirmation: Upgrade tier saved successfully'.",
                    "verbatim_quotes": ["Confirmation: Upgrade tier saved successfully"],
                    "routes": ["/catalog/item"],
                    "witnesses": [{"traj_id": "traj_1", "state_index": 1}],
                },
            ],
        )
        store = V6AtomicMemoryStore.build(archive, det, comp, arwc_graph=arwc)
        st = store.build_stats
        # Deduplication happened across identical states in traj_1 and traj_2
        self.assertLess(st["ui_units"], st["raw_ui_chunks_before_dedup"])
        self.assertGreaterEqual(st["diff_units"], 1)
        self.assertGreaterEqual(st["schema_units"], 1)
        self.assertEqual(st["proc_units"], 2)
        self.assertEqual(st["arwc_units"], 1)  # Only Depth >= 1!

        # Verify past-6,000-char text is searchable in ui_units
        hits = store.search(archive, "Dell XPS 15 Dock Upgrade +$300.00", top_k=5)
        self.assertTrue(any("+$300.00" in h["text"] for h in hits), f"Deep text missing from search: {hits}")

        # Verify StaticText addition is captured in diff_unit
        diff_units = [u for u in store.units if u["kind"] == "diff_unit"]
        self.assertTrue(any("Upgrade tier saved successfully" in u["text"] for u in diff_units))

        # Verify table columnheader captured in schema_unit
        schema_units = [u for u in store.units if u["kind"] == "schema_unit"]
        self.assertTrue(any("Model Name, Unit Cost, Stock Status" in u["text"] for u in schema_units))

        # Verify full-archive grep finds deep text and proves global absence
        g_found = store.grep_full_archive(archive, "Dell XPS 15 Dock Upgrade")
        self.assertEqual(g_found["status"], "FOUND")
        self.assertGreaterEqual(g_found["total_matching_states"], 2)
        g_abs = store.grep_full_archive(archive, "Nonexistent Quantum Button")
        self.assertEqual(g_abs["status"], "ABSENT_IN_ENTIRE_ARCHIVE")
        self.assertEqual(g_abs["total_matching_states"], 0)

        # Save/load roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v6.json"
            store.save(p)
            loaded = V6AtomicMemoryStore.load(p, archive)
            self.assertEqual(len(loaded.units), len(store.units))
            self.assertEqual(loaded.archive_fingerprint, archive.fingerprint)

    def test_verify_prune_reader_prunes_gapfills_and_isolates_verifier_prose(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        store = V6AtomicMemoryStore.build(archive, det, comp)
        q = V2Question(
            qid="q1",
            opaque_id="op1",
            domain="enterprise",
            environment="servicenow",
            question_type="static-environment",
            question="What is the price of `Dell XPS 15 Dock Upgrade` and what happens when clicking Save Upgrade?",
            answer="+$300.00",
            eval_function="exact",
            is_abstention=False,
            image=None,
        )

        # Verifier deliberately puts a canary phrase inside obligations; it MUST NOT leak to answerer!
        canary = "VERIFIER_INTERNAL_CANARY_DO_NOT_LEAK"
        v_resp = json.dumps({
            "obligations": [canary, "Check Save Upgrade confirmation diff"],
            "keep_ids": ["U1"],
            "decision": "FETCH_MISSING",
            "tool_calls": [
                {"name": "search_units", "arguments": {"query": "Confirmation Upgrade tier saved successfully"}},
                {"name": "grep_archive", "arguments": {"pattern": "Dell XPS 15 Dock Upgrade"}},
                {"name": "find_between", "arguments": {"anchor_a": "General", "anchor_b": "Approvals"}},
            ],
        })
        a_resp = json.dumps({
            "reasoning": "The upgrade costs +$300.00 and shows a confirmation banner.",
            "answer": "+$300.00",
            "cited_states": [{"traj_id": "traj_1", "state_index": 0}],
            "pred_abstained": False,
        })
        llm = _StubLLM([v_resp, a_resp])
        reader = V6VerifyPruneReader(archive, det, store, llm, verify_loop=True, top_k=6)
        res = reader.answer(q)

        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(res["answer"], "\\boxed{+$300.00}")
        self.assertFalse(res["pred_abstained"])
        self.assertTrue(res["verifier_triggered"])
        self.assertGreaterEqual(res["tool_counts"].get("search_units", 0), 1)
        self.assertGreaterEqual(res["tool_counts"].get("grep_archive", 0), 1)
        self.assertGreaterEqual(res["tool_counts"].get("find_between", 0), 1)
        # Critical invariant: ZERO verifier prose leaks into the final answerer!
        self.assertNotIn(canary, llm.calls[1]["user"])
        # Gap-filled diff & between span reached the answerer cleanly
        self.assertIn("Upgrade tier saved successfully", llm.calls[1]["user"])
        self.assertIn("Pricing", llm.calls[1]["user"])

    def test_1call_mode_skips_verifier(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        store = V6AtomicMemoryStore.build(archive, det, comp)
        q = V2Question(
            qid="q2",
            opaque_id="op2",
            domain="enterprise",
            environment="servicenow",
            question_type="static-environment",
            question="What is the price of `Dell XPS 15 Dock Upgrade`?",
            answer="+$300.00",
            eval_function="exact",
            is_abstention=False,
            image=None,
        )
        a_resp = json.dumps({
            "reasoning": "Found +$300.00 in denoised UI unit.",
            "answer": "+$300.00",
            "cited_states": [{"traj_id": "traj_1", "state_index": 0}],
            "pred_abstained": False,
        })
        llm = _StubLLM([a_resp])
        reader = V6VerifyPruneReader(archive, det, store, llm, verify_loop=False, top_k=6)
        res = reader.answer(q)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(res["n_router_steps"], 0)
        self.assertEqual(res["answer"], "\\boxed{+$300.00}")

    def test_bigram_complete_dedup_eliminates_phase_shift_duplicates(self):
        ax0 = _make_long_state_axtree()
        # Insert 1 line near the top so EVERY downstream window shifts by 1 line!
        ax_shifted = ax0.replace("[100] main 'Content'", "[100] main 'Content'\n\t\t[1001] StaticText 'Banner: Maintenance tonight'")
        t = V2Trajectory(
            traj_id="t_shift",
            domain="enterprise",
            environment="servicenow",
            goal="Phase shift test",
            outcome="success",
            start_url="https://example.test/catalog/item",
            states=[
                V2State("t_shift", 0, 0, "https://example.test/catalog/item", "/catalog/item", "refresh", "s0", ax0, []),
                V2State("t_shift", 1, 1, "https://example.test/catalog/item", "/catalog/item", "", "s1", ax_shifted, []),
            ],
        )
        arch = V2Archive([t], use_dense=False, use_reranker=False)
        det = V3DeterministicIndex.build(arch)
        comp = V4CompiledIndex.build(arch, det)
        st = V6AtomicMemoryStore.build(arch, det, comp)
        # Only 1 extra UI unit should be added for the banner chunk; all downstream shifted chunks are pruned!
        self.assertLessEqual(st.build_stats["ui_units"], st.build_stats["raw_ui_chunks_before_dedup"] // 2 + 2)
        all_txt = "\n".join(u["text"] for u in st.units if u["kind"] == "ui_unit")
        self.assertIn("Banner: Maintenance tonight", all_txt)
        self.assertIn("Dell XPS 15 Dock Upgrade +$300.00", all_txt)

    def test_stratified_search_surface_lookup_and_write_time_anchors(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        store = V6AtomicMemoryStore.build(archive, det, comp)

        # Stratified search returns mixed unit kinds
        shits = store.search_stratified(archive, "Catalog Item Form Pricing", top_k=6)
        kinds = {u["kind"] for u in shits}
        self.assertIn("ui_unit", kinds)
        self.assertIn("schema_unit", kinds)

        # Surface lookup by route + keyword
        surf = store.get_surface_units(archive, "catalog item", "Dell XPS 15 Dock Upgrade", top_k=3)
        self.assertTrue(any("+$300.00" in u["text"] for u in surf))

        # Write-time Semantic Surface Anchoring attaches lossless Page prefix without losing verbatim text
        anc_resp = json.dumps({
            "page_name": "Hardware Catalog Item Page",
            "entity_type": "Catalog Item",
            "ui_capabilities": "Displays General/Pricing/Approvals tabs, Hardware Grid table, and Optional Upgrades section.",
        })
        llm = _StubLLM([anc_resp])
        astats = store.enrich_surface_anchors(comp, llm, workers=1)
        self.assertEqual(astats["surfaces_anchored"], 1)
        self.assertGreaterEqual(astats["units_tagged"], 2)
        ui_texts = [u["text"] for u in store.units if u["kind"] == "ui_unit"]
        self.assertTrue(all(t.startswith("Page: Hardware Catalog Item Page (Catalog Item)") for t in ui_texts))
        self.assertTrue(any("Dell XPS 15 Dock Upgrade +$300.00" in t for t in ui_texts))

    def test_zero_empty_refutation_recovery_when_model_puts_refutation_in_reasoning(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        store = V6AtomicMemoryStore.build(archive, det, comp)
        q = V2Question(
            qid="q_abs",
            opaque_id="op_abs",
            domain="enterprise",
            environment="servicenow",
            question_type="static-environment-abs",
            question="What is the fourth tab next to Approvals?",
            answer="There is no fourth tab; only General, Pricing, and Approvals exist.",
            eval_function="llm_judge",
            is_abstention=True,
            image=None,
        )
        # Simulate model leaving answer="" while writing the refutation inside reasoning!
        a_resp = json.dumps({
            "reasoning": "The tablist shows exactly 3 tabs: General, Pricing, and Approvals. There is no fourth tab on the Catalog Item Form.",
            "answer": "",
            "cited_states": [{"traj_id": "traj_1", "state_index": 0}],
            "pred_abstained": True,
        })
        llm = _StubLLM([a_resp])
        reader = V6VerifyPruneReader(archive, det, store, llm, verify_loop=False, top_k=6)
        res = reader.answer(q)
        self.assertTrue(res["pred_abstained"])
        self.assertIn("no fourth tab", res["answer"])
        self.assertTrue(res["answer"].startswith("\\boxed{"))

    def test_unquoted_between_and_edge_unit_compilation(self):
        archive = _make_test_archive()
        det = V3DeterministicIndex.build(archive)
        comp = V4CompiledIndex.build(archive, det)
        store = V6AtomicMemoryStore.build(archive, det, comp)
        llm = _StubLLM([
            json.dumps({
                "reasoning": "Between General and Approvals sits Pricing.",
                "answer": "Pricing",
                "cited_states": [{"traj_id": "traj_1", "state_index": 0}],
                "pred_abstained": False,
            })
        ])
        reader = V6VerifyPruneReader(archive, det, store, llm, verify_loop=False, top_k=6)
        q = V2Question(
            qid="q_bt",
            opaque_id="op_bt",
            domain="enterprise",
            environment="servicenow",
            question_type="static-environment",
            question="On the catalog item page, what tab appears between General and Approvals?",
            answer="Pricing",
            eval_function="exact",
            is_abstention=False,
            image=None,
        )
        res = reader.answer(q)
        self.assertEqual(res["answer"], "\\boxed{Pricing}")
        self.assertIn("between_spans", res["final_packet_keys"])
        self.assertIn("Pricing", llm.calls[0]["user"])


if __name__ == "__main__":
    unittest.main()
