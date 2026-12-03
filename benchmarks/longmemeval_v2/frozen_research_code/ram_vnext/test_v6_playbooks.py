"""Unit tests for MemCompile-V6.2 Axis 2 (Recursive Procedural Playbook & SOP Compilation)."""
from __future__ import annotations

import json
import unittest

from ram_vnext.test_v6_memcompile import _StubLLM
from ram_vnext.v2_bench import V2State, V2Trajectory
from ram_vnext.v2_ram import V2Archive
from ram_vnext.v6_playbooks import compile_recursive_playbooks, extract_idf_rare_prose


def _make_procedural_archive() -> V2Archive:
    # 10 trajectories so IDF rarity (<=15% -> <=2 trajs) cleanly separates global boilerplate from SOP text!
    boilerplate = "\t[b1] StaticText 'Global enterprise portal footer text appearing on every single screen in the system'"
    trajs = []
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    for i, nm in enumerate(names):
        ax = "\n".join([
            "[1] RootWebArea 'Home'",
            boilerplate,
            f"\t[u{i}] StaticText 'Routine {nm} ticket number {i} for general lookup and inspection'",
        ])
        trajs.append(
            V2Trajectory(
                traj_id=f"bg_{i}",
                domain="enterprise",
                environment="servicenow",
                goal=f"Handle {nm} module workflow {i}",
                outcome="success",
                start_url="https://example.test/home",
                states=[V2State(f"bg_{i}", 0, 0, "https://example.test/home", "/home", "click('Next')", "Inspecting", ax, [])],
            )
        )

    # Two related trajectories for the SAME workflow (one failure, one success) reading an SOP article!
    sop_article = "\n".join([
        "[1] RootWebArea 'KB Article'",
        boilerplate,
        "\t[10] heading 'Agent Workload Balancing SOP'",
        "\t[11] StaticText 'Step 1: Open Reports to identify overloaded agents before reassigning problems.'",
        "\t[12] StaticText 'Step 2: Open Problems list and filter by the target hashtag to reassign tickets.'",
    ])
    trajs.append(
        V2Trajectory(
            traj_id="wf_fail",
            domain="enterprise",
            environment="servicenow",
            goal="Balance workload for problems with hashtag #PRB100",
            outcome="failure",
            start_url="https://example.test/kb/article",
            states=[
                V2State("wf_fail", 0, 0, "https://example.test/kb/article", "/kb/article", "click('Problems')", "Skipped Reports and went straight to Problems", sop_article, []),
            ],
        )
    )
    trajs.append(
        V2Trajectory(
            traj_id="wf_ok",
            domain="enterprise",
            environment="servicenow",
            goal="Balance workload for problems with hashtag #PRB200",
            outcome="success",
            start_url="https://example.test/kb/article",
            states=[
                V2State("wf_ok", 0, 0, "https://example.test/kb/article", "/kb/article", "click('Reports')", "Following SOP: check Reports first, then Problems", sop_article, []),
            ],
        )
    )
    return V2Archive(trajs, use_dense=False, use_reranker=False)


class TestV6Playbooks(unittest.TestCase):
    def test_idf_rare_prose_strips_global_boilerplate_and_keeps_sop(self):
        archive = _make_procedural_archive()
        rare = extract_idf_rare_prose(archive, max_df_frac=0.15)
        joined_ok = "\n".join(rare["wf_ok"])
        self.assertNotIn("Global enterprise portal footer text", joined_ok)
        self.assertIn("Open Reports to identify overloaded agents", joined_ok)
        self.assertIn("Open Problems list and filter by the target hashtag", joined_ok)

    def test_2pass_recursive_playbook_and_sop_consolidation(self):
        archive = _make_procedural_archive()
        # 8 bg trajs + 2 wf trajs = 10 Pass-1 calls + 1 Pass-2 cluster consolidation call for (wf_fail, wf_ok)!
        pass1_resps = []
        # Note: trajs are sorted by traj_id: bg_0..bg_7, wf_fail, wf_ok
        names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
        for i, nm in enumerate(names):
            pass1_resps.append(json.dumps({
                "workflow_name": f"Process {nm} catalog",
                "first_module": f"Mod{nm}",
                "modules_in_order": [f"Mod{nm}"],
                "rules_and_criteria": [],
                "ordered_steps": [f"Run {nm}"],
                "post_completion_steps": [],
                "outcome_lesson": "Succeeded",
            }))
        pass1_resps.append(json.dumps({
            "workflow_name": "Balance problem workload across agents",
            "first_module": "Reports",
            "modules_in_order": ["Reports", "Problems"],
            "rules_and_criteria": ["Check Reports before reassigning in Problems"],
            "ordered_steps": ["Open Reports", "Open Problems"],
            "post_completion_steps": [],
            "outcome_lesson": "Failed because agent skipped Reports.",
        }))
        pass1_resps.append(json.dumps({
            "workflow_name": "Balance problem workload across agents",
            "first_module": "Reports",
            "modules_in_order": ["Reports", "Problems"],
            "rules_and_criteria": ["Check Reports before reassigning in Problems"],
            "ordered_steps": ["Open Reports", "Open Problems"],
            "post_completion_steps": ["Verify balanced counts"],
            "outcome_lesson": "Succeeded by following Reports then Problems.",
        }))
        pass2_resp = json.dumps({
            "workflow_family": "Balance problem workload across agents",
            "first_module": "Reports",
            "modules_in_order": ["Reports", "Problems"],
            "canonical_rules": ["Always open Reports first to inspect workload before opening Problems."],
            "canonical_steps": ["1. Open Reports", "2. Open Problems and reassign"],
            "post_completion_steps": ["Verify balanced counts"],
            "failure_pitfalls": ["Skipping Reports causes failure"],
        })
        llm = _StubLLM(pass1_resps + [pass2_resp])
        units, stats = compile_recursive_playbooks(archive, llm, workers=1)

        self.assertEqual(stats["playbook_units"], 10)
        self.assertEqual(stats["multi_clusters"], 1)
        self.assertEqual(stats["sop_units"], 1)
        self.assertGreaterEqual(stats["matrix_units"], 1)
        sops = [u for u in units if u["kind"] == "sop_unit"]
        self.assertTrue(any("Reports -> Problems" in u["text"] and "Skipping Reports" in u["text"] for u in sops))
        self.assertTrue(any("WORKFLOW_MODULE_MATRIX" in u["text"] for u in sops))


if __name__ == "__main__":
    unittest.main()
