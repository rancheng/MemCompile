"""Comprehensive test suite for MemCompile library, tools, CLI, HF demo helpers, and benchmarks."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from memcompile import (
    AgentEpisode,
    AgentStep,
    MemCompileMCPServer,
    MemCompileReader,
    MemCompileStore,
    MemCompileToolkit,
    as_langchain_tools,
    compile_lossless,
    dispatch_openai_tool_call,
    openai_tool_schemas,
)
from memcompile.cli import main as cli_main
from memcompile.llm import LLMReply

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockLLM:
    """Deterministic fake LLM for testing Axis 1/2 enrichment and Prose-Isolated Verify-and-Augment."""

    def __init__(self, responses: List[Dict[str, Any]]):
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def complete_json(
        self, system: str, user: str | Dict[str, Any], *, max_tokens: int = 1200, temperature: float = 0.0
    ) -> LLMReply:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        payload = self.responses.pop(0) if self.responses else {}
        return LLMReply(
            text=json.dumps(payload),
            parsed=payload,
            prompt_tokens=120,
            completion_tokens=45,
        )


class TestMemCompileCore(unittest.TestCase):
    def test_theorem1_browser_banner_shift_and_oversized_line(self) -> None:
        long_line = "[999] StaticText '" + ("X" * 3000) + " DEEP_TOKEN_7741'"
        ax1 = "\n".join(
            [
                "RootWebArea 'Portal'",
                "[10] link 'Home'",
                *[f"[1{i:02d}] row 'Stable Row {i:02d}'" for i in range(50)],
                "[800] button 'Alpha'",
                "[801] button 'Beta'",
                "[802] button 'Gamma'",
                long_line,
            ]
        )
        # Insert top banner shifting every single line index, plus new status row
        ax2 = "RootWebArea 'Portal'\n[01] alert 'Banner Shift'\n" + ax1 + "\n[803] status 'Submitted OK'\n"
        ep = AgentEpisode(
            episode_id="ep_browser",
            goal="Submit portal form",
            outcome="success",
            steps=[
                AgentStep("s1", {"url": "https://x.test/portal", "axtree": ax1}, action="click('Beta')", scope="/portal"),
                AgentStep("s2", {"url": "https://x.test/portal", "axtree": ax2}, action="stop()", scope="/portal"),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "store.sqlite"
            compile_lossless([ep], adapter="browser", path=db, max_unit_chars=1200, extractive_playbooks=True)
            store = MemCompileStore.open(db)
            audit = store.audit_coverage()
            self.assertTrue(audit.passed, audit)
            self.assertEqual(audit.missing_lines, 0)
            self.assertEqual(audit.missing_pairs, 0)
            self.assertGreater(store.stats["raw_windows_before_dedup"], store.stats["obs_units"])

            # Verify exact witness resolution inside oversized line
            g = store.grep_archive("DEEP_TOKEN_7741")
            self.assertEqual(g.status, "FOUND")
            self.assertEqual(store.resolve(g.matches[0].witness), "DEEP_TOKEN_7741")

            # Verify global absence proof
            g_abs = store.grep_archive("NONEXISTENT_SENTINEL_999")
            self.assertEqual(g_abs.status, "ABSENT_IN_ENTIRE_ARCHIVE")

            # Verify sibling-between
            bt = store.find_between("Alpha", "Gamma")
            self.assertTrue(bt and any("Beta" in line for line in bt[0]["verbatim_span"]))

    def test_terminal_indentation_and_removal_only_diffs(self) -> None:
        # Two distinct removal-only diffs MUST NOT collide in signature!
        s1 = "def f():\n    if cond:\n        return 0\n        return 1\n"
        s2 = "def f():\n    if cond:\n        return 0\n"
        s3 = "def f():\n    if cond:\n"
        ep = AgentEpisode(
            episode_id="ep_term",
            goal="Edit python function",
            outcome="success",
            steps=[
                AgentStep("t1", s1, action="del_line_a", scope="mod.py"),
                AgentStep("t2", s2, action="del_line_b", scope="mod.py"),
                AgentStep("t3", s3, action="stop", scope="mod.py"),
            ],
        )
        store = compile_lossless([ep], adapter="terminal")
        audit = store.audit_coverage()
        self.assertTrue(audit.passed, audit)
        diffs = [u for u in store.units if u.kind == "diff_unit"]
        self.assertEqual(len(diffs), 2, "Distinct removal-only diffs must both be preserved!")

    def test_prose_isolated_verify_and_augment_and_refutation_recovery(self) -> None:
        ep = AgentEpisode(
            episode_id="ep_ops",
            goal="Check webhook key",
            outcome="success",
            steps=[
                AgentStep(
                    "s1",
                    {"service": "billing", "webhook_id": "whsec_42", "region": "us-east-1"},
                    action="inspect",
                    scope="billing/webhooks",
                )
            ],
        )
        store = compile_lossless([ep], adapter="structured")
        secret_verifier_prose = "VERIFIER_SECRET_LEAK_SENTINEL_DO_NOT_FORWARD"
        fake_llm = _MockLLM(
            [
                # Call 1: Verifier outputs prose obligations + tool call
                {
                    "obligations": [secret_verifier_prose],
                    "priority_ids": ["U1"],
                    "decision": "FETCH_MISSING",
                    "tool_calls": [{"name": "grep_archive", "arguments": {"pattern": "whsec_42"}}],
                },
                # Call 2: Answerer returns empty answer on abstention -> must trigger Zero-Empty Refutation Recovery!
                {
                    "reasoning": "The archive contains whsec_42 in us-east-1. No eu-west-1 endpoint exists in the entire archive.",
                    "answer": "ABSENT",
                    "cited_unit_ids": [],
                    "pred_abstained": True,
                },
            ]
        )
        reader = MemCompileReader(store, llm=fake_llm)
        ans = reader.answer("Does billing have an eu-west-1 webhook?", verify=True)

        self.assertTrue(ans.verifier_triggered)
        self.assertEqual(ans.usage["calls"], 2)
        # Proposition 1: Answerer MUST NEVER see verifier prose!
        answerer_prompt_str = json.dumps(fake_llm.calls[1]["user"])
        self.assertNotIn(secret_verifier_prose, answerer_prompt_str)
        # Zero-Empty Refutation Recovery: bare "ABSENT" replaced with concrete factual sentence
        self.assertTrue(ans.abstained)
        self.assertNotEqual(ans.text.upper(), "ABSENT")
        self.assertIn("eu-west-1", ans.text)

    def test_axis1_and_axis2_llm_enrichment_preserves_lossless_body(self) -> None:
        ep = AgentEpisode(
            episode_id="ep_enrich",
            goal="Deploy service",
            outcome="success",
            steps=[AgentStep("s1", {"env": "prod", "version": "v2.4.1"}, action="deploy", scope="deploy/prod")],
        )
        store = compile_lossless([ep], adapter="structured")
        orig_bodies = {u.unit_id: u.body for u in store.units}
        fake_llm = _MockLLM(
            [
                {"scope": "deploy/prod", "summary": "Production deploy metadata", "aliases": ["release", "rollout"]}
                for _ in range(len(store.units) + 4)
            ]
        )
        enriched = store.enrich(llm=fake_llm, anchors=True, playbooks=True, workers=1)
        # Lossless body invariant: Axis 1 NEVER mutates original compiled body!
        for uid, body in orig_bodies.items():
            self.assertEqual(enriched.units_by_id[uid].body, body)
        self.assertTrue(enriched.audit_coverage().passed)

    def test_openai_mcp_langchain_tools_and_cli(self) -> None:
        ep = AgentEpisode(
            episode_id="ep_tools",
            goal="Rotate token",
            outcome="success",
            steps=[AgentStep("s1", {"token": "tok_9911", "owner": "secops"}, action="rotate", scope="secops/tokens")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "episodes.jsonl"
            db = Path(tmp) / "tools.sqlite"
            inp.write_text(json.dumps(ep.to_dict()) + "\n", encoding="utf-8")

            # CLI compile + audit + grep
            self.assertEqual(cli_main(["compile", str(inp), "--out", str(db), "--adapter", "structured"]), 0)
            self.assertEqual(cli_main(["audit", str(db)]), 0)
            self.assertEqual(cli_main(["grep", str(db), "tok_9911"]), 0)

            store = MemCompileStore.open(db)
            self.assertEqual(len(openai_tool_schemas(store)), 5)

            # OpenAI dispatch
            msg = dispatch_openai_tool_call(
                store,
                {"id": "c1", "function": {"name": "grep_archive", "arguments": json.dumps({"literal": "tok_9911"})}},
            )
            w_oa = json.loads(msg["content"])["matches"][0]["witness"]

            # MCP JSON-RPC stdio
            mcp = MemCompileMCPServer(store)
            buf_in = io.StringIO(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "grep_archive", "arguments": {"literal": "tok_9911"}}})
                + "\n"
            )
            buf_out = io.StringIO()
            mcp.serve_stdio(stdin=buf_in, stdout=buf_out)
            resps = [json.loads(line) for line in buf_out.getvalue().splitlines() if line.strip()]
            w_mcp = resps[1]["result"]["structuredContent"]["matches"][0]["witness"]

            # LangChain shim/tool
            lc = {t.name: t for t in as_langchain_tools(store)}
            w_lc = json.loads(lc["grep_archive"].invoke({"literal": "tok_9911"}))["matches"][0]["witness"]

            self.assertEqual(w_oa, w_mcp)
            self.assertEqual(w_oa, w_lc)
            self.assertEqual(MemCompileToolkit(store).call("read_evidence", w_oa)["verbatim"], "tok_9911")

    def test_hf_space_helpers_offline(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "huggingface/space"))
        try:
            import app as hf_app  # type: ignore

            st, summary = hf_app.compile_from_inputs("Browser Agent (Enterprise Approval Form)", "", "auto")
            self.assertTrue(summary["theorem_1_audit"]["passed"])
            out = hf_app.run_search_and_grep(st, "Which button is between 'Save Draft' and 'Approve & Release Funds'?", "FIN-POL-8842")
            self.assertEqual(out["archive_grep"]["status"], "FOUND")
            self.assertEqual(out["archive_grep"]["matches"][0]["resolved_verbatim"], "FIN-POL-8842")
        finally:
            sys.path.pop(0)

    def test_examples_benchmarks_and_hf_dry_run_end_to_end(self) -> None:
        for script in [
            REPO_ROOT / "examples/01_quickstart_browser_agent.py",
            REPO_ROOT / "examples/02_coding_agent_memory.py",
            REPO_ROOT / "examples/03_openai_tools_and_mcp_server.py",
        ]:
            res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{script.name} failed:\n{res.stdout}\n{res.stderr}")

        bench = subprocess.run(
            [sys.executable, str(REPO_ROOT / "benchmarks/longmemeval_v2/tables.py"), "--all", "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bench.returncode, 0, f"tables.py failed:\n{bench.stdout}\n{bench.stderr}")

        with tempfile.TemporaryDirectory() as tmp:
            # Verify deploy_hf.py NEVER deletes unrelated user files in --build-dir!
            sentinel = Path(tmp) / "keep_me.txt"
            sentinel.write_text("do not delete", encoding="utf-8")
            hf = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deploy_hf.py"),
                    "--namespace",
                    "rancheng",
                    "--release",
                    "v0.1.0",
                    "--build-dir",
                    tmp,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(hf.returncode, 0, f"deploy_hf.py failed:\n{hf.stdout}\n{hf.stderr}")
            self.assertTrue(sentinel.exists(), "deploy_hf.py deleted unrelated file in --build-dir!")
            self.assertTrue((Path(tmp) / "memcompile_hf_manifest.json").exists())
            self.assertTrue((Path(tmp) / "memcompile_hf_space/app.py").exists())
            self.assertTrue((Path(tmp) / "memcompile_hf_dataset/FINAL_LOCKED_302_ANALYSIS.json").exists())

    def test_unicode_witness_key_collision_scoped_absence_and_ssrf_guard(self) -> None:
        # 1. Unicode casefold length expansion ("ßX") + dotted/nested key collision!
        ep = AgentEpisode(
            episode_id="ep_edge",
            goal="Verify exact byte offsets and collision-free keys",
            outcome="success",
            steps=[
                AgentStep("s1", {"a.b": "ßX_LITERAL", "a": {"b": "NESTED_VAL"}}, action="noop", scope="scope_alpha"),
                AgentStep("s2", {"note": "ONLY_IN_BETA"}, action="noop", scope="scope_beta"),
            ],
        )
        store = compile_lossless([ep], adapter="structured")
        g_uni = store.grep_archive("x_literal", case_sensitive=False)
        self.assertEqual(g_uni.status, "FOUND")
        self.assertEqual(store.resolve(g_uni.matches[0].witness), "X_LITERAL")

        g_nested = store.grep_archive("NESTED_VAL")
        self.assertEqual(g_nested.status, "FOUND")
        self.assertEqual(store.resolve(g_nested.matches[0].witness), "NESTED_VAL")
        self.assertNotEqual(g_uni.matches[0].witness.field_path, g_nested.matches[0].witness.field_path)

        # 2. Scoped grep miss MUST return ABSENT_IN_SCOPE (never ABSENT_IN_ENTIRE_ARCHIVE!)
        g_scoped = store.grep_archive("ONLY_IN_BETA", scope="scope_alpha")
        self.assertEqual(g_scoped.status, "ABSENT_IN_SCOPE")
        self.assertEqual(g_scoped.searched_scope, "scope_alpha")

        # 3. Verifier grep pattern text MUST NEVER leak into answerer prompt on zero-hit miss!
        leak_pattern = "VERIFIER_ZERO_HIT_PATTERN_LEAK"
        fake_llm = _MockLLM(
            [
                {
                    "obligations": ["check beta"],
                    "priority_ids": ["U1"],
                    "decision": "FETCH_MISSING",
                    "tool_calls": [{"name": "grep_archive", "arguments": {"pattern": leak_pattern}}],
                },
                {"reasoning": "Not present.", "answer": "Not found.", "cited_unit_ids": [], "pred_abstained": True},
            ]
        )
        MemCompileReader(store, llm=fake_llm).answer("Is something present?", verify=True, scope="scope_alpha")
        self.assertNotIn(leak_pattern, json.dumps(fake_llm.calls[1]["user"]))

        # 4. HF Space SSRF guard rejects arbitrary non-allowlisted outbound base URLs!
        sys.path.insert(0, str(REPO_ROOT / "huggingface/space"))
        try:
            import app as hf_app  # type: ignore

            with self.assertRaises(ValueError):
                hf_app.run_search_and_grep(
                    store, "q", "", api_base="http://169.254.169.254/latest", api_key="sk-test", model="gpt-4o-mini"
                )
        finally:
            sys.path.pop(0)

    def test_frozen_research_checksums_inside_repo(self) -> None:
        code_dir = REPO_ROOT / "benchmarks/longmemeval_v2/frozen_research_code"
        res = subprocess.run(
            ["sha256sum", "-c", "../FROZEN_CODE_V21.sha256", "../FROZEN_CODE_V5.sha256", "../FROZEN_CODE_V6.sha256"],
            cwd=str(code_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Frozen research SHA-256 verification failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
