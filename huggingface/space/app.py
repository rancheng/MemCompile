"""Hugging Face Spaces interactive demo for MemCompile (CPU Basic, zero GPU required).

Run locally:
    pip install 'memcompile[hf]'
    python huggingface/space/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Allow running directly from repo checkout or Hugging Face Space root
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if _REPO_SRC.exists() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from memcompile import (
    AgentEpisode,
    AgentStep,
    MemCompileReader,
    MemCompileStore,
    OpenAICompatibleLLM,
    compile_lossless,
)

ALLOWED_PROVIDER_URLS: Dict[str, str] = {
    "OpenAI (https://api.openai.com/v1)": "https://api.openai.com/v1",
    "Anthropic (https://api.anthropic.com/v1)": "https://api.anthropic.com/v1",
    "Together AI (https://api.together.xyz/v1)": "https://api.together.xyz/v1",
    "OpenRouter (https://openrouter.ai/api/v1)": "https://openrouter.ai/api/v1",
}


def preset_episodes(preset: str) -> Tuple[List[AgentEpisode], str]:
    """Return built-in interactive trajectories and recommended adapter name."""
    if preset == "Coding Agent (Pytest Debugging)":
        repeated = "\n".join(f"tests/test_billing.py::test_case_{i:02d} PASSED" for i in range(1, 20))
        fail_log = (
            "=== pytest session ===\n"
            f"{repeated}\n"
            "tests/test_billing.py::test_proration_rounding FAILED\n"
            "def compute_proration(cents, days):\n"
            "    if days <= 0:\n"
            "        return 0\n"
            "        return round(cents * days / 30)\n"
            "E   AssertionError: expected 1667 cents for 10/30 days, got 0\n"
        )
        pass_log = (
            "WARNING: cache cleared\n"
            "=== pytest session ===\n"
            f"{repeated}\n"
            "tests/test_billing.py::test_proration_rounding PASSED\n"
            "def compute_proration(cents, days):\n"
            "    if days <= 0:\n"
            "        return 0\n"
            "    return round(cents * days / 30)\n"
            "20 passed in 0.31s\n"
        )
        return [
            AgentEpisode(
                episode_id="ci_fail_01",
                goal="Fix billing proration rounding bug",
                outcome="failure",
                steps=[AgentStep("t1", fail_log, action="edit(billing/proration.py)", scope="tests/test_billing.py")],
            ),
            AgentEpisode(
                episode_id="ci_pass_02",
                goal="Fix billing proration rounding bug",
                outcome="success",
                steps=[
                    AgentStep("t1", fail_log, action="edit(billing/proration.py)", scope="tests/test_billing.py"),
                    AgentStep("t2", pass_log, action="git_commit('Fix unreachable return')", scope="tests/test_billing.py"),
                ],
            ),
        ], "terminal"

    # Default: Browser Enterprise Approval Form
    padding = "\n".join(f"[4{i:02d}] row 'Audit Telemetry Row #{i:03d} verified'" for i in range(1, 55))
    deep = (
        "[901] heading 'Enterprise Procurement Approval'\n"
        "[902] textbox 'Purchase Order ID' value='PO-2026-4418'\n"
        "[903] combobox 'Approval Tier' value='VP-Finance'\n"
        "[904] button 'Save Draft'\n"
        "[905] button 'Escalate to Legal'\n"
        "[906] button 'Approve & Release Funds'\n"
        "[907] StaticText 'Policy Reference: FIN-POL-8842 (dual-signature above $50,000)'"
    )
    ax1 = f"RootWebArea 'Procurement Portal'\n[10] link 'Dashboard'\n{padding}\n{deep}\n"
    ax2 = (
        f"RootWebArea 'Procurement Portal'\n[09] alert 'Maintenance Window Saturday 02:00 UTC'\n"
        f"[10] link 'Dashboard'\n{padding}\n{deep}\n"
        "[908] status 'Escalation Ticket Created: LEG-9031'\n"
    )
    return [
        AgentEpisode(
            episode_id="browser_ep_01",
            goal="Escalate PO-2026-4418 to Legal",
            outcome="success",
            steps=[
                AgentStep("s1", {"url": "https://erp.internal/po/4418", "axtree": ax1}, action="click('Escalate to Legal')", scope="/po/4418"),
                AgentStep("s2", {"url": "https://erp.internal/po/4418", "axtree": ax2}, action="stop(ticket='LEG-9031')", scope="/po/4418"),
            ],
        )
    ], "browser"


def compile_from_inputs(preset: str, custom_json: str, adapter_override: str) -> Tuple[MemCompileStore, Dict[str, Any]]:
    """Compile either a preset or custom JSON episodes list and run Theorem 1 coverage audit."""
    if custom_json.strip():
        raw = json.loads(custom_json)
        items = raw if isinstance(raw, list) else raw.get("episodes", [raw])
        episodes = [AgentEpisode.from_dict(x) for x in items]
        adapter = adapter_override if adapter_override != "auto" else "structured"
    else:
        episodes, rec_adapter = preset_episodes(preset)
        adapter = rec_adapter if adapter_override == "auto" else adapter_override

    store = compile_lossless(episodes, adapter=adapter, extractive_playbooks=True)
    audit = store.audit_coverage()
    summary = {
        "adapter": store.adapter_name,
        "episodes": len(store.episodes),
        "compiled_units": len(store.units),
        "raw_windows_before_dedup": store.stats.get("raw_windows_before_dedup", 0),
        "retained_obs_units": store.stats.get("obs_units", 0),
        "archive_bytes": store.stats.get("archive_bytes", 0),
        "compiled_evidence_bytes": store.stats.get("compiled_evidence_bytes", 0),
        "compression_pct": store.stats.get("compression_pct", 0.0),
        "theorem_1_audit": audit.to_dict(),
    }
    return store, summary


def run_search_and_grep(
    store: MemCompileStore,
    question: str,
    grep_literal: str,
    *,
    api_base: str = "",
    api_key: str = "",
    model: str = "",
    verify: bool = False,
) -> Dict[str, Any]:
    """Execute offline 4-channel search, exact archive grep, and optional BYO-key grounded answer."""
    reader = MemCompileReader(store)
    pkt = reader.retrieve(question)
    out: Dict[str, Any] = {
        "stratified_hits": [
            {
                "unit_id": h.unit.unit_id,
                "channel": h.channel,
                "kind": h.unit.kind,
                "scope": h.unit.scope,
                "score": round(h.score, 4),
                "body": h.unit.body,
                "witness": h.unit.witnesses[0].to_dict() if h.unit.witnesses else None,
            }
            for h in pkt.hits[:6]
        ],
        "between_spans": list(pkt.between_spans),
    }
    if grep_literal.strip():
        g = store.grep_archive(grep_literal.strip())
        out["archive_grep"] = {
            "pattern": g.pattern,
            "status": g.status,
            "total_matching_steps": g.total_matching_steps,
            "total_archive_steps": g.total_archive_steps,
            "matches": [
                {
                    "witness": m.witness.to_dict(),
                    "resolved_verbatim": store.resolve(m.witness),
                    "context": m.context,
                }
                for m in g.matches
            ],
        }
    if api_key.strip() and model.strip():
        resolved_base = ALLOWED_PROVIDER_URLS.get(api_base, api_base.strip())
        if resolved_base not in ALLOWED_PROVIDER_URLS.values():
            raise ValueError(
                f"Disallowed provider URL in public Space demo: {resolved_base!r}. "
                f"Allowed providers: {sorted(ALLOWED_PROVIDER_URLS.values())}"
            )
        llm = OpenAICompatibleLLM(
            base_url=resolved_base,
            api_key=api_key.strip(),
            model=model.strip(),
        )
        ans = MemCompileReader(store, llm=llm).answer(question, verify=verify)
        out["grounded_answer"] = {
            "answer": ans.text,
            "reasoning": ans.reasoning,
            "abstained": ans.abstained,
            "verifier_triggered": ans.verifier_triggered,
            "usage": ans.usage,
            "citations": [w.to_dict() for w in ans.citations],
        }
    return out


def build_demo():
    import gradio as gr  # type: ignore

    with gr.Blocks(title="MemCompile — Lossless Write-Time Agent Memory") as demo:
        gr.Markdown(
            "# MemCompile: Lossless Write-Time Compilation for Agent Memory\n"
            "Inspect **Theorem 1 Bigram-Complete Compilation**, **4-Channel Stratified Retrieval**, "
            "**Exact Archive Grep & Witness Resolution**, and **Prose-Isolated Additive Verify-and-Augment**.\n"
            "*Runs 100% offline on CPU Basic (zero LLM calls required). Optional BYO API key stays in-session only.*"
        )
        store_state = gr.State(value=None)

        with gr.Row():
            preset = gr.Dropdown(
                choices=["Browser Agent (Enterprise Approval Form)", "Coding Agent (Pytest Debugging)"],
                value="Browser Agent (Enterprise Approval Form)",
                label="Preset Trajectory",
            )
            adapter = gr.Dropdown(choices=["auto", "browser", "terminal", "structured"], value="auto", label="Adapter")
        custom_json = gr.Textbox(label="Optional Custom Episodes JSON (overrides preset when non-empty)", lines=4)
        compile_btn = gr.Button("1. Compile Lossless Store & Verify Theorem 1", variant="primary")
        compile_out = gr.JSON(label="Compilation Stats & Theorem 1 Coverage Audit")

        with gr.Row():
            question = gr.Textbox(
                value="Which button is between 'Save Draft' and 'Approve & Release Funds'?",
                label="Query / Question",
            )
            grep_lit = gr.Textbox(value="FIN-POL-8842", label="Exact Archive Grep Literal (0 hits = global absence proof)")
        with gr.Accordion("Optional BYO Allowlisted LLM Provider (session-only, never persisted)", open=False):
            with gr.Row():
                api_base = gr.Dropdown(
                    choices=list(ALLOWED_PROVIDER_URLS.keys()),
                    value="OpenAI (https://api.openai.com/v1)",
                    label="Provider (HTTPS allowlisted)",
                )
                model_name = gr.Textbox(value="", label="Model (e.g. gpt-4o-mini or Qwen/Qwen3-4B-Instruct-2507)")
                api_key = gr.Textbox(value="", type="password", label="API Key (session-only)")
                use_verify = gr.Checkbox(value=False, label="Prose-Isolated Verify-and-Augment (2 calls)")

        query_btn = gr.Button("2. Search Units & Verify Archive Witnesses", variant="secondary")
        query_out = gr.JSON(label="4-Channel Stratified Hits, Archive Grep & Witness Resolution")

        def _on_compile(p: str, cj: str, ad: str):
            st, summary = compile_from_inputs(p, cj, ad)
            return st, summary

        def _on_query(st, q: str, gl: str, ab: str, ak: str, mn: str, vf: bool):
            if st is None:
                st, _ = compile_from_inputs("Browser Agent (Enterprise Approval Form)", "", "auto")
            return run_search_and_grep(st, q, gl, api_base=ab, api_key=ak, model=mn, verify=vf)

        compile_btn.click(_on_compile, inputs=[preset, custom_json, adapter], outputs=[store_state, compile_out])
        query_btn.click(
            _on_query,
            inputs=[store_state, question, grep_lit, api_base, api_key, model_name, use_verify],
            outputs=[query_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
