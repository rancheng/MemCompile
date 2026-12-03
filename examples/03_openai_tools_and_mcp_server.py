#!/usr/bin/env python3
"""Example 3: Plug-and-Play OpenAI Tools, MCP JSON-RPC Server, and LangChain Adapter.

All three surfaces back onto the identical SQLite MemCompileStore and resolve the exact same
verbatim archive witness. Strictly zero external dependencies required!
"""
from __future__ import annotations

import argparse
import io
import json
import tempfile
from pathlib import Path

from memcompile import (
    AgentEpisode,
    AgentStep,
    MemCompileMCPServer,
    MemCompileStore,
    as_langchain_tools,
    compile_lossless,
    dispatch_openai_tool_call,
    openai_tool_schemas,
)


def build_store(db_path: Path) -> MemCompileStore:
    episodes = [
        AgentEpisode(
            episode_id="ops_ep_01",
            goal="Rotate production webhook signing secret",
            outcome="success",
            steps=[
                AgentStep(
                    step_id="s1",
                    scope="settings/webhooks",
                    observation={
                        "service": "payments-gateway",
                        "active_secret_id": "whsec_live_9821",
                        "rotation_window_hours": "24",
                        "alert_channel": "#secops-webhooks",
                    },
                    action="rotate_secret(service='payments-gateway')",
                ),
                AgentStep(
                    step_id="s2",
                    scope="settings/webhooks",
                    observation={
                        "service": "payments-gateway",
                        "active_secret_id": "whsec_live_9940",
                        "previous_secret_grace_hours": "24",
                        "alert_channel": "#secops-webhooks",
                    },
                    action="verify_delivery(status=200)",
                ),
            ],
        )
    ]
    compile_lossless(episodes, adapter="structured", path=db_path)
    return MemCompileStore.open(db_path)


def run_openai_demo(store: MemCompileStore) -> dict:
    schemas = openai_tool_schemas(store)
    grep_msg = dispatch_openai_tool_call(
        store,
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "grep_archive", "arguments": json.dumps({"literal": "whsec_live_9940"})},
        },
    )
    witness = json.loads(grep_msg["content"])["matches"][0]["witness"]
    ev_msg = dispatch_openai_tool_call(
        store,
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "read_evidence", "arguments": json.dumps(witness)},
        },
    )
    resolved = json.loads(ev_msg["content"])["verbatim"]
    assert resolved == "whsec_live_9940"
    print(f"[OPENAI]    schemas={len(schemas)} | resolved={resolved!r} | witness={witness['episode_id']}:{witness['step_id']}")
    return witness


def run_mcp_demo(store: MemCompileStore, serve_stdio: bool = False) -> dict:
    server = MemCompileMCPServer(store)
    if serve_stdio:
        server.serve_stdio()
        return {}
    # Simulate an in-process JSON-RPC 2.0 MCP client session over stdio buffers
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "grep_archive", "arguments": {"literal": "whsec_live_9940"}}},
    ]
    buf_in = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    buf_out = io.StringIO()
    server.serve_stdio(stdin=buf_in, stdout=buf_out)
    responses = [json.loads(line) for line in buf_out.getvalue().splitlines() if line.strip()]
    witness = responses[2]["result"]["structuredContent"]["matches"][0]["witness"]
    read_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "read_evidence", "arguments": witness}}
    )
    resolved = read_resp["result"]["structuredContent"]["verbatim"]
    assert resolved == "whsec_live_9940"
    print(f"[MCP]       tools={len(responses[1]['result']['tools'])} | resolved={resolved!r} | witness={witness['episode_id']}:{witness['step_id']}")
    return witness


def run_langchain_demo(store: MemCompileStore) -> dict:
    tools = {t.name: t for t in as_langchain_tools(store)}
    grep_out = json.loads(tools["grep_archive"].invoke({"literal": "whsec_live_9940"}))
    witness = grep_out["matches"][0]["witness"]
    ev_out = json.loads(tools["read_evidence"].invoke(witness))
    assert ev_out["verbatim"] == "whsec_live_9940"
    print(f"[LANGCHAIN] tools={len(tools)} | resolved={ev_out['verbatim']!r} | witness={witness['episode_id']}:{witness['step_id']}")
    return witness


def main() -> int:
    parser = argparse.ArgumentParser(description="MemCompile Example 3: OpenAI Tools, MCP Server, LangChain")
    parser.add_argument("--mcp", action="store_true", help="Run live JSON-RPC 2.0 MCP server on stdin/stdout")
    parser.add_argument("--langchain", action="store_true", help="Run LangChain tool demo only")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        store = build_store(Path(tmp) / "ops.sqlite")
        if args.mcp:
            run_mcp_demo(store, serve_stdio=True)
            return 0
        if args.langchain:
            run_langchain_demo(store)
            return 0
        w1 = run_openai_demo(store)
        w2 = run_mcp_demo(store, serve_stdio=False)
        w3 = run_langchain_demo(store)
        assert w1 == w2 == w3
        print("[PARITY]    OpenAI, MCP, and LangChain resolved the exact identical witness!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
