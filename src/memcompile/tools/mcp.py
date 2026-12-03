"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for MemCompileStore."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional, TextIO

from ..store import MemCompileStore
from .registry import MemCompileToolkit

MCP_PROTOCOL_VERSION = "2024-11-05"


class MemCompileMCPServer:
    """Standards-compliant JSON-RPC 2.0 MCP server exposing MemCompileStore tools over stdio."""

    def __init__(self, store: MemCompileStore, *, server_name: str = "memcompile", server_version: str = "0.1.0"):
        self.toolkit = MemCompileToolkit(store)
        self.server_name = server_name
        self.server_version = server_version

    def handle_request(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request dict; returns None for notifications."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") if isinstance(request.get("params"), dict) else {}

        if method == "notifications/initialized":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": spec.name,
                            "description": spec.description,
                            "inputSchema": spec.parameters,
                        }
                        for spec in self.toolkit.specs
                    ]
                },
            }
        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                out = self.toolkit.call(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "structuredContent": out,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP requests over stdio until EOF."""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp: Optional[Dict[str, Any]] = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                resp = self.handle_request(req)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
