"""OpenAI Chat Completions / Responses compatible tool schemas and dispatcher."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from ..store import MemCompileStore
from .registry import MemCompileToolkit


def openai_tool_schemas(store: MemCompileStore) -> List[Dict[str, Any]]:
    """Return OpenAI Chat Completions `tools=[...]` JSON definitions."""
    tk = MemCompileToolkit(store)
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in tk.specs
    ]


def dispatch_openai_tool_call(store: MemCompileStore, tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one OpenAI-style `tool_call` dict and return a `role='tool'` message dict."""
    tk = MemCompileToolkit(store)
    fn = tool_call.get("function") or {}
    name = str(fn.get("name") or tool_call.get("name") or "")
    raw_args = fn.get("arguments") if "arguments" in fn else tool_call.get("arguments", {})
    result = tk.call(name, raw_args)
    return {
        "role": "tool",
        "tool_call_id": str(tool_call.get("id", "")),
        "name": name,
        "content": json.dumps(result, ensure_ascii=False),
    }


def dispatch_openai_tool_calls(store: MemCompileStore, tool_calls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Execute a batch of OpenAI `tool_calls` in order."""
    return [dispatch_openai_tool_call(store, tc) for tc in tool_calls]
