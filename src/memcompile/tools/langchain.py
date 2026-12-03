"""LangChain StructuredTool adapter for MemCompileStore (optional dependency `langchain-core`)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from ..store import MemCompileStore
from .registry import MemCompileToolkit, ToolSpec


class _LiteTool:
    """Minimal LangChain-compatible invoke() shim used when `langchain-core` is not installed."""

    def __init__(self, spec: ToolSpec):
        self.name = spec.name
        self.description = spec.description
        self.parameters = spec.parameters
        self._func = spec.handler

    def invoke(self, tool_input: Dict[str, Any]) -> str:
        return json.dumps(self._func(**tool_input), ensure_ascii=False)

    def __call__(self, **kwargs: Any) -> str:
        return self.invoke(kwargs)


def _build_pydantic_args_schema(spec: ToolSpec) -> Any:
    """Build a typed Pydantic BaseModel from `spec.parameters` so LangChain gets exact named arguments."""
    from pydantic import Field, create_model  # type: ignore

    type_map = {"string": str, "integer": int, "boolean": bool, "number": float}
    props = spec.parameters.get("properties") or {}
    required = set(spec.parameters.get("required") or [])
    fields: Dict[str, Tuple[Any, Any]] = {}
    for pname, pdef in props.items():
        py_t: Any = type_map.get(str(pdef.get("type", "string")), str)
        desc = str(pdef.get("description", ""))
        if pname in required:
            fields[pname] = (py_t, Field(..., description=desc))
        else:
            default = pdef.get("default", None)
            fields[pname] = (Optional[py_t] if default is None else py_t, Field(default=default, description=desc))
    return create_model(f"MemCompile_{spec.name}_Args", **fields)


def as_langchain_tools(store: MemCompileStore, *, require_langchain: bool = False) -> List[Any]:
    """Return LangChain `StructuredTool` objects with typed schemas (or `_LiteTool` shims if `require_langchain=False`)."""
    tk = MemCompileToolkit(store)
    try:
        from langchain_core.tools import StructuredTool  # type: ignore
    except ImportError:
        if require_langchain:
            raise ImportError(
                "LangChain integration requires `langchain-core` and `pydantic`. "
                "Install with: pip install 'memcompile[langchain]'"
            ) from None
        return [_LiteTool(spec) for spec in tk.specs]

    tools: List[Any] = []
    for spec in tk.specs:
        def _make_fn(handler: Any) -> Any:
            def _wrapped(**kwargs: Any) -> str:
                return json.dumps(handler(**kwargs), ensure_ascii=False)
            return _wrapped

        tools.append(
            StructuredTool.from_function(
                func=_make_fn(spec.handler),
                name=spec.name,
                description=spec.description,
                args_schema=_build_pydantic_args_schema(spec),
            )
        )
    return tools
