"""Shared, zero-dependency tool registry backed by MemCompileStore."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..models import Witness
from ..store import MemCompileStore


@dataclass(frozen=True)
class ToolSpec:
    """Framework-agnostic tool specification with JSON Schema parameters."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Dict[str, Any]]


class MemCompileToolkit:
    """Shared tool registry exposing MemCompileStore to OpenAI, Anthropic, MCP, and LangChain."""

    def __init__(self, store: MemCompileStore):
        self.store = store
        self._specs: Dict[str, ToolSpec] = {
            spec.name: spec
            for spec in (
                ToolSpec(
                    name="search_units",
                    description=(
                        "Search compiled lossless memory units using 4-channel stratified BM25 "
                        "(observation, schema, change, procedure). Returns verbatim units with exact archive witnesses."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Natural language or keyword query."},
                            "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 6},
                            "scope": {"type": "string", "description": "Optional scope/page/module substring filter."},
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                    handler=self.search_units,
                ),
                ToolSpec(
                    name="grep_archive",
                    description=(
                        "Run an exact literal substring scan across 100% of raw immutable archive bytes "
                        "(including lines stripped by denoising). Zero matches proves global absence."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "literal": {"type": "string", "description": "Exact substring to search for."},
                            "scope": {"type": "string", "description": "Optional scope substring filter."},
                            "case_sensitive": {"type": "boolean", "default": False},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 25, "default": 5},
                        },
                        "required": ["literal"],
                        "additionalProperties": False,
                    },
                    handler=self.grep_archive,
                ),
                ToolSpec(
                    name="read_evidence",
                    description=(
                        "Resolve an exact Witness pointer (episode_id, step_id, field_path, byte_start, byte_end) "
                        "back to its verbatim UTF-8 bytes in the immutable archive."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "episode_id": {"type": "string"},
                            "step_id": {"type": "string"},
                            "field_path": {"type": "string", "default": "observation"},
                            "byte_start": {"type": "integer", "minimum": 0, "default": 0},
                            "byte_end": {"type": "integer", "minimum": 0, "default": 0},
                            "line_start": {"type": "integer", "minimum": 0, "default": 0},
                            "line_end": {"type": "integer", "minimum": 0, "default": 0},
                        },
                        "required": ["episode_id", "step_id"],
                        "additionalProperties": False,
                    },
                    handler=self.read_evidence,
                ),
                ToolSpec(
                    name="get_surface_units",
                    description="Retrieve compiled units associated with a specific scope, page, route, or module.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "scope_query": {"type": "string", "description": "Scope, route, or module name."},
                            "keyword": {"type": "string", "default": ""},
                            "k": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4},
                        },
                        "required": ["scope_query"],
                        "additionalProperties": False,
                    },
                    handler=self.get_surface_units,
                ),
                ToolSpec(
                    name="find_between",
                    description="Return verbatim lines strictly between two sibling anchors across the full archive.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "anchor_a": {"type": "string"},
                            "anchor_b": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
                        },
                        "required": ["anchor_a", "anchor_b"],
                        "additionalProperties": False,
                    },
                    handler=self.find_between,
                ),
            )
        }

    @property
    def specs(self) -> List[ToolSpec]:
        return list(self._specs.values())

    def call(self, name: str, arguments: Optional[Dict[str, Any] | str] = None) -> Dict[str, Any]:
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown MemCompile tool {name!r}; available: {sorted(self._specs)}")
        if isinstance(arguments, str):
            parsed = json.loads(arguments) if arguments.strip() else {}
        elif arguments is None:
            parsed = {}
        else:
            parsed = dict(arguments)
        return spec.handler(**parsed)

    # --- Tool Handlers ---
    def search_units(self, query: str, k: int = 6, scope: Optional[str] = None) -> Dict[str, Any]:
        hits = self.store.search(query, k=int(k), scope=scope)
        return {
            "query": query,
            "count": len(hits),
            "hits": [
                {
                    "unit_id": h.unit.unit_id,
                    "channel": h.channel,
                    "kind": h.unit.kind,
                    "scope": h.unit.scope,
                    "score": round(h.score, 4),
                    "derived_prefix": h.unit.derived_prefix or None,
                    "body": h.unit.body,
                    "witnesses": [w.to_dict() for w in h.unit.witnesses[:3]],
                }
                for h in hits
            ],
        }

    def grep_archive(
        self,
        literal: str,
        scope: Optional[str] = None,
        case_sensitive: bool = False,
        limit: int = 5,
    ) -> Dict[str, Any]:
        res = self.store.grep_archive(literal, scope=scope, case_sensitive=bool(case_sensitive), limit=int(limit))
        return {
            "pattern": res.pattern,
            "status": res.status,
            "searched_scope": res.searched_scope,
            "total_matching_steps": res.total_matching_steps,
            "total_archive_steps": res.total_archive_steps,
            "matches": [
                {
                    "witness": m.witness.to_dict(),
                    "scope": m.scope,
                    "outcome": m.outcome,
                    "matched_text": m.matched_text,
                    "context": m.context,
                }
                for m in res.matches
            ],
        }

    def read_evidence(
        self,
        episode_id: str,
        step_id: str,
        field_path: str = "observation",
        byte_start: int = 0,
        byte_end: int = 0,
        line_start: int = 0,
        line_end: int = 0,
    ) -> Dict[str, Any]:
        w = Witness(
            episode_id=episode_id,
            step_id=step_id,
            field_path=field_path,
            byte_start=int(byte_start),
            byte_end=int(byte_end),
            line_start=int(line_start),
            line_end=int(line_end),
        )
        verbatim = self.store.resolve(w)
        return {"witness": w.to_dict(), "verbatim": verbatim}

    def get_surface_units(self, scope_query: str, keyword: str = "", k: int = 4) -> Dict[str, Any]:
        units = self.store.get_surface_units(scope_query, keyword, k=int(k))
        return {
            "scope_query": scope_query,
            "keyword": keyword,
            "count": len(units),
            "units": [
                {
                    "unit_id": u.unit_id,
                    "channel": u.channel,
                    "kind": u.kind,
                    "scope": u.scope,
                    "body": u.body,
                    "witnesses": [w.to_dict() for w in u.witnesses[:2]],
                }
                for u in units
            ],
        }

    def find_between(self, anchor_a: str, anchor_b: str, limit: int = 3) -> Dict[str, Any]:
        spans = self.store.find_between(anchor_a, anchor_b, limit=int(limit))
        return {"anchor_a": anchor_a, "anchor_b": anchor_b, "count": len(spans), "spans": spans}
