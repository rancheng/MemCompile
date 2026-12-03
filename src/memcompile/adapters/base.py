"""Base adapter protocol and shared normalization helpers."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Protocol, Tuple

from ..models import AgentEpisode, AgentStep, ProjectedLine, Stream

_SCOPE_NOISE = frozenset({
    "now", "nav", "ui", "classic", "params", "target", "do", "html", "php", "index",
    "id", "sysparm", "view", "key", "www", "http", "https", "en", "v1", "v2",
})


def humanize_scope(scope: str) -> str:
    """Turn URL/file/route slugs into clean searchable words."""
    if not scope:
        return ""
    base = scope.split("?", 1)[0]
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", base)
    toks = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", s) if len(t) >= 2]
    clean = [t for t in toks if t not in _SCOPE_NOISE and not t.isdigit() and len(t) <= 32]
    return " ".join(dict.fromkeys(clean))[:100]


def _escape_ptr(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def flatten_fields(value: Any, prefix: str = "observation") -> List[Tuple[str, str]]:
    """Flatten arbitrary JSON observations into collision-free RFC-6901-style `(field_path, text)` pairs."""
    if isinstance(value, str):
        return [(prefix, value)]
    if isinstance(value, dict):
        out: List[Tuple[str, str]] = []
        for k in sorted(value.keys(), key=str):
            seg = _escape_ptr(str(k))
            sub = f"{prefix}/{seg}" if prefix else seg
            out.extend(flatten_fields(value[k], sub))
        return out
    if isinstance(value, list):
        if all(isinstance(x, str) for x in value):
            return [(prefix, "\n".join(value))]
        out = []
        for i, item in enumerate(value):
            out.extend(flatten_fields(item, f"{prefix}/{i}"))
        return out
    if value is None:
        return []
    return [(prefix, json.dumps(value, ensure_ascii=False))]


def line_byte_spans(text: str) -> List[Tuple[int, str, int, int]]:
    """Return `(1_based_line_no, raw_line_no_nl, utf8_byte_start, utf8_byte_end)` preserving exact offsets."""
    raw_bytes = text.encode("utf-8")
    out: List[Tuple[int, str, int, int]] = []
    pos = 0
    line_no = 1
    n = len(raw_bytes)
    while pos < n:
        nl = raw_bytes.find(b"\n", pos)
        if nl == -1:
            end = n
            nxt = n
        else:
            end = nl
            nxt = nl + 1
        # Strip trailing \r for display while keeping byte_end tight to content
        c_end = end - 1 if (end > pos and raw_bytes[end - 1 : end] == b"\r") else end
        line_str = raw_bytes[pos:c_end].decode("utf-8", errors="replace")
        out.append((line_no, line_str, pos, c_end))
        pos = nxt
        line_no += 1
    return out


class Adapter(Protocol):
    """Domain-general projection protocol from raw agent steps into deterministic streams."""

    name: str
    version: str

    def project(self, episode: AgentEpisode, step: AgentStep) -> Iterable[Stream]:
        ...
