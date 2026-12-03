"""Domain-general adapters projecting raw agent steps into deterministic streams."""
from __future__ import annotations

from .base import Adapter, humanize_scope
from .browser import BrowserAXTreeAdapter
from .structured import StructuredAdapter
from .terminal import TerminalLogAdapter

_REGISTRY = {
    "structured": StructuredAdapter,
    "browser": BrowserAXTreeAdapter,
    "terminal": TerminalLogAdapter,
}


def get_adapter(adapter: str | Adapter = "structured") -> Adapter:
    if not isinstance(adapter, str):
        return adapter
    key = adapter.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown adapter {adapter!r}; expected one of {sorted(_REGISTRY)}")
    return _REGISTRY[key]()


__all__ = [
    "Adapter",
    "BrowserAXTreeAdapter",
    "StructuredAdapter",
    "TerminalLogAdapter",
    "get_adapter",
    "humanize_scope",
]
