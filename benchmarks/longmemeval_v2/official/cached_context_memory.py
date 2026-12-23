"""Memory backend for the official LongMemEval-V2 harness that serves precomputed contexts.

The contexts are produced beforehand by a memory system that sees the 100 inserted trajectories and
the question text only (see README.md in this directory). Serving them from a cache lets the 9B
reader have the whole GPU; the latency the harness records for this backend is therefore NOT the
latency of the memory system, which is measured separately.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from memory_modules.memory import Memory, MemoryContextItem, register_memory, require


@register_memory
class CachedContextMemory(Memory):
    memory_type = "cached_context"

    def __init__(self, memory_params: dict[str, object]) -> None:
        super().__init__(memory_params)
        self._ctx: dict[str, str] = {}
        for p in memory_params["cache_paths"]:  # type: ignore[union-attr]
            with Path(p).open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self._ctx[row["qkey"]] = row["context"]
        self.inserted = 0

    def insert(self, trajectory: dict[str, object]) -> None:
        self.inserted += 1

    def query(self, query: str, query_image: str | None = None) -> list[MemoryContextItem]:
        key = hashlib.sha1(query.strip().encode("utf-8")).hexdigest()
        require(key in self._ctx, f"no cached context for question: {query[:80]!r}")
        text = self._ctx[key]
        return [{"type": "text", "value": text}] if text.strip() else []
