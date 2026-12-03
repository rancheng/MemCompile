"""4-Channel Stratified Retrieval (observation, schema, change, procedure) and query parsing helpers."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..models import Channel, SearchHit
from .bm25 import BM25Index

_QUOTED_RE = re.compile(r"`([^`]{2,64})`|\"([^\"]{2,64})\"|'([^']{3,48})'")
_VS_RE = re.compile(r"\b([A-Z][A-Za-z0-9 /\-]{1,28})\s+vs\.?\s+([A-Z][A-Za-z0-9 /\-]{1,28})\b")
_COMMA_AND_RE = re.compile(
    r"\b(?:these|the|of|across|comparing|compare|between|among)\s+(?:three|four|five|two)?\s*"
    r"(?:forms?|pages?|tables?|grids?|views?|items?|options?|runs?|workflows?)?\s*"
    r"(?:\(([^()]{4,180})\)|([A-Z][A-Za-z0-9 /\-]{1,28}(?:,\s*[A-Z][A-Za-z0-9 /\-]{1,28})+(?:,?\s+and\s+[A-Z][A-Za-z0-9 /\-]{1,28})))",
    re.I,
)
_PROC_RE = re.compile(
    r"\b(workflow|workflows|procedure|action space|how many actions|module|modules|"
    r"typically|in order|what step remains|protocol|rebalance|onboard|compare two workflows|"
    r"which of the following shows the correct steps|work in first|try to use first|how to fix|debugging steps)\b",
    re.I,
)


def is_procedural_query(query: str) -> bool:
    return bool(_PROC_RE.search(query or ""))


def extract_quoted(query: str) -> List[str]:
    found: List[str] = []
    for m in _QUOTED_RE.finditer(query or ""):
        lit = next(g for g in m.groups() if g is not None).strip()
        if 2 <= len(lit) <= 64 and lit.casefold() not in {"unknown", "boxed", "true", "false", "yes", "no"}:
            if lit not in found:
                found.append(lit)
    return found[:6]


def extract_operands(query: str) -> List[str]:
    def _clean(items: List[str]) -> List[str]:
        out: List[str] = []
        for it in items:
            s = re.sub(r"^(?:and|or)\s+", "", it.strip(" \t\"'`().,;"), flags=re.I).strip()
            if 2 <= len(s) <= 45 and s not in out:
                out.append(s)
        return out

    m_vs = _VS_RE.findall(query or "")
    if m_vs:
        ops = _clean([x for pair in m_vs for x in pair])
        if len(ops) >= 2:
            return ops[:6]
    m = _COMMA_AND_RE.search(query or "")
    if m:
        grp = m.group(1) or m.group(2) or ""
        parts = _clean(re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+|/", grp))
        if len(parts) >= 2:
            return parts[:8]
    if re.search(r"\b(compare|comparing|both|difference|differences|between|either|neither|which of)\b", query or "", re.I):
        lits = extract_quoted(query)
        if len(lits) >= 2:
            return lits[:6]
    return []


def search_stratified(
    index: BM25Index,
    query: str,
    *,
    k: int = 9,
    scope: Optional[str] = None,
) -> Tuple[List[SearchHit], bool]:
    """4-channel balanced retrieval preventing verbose change diffs from drowning observations/schemas/procedures.

    Allocation at k=9:
      - Ordinary query   : observation(4) / schema(2) / change(2) / procedure(1)
      - Procedural query : procedure(3) / observation(3) / change(2) / schema(1)
    Empty buckets automatically backfill from remaining channels without duplicating unit IDs.
    """
    is_proc = is_procedural_query(query)
    per_ch: Dict[Channel, List[SearchHit]] = {
        "observation": index.search(query, k=max(6, k), channels={"observation"}, scope=scope),
        "schema": index.search(query, k=max(3, k // 2), channels={"schema"}, scope=scope),
        "change": index.search(query, k=max(4, k // 2), channels={"change"}, scope=scope),
        "procedure": index.search(query, k=max(4, k // 2), channels={"procedure"}, scope=scope),
    }

    if is_proc:
        primary: List[Tuple[Channel, int]] = [("procedure", 3), ("observation", 3), ("change", 2), ("schema", 1)]
        overflow_order: List[Channel] = ["procedure", "observation", "change", "schema"]
    else:
        primary = [("observation", 4), ("schema", 2), ("change", 2), ("procedure", 1)]
        overflow_order = ["observation", "change", "schema", "procedure"]

    merged: List[SearchHit] = []
    seen: set[str] = set()
    for ch, quota in primary:
        for h in per_ch[ch][:quota]:
            if h.unit.unit_id not in seen:
                seen.add(h.unit.unit_id)
                merged.append(h)
                if len(merged) >= k:
                    return _rerank_positions(merged), is_proc

    # Backfill if any bucket was empty or under quota
    for ch in overflow_order:
        for h in per_ch[ch]:
            if h.unit.unit_id not in seen:
                seen.add(h.unit.unit_id)
                merged.append(h)
                if len(merged) >= k:
                    return _rerank_positions(merged), is_proc

    return _rerank_positions(merged), is_proc


def _rerank_positions(hits: List[SearchHit]) -> List[SearchHit]:
    return [SearchHit(unit=h.unit, score=h.score, channel=h.channel, rank=i + 1) for i, h in enumerate(hits)]
