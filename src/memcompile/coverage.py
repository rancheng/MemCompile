"""Executable verification of Theorem 1 (Per-Scope Line and Adjacent-Bigram Completeness)."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Sequence, Tuple

from .adapters import Adapter, get_adapter
from .models import AgentEpisode, CoverageAudit, MemoryUnit

_LINE_NO_RE = re.compile(r"^L\d+:\s*")


def _extract_unit_norms(unit: MemoryUnit, adapter_name: str) -> list[str]:
    """Re-derive normalized line sequence directly from persisted unit body (skipping line 0 header)."""
    body_lines = unit.body.splitlines()[1:]  # Line 0 is [OBS ...] header
    if adapter_name == "terminal":
        return list(body_lines)
    if adapter_name == "browser":
        return [re.sub(r"\s+", " ", _LINE_NO_RE.sub("", ln)).strip().casefold() for ln in body_lines]
    return [re.sub(r"\s+", " ", ln).strip().casefold() for ln in body_lines]


def audit_bigram_coverage(
    episodes: Sequence[AgentEpisode],
    units: Sequence[MemoryUnit],
    *,
    adapter: str | Adapter = "structured",
) -> CoverageAudit:
    """Independently re-project source episodes and verify every line & adjacent pair is persisted in `units`."""
    adp = get_adapter(adapter)
    persisted_lines: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    persisted_pairs: Dict[Tuple[str, str], set[Tuple[str, str]]] = defaultdict(set)

    for u in units:
        if u.kind != "obs_unit":
            continue
        st_type = str(u.metadata.get("stream_type", ""))
        key = (u.scope, st_type)
        norms = _extract_unit_norms(u, adp.name)
        persisted_lines[key].update(norms)
        for i in range(len(norms) - 1):
            persisted_pairs[key].add((norms[i], norms[i + 1]))

    source_lines: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    source_pairs: Dict[Tuple[str, str], set[Tuple[str, str]]] = defaultdict(set)

    for ep in episodes:
        for step in ep.steps:
            for st in adp.project(ep, step):
                key = (st.scope, st.stream_type)
                norms = [pl.norm_key for pl in st.lines]
                source_lines[key].update(norms)
                for i in range(len(norms) - 1):
                    source_pairs[key].add((norms[i], norms[i + 1]))

    total_l = sum(len(s) for s in source_lines.values())
    total_p = sum(len(s) for s in source_pairs.values())
    miss_l = 0
    miss_p = 0
    samples: list[str] = []

    for key, sl in source_lines.items():
        pl = persisted_lines.get(key, set())
        diff_l = sl - pl
        miss_l += len(diff_l)
        for item in list(diff_l)[:3]:
            if len(samples) < 5:
                samples.append(f"LINE[{key[0]}]: {item[:80]}")

    for key, sp in source_pairs.items():
        pp = persisted_pairs.get(key, set())
        diff_p = sp - pp
        miss_p += len(diff_p)
        for a, b in list(diff_p)[:3]:
            if len(samples) < 5:
                samples.append(f"PAIR[{key[0]}]: {a[:40]} -> {b[:40]}")

    return CoverageAudit(
        passed=(miss_l == 0 and miss_p == 0),
        scopes_checked=len(source_lines),
        total_source_lines=total_l,
        total_source_pairs=total_p,
        missing_lines=miss_l,
        missing_pairs=miss_p,
        sample_missing=tuple(samples),
    )
