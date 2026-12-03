"""Axis 1 Write-Time Compilation: Lossless Semantic Surface Anchoring."""
from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Sequence, Tuple

from .adapters import humanize_scope
from .llm import LLM
from .models import MemoryUnit

_ANCHOR_SYS = """You are an offline Write-Time Memory Compiler generating a concise, grounded Semantic Scope Anchor for one UI page, repository module, or tool scope from verbatim samples.
Do NOT invent features absent from the samples.
Return strict JSON:
{
  "scope_name": "Canonical human name of this page/module/view",
  "entity_type": "Primary object, workflow, or subsystem",
  "capabilities": "1-2 concise sentences listing major sections, controls, commands, or dynamic behaviors observed here."
}"""


def enrich_semantic_anchors(
    units: Sequence[MemoryUnit],
    llm: LLM,
    *,
    workers: int = 4,
) -> Tuple[List[MemoryUnit], Dict[str, Any]]:
    """Attach derived semantic retrieval prefixes per scope WITHOUT altering verbatim unit bodies."""
    t0 = time.perf_counter()
    by_scope: Dict[str, List[MemoryUnit]] = defaultdict(list)
    for u in units:
        if u.scope:
            by_scope[u.scope].append(u)

    scopes = sorted(by_scope.keys())
    anchors: Dict[str, Dict[str, str]] = {}
    prompt_toks = 0
    comp_toks = 0

    def _one(sc: str) -> Tuple[str, Dict[str, str], int, int]:
        sc_units = by_scope[sc]
        obs = [u.body[:450] for u in sc_units if u.kind == "obs_unit"][:4]
        diffs = [u.body[:320] for u in sc_units if u.kind in ("diff_unit", "edge_unit")][:3]
        schemas = [u.body[:600] for u in sc_units if u.kind == "schema_unit"][:2]
        payload = {
            "scope": sc,
            "scope_words": humanize_scope(sc),
            "schema_samples": schemas,
            "observation_samples": obs,
            "change_samples": diffs,
        }
        rep = llm.complete_json(_ANCHOR_SYS, payload, max_tokens=280)
        parsed = rep.parsed or {}
        return (
            sc,
            {
                "scope_name": str(parsed.get("scope_name", "")).strip()[:90],
                "entity_type": str(parsed.get("entity_type", "")).strip()[:60],
                "capabilities": str(parsed.get("capabilities", "")).strip()[:280],
            },
            rep.prompt_tokens,
            rep.completion_tokens,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_one, sc) for sc in scopes]
        for fut in as_completed(futs):
            sc, anc, pt, ct = fut.result()
            prompt_toks += pt
            comp_toks += ct
            if anc["scope_name"] or anc["capabilities"]:
                anchors[sc] = anc

    updated: List[MemoryUnit] = []
    n_tagged = 0
    for u in units:
        anc = anchors.get(u.scope)
        if anc and u.kind in ("schema_unit", "obs_unit", "diff_unit", "edge_unit"):
            if u.kind == "schema_unit":
                prefix = f"Scope: {anc['scope_name']} ({anc['entity_type']}) | Capabilities: {anc['capabilities']}"
            else:
                prefix = f"Scope: {anc['scope_name']} ({anc['entity_type']})"
            updated.append(
                MemoryUnit(
                    unit_id=u.unit_id,
                    kind=u.kind,
                    channel=u.channel,
                    scope=u.scope,
                    body=u.body,  # 100% verbatim untouched!
                    witnesses=u.witnesses,
                    derived_prefix=prefix,
                    visits=u.visits,
                    metadata=u.metadata,
                )
            )
            n_tagged += 1
        else:
            updated.append(u)

    stats = {
        "scopes_total": len(scopes),
        "scopes_anchored": len(anchors),
        "units_tagged": n_tagged,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return updated, stats
