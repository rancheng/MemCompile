"""Axis 2 Write-Time Compilation: IDF-Rare Document Extraction & 2-Pass Recursive Playbooks/SOPs.

Supports BOTH:
  - Extractive offline mode (`llm=None`): zero-LLM clustering of pass/fail episodes into grounded SOPs.
  - LLM 2-pass recursive mode (`llm=LLM`): Pass-1 grounded playbooks -> Pass-2 consolidated SOPs + Workflow Matrix.
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import Adapter, get_adapter, humanize_scope
from .llm import LLM
from .models import AgentEpisode, MemoryUnit, Witness

_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "are", "was",
    "were", "will", "have", "has", "had", "not", "but", "all", "any", "can", "use", "using",
    "follow", "protocol", "task", "step", "steps", "page", "list", "new", "user", "create",
    "open", "click", "view", "one", "two", "three", "make", "sure", "find", "workflow",
    "module", "process", "handle", "record", "item", "system", "portal", "website",
})

_PASS1_SYS = """You are an offline Write-Time Procedural Memory Compiler analyzing ONE agent episode.
Compile a concise, verbatim-grounded Procedural Playbook capturing ONLY facts, modules/commands, rules, and steps present in the trace or read documents.
Return strict JSON (max 6 short items per list):
{
  "workflow_name": "Canonical task/procedure name",
  "first_module": "Exact first page, module, or command entered",
  "modules_in_order": ["Module/Command 1", "..."],
  "rules_and_criteria": ["Exact rules, thresholds, or error conditions observed"],
  "ordered_steps": ["Step 1: ...", "Step 2: ..."],
  "post_completion_steps": ["Verification or follow-up steps"],
  "outcome_lesson": "1 concise sentence explaining why the run succeeded or failed"
}"""

_PASS2_SYS = """You are a Recursive Write-Time Workflow Consolidator synthesizing MULTIPLE Pass-1 playbooks from the SAME task family (including success and failure runs).
Reconcile contradictions using successful runs and verified documents to emit ONE canonical SOP.
Return strict JSON (max 6 short items per list):
{
  "workflow_family": "Canonical workflow family name",
  "first_module": "Exact first page, module, or command",
  "modules_in_order": ["Module/Command 1", "..."],
  "canonical_rules": ["Verified rules and constraints"],
  "canonical_steps": ["Step 1: ...", "Step 2: ..."],
  "post_completion_steps": ["Final verification steps"],
  "failure_pitfalls": ["Mistakes observed in failed runs"]
}"""


def _norm_toks(text: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{3,}", text or "")
        if t.lower() not in _STOP and not t.isdigit()
    }


def extract_idf_rare_lines(
    episodes: Sequence[AgentEpisode],
    *,
    adapter: str | Adapter = "structured",
    max_df_frac: float = 0.15,
) -> Dict[str, List[str]]:
    """Domain-general IDF-rarity filter separating episode-specific SOPs/errors from global boilerplate."""
    adp = get_adapter(adapter)
    n_ep = max(1, len(episodes))
    max_df = max(2, int(max_df_frac * n_ep)) if n_ep >= 4 else n_ep
    df: Counter = Counter()
    per_ep: Dict[str, List[str]] = {}

    for ep in episodes:
        seen_list: List[str] = []
        seen_set: set[str] = set()
        for step in ep.steps:
            for st in adp.project(ep, step):
                for pl in st.lines:
                    txt = pl.text.strip()
                    alnum = sum(ch.isalnum() for ch in txt)
                    if (
                        len(txt) >= 24
                        and alnum >= 12
                        and alnum / len(txt) >= 0.45
                        and not re.match(r"^[=\-*_#~]{3,}", txt)
                        and txt not in seen_set
                    ):
                        seen_set.add(txt)
                        seen_list.append(txt)
        per_ep[ep.episode_id] = seen_list
        for ln in seen_set:
            df[ln] += 1

    return {eid: [ln for ln in lines if df[ln] <= max_df] for eid, lines in per_ep.items()}


def _cluster_records(records: List[Dict[str, Any]], *, sim_threshold: float = 0.28) -> List[List[Dict[str, Any]]]:
    tok_sets = [
        _norm_toks(
            f"{r.get('workflow_name', '')} {r.get('goal', '')[:160]} "
            f"{' '.join(r.get('modules_in_order') or [])}"
        )
        for r in records
    ]
    used = [False] * len(records)
    clusters: List[List[Dict[str, Any]]] = []
    for i, rec in enumerate(records):
        if used[i]:
            continue
        used[i] = True
        grp = [rec]
        base = tok_sets[i]
        for j in range(i + 1, len(records)):
            if used[j]:
                continue
            inter = len(base & tok_sets[j])
            union = max(1, len(base | tok_sets[j]))
            if inter >= 2 and (inter / union) >= sim_threshold:
                used[j] = True
                grp.append(records[j])
        clusters.append(grp)
    return clusters


def compile_playbooks(
    episodes: Sequence[AgentEpisode],
    *,
    adapter: str | Adapter = "structured",
    llm: Optional[LLM] = None,
    workers: int = 4,
) -> Tuple[List[MemoryUnit], Dict[str, Any]]:
    """Compile per-episode playbooks + cross-episode consolidated SOPs (extractive if llm=None, 2-pass LLM otherwise)."""
    t0 = time.perf_counter()
    rare_by_eid = extract_idf_rare_lines(episodes, adapter=adapter)
    eps = sorted(episodes, key=lambda e: e.episode_id)
    prompt_toks = 0
    comp_toks = 0
    pass1_records: List[Dict[str, Any]] = []

    if llm is None:
        # Extractive deterministic Pass 1 (zero LLM!)
        for ep in eps:
            actions = [str(s.action).strip() for s in ep.steps if s.action]
            scopes = list(dict.fromkeys((s.scope or "default") for s in ep.steps))
            rare = rare_by_eid.get(ep.episode_id, [])[:5]
            pass1_records.append({
                "episode_id": ep.episode_id,
                "outcome": ep.outcome,
                "goal": ep.goal[:300],
                "first_scope": scopes[0] if scopes else "default",
                "workflow_name": ep.goal[:100] or f"Episode {ep.episode_id}",
                "first_module": scopes[0] if scopes else "default",
                "modules_in_order": scopes[:8],
                "rules_and_criteria": rare,
                "ordered_steps": [f"{s.step_id}: {str(s.action).strip()[:120]}" for s in ep.steps if s.action][:10],
                "post_completion_steps": [],
                "outcome_lesson": f"Episode ended with outcome={ep.outcome} after {len(actions)} actions.",
                "first_step_id": ep.steps[0].step_id if ep.steps else "0",
            })
    else:
        def _p1(ep: AgentEpisode) -> Tuple[Optional[Dict[str, Any]], int, int]:
            trace = [
                f"{s.step_id} [{humanize_scope(s.scope or '') or (s.scope or 'default')}]: act={str(s.action or '')[:140]} | thought={s.thought[:200]}"
                for s in ep.steps[:32]
                if s.action or s.thought
            ]
            rare = rare_by_eid.get(ep.episode_id, [])
            packed, used_c = [], 0
            for ln in rare:
                if used_c + len(ln) > 3400:
                    break
                packed.append(ln[:240])
                used_c += len(ln[:240]) + 1
            payload = {
                "episode_id": ep.episode_id,
                "outcome": ep.outcome,
                "goal": ep.goal[:500],
                "step_trace": trace,
                "rare_documents_and_logs": packed,
            }
            rep = llm.complete_json(_PASS1_SYS, payload, max_tokens=1400)
            p = rep.parsed or {}
            if not (p.get("workflow_name") or p.get("ordered_steps")):
                return None, rep.prompt_tokens, rep.completion_tokens
            p["episode_id"] = ep.episode_id
            p["outcome"] = ep.outcome
            p["goal"] = ep.goal[:300]
            p["first_scope"] = ep.steps[0].scope or "default" if ep.steps else "default"
            p["first_step_id"] = ep.steps[0].step_id if ep.steps else "0"
            return p, rep.prompt_tokens, rep.completion_tokens

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_p1, ep) for ep in eps]
            for fut in as_completed(futs):
                rec, pt, ct = fut.result()
                prompt_toks += pt
                comp_toks += ct
                if rec is not None:
                    pass1_records.append(rec)
        pass1_records.sort(key=lambda r: r["episode_id"])

    units: List[MemoryUnit] = []
    for r in pass1_records:
        mods = [str(x).strip() for x in (r.get("modules_in_order") or []) if str(x).strip()][:8]
        rules = [str(x).strip() for x in (r.get("rules_and_criteria") or []) if str(x).strip()][:6]
        steps = [str(x).strip() for x in (r.get("ordered_steps") or []) if str(x).strip()][:10]
        post = [str(x).strip() for x in (r.get("post_completion_steps") or []) if str(x).strip()][:4]
        body = (
            f"[PLAYBOOK {r['episode_id']} | outcome={r['outcome']} | {str(r.get('workflow_name', ''))[:100]}]\n"
            f"Goal: {r['goal']}\n"
            f"FirstModule: {str(r.get('first_module', ''))[:100]}\n"
            + (f"ModulesInOrder: {' -> '.join(mods)}\n" if mods else "")
            + ("RulesAndCriteria:\n- " + "\n- ".join(rules) + "\n" if rules else "")
            + ("OrderedSteps:\n- " + "\n- ".join(steps) + "\n" if steps else "")
            + ("PostCompletion:\n- " + "\n- ".join(post) + "\n" if post else "")
            + (f"OutcomeNote: {str(r.get('outcome_lesson', ''))[:200]}" if r.get("outcome_lesson") else "")
        )
        units.append(
            MemoryUnit(
                unit_id=f"playbook:{r['episode_id']}",
                kind="playbook_unit",
                channel="procedure",
                scope=str(r.get("first_scope", "default")),
                body=body,
                witnesses=(Witness(r["episode_id"], str(r.get("first_step_id", "0")), "observation", 0, 0, 1, 1),),
                derived_prefix="Derived Playbook (LLM)" if llm is not None else "Extractive Playbook (Offline)",
                visits=1,
            )
        )

    # Pass 2: Recursive multi-episode clustering & consolidation
    clusters = _cluster_records(pass1_records)
    multi = [c for c in clusters if len(c) >= 2]
    sop_records: List[Dict[str, Any]] = []

    if llm is None:
        for idx, grp in enumerate(multi):
            ok_runs = [r for r in grp if r["outcome"] == "success"]
            fail_runs = [r for r in grp if r["outcome"] != "success"]
            canon = ok_runs[0] if ok_runs else grp[0]
            sop_records.append({
                "cluster_idx": idx,
                "workflow_family": canon.get("workflow_name", canon["goal"][:80]),
                "first_module": canon.get("first_module", ""),
                "modules_in_order": canon.get("modules_in_order", []),
                "canonical_rules": canon.get("rules_and_criteria", []),
                "canonical_steps": canon.get("ordered_steps", []),
                "post_completion_steps": canon.get("post_completion_steps", []),
                "failure_pitfalls": [
                    f"Failed run {fr['episode_id']}: {'; '.join((fr.get('ordered_steps') or [])[:3])}"
                    for fr in fail_runs[:3]
                ],
                "witness_eids": [r["episode_id"] for r in grp],
                "n_success": len(ok_runs),
                "n_failure": len(fail_runs),
            })
    else:
        def _p2(idx: int, grp: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], int, int]:
            rep = llm.complete_json(_PASS2_SYS, {"cluster_size": len(grp), "playbooks": grp[:8]}, max_tokens=1400)
            p = rep.parsed or {}
            if not (p.get("workflow_family") or p.get("canonical_steps")):
                return None, rep.prompt_tokens, rep.completion_tokens
            p["cluster_idx"] = idx
            p["witness_eids"] = [r["episode_id"] for r in grp]
            p["n_success"] = sum(1 for r in grp if r["outcome"] == "success")
            p["n_failure"] = sum(1 for r in grp if r["outcome"] != "success")
            return p, rep.prompt_tokens, rep.completion_tokens

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_p2, i, g) for i, g in enumerate(multi)]
            for fut in as_completed(futs):
                rec, pt, ct = fut.result()
                prompt_toks += pt
                comp_toks += ct
                if rec is not None:
                    sop_records.append(rec)
        sop_records.sort(key=lambda r: r["cluster_idx"])

    for r in sop_records:
        w_eids = r["witness_eids"]
        sig = hashlib.sha1(",".join(sorted(w_eids)).encode()).hexdigest()[:12]
        mods = [str(x).strip() for x in (r.get("modules_in_order") or []) if str(x).strip()][:8]
        rules = [str(x).strip() for x in (r.get("canonical_rules") or []) if str(x).strip()][:6]
        steps = [str(x).strip() for x in (r.get("canonical_steps") or []) if str(x).strip()][:10]
        pits = [str(x).strip() for x in (r.get("failure_pitfalls") or []) if str(x).strip()][:4]
        body = (
            f"[CONSOLIDATED_SOP | {str(r.get('workflow_family', ''))[:100]} | episodes={len(w_eids)} (ok={r['n_success']}, fail={r['n_failure']})]\n"
            f"FirstModule: {str(r.get('first_module', ''))[:100]}\n"
            + (f"ModulesInOrder: {' -> '.join(mods)}\n" if mods else "")
            + ("CanonicalRules:\n- " + "\n- ".join(rules) + "\n" if rules else "")
            + ("CanonicalSteps:\n- " + "\n- ".join(steps) + "\n" if steps else "")
            + ("FailurePitfalls:\n- " + "\n- ".join(pits) if pits else "")
        )
        units.append(
            MemoryUnit(
                unit_id=f"sop:{sig}",
                kind="sop_unit",
                channel="procedure",
                scope="global",
                body=body,
                witnesses=tuple(Witness(eid, "0", "observation", 0, 0, 1, 1) for eid in w_eids[:4]),
                derived_prefix="Consolidated SOP (LLM Pass-2)" if llm is not None else "Extractive Consolidated SOP (Offline)",
                visits=len(w_eids),
            )
        )

    # Emit Global Cross-Workflow Module Matrix
    matrix_lines = []
    seen_wf: set[str] = set()
    for r in sop_records:
        wf = str(r.get("workflow_family", "")).strip()[:75]
        if wf and wf.casefold() not in seen_wf:
            seen_wf.add(wf.casefold())
            mods = " -> ".join(str(x).strip() for x in (r.get("modules_in_order") or [])[:6])
            matrix_lines.append(f"- {wf} | first={str(r.get('first_module', ''))[:45]} | modules={mods}")
    for grp in clusters:
        if len(grp) == 1:
            r = grp[0]
            wf = str(r.get("workflow_name", "")).strip()[:75]
            if wf and wf.casefold() not in seen_wf:
                seen_wf.add(wf.casefold())
                mods = " -> ".join(str(x).strip() for x in (r.get("modules_in_order") or [])[:6])
                matrix_lines.append(f"- {wf} | first={str(r.get('first_module', ''))[:45]} | modules={mods}")

    n_matrix = 0
    for start in range(0, len(matrix_lines), 18):
        chunk = matrix_lines[start : start + 18]
        if chunk:
            units.append(
                MemoryUnit(
                    unit_id=f"wf_matrix:{n_matrix}",
                    kind="sop_unit",
                    channel="procedure",
                    scope="global",
                    body=f"[WORKFLOW_MODULE_MATRIX part={n_matrix + 1}]\n" + "\n".join(chunk),
                    witnesses=(),
                    derived_prefix="Cross-Workflow Module Matrix",
                    visits=len(chunk),
                )
            )
            n_matrix += 1

    stats = {
        "mode": "llm_2pass" if llm is not None else "extractive_offline",
        "episodes": len(eps),
        "playbook_units": len(pass1_records),
        "multi_clusters": len(multi),
        "sop_units": len(sop_records),
        "matrix_units": n_matrix,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return units, stats
