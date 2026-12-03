"""MemCompile-V6.2 Axis 2: Recursive Procedural Playbook & SOP Write-Time Compilation.

Completely domain-general, question-blind 2-pass write-time procedural compiler:
  - Pass 1 (Per-Trajectory Grounded Playbook Extraction):
      Uses corpus-level IDF rarity (df <= 15% of trajectories) to separate trajectory-specific
      documents/articles/SOPs/dialogs from global site chrome, and combines them with each
      trajectory's full step-by-step (route, action, thought) timeline to compile a structured,
      verbatim-grounded `playbook_unit`.
  - Pass 2 (Recursive Cross-Trajectory Workflow Consolidation):
      Clusters related Pass-1 playbooks (multiple episodes of the same task family, including
      success vs failure runs) and runs a second recursive write pass to synthesize canonical
      `sop_unit` playbooks plus compact `workflow_matrix_unit` cross-workflow module directories.
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .llm import LLMClient, TokenLedger
from .v2_ram import V2Archive, _Calls
from .v3_compiler import _route_key
from .v6_memcompile import _denoise_state_lines, _humanize_route

Row = Dict[str, Any]

_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "are", "was",
    "were", "will", "have", "has", "had", "not", "but", "all", "any", "can", "use", "using",
    "follow", "protocol", "task", "step", "steps", "page", "list", "new", "user", "create",
    "open", "click", "view", "one", "two", "three", "make", "sure", "find", "workflow",
    "module", "process", "handle", "record", "item", "system", "portal", "website",
})

_PASS1_PLAYBOOK_SYS = """You are an offline Write-Time Procedural Memory Compiler analyzing ONE trajectory from an agent archive.
You are given the trajectory's goal, outcome, step-by-step (route, action, thought) trace, and rare document/article/instruction prose read during the run.
Compile a grounded, compact Procedural Playbook capturing ONLY facts, modules, rules, and steps explicitly present in the trace or read documents. NEVER invent steps or UI labels!

Return strict JSON (keep each list concise, max 6 short items per list, so JSON always closes cleanly):
{
  "workflow_name": "Canonical task/procedure name (e.g., 'Rebalance problem workload across agents', 'Disperse overlapping change requests')",
  "first_module": "Exact first application/module/page entered to start the workflow (e.g., 'Reports', 'Cost > Expense Lines', 'Catalog')",
  "modules_in_order": ["Module 1", "Module 2", "..."],
  "rules_and_criteria": ["Exact SOP rules, decision fields/criteria, thresholds, or formulas read from documents or thoughts (verbatim labels!)"],
  "ordered_steps": ["Step 1: exact UI control/filter/action sequence", "Step 2: ..."],
  "post_completion_steps": ["Any final verification, logging, status update, or follow-up steps after the main action"],
  "outcome_lesson": "1 concise sentence noting whether the run succeeded or why it failed"
}"""

_PASS2_SOP_SYS = """You are a Recursive Write-Time Workflow Consolidator synthesizing MULTIPLE Pass-1 trajectory playbooks from the SAME workflow family (some may be success, some failure).
Merge overlapping steps, reconcile contradictions using verified rules/documents and successful runs, and produce ONE canonical, verbatim-grounded SOP Playbook.
NEVER invent UI labels, modules, or rules not supported by the input playbooks!

Return strict JSON (keep each list concise, max 6 short items per list, so JSON always closes cleanly):
{
  "workflow_family": "Canonical workflow family name",
  "first_module": "Exact first application/module/page used to begin this workflow",
  "modules_in_order": ["Module 1", "Module 2", "..."],
  "canonical_rules": ["Verified decision fields, matching rules, thresholds, or SOP constraints with verbatim names"],
  "canonical_steps": ["Step 1: ...", "Step 2: ..."],
  "post_completion_steps": ["Final steps after main action"],
  "failure_pitfalls": ["Common mistakes observed in failed runs, if any"]
}"""


def _norm_toks(text: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{3,}", text or "")
        if t.lower() not in _STOP and not t.isdigit()
    }


def extract_idf_rare_prose(archive: V2Archive, *, max_df_frac: float = 0.15) -> Dict[str, List[str]]:
    """Domain-general IDF-rarity filter: extracts trajectory-specific articles/SOPs/dialogs while ignoring global site chrome."""
    trajs = list(archive.trajectory_map.values())
    n_trajs = max(1, len(trajs))
    max_df = max(2, int(max_df_frac * n_trajs))
    df: Counter = Counter()
    per_traj: Dict[str, List[str]] = {}
    for t in trajs:
        seen_list: List[str] = []
        seen_set: set[str] = set()
        for st in t.states:
            for _, role, txt in _denoise_state_lines(st.axtree, skip_chrome=True):
                if role in ("statictext", "paragraph", "listitem", "heading", "article", "cell") and len(txt) >= 35:
                    body = txt.split(": ", 1)[-1].strip()
                    # Strip leading role token for cleaner prose packing
                    body = re.sub(r"^(?:StaticText|paragraph|listitem|heading|article|cell)\s+", "", body, flags=re.I).strip(" '\"`")
                    if len(body) >= 24 and body not in seen_set:
                        seen_set.add(body)
                        seen_list.append(body)
        per_traj[t.traj_id] = seen_list
        for b in seen_set:
            df[b] += 1

    out: Dict[str, List[str]] = {}
    for tid, lines in per_traj.items():
        out[tid] = [b for b in lines if df[b] <= max_df]
    return out


def _cluster_playbooks(playbooks: List[Row], *, sim_threshold: float = 0.28) -> List[List[Row]]:
    """Deterministic greedy single-linkage clustering over workflow tokens (zero external dependencies)."""
    tok_sets = [
        _norm_toks(
            f"{p.get('workflow_name', '')} {p.get('goal', '')[:160]} "
            f"{' '.join(p.get('modules_in_order') or [])}"
        )
        for p in playbooks
    ]
    used = [False] * len(playbooks)
    clusters: List[List[Row]] = []
    for i, pb in enumerate(playbooks):
        if used[i]:
            continue
        used[i] = True
        grp = [pb]
        base_toks = set(tok_sets[i])
        for j in range(i + 1, len(playbooks)):
            if used[j]:
                continue
            inter = len(base_toks & tok_sets[j])
            union = max(1, len(base_toks | tok_sets[j]))
            if inter >= 2 and (inter / union) >= sim_threshold:
                used[j] = True
                grp.append(playbooks[j])
        clusters.append(grp)
    return clusters


def compile_recursive_playbooks(
    archive: V2Archive,
    llm: LLMClient,
    *,
    workers: int = 6,
) -> Tuple[List[Row], Row]:
    """Run 2-pass Recursive Procedural Playbook Compilation (Pass 1 per-traj -> Pass 2 cross-traj SOP + workflow matrix).

    Returns (units, stats) where units have kinds: 'playbook_unit', 'sop_unit', 'workflow_matrix_unit'.
    """
    t0 = time.perf_counter()
    rare_prose_by_tid = extract_idf_rare_prose(archive)
    trajs = sorted(archive.trajectory_map.values(), key=lambda t: t.traj_id)

    ledger = TokenLedger()
    pass1_records: List[Row] = []

    def _compile_traj(t) -> Tuple[Optional[Row], TokenLedger]:
        step_trace: List[str] = []
        for st in t.states[:36]:
            rk = _route_key(st.canonical_route or "")
            hrk = _humanize_route(rk) or rk
            act = (st.action or "").strip()[:140]
            th = (st.thought or "").strip()[:220]
            if act or th:
                step_trace.append(f"s{st.state_index} [{hrk}]: act={act} | thought={th}")
        rare = rare_prose_by_tid.get(t.traj_id, [])
        # Cap rare prose budget to ~3,500 chars so every KB article / SOP fits cleanly inside 4B context
        prose_packed: List[str] = []
        used_c = 0
        for ln in rare:
            if used_c + len(ln) > 3600:
                break
            prose_packed.append(ln[:240])
            used_c += len(ln[:240]) + 1

        payload = {
            "traj_id": t.traj_id,
            "outcome": t.outcome,
            "n_states": len(t.states),
            "goal": (t.goal or "")[:500],
            "step_trace": step_trace[:32],
            "read_documents_and_rare_text": prose_packed,
        }
        calls = _Calls(llm)
        rep = calls.object(_PASS1_PLAYBOOK_SYS, payload, 1400)
        if not isinstance(rep, dict) or not (rep.get("workflow_name") or rep.get("ordered_steps")):
            return None, calls.ledger
        rep["traj_id"] = t.traj_id
        rep["outcome"] = t.outcome
        rep["goal"] = (t.goal or "")[:300]
        rep["first_route"] = _route_key(t.states[0].canonical_route or "") if t.states else ""
        return rep, calls.ledger

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_compile_traj, t) for t in trajs]
        for fut in as_completed(futs):
            rec, led = fut.result()
            ledger.merge(led)
            if rec is not None:
                pass1_records.append(rec)

    pass1_records.sort(key=lambda r: r["traj_id"])
    units: List[Row] = []

    # Emit Pass-1 playbook_units
    for r in pass1_records:
        mods = [str(x).strip() for x in (r.get("modules_in_order") or []) if str(x).strip()][:10]
        rules = [str(x).strip() for x in (r.get("rules_and_criteria") or []) if str(x).strip()][:8]
        steps = [str(x).strip() for x in (r.get("ordered_steps") or []) if str(x).strip()][:12]
        post = [str(x).strip() for x in (r.get("post_completion_steps") or []) if str(x).strip()][:4]
        txt = (
            f"[PLAYBOOK {r['traj_id']} | outcome={r['outcome']} | {str(r.get('workflow_name', ''))[:100]}]\n"
            f"Goal: {r['goal']}\n"
            f"FirstModule: {str(r.get('first_module', ''))[:100]}\n"
            + (f"ModulesInOrder: {' -> '.join(mods)}\n" if mods else "")
            + ("RulesAndCriteria:\n- " + "\n- ".join(rules) + "\n" if rules else "")
            + ("OrderedSteps:\n- " + "\n- ".join(steps) + "\n" if steps else "")
            + ("PostCompletion:\n- " + "\n- ".join(post) + "\n" if post else "")
            + (f"OutcomeNote: {str(r.get('outcome_lesson', ''))[:200]}" if r.get("outcome_lesson") else "")
        )[:2200]
        units.append({
            "unit_id": f"playbook:{r['traj_id']}",
            "kind": "playbook_unit",
            "route": r.get("first_route", ""),
            "title": str(r.get("workflow_name", r["goal"]))[:90],
            "visits": 1,
            "witnesses": [{"traj_id": r["traj_id"], "state_index": 0}],
            "text": txt,
        })

    # Pass 2: Recursive Cross-Trajectory Consolidation over multi-episode workflow clusters
    clusters = _cluster_playbooks(pass1_records)
    multi_clusters = [c for c in clusters if len(c) >= 2]
    sop_records: List[Row] = []

    def _consolidate_cluster(idx_c: int, grp: List[Row]) -> Tuple[Optional[Row], TokenLedger]:
        payload = {
            "cluster_size": len(grp),
            "playbooks": [
                {
                    "traj_id": r["traj_id"],
                    "outcome": r["outcome"],
                    "workflow_name": r.get("workflow_name", ""),
                    "goal": r.get("goal", "")[:220],
                    "first_module": r.get("first_module", ""),
                    "modules_in_order": (r.get("modules_in_order") or [])[:8],
                    "rules_and_criteria": (r.get("rules_and_criteria") or [])[:6],
                    "ordered_steps": (r.get("ordered_steps") or [])[:8],
                    "post_completion_steps": (r.get("post_completion_steps") or [])[:3],
                    "outcome_lesson": r.get("outcome_lesson", ""),
                }
                for r in grp[:8]
            ],
        }
        calls = _Calls(llm)
        rep = calls.object(_PASS2_SOP_SYS, payload, 1400)
        if not isinstance(rep, dict) or not (rep.get("workflow_family") or rep.get("canonical_steps")):
            return None, calls.ledger
        rep["cluster_idx"] = idx_c
        rep["witness_trajs"] = [r["traj_id"] for r in grp]
        rep["n_success"] = sum(1 for r in grp if r.get("outcome") == "success")
        rep["n_failure"] = sum(1 for r in grp if r.get("outcome") != "success")
        return rep, calls.ledger

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_consolidate_cluster, i, grp) for i, grp in enumerate(multi_clusters)]
        for fut in as_completed(futs):
            rec, led = fut.result()
            ledger.merge(led)
            if rec is not None:
                sop_records.append(rec)

    sop_records.sort(key=lambda r: r["cluster_idx"])
    for r in sop_records:
        mods = [str(x).strip() for x in (r.get("modules_in_order") or []) if str(x).strip()][:10]
        rules = [str(x).strip() for x in (r.get("canonical_rules") or []) if str(x).strip()][:8]
        steps = [str(x).strip() for x in (r.get("canonical_steps") or []) if str(x).strip()][:12]
        post = [str(x).strip() for x in (r.get("post_completion_steps") or []) if str(x).strip()][:4]
        pits = [str(x).strip() for x in (r.get("failure_pitfalls") or []) if str(x).strip()][:4]
        w_tids = r["witness_trajs"]
        sig = hashlib.sha1(",".join(sorted(w_tids)).encode()).hexdigest()[:12]
        txt = (
            f"[CONSOLIDATED_SOP | {str(r.get('workflow_family', ''))[:100]} | episodes={len(w_tids)} (ok={r['n_success']}, fail={r['n_failure']})]\n"
            f"FirstModule: {str(r.get('first_module', ''))[:100]}\n"
            + (f"ModulesInOrder: {' -> '.join(mods)}\n" if mods else "")
            + ("CanonicalRules:\n- " + "\n- ".join(rules) + "\n" if rules else "")
            + ("CanonicalSteps:\n- " + "\n- ".join(steps) + "\n" if steps else "")
            + ("PostCompletion:\n- " + "\n- ".join(post) + "\n" if post else "")
            + ("FailurePitfalls:\n- " + "\n- ".join(pits) if pits else "")
        )[:2300]
        units.append({
            "unit_id": f"sop:{sig}",
            "kind": "sop_unit",
            "route": "",
            "title": str(r.get("workflow_family", ""))[:90],
            "visits": len(w_tids),
            "witnesses": [{"traj_id": tid, "state_index": 0} for tid in w_tids[:4]],
            "text": txt,
        })

    # Emit compact Global Cross-Workflow Module Matrix units (chunked ~18 workflows per unit for cross-workflow comparison!)
    matrix_lines: List[str] = []
    seen_wf: set[str] = set()
    # Prefer consolidated SOP entries first, then singleton playbooks
    for r in sop_records:
        wf = str(r.get("workflow_family", "")).strip()[:75]
        if not wf or wf.casefold() in seen_wf:
            continue
        seen_wf.add(wf.casefold())
        mods = " -> ".join(str(x).strip() for x in (r.get("modules_in_order") or [])[:6])
        fm = str(r.get("first_module", "")).strip()[:45]
        matrix_lines.append(f"- {wf} | first={fm} | modules={mods}")
    for grp in clusters:
        if len(grp) == 1:
            r = grp[0]
            wf = str(r.get("workflow_name", "")).strip()[:75]
            if not wf or wf.casefold() in seen_wf:
                continue
            seen_wf.add(wf.casefold())
            mods = " -> ".join(str(x).strip() for x in (r.get("modules_in_order") or [])[:6])
            fm = str(r.get("first_module", "")).strip()[:45]
            matrix_lines.append(f"- {wf} | first={fm} | modules={mods}")

    n_matrix = 0
    for start in range(0, len(matrix_lines), 18):
        chunk = matrix_lines[start : start + 18]
        if not chunk:
            continue
        txt = f"[WORKFLOW_MODULE_MATRIX part={n_matrix + 1}]\n" + "\n".join(chunk)
        units.append({
            "unit_id": f"wf_matrix:{n_matrix}",
            "kind": "sop_unit",
            "route": "",
            "title": f"Cross-Workflow Module Matrix {n_matrix + 1}",
            "visits": len(chunk),
            "witnesses": [{"traj_id": pass1_records[0]["traj_id"], "state_index": 0}] if pass1_records else [],
            "text": txt[:2300],
        })
        n_matrix += 1

    stats = {
        "n_trajectories": len(trajs),
        "playbook_units": len(pass1_records),
        "clusters_total": len(clusters),
        "multi_clusters": len(multi_clusters),
        "sop_units": len(sop_records),
        "matrix_units": n_matrix,
        "wall_s": round(time.perf_counter() - t0, 2),
        "write_ledger": ledger.to_dict(),
    }
    return units, stats
