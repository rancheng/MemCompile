"""Deterministic Bigram-Complete Lossless Compiler (Theorem 1 with executable coverage contract)."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import Adapter, get_adapter, humanize_scope
from .models import AgentEpisode, MemoryUnit, ProjectedLine, Stream, Witness


def _sha16(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _format_action(action: Any) -> str:
    if action is None:
        return ""
    if isinstance(action, str):
        return action.strip()
    return json.dumps(action, ensure_ascii=False, sort_keys=True)


def _signed_diff(prev_keys: Sequence[str], cur_keys: Sequence[str], prev_lines: Sequence[str], cur_lines: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Order- and multiplicity-preserving signed diff (retains both additions AND removals!)."""
    prev_counts = Counter(prev_keys)
    cur_counts = Counter(cur_keys)
    added: List[str] = []
    seen_add = Counter()
    for k, disp in zip(cur_keys, cur_lines):
        seen_add[k] += 1
        if seen_add[k] > prev_counts[k]:
            added.append(disp)
    removed: List[str] = []
    seen_rem = Counter()
    for k, disp in zip(prev_keys, prev_lines):
        seen_rem[k] += 1
        if seen_rem[k] > cur_counts[k]:
            removed.append(disp)
    return added, removed


def compile_units(
    episodes: Sequence[AgentEpisode],
    *,
    adapter: str | Adapter = "structured",
    window_lines: int = 36,
    overlap_lines: int = 5,
    max_unit_chars: int = 2400,
) -> Tuple[List[MemoryUnit], Dict[str, Any]]:
    """Compile raw episodes into bigram-complete observation units, full signed diffs, schemas, edges, and procedures.

    Executable Lossless Invariant (Theorem 1):
      Windows are dynamically sized to fit `max_unit_chars` BEFORE marking lines/pairs covered.
      An oversized single line or adjacent pair occupies its own unit verbatim so NO projected
      line or adjacent pair is ever silently clipped after being marked covered!
    """
    t0 = time.perf_counter()
    adp = get_adapter(adapter)
    if overlap_lines < 1:
        raise ValueError("overlap_lines must be >= 1 to guarantee adjacent-pair coverage")

    seen_lines: Dict[Tuple[str, str, str], set[str]] = defaultdict(set)
    seen_pairs: Dict[Tuple[str, str, str], set[Tuple[str, str]]] = defaultdict(set)
    obs_by_id: Dict[str, MemoryUnit] = {}
    diff_by_id: Dict[str, MemoryUnit] = {}
    edge_agg: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    schema_agg: Dict[str, Dict[str, Any]] = {}
    proc_units: List[MemoryUnit] = []

    raw_windows = 0
    for ep in episodes:
        prev_stream_by_field: Dict[str, Stream] = {}
        prev_step_id: Optional[str] = None
        prev_action: str = ""
        prev_thought: str = ""
        prev_scope: str = ""
        ep_timeline: List[str] = []

        for step in ep.steps:
            streams = list(adp.project(ep, step))
            act_str = _format_action(step.action)
            cur_scope = step.scope or (streams[0].scope if streams else "default")
            if act_str:
                ep_timeline.append(f"{step.step_id} [{humanize_scope(cur_scope) or cur_scope}]: {act_str[:140]}")

            for st in streams:
                bucket_key = (adp.name, st.scope, st.stream_type)
                n_lines = len(st.lines)
                hrk = humanize_scope(st.scope) or st.scope
                header_base = f"[OBS {hrk} | {st.title} | scope={st.scope}]"

                # Accumulate multi-visit schema facts
                if st.schema_facts:
                    sc = schema_agg.setdefault(
                        st.scope,
                        {
                            "titles": [],
                            "tabs": [],
                            "columns": [],
                            "fields": {},
                            "visits": 0,
                            "witnesses": [],
                        },
                    )
                    sc["visits"] += 1
                    if st.title and st.title not in sc["titles"]:
                        sc["titles"].append(st.title)
                    for tb in st.schema_facts.get("tabs", []):
                        if tb not in sc["tabs"]:
                            sc["tabs"].append(tb)
                    for col in st.schema_facts.get("columns", []):
                        if col not in sc["columns"]:
                            sc["columns"].append(col)
                    for f in st.schema_facts.get("form_fields", []):
                        fkey = (f["role"], f["label"])
                        existing_f = sc["fields"].get(fkey)
                        if existing_f is None:
                            sc["fields"][fkey] = dict(f)
                        else:
                            merged_flags = list(dict.fromkeys([*existing_f.get("flags", []), *f.get("flags", [])]))
                            existing_f["flags"] = merged_flags
                    if len(sc["witnesses"]) < 4:
                        sc["witnesses"].append(
                            Witness(
                                episode_id=ep.episode_id,
                                step_id=step.step_id,
                                field_path=st.field_path,
                                byte_start=st.lines[0].byte_start,
                                byte_end=st.lines[-1].byte_end,
                                line_start=st.lines[0].line_no,
                                line_end=st.lines[-1].line_no,
                            )
                        )

                # Dynamic budget-aware windowing (ZERO post-mark clipping!)
                pos = 0
                cur_heading = ""
                while pos < n_lines:
                    max_end = min(n_lines, pos + window_lines)
                    # Fit lines strictly within max_unit_chars (always admit >=2 lines if available so every pair fits!)
                    end = pos
                    used_chars = len(header_base) + 40
                    while end < max_end:
                        ln_len = len(st.lines[end].text) + 1
                        if end >= pos + 2 and used_chars + ln_len > max_unit_chars:
                            break
                        used_chars += ln_len
                        end += 1
                    # Snap to semantic boundary if near trailing portion
                    if end < n_lines and (end - pos) >= 12:
                        for look in range(max(pos + 8, end - 10), end):
                            if st.lines[look].is_boundary:
                                end = look
                                break
                    if end <= pos:
                        end = min(n_lines, pos + 1)

                    chunk: Tuple[ProjectedLine, ...] = st.lines[pos:end]
                    for pl in chunk:
                        if pl.heading:
                            cur_heading = pl.heading

                    raw_windows += 1
                    norms = [pl.norm_key for pl in chunk]
                    pairs = [(norms[i], norms[i + 1]) for i in range(len(norms) - 1)]
                    has_new_line = any(nk not in seen_lines[bucket_key] for nk in norms)
                    has_new_pair = any(pr not in seen_pairs[bucket_key] for pr in pairs)

                    w = Witness(
                        episode_id=ep.episode_id,
                        step_id=step.step_id,
                        field_path=st.field_path,
                        byte_start=chunk[0].byte_start,
                        byte_end=chunk[-1].byte_end,
                        line_start=chunk[0].line_no,
                        line_end=chunk[-1].line_no,
                    )
                    header = f"[OBS {hrk} | {st.title}" + (f" | {cur_heading}" if cur_heading else "") + f" | scope={st.scope}]"
                    body_txt = f"{header}\n" + "\n".join(pl.text for pl in chunk)
                    sig = _sha16(f"{adp.name}|{st.scope}|{st.stream_type}|\n" + "\n".join(norms))
                    uid = f"obs:{sig}"

                    if uid in obs_by_id:
                        old = obs_by_id[uid]
                        new_w = old.witnesses if (len(old.witnesses) >= 4 or any(x.episode_id == ep.episode_id and x.step_id == step.step_id for x in old.witnesses)) else (*old.witnesses, w)
                        obs_by_id[uid] = MemoryUnit(
                            unit_id=old.unit_id,
                            kind=old.kind,
                            channel=old.channel,
                            scope=old.scope,
                            body=old.body,
                            witnesses=new_w,
                            derived_prefix=old.derived_prefix,
                            visits=old.visits + 1,
                            metadata=old.metadata,
                        )
                    elif has_new_line or has_new_pair:
                        # Mark ONLY the exact lines/pairs that are ACTUALLY stored verbatim in body_txt!
                        seen_lines[bucket_key].update(norms)
                        seen_pairs[bucket_key].update(pairs)
                        obs_by_id[uid] = MemoryUnit(
                            unit_id=uid,
                            kind="obs_unit",
                            channel="observation",
                            scope=st.scope,
                            body=body_txt,
                            witnesses=(w,),
                            visits=1,
                            metadata={"stream_type": st.stream_type, "field_path": st.field_path, "title": st.title},
                        )

                    if end >= n_lines:
                        break
                    # Guarantee at least `overlap_lines` overlap (minimum 1) so no boundary pair is ever skipped!
                    step_back = min(overlap_lines, max(1, (end - pos) - 1))
                    pos = max(pos + 1, end - step_back)

                # Signed diff between previous step's matching field and current step
                prev_st = prev_stream_by_field.get(st.field_path)
                if prev_st is not None and prev_step_id is not None and prev_action:
                    added, removed = _signed_diff(
                        [p.norm_key for p in prev_st.lines],
                        [p.norm_key for p in st.lines],
                        [p.text for p in prev_st.lines],
                        [p.text for p in st.lines],
                    )
                    if added or removed:
                        # Full signed edit signature (BOTH additions AND removals!) so distinct failures never collide
                        signed_seq = (
                            f"{prev_st.scope}->{st.scope}|{prev_action}|"
                            + "ADD:" + "\n".join(added)
                            + "|REM:" + "\n".join(removed)
                        )
                        dsig = _sha16(signed_seq)
                        duid = f"diff:{dsig}"
                        w_prev = Witness(ep.episode_id, prev_step_id, prev_st.field_path, prev_st.lines[0].byte_start, prev_st.lines[-1].byte_end, prev_st.lines[0].line_no, prev_st.lines[-1].line_no)
                        w_cur = Witness(ep.episode_id, step.step_id, st.field_path, st.lines[0].byte_start, st.lines[-1].byte_end, st.lines[0].line_no, st.lines[-1].line_no)
                        if duid in diff_by_id:
                            old = diff_by_id[duid]
                            new_w = old.witnesses if len(old.witnesses) >= 6 else (*old.witnesses, w_prev, w_cur)
                            diff_by_id[duid] = MemoryUnit(
                                unit_id=old.unit_id,
                                kind=old.kind,
                                channel=old.channel,
                                scope=old.scope,
                                body=old.body,
                                witnesses=new_w,
                                visits=old.visits + 1,
                                metadata=old.metadata,
                            )
                        else:
                            p_hrk = humanize_scope(prev_st.scope) or prev_st.scope
                            d_parts = [
                                f"[DIFF {p_hrk} -> {hrk} | outcome={ep.outcome} | scope={st.scope}]",
                                f"Goal: {ep.goal[:200]}" if ep.goal else "",
                                f"Action ({prev_step_id}->{step.step_id}): {prev_action[:180]}",
                                f"Thought: {prev_thought[:180]}" if prev_thought else "",
                            ]
                            if added:
                                d_parts.append(f"ADDED ({len(added)}):\n" + "\n".join(added[:30]))
                            if removed:
                                d_parts.append(f"REMOVED ({len(removed)}):\n" + "\n".join(removed[:20]))
                            diff_body = "\n".join(p for p in d_parts if p)
                            diff_by_id[duid] = MemoryUnit(
                                unit_id=duid,
                                kind="diff_unit",
                                channel="change",
                                scope=st.scope,
                                body=diff_body,
                                witnesses=(w_prev, w_cur),
                                visits=1,
                                metadata={"from_scope": prev_st.scope, "to_scope": st.scope, "action": prev_action[:180]},
                            )

                    # Aggregated interactive control edges (immune to StaticText overflow!)
                    if prev_st.controls or st.controls:
                        add_c = [c for c in st.controls if c not in set(prev_st.controls)]
                        rem_c = [c for c in prev_st.controls if c not in set(st.controls)]
                        if add_c or rem_c:
                            ekey = (prev_st.scope, st.scope, prev_action[:120])
                            agg = edge_agg.setdefault(ekey, {"added": [], "removed": [], "count": 0, "witnesses": []})
                            agg["count"] += 1
                            for c in add_c:
                                if c not in agg["added"]:
                                    agg["added"].append(c)
                            for c in rem_c:
                                if c not in agg["removed"]:
                                    agg["removed"].append(c)
                            if len(agg["witnesses"]) < 4:
                                agg["witnesses"].append(Witness(ep.episode_id, step.step_id, st.field_path, st.lines[0].byte_start, st.lines[-1].byte_end, st.lines[0].line_no, st.lines[-1].line_no))

                prev_stream_by_field[st.field_path] = st

            prev_step_id = step.step_id
            prev_action = act_str
            prev_thought = step.thought
            prev_scope = cur_scope

        # Emit compact per-episode procedure timeline
        ep_txt = (
            f"[PROCEDURE {ep.episode_id} | outcome={ep.outcome} | steps={len(ep.steps)}]\n"
            + (f"Goal: {ep.goal[:360]}\n" if ep.goal else "")
            + "\n".join(ep_timeline[:36])
        )
        ep_w = (Witness(ep.episode_id, ep.steps[0].step_id, "observation", 0, 0, 1, 1),) if ep.steps else ()
        proc_units.append(
            MemoryUnit(
                unit_id=f"proc:{ep.episode_id}",
                kind="proc_unit",
                channel="procedure",
                scope=ep.steps[0].scope or "default" if ep.steps else "default",
                body=ep_txt,
                witnesses=ep_w,
                visits=1,
                metadata={"outcome": ep.outcome, "goal": ep.goal[:200]},
            )
        )

    units: List[MemoryUnit] = []
    units.extend(obs_by_id.values())
    units.extend(diff_by_id.values())

    # Emit aggregated control edge units
    n_edge = 0
    for (f_sc, t_sc, act), agg in sorted(edge_agg.items()):
        f_h = humanize_scope(f_sc) or f_sc
        t_h = humanize_scope(t_sc) or t_sc
        parts = [f"[CONTROL_EDGE {f_h} -> {t_h} | count={agg['count']} | scope={f_sc}]", f"Action: {act}"]
        if agg["added"]:
            parts.append(f"AddedControls ({len(agg['added'])}): " + " | ".join(agg["added"][:50]))
        if agg["removed"]:
            parts.append(f"RemovedControls ({len(agg['removed'])}): " + " | ".join(agg["removed"][:20]))
        esig = _sha16(f"{f_sc}|{t_sc}|{act}|" + "|".join(agg["added"]) + "|" + "|".join(agg["removed"]))
        units.append(
            MemoryUnit(
                unit_id=f"edge:{esig}",
                kind="edge_unit",
                channel="change",
                scope=f_sc or t_sc,
                body="\n".join(parts),
                witnesses=tuple(agg["witnesses"]),
                visits=agg["count"],
                metadata={"from_scope": f_sc, "to_scope": t_sc},
            )
        )
        n_edge += 1

    # Emit multi-visit schema units
    n_schema = 0
    for sc_key, sc in sorted(schema_agg.items()):
        hrk = humanize_scope(sc_key) or sc_key
        parts = [f"[SCHEMA {hrk} | titles={sc['titles'][:3]} | visits={sc['visits']} | scope={sc_key}]"]
        if sc["tabs"]:
            parts.append(f"Tablist (count={len(sc['tabs'])}): {', '.join(sc['tabs'])}")
        if sc["fields"]:
            flds = list(sc["fields"].values())
            req_n = sum(1 for f in flds if "required" in f.get("flags", []))
            ro_n = sum(1 for f in flds if "readonly" in f.get("flags", []) or "disabled" in f.get("flags", []))
            parts.append(f"FieldCounts: total={len(flds)}, required={req_n}, readonly/disabled={ro_n}")
            f_strs = [
                f"{f['role']} '{f['label']}'" + (f"[{','.join(f['flags'])}]" if f.get("flags") else "")
                for f in flds[:50]
            ]
            parts.append("FormFields: " + " | ".join(f_strs))
        if sc["columns"]:
            parts.append(f"TableColumns ({len(sc['columns'])}): {', '.join(sc['columns'][:40])}")
        if len(parts) > 1:
            units.append(
                MemoryUnit(
                    unit_id=f"schema:{_sha16(sc_key)}",
                    kind="schema_unit",
                    channel="schema",
                    scope=sc_key,
                    body="\n".join(parts),
                    witnesses=tuple(sc["witnesses"]),
                    visits=sc["visits"],
                    metadata={"titles": sc["titles"][:4]},
                )
            )
            n_schema += 1

    units.extend(proc_units)

    stats = {
        "adapter": f"{adp.name}@{adp.version}",
        "episodes": len(episodes),
        "raw_windows_before_dedup": raw_windows,
        "obs_units": len(obs_by_id),
        "diff_units": len(diff_by_id),
        "edge_units": n_edge,
        "schema_units": n_schema,
        "proc_units": len(proc_units),
        "total_units": len(units),
        "dedup_ratio": round(1.0 - (len(obs_by_id) / max(1, raw_windows)), 4),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return units, stats
