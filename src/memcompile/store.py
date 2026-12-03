"""Versioned single-file SQLite MemCompileStore with immutable archive, exact resolution, and coverage audit."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import Adapter, get_adapter
from .adapters.base import flatten_fields, line_byte_spans
from .anchors import enrich_semantic_anchors
from .compiler import compile_units
from .coverage import audit_bigram_coverage
from .llm import LLM
from .models import (
    AgentEpisode,
    Channel,
    CoverageAudit,
    GrepMatch,
    GrepResult,
    MemoryUnit,
    SearchHit,
    Witness,
)
from .playbooks import compile_playbooks
from .retrieval import BM25Index, search_stratified

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    outcome TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    episode_id TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    step_id TEXT NOT NULL,
    scope TEXT,
    observation_json TEXT NOT NULL,
    action_json TEXT NOT NULL,
    thought TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (episode_id, step_id)
);
CREATE TABLE IF NOT EXISTS units (
    unit_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    channel TEXT NOT NULL,
    scope TEXT NOT NULL,
    body TEXT NOT NULL,
    derived_prefix TEXT NOT NULL,
    visits INTEGER NOT NULL,
    witnesses_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
"""


def _fingerprint_episodes(episodes: Sequence[AgentEpisode], adapter_spec: str) -> str:
    h = hashlib.sha256()
    h.update(adapter_spec.encode("utf-8"))
    for ep in sorted(episodes, key=lambda e: e.episode_id):
        h.update(json.dumps(ep.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:24]


class MemCompileStore:
    """Immutable-archive + compiled-units store backed by SQLite (in-memory or single file)."""

    def __init__(
        self,
        episodes: Sequence[AgentEpisode],
        units: Sequence[MemoryUnit],
        *,
        adapter_name: str = "structured",
        stats: Optional[Dict[str, Any]] = None,
        fingerprint: str = "",
        path: Optional[str | Path] = None,
    ):
        seen_eids: set[str] = set()
        for ep in episodes:
            if ep.episode_id in seen_eids:
                raise ValueError(f"Duplicate episode_id {ep.episode_id!r}")
            seen_eids.add(ep.episode_id)
        self.episodes: List[AgentEpisode] = list(episodes)
        self.episodes_by_id: Dict[str, AgentEpisode] = {e.episode_id: e for e in self.episodes}
        self.units: List[MemoryUnit] = list(units)
        self.units_by_id: Dict[str, MemoryUnit] = {u.unit_id: u for u in self.units}
        self.adapter_name = adapter_name
        self.stats: Dict[str, Any] = dict(stats or {})
        self.fingerprint = fingerprint or _fingerprint_episodes(self.episodes, adapter_name)
        self.path = Path(path) if path is not None else None
        self._bm25 = BM25Index(self.units)

        # Compute exact raw archive vs compiled evidence byte footprints
        raw_b = sum(len(json.dumps(s.observation, ensure_ascii=False).encode("utf-8")) for e in self.episodes for s in e.steps)
        comp_b = sum(len(u.body.encode("utf-8")) for u in self.units)
        self.stats.setdefault("archive_bytes", raw_b)
        self.stats.setdefault("compiled_evidence_bytes", comp_b)
        self.stats.setdefault("compression_pct", round(100.0 * comp_b / max(1, raw_b), 2))

    # --- Persistence ---
    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        conn = sqlite3.connect(str(tmp))
        try:
            conn.executescript(_SCHEMA_SQL)
            meta_rows = [
                ("schema_version", "memcompile-sqlite-1"),
                ("adapter_name", self.adapter_name),
                ("fingerprint", self.fingerprint),
                ("stats_json", json.dumps(self.stats, ensure_ascii=False)),
            ]
            conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_rows)
            conn.executemany(
                "INSERT INTO episodes(episode_id, goal, outcome, metadata_json) VALUES (?, ?, ?, ?)",
                [(e.episode_id, e.goal, e.outcome, json.dumps(e.metadata, ensure_ascii=False)) for e in self.episodes],
            )
            step_rows = []
            for e in self.episodes:
                for idx, s in enumerate(e.steps):
                    step_rows.append((
                        e.episode_id,
                        idx,
                        s.step_id,
                        s.scope,
                        json.dumps(s.observation, ensure_ascii=False),
                        json.dumps(s.action, ensure_ascii=False),
                        s.thought,
                        json.dumps(s.metadata, ensure_ascii=False),
                    ))
            conn.executemany(
                "INSERT INTO steps(episode_id, step_order, step_id, scope, observation_json, action_json, thought, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                step_rows,
            )
            conn.executemany(
                "INSERT INTO units(unit_id, kind, channel, scope, body, derived_prefix, visits, witnesses_json, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        u.unit_id,
                        u.kind,
                        u.channel,
                        u.scope,
                        u.body,
                        u.derived_prefix,
                        u.visits,
                        json.dumps([w.to_dict() for w in u.witnesses], ensure_ascii=False),
                        json.dumps(u.metadata, ensure_ascii=False),
                    )
                    for u in self.units
                ],
            )
            conn.commit()
        finally:
            conn.close()
        tmp.replace(dest)
        self.path = dest
        self.stats["total_store_bytes"] = dest.stat().st_size
        return dest

    @classmethod
    def open(cls, path: str | Path) -> "MemCompileStore":
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"MemCompileStore not found: {src}")
        conn = sqlite3.connect(str(src))
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta.get("schema_version") != "memcompile-sqlite-1":
                raise ValueError(f"Unsupported store schema: {meta.get('schema_version')!r}")
            ep_map: Dict[str, Dict[str, Any]] = {}
            for eid, goal, outcome, mjson in conn.execute("SELECT episode_id, goal, outcome, metadata_json FROM episodes ORDER BY episode_id"):
                ep_map[eid] = {"episode_id": eid, "goal": goal, "outcome": outcome, "metadata": json.loads(mjson), "steps": []}
            for eid, _, sid, scope, ojson, ajson, thought, mjson in conn.execute(
                "SELECT episode_id, step_order, step_id, scope, observation_json, action_json, thought, metadata_json "
                "FROM steps ORDER BY episode_id, step_order"
            ):
                ep_map[eid]["steps"].append({
                    "step_id": sid,
                    "scope": scope,
                    "observation": json.loads(ojson),
                    "action": json.loads(ajson),
                    "thought": thought,
                    "metadata": json.loads(mjson),
                })
            episodes = [AgentEpisode.from_dict(d) for d in ep_map.values()]
            units: List[MemoryUnit] = []
            for uid, kind, ch, scope, body, dpref, visits, wjson, mjson in conn.execute(
                "SELECT unit_id, kind, channel, scope, body, derived_prefix, visits, witnesses_json, metadata_json FROM units ORDER BY unit_id"
            ):
                units.append(
                    MemoryUnit(
                        unit_id=uid,
                        kind=kind,
                        channel=ch,
                        scope=scope,
                        body=body,
                        derived_prefix=dpref,
                        visits=int(visits),
                        witnesses=tuple(Witness.from_dict(w) for w in json.loads(wjson)),
                        metadata=json.loads(mjson),
                    )
                )
            stats = json.loads(meta.get("stats_json", "{}"))
            stats["total_store_bytes"] = src.stat().st_size
            return cls(
                episodes=episodes,
                units=units,
                adapter_name=meta.get("adapter_name", "structured"),
                stats=stats,
                fingerprint=meta.get("fingerprint", ""),
                path=src,
            )
        finally:
            conn.close()

    # --- Querying & Exact Resolution ---
    def search(
        self,
        query: str,
        *,
        k: int = 9,
        scope: Optional[str] = None,
        channels: Optional[Sequence[Channel]] = None,
    ) -> List[SearchHit]:
        if channels is not None:
            return self._bm25.search(query, k=k, channels=channels, scope=scope)
        hits, _ = search_stratified(self._bm25, query, k=k, scope=scope)
        return hits

    def get_surface_units(
        self, scope_query: str, keyword: str = "", *, k: int = 4, scope_filter: Optional[str] = None
    ) -> List[MemoryUnit]:
        sq = scope_query.strip().casefold()
        kw = keyword.strip().casefold()
        sf = scope_filter.strip().casefold() if scope_filter else None
        if not sq:
            return []
        sq_toks = [t for t in re.split(r"[^a-z0-9]+", sq) if len(t) >= 2]
        scored: List[Tuple[float, str, MemoryUnit]] = []
        for u in self.units:
            sc_cf = u.scope.casefold()
            if sf and sf not in sc_cf:
                continue
            hdr = u.searchable_text.splitlines()[0].casefold() if u.searchable_text else ""
            if sq in sc_cf or sq in hdr:
                score = 5.0
            else:
                hits = sum(1 for t in sq_toks if t in sc_cf or t in hdr)
                if not sq_toks or hits < max(1, (len(sq_toks) + 1) // 2):
                    continue
                score = hits / len(sq_toks)
            if kw:
                if kw in u.searchable_text.casefold():
                    score += 4.0
                else:
                    kt = [t for t in re.split(r"[^a-z0-9]+", kw) if len(t) >= 3]
                    score += 2.0 * sum(1 for t in kt if t in u.searchable_text.casefold()) / max(1, len(kt))
            if u.channel == "schema":
                score += 0.5
            scored.append((score, u.unit_id, u))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [u for _, _, u in scored[:k]]

    def resolve(self, witness: Witness) -> str:
        """Resolve a Witness back to the EXACT verbatim UTF-8 byte slice in the immutable archive."""
        ep = self.episodes_by_id.get(witness.episode_id)
        if ep is None:
            raise KeyError(f"Episode {witness.episode_id!r} not found")
        step = next((s for s in ep.steps if s.step_id == witness.step_id), None)
        if step is None:
            raise KeyError(f"Step {witness.step_id!r} not found in episode {witness.episode_id!r}")
        fields = dict(flatten_fields(step.observation, prefix="observation"))
        raw_text = fields.get(witness.field_path)
        if raw_text is None:
            raise KeyError(f"Field path {witness.field_path!r} not found in step {witness.step_id!r}")
        raw_bytes = raw_text.encode("utf-8")
        if witness.byte_end > witness.byte_start:
            return raw_bytes[witness.byte_start : witness.byte_end].decode("utf-8", errors="replace")
        return raw_text

    def grep_archive(
        self,
        literal: str,
        *,
        scope: Optional[str] = None,
        case_sensitive: bool = False,
        limit: int = 10,
    ) -> GrepResult:
        """Exact literal substring scan across 100% of ALL original archive fields (even text removed by denoising!)."""
        if not literal.strip():
            return GrepResult(literal, "EMPTY", scope, 0, sum(len(e.steps) for e in self.episodes), ())
        rx = re.compile(re.escape(literal), 0 if case_sensitive else re.IGNORECASE)
        scope_cf = scope.strip().casefold() if scope else None
        total_steps = 0
        matched_steps = 0
        matches: List[GrepMatch] = []

        for ep in self.episodes:
            for step in ep.steps:
                cur_scope = step.scope or "default"
                if scope_cf and scope_cf not in cur_scope.casefold():
                    continue
                total_steps += 1
                step_hit = False
                for fpath, text in flatten_fields(step.observation, prefix="observation"):
                    m = rx.search(text)
                    if m is None:
                        continue
                    idx, end_idx = m.start(), m.end()
                    step_hit = True
                    if len(matches) < limit:
                        # Compute exact UTF-8 byte offsets directly from original-text match span!
                        b_start = len(text[:idx].encode("utf-8"))
                        b_end = b_start + len(text[idx:end_idx].encode("utf-8"))
                        # Find line number and surrounding context
                        spans = line_byte_spans(text)
                        hit_i = next((i for i, (_, _, s0, s1) in enumerate(spans) if s0 <= b_start <= s1), 0)
                        lo = max(0, hit_i - 2)
                        hi = min(len(spans), hit_i + 3)
                        ctx = "\n".join(f"L{spans[i][0]}: {spans[i][1]}" for i in range(lo, hi))
                        w = Witness(
                            episode_id=ep.episode_id,
                            step_id=step.step_id,
                            field_path=fpath,
                            byte_start=b_start,
                            byte_end=b_end,
                            line_start=spans[hit_i][0] if spans else 1,
                            line_end=spans[hit_i][0] if spans else 1,
                        )
                        matches.append(
                            GrepMatch(
                                witness=w,
                                scope=cur_scope,
                                outcome=ep.outcome,
                                matched_text=text[idx:end_idx],
                                context=ctx,
                            )
                        )
                if step_hit:
                    matched_steps += 1

        if matched_steps > 0:
            status = "FOUND"
        elif scope_cf:
            status = "ABSENT_IN_SCOPE"
        else:
            status = "ABSENT_IN_ENTIRE_ARCHIVE"
        return GrepResult(
            pattern=literal,
            status=status,  # type: ignore[arg-type]
            searched_scope=scope,
            total_matching_steps=matched_steps,
            total_archive_steps=total_steps,
            matches=tuple(matches),
        )

    def find_between(
        self, anchor_a: str, anchor_b: str, *, limit: int = 3, scope: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return verbatim lines strictly between two sibling anchors across the archive (optionally scoped)."""
        a_cf = anchor_a.strip().casefold()
        b_cf = anchor_b.strip().casefold()
        scope_cf = scope.strip().casefold() if scope else None
        if not a_cf or not b_cf:
            return []
        results: List[Dict[str, Any]] = []
        seen_sigs: set[str] = set()
        for ep in self.episodes:
            for step in ep.steps:
                cur_scope = step.scope or "default"
                if scope_cf and scope_cf not in cur_scope.casefold():
                    continue
                for fpath, text in flatten_fields(step.observation, prefix="observation"):
                    lines = text.splitlines()
                    ia = [i for i, ln in enumerate(lines) if a_cf in ln.casefold()]
                    ib = [i for i, ln in enumerate(lines) if b_cf in ln.casefold()]
                    if not ia or not ib:
                        continue
                    best: Optional[Tuple[int, int]] = None
                    for i in ia:
                        for j in ib:
                            if 1 <= abs(j - i) <= 15:
                                lo, hi = (i, j) if i < j else (j, i)
                                if best is None or (hi - lo) < (best[1] - best[0]):
                                    best = (lo, hi)
                    if best is not None:
                        lo, hi = best
                        mid = [f"L{k + 1}: {lines[k].strip()}" for k in range(lo, hi + 1) if lines[k].strip()]
                        sig = "|".join(mid)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            results.append({
                                "episode_id": ep.episode_id,
                                "step_id": step.step_id,
                                "scope": step.scope or "default",
                                "anchor_a": anchor_a,
                                "anchor_b": anchor_b,
                                "verbatim_span": mid,
                            })
                            if len(results) >= limit:
                                return results
        return results

    # --- Verification & Enrichment ---
    def audit_coverage(self, *, adapter: Optional[str | Adapter] = None) -> CoverageAudit:
        """Independently verify Theorem 1: 0 missing projected lines and 0 missing adjacent pairs."""
        return audit_bigram_coverage(self.episodes, self.units, adapter=adapter or self.adapter_name)

    def enrich(
        self,
        *,
        llm: Optional[LLM] = None,
        anchors: bool = True,
        playbooks: bool = True,
        workers: int = 4,
        save_path: Optional[str | Path] = None,
    ) -> "MemCompileStore":
        """Produce a new enriched MemCompileStore (Axis 1 Semantic Anchors + Axis 2 Playbooks/SOPs).

        If `llm=None` and `playbooks=True`, runs offline extractive playbook & pass/fail SOP consolidation!
        """
        new_units = [u for u in self.units if u.kind not in ("playbook_unit", "sop_unit")]
        new_stats = dict(self.stats)

        if anchors and llm is not None:
            new_units, astats = enrich_semantic_anchors(new_units, llm, workers=workers)
            new_stats["axis1_anchors"] = astats
        if playbooks:
            pb_units, pstats = compile_playbooks(self.episodes, adapter=self.adapter_name, llm=llm, workers=workers)
            new_units.extend(pb_units)
            new_stats["axis2_playbooks"] = pstats

        new_stats["total_units"] = len(new_units)
        enriched = MemCompileStore(
            episodes=self.episodes,
            units=new_units,
            adapter_name=self.adapter_name,
            stats=new_stats,
            fingerprint=self.fingerprint,
            path=save_path or self.path,
        )
        if save_path is not None:
            enriched.save(save_path)
        return enriched


def compile_lossless(
    episodes: Sequence[AgentEpisode],
    *,
    adapter: str | Adapter = "structured",
    path: Optional[str | Path] = None,
    window_lines: int = 36,
    overlap_lines: int = 5,
    max_unit_chars: int = 2400,
    extractive_playbooks: bool = False,
) -> MemCompileStore:
    """Deterministic zero-LLM entry point compiling episodes into a verifiable MemCompileStore."""
    adp = get_adapter(adapter)
    units, stats = compile_units(
        episodes,
        adapter=adp,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
        max_unit_chars=max_unit_chars,
    )
    store = MemCompileStore(
        episodes=episodes,
        units=units,
        adapter_name=adp.name,
        stats=stats,
        path=path,
    )
    if extractive_playbooks:
        store = store.enrich(llm=None, anchors=False, playbooks=True)
    if path is not None:
        store.save(path)
    return store
