"""Additive SQLite compiled-unit index alongside Store's append-only turns table."""
from __future__ import annotations

import re
from hashlib import sha256
from typing import Sequence

from .compiler import COMPILER_VERSION, CompiledUnit, CompilerConfig, DeterministicCompiler, SourceRecord
from .provenance import SourceRef

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "which", "when", "where",
    "were", "been", "have", "has", "had", "are", "was", "does", "did", "not", "but", "all",
    "any", "can", "how", "who", "why", "into", "onto", "over", "under", "about", "between",
    "after", "before", "during", "than", "then", "also", "only", "most", "more", "some",
})


_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def _cjk_bigrams(text: str) -> list[str]:
    """Character bigrams for CJK runs.

    FTS5's unicode61 tokenizer treats a whole CJK run as one token, so a
    Chinese query term almost never equals a document token and retrieval
    returns nothing. Indexing and querying CJK bigrams restores recall
    without a segmentation dependency.
    """
    terms: list[str] = []
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[i:i + 2] for i in range(len(run) - 1))
    return terms


def _query_terms(query: str) -> list[str]:
    raw = re.findall(r"[^\W_]+", query.casefold())
    # Prefer informative terms (digits, long identifiers, non-stopwords)
    kept = [w for w in dict.fromkeys(raw) if len(w) >= 2 and (w not in _STOPWORDS or any(c.isdigit() for c in w))]
    if not kept:
        kept = list(dict.fromkeys(raw))
    # Replace whole-CJK-run terms with bigrams (see _cjk_bigrams).
    terms = [w for w in kept if not _CJK_RUN.fullmatch(w)]
    for w in _cjk_bigrams(query):
        if w not in terms:
            terms.append(w)
    return terms[:32]


class UnitStore:
    """Manages compiled_units and per-namespace FTS5 search without modifying turns schema."""

    def __init__(self, store, config: CompilerConfig | None = None) -> None:
        self.store = store
        self.compiler = DeterministicCompiler(config)
        suffix = sha256(store.ns.encode()).hexdigest()
        self.fts_table = "units_fts_" + suffix
        self._init_schema()

    def _init_schema(self) -> None:
        db = self.store.db
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """CREATE TABLE IF NOT EXISTS compiled_units(
                    unit_seq INTEGER PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    unit_id TEXT NOT NULL,
                    turn_seq INTEGER NOT NULL REFERENCES turns(seq),
                    record_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    thread TEXT NOT NULL,
                    offset INTEGER NOT NULL,
                    start_byte INTEGER NOT NULL,
                    end_byte INTEGER NOT NULL,
                    line_lo INTEGER NOT NULL,
                    line_hi INTEGER NOT NULL,
                    revision TEXT NOT NULL,
                    compiler_version TEXT NOT NULL,
                    searchable TEXT NOT NULL,
                    UNIQUE(namespace, unit_id)
                )"""
            )
            db.execute("CREATE INDEX IF NOT EXISTS idx_cu_ns_kind ON compiled_units(namespace, kind)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_cu_ns_turn ON compiled_units(namespace, turn_seq)")
            if self.store.fts:
                db.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.fts_table} "
                    "USING fts5(searchable, tokenize='porter unicode61')"
                )

    def compile_turn_row(self, row, *, in_tx: bool = False) -> list[CompiledUnit]:
        rec = SourceRecord(
            record_id=row["id"],
            raw_bytes=row["body"],
            thread=row["thread"],
            offset=row["offset"],
            title=row["title"],
            role=row["role"],
            revision=row["sha256"],
        )
        units = self.compiler.compile(rec)
        if not units:
            return []
        self._write_units(row["seq"], units, in_tx=in_tx)
        return units

    def _write_units(self, turn_seq: int, units: Sequence[CompiledUnit], *, in_tx: bool = False) -> None:
        db, ns = self.store.db, self.store.ns

        def _do() -> None:
            for u in units:
                bigrams = _cjk_bigrams(u.searchable_text)
                if bigrams:
                    u = CompiledUnit(
                        unit_id=u.unit_id, kind=u.kind, ref=u.ref,
                        searchable_text=u.searchable_text + " " + " ".join(bigrams),
                        compiler_version=u.compiler_version, score=u.score,
                    )
                cur = db.execute(
                    """INSERT OR IGNORE INTO compiled_units(
                        namespace, unit_id, turn_seq, record_id, kind, thread, offset,
                        start_byte, end_byte, line_lo, line_hi, revision, compiler_version, searchable
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        ns, u.unit_id, turn_seq, u.ref.record_id, u.kind, u.ref.thread, u.ref.offset,
                        u.ref.start_byte, u.ref.end_byte, u.ref.line_lo, u.ref.line_hi,
                        u.ref.revision, u.compiler_version, u.searchable_text,
                    ),
                )
                if cur.rowcount == 1 and self.store.fts:
                    db.execute(
                        f"INSERT INTO {self.fts_table}(rowid, searchable) VALUES (?, ?)",
                        (cur.lastrowid, u.searchable_text),
                    )

        if in_tx:
            _do()
        else:
            with db:
                db.execute("BEGIN IMMEDIATE")
                _do()

    def backfill(self) -> int:
        """Idempotently compile all turns in this namespace that do not yet have compiled units."""
        db, ns = self.store.db, self.store.ns
        rows = db.execute(
            """SELECT t.* FROM turns t
               WHERE t.namespace=? AND NOT EXISTS (
                   SELECT 1 FROM compiled_units c WHERE c.namespace=t.namespace AND c.turn_seq=t.seq
               )
               ORDER BY t.seq""",
            (ns,),
        ).fetchall()
        total = 0
        if not rows:
            return 0
        with db:
            db.execute("BEGIN IMMEDIATE")
            for row in rows:
                total += len(self.compile_turn_row(row, in_tx=True))
        return total

    def count_units(self) -> int:
        return int(
            self.store.db.execute(
                "SELECT count(*) FROM compiled_units WHERE namespace=?", (self.store.ns,)
            ).fetchone()[0]
        )

    def resolve(self, ref: SourceRef) -> str:
        row = self.store.db.execute(
            "SELECT body, sha256 FROM turns WHERE namespace=? AND id=?",
            (self.store.ns, ref.record_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown record_id: {ref.record_id}")
        return ref.resolve(row["body"])

    def search(
        self,
        query: str,
        *,
        unit_type: str | None = None,
        top_k: int = 8,
    ) -> list[CompiledUnit]:
        terms = _query_terms(query)
        if not terms:
            return []
        db, ns = self.store.db, self.store.ns
        limit = max(1, int(top_k))

        if self.store.fts:
            # First try high-precision AND over top rare/identifier terms if <= 4 terms, then fall back to OR BM25
            or_expr = " OR ".join(f'"{w}"' for w in terms)
            kind_clause = " AND c.kind=?" if unit_type else ""
            params_or: list[object] = [or_expr, ns]
            if unit_type:
                params_or.append(unit_type)
            params_or.append(max(limit * 4, 24))

            rows = db.execute(
                f"""SELECT c.*, bm25({self.fts_table}) AS bm
                    FROM {self.fts_table} f
                    JOIN compiled_units c ON c.unit_seq = f.rowid
                    WHERE {self.fts_table} MATCH ? AND c.namespace=?{kind_clause}
                    ORDER BY bm ASC, c.unit_seq DESC
                    LIMIT ?""",
                params_or,
            ).fetchall()

            # Rerank candidate pool cleanly by distinct query-term coverage + BM25 + structural boost
            scored: list[tuple[float, int, CompiledUnit]] = []
            term_set = set(terms)
            for r in rows:
                body_cf = r["searchable"].casefold()
                hits = sum(1 for w in term_set if w in body_cf)
                cov = hits / max(1, len(term_set))
                bm_score = -float(r["bm"])
                kind_bonus = 0.25 if r["kind"] in ("diff", "schema", "proc", "ui") else 0.0
                score = cov * 4.0 + bm_score * 0.15 + kind_bonus
                ref = SourceRef(
                    record_id=r["record_id"],
                    start_byte=r["start_byte"],
                    end_byte=r["end_byte"],
                    thread=r["thread"],
                    offset=r["offset"],
                    line_lo=r["line_lo"],
                    line_hi=r["line_hi"],
                    revision=r["revision"],
                )
                scored.append(
                    (
                        score,
                        int(r["unit_seq"]),
                        CompiledUnit(
                            unit_id=r["unit_id"],
                            kind=r["kind"],
                            ref=ref,
                            searchable_text=r["searchable"],
                            compiler_version=r["compiler_version"],
                            score=round(score, 4),
                        ),
                    )
                )
            scored.sort(key=lambda x: (-x[0], -x[1]))
            return [u for _, _, u in scored[:limit]]

        # Fallback without FTS5
        sql = "SELECT * FROM compiled_units WHERE namespace=?"
        params: list[object] = [ns]
        if unit_type:
            sql += " AND kind=?"
            params.append(unit_type)
        all_rows = db.execute(sql, params).fetchall()
        term_set = set(terms)
        scored_nf: list[tuple[float, int, CompiledUnit]] = []
        for r in all_rows:
            body_cf = r["searchable"].casefold()
            hits = sum(1 for w in term_set if w in body_cf)
            if hits == 0:
                continue
            ref = SourceRef(
                record_id=r["record_id"],
                start_byte=r["start_byte"],
                end_byte=r["end_byte"],
                thread=r["thread"],
                offset=r["offset"],
                line_lo=r["line_lo"],
                line_hi=r["line_hi"],
                revision=r["revision"],
            )
            scored_nf.append(
                (
                    float(hits),
                    int(r["unit_seq"]),
                    CompiledUnit(
                        unit_id=r["unit_id"],
                        kind=r["kind"],
                        ref=ref,
                        searchable_text=r["searchable"],
                        compiler_version=r["compiler_version"],
                        score=float(hits),
                    ),
                )
            )
        scored_nf.sort(key=lambda x: (-x[0], -x[1]))
        return [u for _, _, u in scored_nf[:limit]]
