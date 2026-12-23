"""Query-only multi-view retrieval. No annotation or generation dependency."""
from collections import Counter, defaultdict
import json
from math import log
import re
from hashlib import sha256
from time import perf_counter
from typing import NamedTuple
import logging

from .factory import DEFAULTS, MAX_VIEWS, canonical, index_spec, token_hash
from .store import words
from .types import BudgetExceededError, CapabilityError

logger = logging.getLogger(__name__)


def priority(hits):
    total = Counter()
    for j, scores in enumerate(hits):
        for i, score in scores.items():
            total[i] += score * (2 if j == 0 else 1 / max(1, len(hits) - 1))
    return {i: total[i] + max(h.get(i, 0) for h in hits) for i in total}


class TurnViews:
    def __init__(self, base, context, rows):
        self.base, self.context = base, context
        self.postings = defaultdict(list)
        self.terms = {}
        self.speakers = set()
        for i, t in rows.items():
            tokens = json.loads(t["terms"])
            self.speakers.update(json.loads(t["speakers"]))
            self.terms[i] = tokens
            for token in tokens:
                self.postings[token].append(i)

    def idf(self, term):
        return log((1 + len(self.terms)) / (1 + len(self.postings.get(term, ()))))

    def views(self, question):
        parts = re.split(r"(?:[,;:?!]|—| -- |\s+(?:and|versus|whereas|while|compared with|or)\s+)",
                         question, flags=re.I)
        clauses = [p.strip() for p in parts if len(words(p)) >= 4]
        quoted = re.findall(r"""(?<!\w)["'“‘]([^"'”’]{2,80})["'”’](?!\w)""", question)
        terms = [w for w in dict.fromkeys(words(question))
                 if (len(w) >= 4 or any(c.isdigit() for c in w)) and w in self.postings]
        rare = sorted(terms, key=lambda w: (w in self.speakers, self.idf(w)), reverse=True)[:6]
        literal = [w for w in re.findall(r"\b[\w.-]+", question)
                   if any(c.isdigit() for c in w) or any(c.isupper() for c in w[1:])
                   or w.casefold() in self.speakers
                   or (w[0].isupper() and not question.startswith(w))]
        extra = quoted[:2] + [" ".join(rare), " ".join(dict.fromkeys(literal))]
        return list(dict.fromkeys([question] + (clauses[:4] if len(parts) > 1 else [])
                                  + [p for p in extra if p.strip()]))

    def retrieve(self, queries, vectors):
        # Each index independently fuses stable dense and FTS5 BM25 ranks.
        hits = []
        for q, vec in zip(queries, vectors, strict=True):
            scores = Counter()
            for index in (self.base, self.context):
                for rank, i in enumerate(index.search(q, vec, 100), 1):
                    scores[i] += 20 / (19 + rank)
            hits.append(dict(scores))
        fused = priority(hits)
        ranked = sorted(fused, key=lambda i: (-fused[i], i))
        leaders = [i for h in hits for i in sorted(h, key=h.get, reverse=True)[:3]]
        seeds = list(dict.fromkeys(ranked[:8] + leaders))[:16]
        neighbors = []
        for i in seeds:
            t = self.base.turns[i]
            nearby = [self.base.at.get((t.thread, t.offset + n)) for n in (-2, -1, 1, 2)]
            children = sorted(self.base.children.get(i, ()), key=lambda x: (-fused.get(x, 0), x))
            neighbors.extend(x for x in [t.parent, *children[:4], *nearby] if x in self.terms)
            shared = Counter()
            for w in sorted(self.terms[i]):
                if len(w) >= 4 and 1 < len(self.postings[w]) <= max(4, len(self.terms) // 20):
                    for other in self.postings[w]:
                        if other != i:
                            shared[other] += self.idf(w)
            neighbors.extend(x for x, _ in shared.most_common(2))
        candidates = list(dict.fromkeys(ranked[:80] + leaders + neighbors + ranked))[:160]
        return dict(queries=queries, candidates=candidates, seeds=seeds,
                    votes=[{i: h.get(i, 0) / 2 for i in candidates} for h in hits])


def order(fused, votes):
    def key(i):
        return -(fused[i] ** .5 + .12 * votes[0][i] + .08 * max(h[i] for h in votes)), i

    return sorted(fused, key=key)


class Index:
    def __init__(self, turns, matrix, lexical):
        self.turns = turns
        self.ids = list(turns)
        self.matrix, self.lexical = matrix, lexical
        self.at, self.children = {}, defaultdict(list)
        for i, t in turns.items():
            self.at[t.thread, t.offset] = i
            if t.parent:
                self.children[t.parent].append(i)

    def search(self, query, vector, k):
        import numpy as np

        depth = max(80, 3 * k)
        dense = np.argsort(-(self.matrix @ vector), kind="stable")[:depth]
        scores = Counter()
        for weight, channel in ((1.8, (self.ids[i] for i in dense)), (1., self.lexical[query])):
            for rank, tid in enumerate(channel, 1):
                scores[tid] += weight / (40 + rank)
        return dict(scores.most_common(k))


class Turn(NamedTuple):
    thread: str
    offset: int
    parent: str | None
    body: str


def snapshot(store, question, cached=None, max_views=None):
    # Resolve the corpus and lexical ranks under one snapshot. Later feature
    # lookups must match these exact documents by digest.
    db = store.db
    with db:
        db.execute("BEGIN")
        seq = store._last() or 0
        if cached and cached[0] == seq:
            _, rows, engine = cached
            engine.base.lexical.clear()
            engine.context.lexical.clear()
        else:
            rows = {t["id"]: t for t in db.execute(
                f"""SELECT t.*,c.body AS enriched,f.terms,f.speakers FROM turns t
                JOIN {store.context} c ON t.seq=c.rowid JOIN term_features f USING(seq)
                WHERE t.namespace=? ORDER BY t.seq""", (store.ns,))}
            turns = {i: Turn(t["thread"], t["offset"], t["parent"], t["body"].decode())
                     for i, t in rows.items()}
            engine = TurnViews(Index(turns, None, {}), Index(turns, None, {}), rows)
        by_seq = {t["seq"]: i for i, t in rows.items()}
        queries = engine.views(question)[:max_views]
        for q in queries:
            terms = list(dict.fromkeys(re.findall(r"[^\W_]+", q.casefold())))[:64]
            expr = " OR ".join(f'"{w}"' for w in terms)
            for index, table in zip((engine.base, engine.context), (store.plain, store.context)):
                hits = db.execute(f"""SELECT rowid FROM {table}
                    WHERE {table} MATCH ? ORDER BY rank,rowid LIMIT 300""", (expr,)) if expr else ()
                index.lexical[q] = [by_seq[rowid] for rowid, in hits]
    return seq, rows, engine, queries


def widen(blobs):
    import numpy as np

    vectors = np.asarray([np.frombuffer(b, dtype="<f2") for b in blobs], dtype=np.float32)
    if vectors.shape != (len(blobs), 1024) or not np.isfinite(vectors).all():
        raise CapabilityError("Invalid turn vectors")
    return vectors


class Retrieval:
    def __init__(self, encoder, ranker, frame, device="cpu", dtype="float32", top_n=None):
        self.encoder, self.ranker, self.frame = encoder, ranker, frame
        self.top_n = top_n
        self.index_hash = canonical(index_spec(device, dtype))[1]
        self.token_hash = token_hash()
        self.cached = None

    def prepare(self, store, seq, rows, engine, context):
        db = store.db
        saved = {(n, v): (h, b) for n, v, h, b in db.execute("""
            SELECT seq,view,source_hash,vector FROM features JOIN turns USING(seq)
            WHERE namespace=? AND index_hash=?""", (store.ns, self.index_hash))}
        encoded_docs = {(n, v): (h, data) for n, v, h, data in db.execute("""
            SELECT seq,view,source_hash,data FROM token_features JOIN turns USING(seq)
            WHERE namespace=? AND index_hash=?""", (store.ns, self.token_hash))}
        tokens, pending, pending_tokens = {}, [], []
        plain = {i: f"[Thread {t.thread}] [{i}] {t.body}" for i, t in engine.base.turns.items()}
        for name, index, docs in (("plain", engine.base, plain), ("context", engine.context, context)):
            vectors, missing = {}, []
            for i, doc in docs.items():
                n = rows[i]["seq"]
                digest = sha256(doc.encode()).hexdigest()
                source, blob = saved.get((n, name), (None, None))
                if source == digest:
                    vectors[i] = blob
                else:
                    missing.append((i, n, digest))
                source, data = encoded_docs.get((n, name), (None, None))
                if source == digest:
                    tokens[i, name] = json.loads(data)
                else:
                    body = engine.base.turns[i].body
                    plain_view = name == "plain"
                    ids, offsets = self.ranker.document(body if plain_view else doc, plain_view)
                    line = DEFAULTS["line"].format(id=i, body=body)
                    length = self.frame.count(line + "\n") if plain_view else None
                    tokens[i, name] = ids, offsets, length
                    data = json.dumps(tokens[i, name], separators=(",", ":"))
                    pending_tokens.append((n, name, self.token_hash, digest, data))
            if missing:
                encoded = self.encoder.encode([docs[i] for i, _, _ in missing])
                for (i, n, digest), vector in zip(missing, encoded, strict=True):
                    vectors[i] = vector.astype("<f2").tobytes()
                    pending.append((n, name, self.index_hash, digest, vectors[i]))
            index.matrix = widen([vectors[i] for i in docs])
        if pending or pending_tokens:
            # Inference held no transaction. Never restore a stale contextual
            # feature after a concurrent parent or root invalidated it.
            with db:
                db.execute("BEGIN IMMEDIATE")
                if store._last() == seq:
                    db.executemany("INSERT OR REPLACE INTO features VALUES (?,?,?,?,?)", pending)
                    db.executemany("INSERT OR REPLACE INTO token_features VALUES (?,?,?,?,?)", pending_tokens)
        self.tokens = tokens
        self.cached = seq, rows, engine

    def search(self, store, question):
        seq, rows, engine, queries = snapshot(store, question, self.cached, MAX_VIEWS)
        if not rows:
            return seq, []
        try:
            start = perf_counter()
            context = {i: t["enriched"] for i, t in rows.items()}
            if engine.base.matrix is None:
                self.prepare(store, seq, rows, engine, context)
            built = perf_counter()
            vectors = self.encoder.encode(queries, is_query=True)
            pool = engine.retrieve(queries, vectors)
            found = perf_counter()
            # Expansion order alone is not fused rank, especially beyond 80.
            fused = priority(pool["votes"])
            candidates = sorted(fused, key=lambda i: (-fused[i], i))
            raw = {i: engine.base.turns[i].body for i in candidates[:self.top_n]}
            scores = self.ranker.score_turns(question, raw, {i: context[i] for i in raw}, self.tokens)
            ranked = order(scores["fused"], pool["votes"]) + candidates[len(raw):]
            logger.info("build=%.3f search=%.3f rerank=%.3f", built-start, found-built, perf_counter()-found)
            return seq, [dict(rows[i], line_tokens=self.tokens[i, "plain"][2]) for i in ranked]
        except (BudgetExceededError, CapabilityError):
            raise
        except Exception as e:
            raise CapabilityError("Local A2 retrieval failed") from e
