"""Zero-dependency inverted-index BM25 retriever with deterministic tie-breaking."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..models import Channel, MemoryUnit, SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").casefold())


class BM25Index:
    """Fast stdlib BM25 inverted index with channel & scope pre-filtering and deterministic tie-breaks."""

    def __init__(self, units: Sequence[MemoryUnit], *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.units: Dict[str, MemoryUnit] = {u.unit_id: u for u in units}
        self.doc_len: Dict[str, int] = {}
        self.postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self.df: Dict[str, int] = {}

        total_len = 0
        for u in units:
            toks = tokenize(u.searchable_text)
            dl = len(toks)
            self.doc_len[u.unit_id] = dl
            total_len += dl
            tf = Counter(toks)
            for term, freq in tf.items():
                self.postings[term].append((u.unit_id, freq))

        self.n_docs = max(1, len(units))
        self.avgdl = total_len / self.n_docs if units else 1.0
        for term, plist in self.postings.items():
            self.df[term] = len(plist)

    def search(
        self,
        query: str,
        *,
        k: int = 9,
        channels: Optional[Iterable[Channel]] = None,
        scope: Optional[str] = None,
    ) -> List[SearchHit]:
        q_terms = tokenize(query)
        if not q_terms or not self.units:
            return []
        ch_set = set(channels) if channels is not None else None
        scope_cf = scope.strip().casefold() if scope else None

        scores: Dict[str, float] = defaultdict(float)
        for term in q_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for uid, tf in plist:
                u = self.units[uid]
                if ch_set is not None and u.channel not in ch_set:
                    continue
                if scope_cf is not None and scope_cf not in u.scope.casefold():
                    continue
                dl = self.doc_len[uid]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
                scores[uid] += idf * (tf * (self.k1 + 1.0)) / max(1e-9, denom)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [
            SearchHit(unit=self.units[uid], score=round(sc, 6), channel=self.units[uid].channel, rank=i + 1)
            for i, (uid, sc) in enumerate(ranked)
        ]
