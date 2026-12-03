"""Isolated session-window and directory indexes using the repository's RAG models."""
from __future__ import annotations

import calendar
import gc
import math
import re
import threading
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from baselines.rag import retrievers as rag


QUERY_INSTRUCTION = "Instruct: Given a question about a user's long-term conversation history, retrieve the relevant session or turn\nQuery: "
RERANK_INSTRUCTION = "Given a question about a user's long-term conversation history, judge whether this passage supplies relevant evidence or temporal context"
_MODES = {'bm25', 'dense', 'hybrid', 'hybrid_rerank', 'time_aware_hybrid_rerank'}
_MODEL_LOCK = threading.RLock()
_SHARED_MODELS: Dict[tuple, Any] = {}
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if i}
_MONTH_PATTERN = '|'.join(_MONTHS)


@dataclass
class IndexedDoc:
    doc_id: str
    channel: str
    text: str
    session_id: str = ''
    obs_ts: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    doc_id: str
    channel: str
    score: float
    text: str
    session_id: str
    obs_ts: Optional[float]
    meta: Dict[str, Any]
    provenance: Dict[str, Any]


@dataclass
class _Channel:
    docs: tuple
    sparse: rag.BM25
    vectors: Any


def _temporal_constraints(query, lower, upper):
    """Bounds are inclusive UTC epoch seconds. Relative weeks use the upper bound as clock."""
    month_filter = None
    low = -math.inf if lower is None else lower
    high = math.inf if upper is None else upper
    anchor_ts = upper if upper is not None else lower
    anchor = datetime.fromtimestamp(anchor_ts, timezone.utc) if anchor_ts is not None else None
    q = query.casefold()
    if anchor and re.search(r'\blast week\b', q):
        monday = anchor.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=anchor.weekday())
        low = max(low, (monday - timedelta(days=7)).timestamp())
        high = min(high, math.nextafter(monday.timestamp(), -math.inf))
    pattern = rf'\b(before|after|in)\s+(?:(\d{{4}}-\d{{2}}-\d{{2}})|({_MONTH_PATTERN})(?:\s+(\d{{4}}))?)\b'
    for match in re.finditer(pattern, q):
        relation, iso, month, year = match.groups()
        if iso:
            try:
                first = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            end = first + timedelta(days=1)
        else:
            if year is None and anchor is None:
                if relation == 'in':
                    month_filter = _MONTHS[month]
                continue
            y = int(year) if year else anchor.year
            m = _MONTHS[month]
            first = datetime(y, m, 1, tzinfo=timezone.utc)
            end = first + timedelta(days=calendar.monthrange(y, m)[1])
        if relation == 'before':
            high = min(high, math.nextafter(first.timestamp(), -math.inf))
        elif relation == 'after':
            low = max(low, end.timestamp())
        else:
            low = max(low, first.timestamp())
            high = min(high, math.nextafter(end.timestamp(), -math.inf))
    return low, high, month_filter


def _card_score(meta, query):
    fields = meta.get('card') or {}
    score = 0
    for key, expected in query.items():
        expected = str(expected).strip().casefold()
        if not expected:
            continue
        value = fields.get(key, meta.get(key))
        values = value if isinstance(value, (list, set, tuple)) else (value,)
        score += any(v is not None and str(v).strip().casefold() == expected for v in values)
    return score


class DualChannelIndex:
    def __init__(self, use_dense: bool = False, use_reranker: bool = False,
                 low_vram: bool = False, *, device: str = 'cuda',
                 dense_model: str = rag.EMBED_MODEL, rerank_model: str = rag.RERANK_MODEL):
        self.use_dense, self.use_reranker = use_dense, use_reranker
        self.low_vram, self.device = low_vram, device
        self.dense_model, self.rerank_model = dense_model, rerank_model
        self._models = {}
        self._channels = {}
        self._lock = threading.RLock()

    def _with_model(self, kind, operation):
        # Share one resident model instance per (kind, model_name, device) across DualChannelIndex
        # objects so raw/state/directory indexes never load duplicate copies onto the GPU.
        with _MODEL_LOCK:
            model_name = self.dense_model if kind == 'dense' else self.rerank_model
            cache_key = (kind, model_name, self.device)
            try:
                model = _SHARED_MODELS.get(cache_key)
                if model is None:
                    if kind == 'dense':
                        model = rag.DenseEncoder(model_name, device=self.device,
                            batch=1 if self.low_vram else 16, query_instruct=QUERY_INSTRUCTION)
                    else:
                        model = rag.CrossEncoder(model_name, device=self.device,
                            batch=1 if self.low_vram else 2, instruct=RERANK_INSTRUCTION)
                    if not self.low_vram:
                        _SHARED_MODELS[cache_key] = model
                return operation(model)
            finally:
                if self.low_vram:
                    _SHARED_MODELS.pop(cache_key, None)
                    gc.collect()
                    if self.device.startswith('cuda'):
                        import torch
                        torch.cuda.empty_cache()

    def _build(self, channel, docs, cache_dir, tag):
        docs = tuple(replace(d, meta=deepcopy(d.meta)) for d in docs)
        ids = [d.doc_id for d in docs]
        if any(d.channel != channel for d in docs):
            raise ValueError(f'every document must belong to {channel!r}')
        if len(set(ids)) != len(ids):
            raise ValueError(f'duplicate document id within {channel}')
        texts = [d.text for d in docs]
        sparse = rag.BM25(texts)
        vectors = None
        if docs and self.use_dense:
            if cache_dir is None:
                vectors = self._with_model('dense', lambda encoder: encoder.encode(texts))
            else:
                if not tag or Path(tag).name != tag:
                    raise ValueError('cache tag must be a single filename component')
                vectors = self._with_model('dense', lambda encoder: rag.embed_chunks_cached(
                    encoder, ids, texts, Path(cache_dir) / channel, tag))
        with self._lock:
            self._channels[channel] = _Channel(docs, sparse, vectors)

    def build_raw(self, docs: Sequence[IndexedDoc], cache_dir: Optional[Path] = None,
                  tag: str = 'raw'):
        self._build('raw', docs, cache_dir, tag)

    def build_directory(self, docs: Sequence[IndexedDoc], cache_dir: Optional[Path] = None,
                        tag: str = 'dir'):
        self._build('directory', docs, cache_dir, tag)

    def search_raw(self, query: str, top_k: int = 10, mode: str = 'hybrid_rerank',
                   rerank_pool: int = 40, time_min_ts: Optional[float] = None,
                   time_max_ts: Optional[float] = None, exclude_ids: Optional[Set[str]] = None) -> List[SearchHit]:
        if time_min_ts is not None and time_max_ts is not None and time_min_ts > time_max_ts:
            raise ValueError('time_min_ts exceeds time_max_ts')
        timed = mode == 'time_aware_hybrid_rerank'
        low, high, month = _temporal_constraints(query if timed else '', time_min_ts, time_max_ts)
        constrained = month is not None or math.isfinite(low) or math.isfinite(high)
        excluded = exclude_ids or set()

        def eligible(doc):
            if doc.doc_id in excluded:
                return False
            if not constrained:
                return True
            ts = doc.obs_ts
            return (ts is not None and low <= ts <= high and
                    (month is None or datetime.fromtimestamp(ts, timezone.utc).month == month))

        recent = timed and bool(re.search(r'\b(most recent|latest|newest|last week)\b', query, re.I))
        return self._search('raw', query, top_k, mode, rerank_pool, eligible, {}, recent)

    def search_directory(self, query: str, top_k: int = 10, mode: str = 'hybrid_rerank',
                         node_types: Optional[Set[str]] = None, card_query: Optional[Dict[str, str]] = None,
                         rerank_pool: int = 40) -> List[SearchHit]:
        def eligible(doc):
            return node_types is None or doc.meta.get('node_type', doc.meta.get('type')) in node_types
        return self._search('directory', query, top_k, mode, rerank_pool, eligible, card_query or {}, False)

    def _search(self, channel, query, top_k, mode, rerank_pool, eligible, card_query, recent):
        if mode not in _MODES:
            raise ValueError(f'unknown retrieval mode {mode!r}')
        if top_k < 0 or rerank_pool < 1:
            raise ValueError('invalid retrieval depth')
        if mode == 'dense' and not self.use_dense:
            raise ValueError('dense-only search requires use_dense=True')
        with self._lock:
            index = self._channels.get(channel)
        if not top_k or index is None:
            return []
        candidates = [i for i, doc in enumerate(index.docs) if eligible(doc)]
        if not candidates:
            return []
        runs = {}

        def ranked(pairs):
            return sorted(pairs, key=lambda x: (-x[1], x[0]))

        if mode != 'dense':
            scores = index.sparse.scores(query)
            runs['sparse'] = ranked((i, float(scores[i])) for i in candidates if scores[i] > 0)
        if self.use_dense and mode != 'bm25':
            qvec = self._with_model('dense', lambda encoder: encoder.encode([query], is_query=True)[0])
            scores = index.vectors @ qvec
            runs['dense'] = ranked((i, float(scores[i])) for i in candidates)
        if card_query:
            agreement = [(i, _card_score(index.docs[i].meta, card_query)) for i in candidates]
            runs['card'] = ranked(pair for pair in agreement if pair[1])
        ranks = {name: {i: r for r, (i, _) in enumerate(run, 1)} for name, run in runs.items()}
        if recent:
            supported = {i for run in runs.values() for i, _ in run}
            runs['recency'] = ranked((i, index.docs[i].obs_ts) for i in supported if index.docs[i].obs_ts is not None)
        if len(runs) == 1:
            fused = next(iter(runs.values()))
        else:
            fused = rag.rrf(list(runs.values()))
        pool = fused[:max(top_k, rerank_pool)]
        reranked = {}
        if pool and self.use_reranker and mode.endswith('_rerank'):
            passages = [index.docs[i].text for i, _ in pool]
            values = self._with_model('rerank', lambda model: model.score(query, passages))
            reranked = {i: float(value) for (i, _), value in zip(pool, values, strict=True)}
            # Stable ties retain the fusion order, including time/card evidence.
            pool = sorted(reranked.items(), key=lambda pair: -pair[1])
        hits = []
        for i, score in pool[:top_k]:
            doc = index.docs[i]
            provenance = {name + '_rank': ranks.get(name, {}).get(i) for name in ('sparse', 'dense', 'card')}
            provenance['rerank_score'] = reranked.get(i)
            hits.append(SearchHit(doc.doc_id, channel, float(score), doc.text, doc.session_id,
                                  doc.obs_ts, deepcopy(doc.meta), provenance))
        return hits
