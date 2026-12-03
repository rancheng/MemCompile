"""The retrieval legs of a 2026-standard RAG stack: BM25, dense bi-encoder, RRF fusion, cross-encoder.

WHY EACH LEG IS HERE, AND WHAT IT IS ALLOWED TO BE

* **BM25.** Okapi at the literature constants, over the SAME morphological fold our own retriever uses
  (`ram.retrieval.tokens`). Reusing the fold is deliberate: it makes the baseline's sparse leg exactly
  as strong as ours, so nothing in the comparison can be attributed to us having a better tokenizer.
  It is the only thing imported from `ram/**` and it is read-only.

* **Dense bi-encoder.** `Qwen/Qwen3-Embedding-0.6B`, run locally on the RTX 3090. Our own harness
  BANS embeddings (D9: a semantic retriever answers "which note is about this" on the model's behalf,
  which is the capability the programme exists to elicit). That ban is a rule about what OUR system
  may contain -- it is not a rule the baseline has to obey, and applying it to the baseline would be
  the definition of handicapping the comparison. The baseline gets the embeddings.

* **RRF fusion.** `From BM25 to Corrective RAG` (arXiv 2604.01733) reports hybrid RRF + cross-encoder
  reranking dominating every other configuration it benchmarks; that is the configuration built here.
  k=60 is the Cormack et al. constant everyone uses.

* **Cross-encoder rerank.** `Qwen/Qwen3-Reranker-0.6B`, yes/no logit, also local. Reranks the fused
  top-N. `SciRerankBench` and the QRRanker paper both put a dedicated cross-encoder above pointwise
  bi-encoder scores; this is the strongest one that fits on the GPU we have.

WHAT WE DO NOT HAVE, STATED RATHER THAN SUBSTITUTED: no ColBERT/PLAID index (no served late-
interaction engine here, and PLAID's win is latency, not accuracy); no trained Self-RAG critic
(the released checkpoints are Llama-2-7B/13B fine-tunes and swapping in an untrained critic would
report a method we did not run); no Q-RAG value-trained embedder (training a retriever on this bench
would fit a component on our own questions, which is the one thing neither side may do).
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ram.retrieval import FOLD_VERSION, tokens as fold_tokens  # noqa: E402  read-only import

BM25_K1, BM25_B = 1.2, 0.75
RRF_K = 60

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"

# ONE GPU, MANY WORKER THREADS. The driver parallelises on the LLM call, and every one of those
# workers also wants the reranker: four concurrent forward passes over 200 x 1024-token pairs
# allocated four sets of activations at once and the run died with
#   exception:AcceleratorError: CUDA error: out of memory
# on 5 of 5 items -- recorded as `degraded`, which is exactly right and exactly useless. The GPU work
# is milliseconds next to a 200k-token completion, so serialising it costs nothing and removes the
# failure mode. A crashed arm is not a weak baseline, it is no baseline.
import threading  # noqa: E402
_GPU = threading.Lock()


# ---------------------------------------------------------------------------------------------
# sparse
# ---------------------------------------------------------------------------------------------

class BM25:
    """Okapi BM25 over whole chunks. Deterministic ties broken on corpus position."""

    def __init__(self, texts: Sequence[str]):
        self.docs = [fold_tokens(t) for t in texts]
        self.N = len(self.docs)
        self.dl = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.N else 1.0
        self.post: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(self.docs):
            for term, tf in Counter(d).items():
                self.post[term].append((i, tf))
        self.idf = {t: math.log(1.0 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.post.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        qt = fold_tokens(query)
        if not qt:
            return s
        norm = BM25_K1 * (1 - BM25_B + BM25_B * self.dl / max(1e-6, self.avgdl))
        for term in qt:
            p = self.post.get(term)
            if not p:
                continue
            idf = self.idf[term]
            idx = np.fromiter((i for i, _ in p), dtype=np.int64, count=len(p))
            tf = np.fromiter((f for _, f in p), dtype=np.float32, count=len(p))
            s[idx] += idf * (tf * (BM25_K1 + 1.0)) / (tf + norm[idx])
        return s

    def topk(self, query: str, k: int) -> List[Tuple[int, float]]:
        s = self.scores(query)
        k = min(k, self.N)
        idx = np.argpartition(-s, k - 1)[:k] if k < self.N else np.arange(self.N)
        idx = idx[np.lexsort((idx, -s[idx]))]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]


# ---------------------------------------------------------------------------------------------
# dense
# ---------------------------------------------------------------------------------------------

_QUERY_INSTRUCT = ("Instruct: Given a question about a forum conversation, retrieve the forum turn "
                   "that answers it\nQuery: ")
POOL_VERSION = "left_pad_last_tok_v2"


class DenseEncoder:
    """Qwen3-Embedding-0.6B, last-token pooled, L2-normalised, fp16 on the local GPU.

    Vectors are CACHED to disk keyed on (model, pooling version, chunk id list hash, text hash),
    because the distractor block is shared across every host env and re-embedding chunks per env
    would be paying multiple times for one thing.
    """

    def __init__(self, model_name: str = EMBED_MODEL, device: str = "cuda",
                 max_len: int = 1024, batch: int = 16,
                 query_instruct: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.pool_version = POOL_VERSION
        self.query_instruct = _QUERY_INSTRUCT if query_instruct is None else query_instruct
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.device, self.max_len, self.batch = device, max_len, batch

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        with _GPU:
            return self._encode(texts, is_query)

    def _encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        torch = self.torch
        out = []
        payload = [(self.query_instruct + t) if is_query else t for t in texts]
        for i in range(0, len(payload), self.batch):
            part = payload[i:i + self.batch]
            enc = self.tok(part, padding=True, truncation=True, max_length=self.max_len,
                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"]
            # Official Qwen3-Embedding pooling: when left-padded, the final non-pad token is always
            # index -1; fall back to right-pad mask sum only if padding_side is not left.
            left_padding = (mask[:, -1].sum() == mask.shape[0])
            if left_padding:
                v = h[:, -1]
            else:
                last = mask.sum(dim=1) - 1
                v = h[torch.arange(h.shape[0], device=h.device), last]
            v = torch.nn.functional.normalize(v.float(), p=2, dim=1)
            out.append(v.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype=np.float32)


class DenseIndex:
    def __init__(self, vecs: np.ndarray):
        self.vecs = vecs

    def topk(self, qvec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        s = self.vecs @ qvec.reshape(-1)
        k = min(k, s.shape[0])
        idx = np.argpartition(-s, k - 1)[:k] if k < s.shape[0] else np.arange(s.shape[0])
        idx = idx[np.lexsort((idx, -s[idx]))]
        return [(int(i), float(s[i])) for i in idx]


def embed_chunks_cached(encoder: DenseEncoder, chunk_ids: Sequence[str], texts: Sequence[str],
                        cache_dir: Path, tag: str) -> np.ndarray:
    import hashlib
    cache_dir.mkdir(parents=True, exist_ok=True)
    # THE TEXT + POOL_VERSION ARE IN THE KEY. Ids alone collided across corpus versions, and
    # pre-fix left-pad caches used broken right-pad indexing.
    th = hashlib.sha1("\x1e".join(texts).encode("utf-8", "replace")).hexdigest()
    pv = getattr(encoder, "pool_version", POOL_VERSION)
    h = hashlib.sha1(("|".join(chunk_ids) + "||" + encoder.name + "||" + pv + "||" + str(encoder.max_len) + "||" + th).encode()).hexdigest()[:16]
    p = cache_dir / f"{tag}.{h}.npy"
    if p.exists():
        return np.load(p)
    v = encoder.encode(texts, is_query=False)
    np.save(p, v)
    return v


# ---------------------------------------------------------------------------------------------
# fusion + rerank
# ---------------------------------------------------------------------------------------------

def rrf(rankings: Sequence[Sequence[Tuple[int, float]]], k: int = RRF_K,
        weights: Optional[Sequence[float]] = None) -> List[Tuple[int, float]]:
    """Reciprocal rank fusion. Ties break on the document index so the order is reproducible."""
    w = list(weights or [1.0] * len(rankings))
    acc: Dict[int, float] = defaultdict(float)
    for wi, run in zip(w, rankings):
        for rank, (doc, _) in enumerate(run):
            acc[doc] += wi / (k + rank + 1)
    return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))


class CrossEncoder:
    """Qwen3-Reranker-0.6B as a pointwise yes/no cross-encoder, the released usage."""

    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
              "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
              "<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = ("Given a question about a forum conversation, decide whether this forum turn supplies "
                "any part of the evidence needed to answer it")

    def __init__(self, model_name: str = RERANK_MODEL, device: str = "cuda",
                 max_len: int = 1024, batch: int = 2, instruct: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.instruct = self.INSTRUCT if instruct is None else instruct
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.device, self.max_len, self.batch = device, max_len, batch
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self._prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self._suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)

    def score(self, query: str, docs: Sequence[str]) -> List[float]:
        with _GPU:
            return self._score(query, docs)

    def _score(self, query: str, docs: Sequence[str]) -> List[float]:
        torch = self.torch
        body_budget = max(32, self.max_len - len(self._prefix_ids) - len(self._suffix_ids))
        bodies = [f"<Instruct>: {self.instruct}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        out: List[float] = []
        for i in range(0, len(bodies), self.batch):
            part = bodies[i:i + self.batch]
            # Official Qwen3-Reranker truncation: truncate ONLY the body so PREFIX and SUFFIX
            # (assistant turn + empty think block) are NEVER clipped off long documents.
            body_enc = self.tok(part, padding=False, truncation=True, max_length=body_budget,
                                add_special_tokens=False)
            seqs = [self._prefix_ids + ids + self._suffix_ids for ids in body_enc["input_ids"]]
            enc = self.tok.pad({"input_ids": seqs}, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                try:
                    logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = self.model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out.extend(torch.log_softmax(pair, dim=1)[:, 1].exp().cpu().numpy().tolist())
        return out


def retriever_manifest() -> Dict:
    return {"bm25": {"k1": BM25_K1, "b": BM25_B, "fold": FOLD_VERSION,
                     "note": "same morphological fold as ram/retrieval.py, on purpose"},
            "dense": EMBED_MODEL, "dense_pool": POOL_VERSION,
            "reranker": RERANK_MODEL, "reranker_truncation": "body_only_preserve_suffix",
            "fusion": f"RRF k={RRF_K}"}
