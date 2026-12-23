"""Pinned, offline-only retrieval inference."""
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
import logging

from .retrieval import Retrieval
from .types import CapabilityError, BudgetExceededError

ASSETS = json.loads(files(__package__).joinpath("assets.json").read_bytes())
QUERY = "Instruct: Given a memory query, retrieve relevant verbatim passages from history\nQuery: "
BATCH = 8
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_pair(query: str, document: str) -> str:
    return f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}"


@lru_cache(maxsize=64)
def file_digest(path, stamp):
    # A changed file, inode or symlink target must be checked again.
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, pins):
    for name, expected in pins.items():
        p = path / name
        try:
            st = p.stat()
            actual = file_digest(p, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        except OSError as e:
            raise CapabilityError(f"Missing or unreadable asset {p}") from e
        if actual != expected:
            raise CapabilityError(f"Asset digest mismatch for {p}")


def validate(root):
    try:
        if json.loads((root / "manifest.json").read_bytes()) != ASSETS:
            raise CapabilityError("Unknown local asset manifest")
    except (OSError, ValueError) as e:
        raise CapabilityError("Missing or invalid local-v1 manifest") from e
    for key, spec in ASSETS.items():
        verify(root / key, spec["sha256"])


@lru_cache(maxsize=2)
def tokenizer(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    return tok


def resolve_device(requested):
    if requested != "cpu":
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
                return "cuda"
        except (ImportError, RuntimeError) as e:
            if requested == "cuda":
                raise CapabilityError("CUDA bfloat16 unavailable") from e
        if requested == "cuda":
            raise CapabilityError("CUDA bfloat16 unavailable")
    return "cpu"


def allocation_error(exc):
    import torch

    cause = exc.__cause__ or exc
    return isinstance(cause, torch.OutOfMemoryError) or (
        isinstance(cause, RuntimeError) and any(msg in str(cause).lower()
        for msg in ("out of memory", "cublas_status_alloc_failed", "cuda error: memory allocation")))


def release_cuda():
    import gc
    import torch

    load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


class Backbone:
    def __init__(self, path, device, dtype):
        import torch
        from transformers import AutoModel

        net = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                        dtype=getattr(torch, dtype)).eval()
        if not net.config.tie_word_embeddings:
            raise CapabilityError("Expected tied Qwen3 vocabulary")
        # Two 151669 x 1024 tables would occupy another 592 MiB of VRAM.
        # Gather only the requested rows on host. All transformer layers
        # and the two-label output projection run on the selected device.
        self.vocab = net.get_input_embeddings()
        net.set_input_embeddings(None)
        self.net, self.device = net.to(device), device

    def __call__(self, input_ids, attention_mask=None, **kwargs):
        return self.net(inputs_embeds=self.vocab(input_ids).to(self.device),
                        attention_mask=None if attention_mask is None else attention_mask.to(self.device),
                        **kwargs)


@lru_cache(maxsize=2)
def load(path, device, dtype):
    return Backbone(path, device, dtype)


def retrieval(root, device, dtype, top_n, frame):
    try:
        return Retrieval(Encoder(tokenizer(root / "embedding"), load(root / "embedding", device, dtype)),
                         Ranker(root / "reranker", load(root / "reranker", device, dtype)),
                         frame, device, dtype, top_n)
    except Exception as e:
        raise CapabilityError(f"Unable to load local {device} models") from e


class Encoder:
    def __init__(self, tok, model):
        self.tokenizer, self.model = tok, model

    def encode(self, texts, is_query=False):
        import numpy as np
        import torch

        prefix, limit = (QUERY, 256) if is_query else ("", 384)
        token_ids = [enc.ids for enc in self.tokenizer.encode_batch([prefix + t for t in texts])]
        lengths = list(map(len, token_ids))
        logging.getLogger(__name__).info("Derived feature prefix=%d original lengths=%s", limit, lengths)
        features = [ids[:limit] for ids in token_ids]
        vectors = np.empty((len(texts), 1024), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(features[i]))
        with torch.inference_mode():
            for start in range(0, len(order), BATCH):
                chunk = order[start:start+BATCH]
                width = len(features[chunk[-1]])
                pad = self.tokenizer.token_to_id("<|endoftext|>")
                ids = torch.tensor([[pad] * (width-len(features[i])) + features[i] for i in chunk])
                mask = torch.tensor([[0] * (width-len(features[i])) + [1] * len(features[i]) for i in chunk])
                hidden = self.model(ids, mask, use_cache=False).last_hidden_state[:, -1]
                vectors[chunk] = torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy()
        if not np.isfinite(vectors).all():
            raise CapabilityError("Invalid embeddings")
        return vectors


def query_cache(model, prefix):
    """One immutable causal prefix per question. Discard each batch's KV tail."""
    import torch
    from transformers import DynamicCache

    class Prefix(DynamicCache):
        frozen = False

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if not self.frozen:
                return super().update(key_states, value_states, layer_idx, *args, **kwargs)
            layer = self.layers[layer_idx]

            def extend(head, tail):
                return torch.cat((head.expand(tail.shape[0], -1, -1, -1), tail), dim=-2)

            return extend(layer.keys, key_states), extend(layer.values, value_states)

    cache = Prefix(config=model.net.config)
    model(torch.tensor([prefix]), past_key_values=cache, use_cache=True)
    cache.frozen = True
    return cache


class Ranker:
    def __init__(self, snapshot, model):
        self.model = model
        self.max_length, self.batch_size = 512, BATCH
        self.tokenizer = tok = tokenizer(snapshot)
        # tokenizer_config.json also contains a generic chat template. Use the
        # snapshot's dedicated reranker template, including its final blank line.
        template = (snapshot / "chat_template.jinja").read_text()
        start = template.index("<|im_start|>system")
        prefix = template[start:template.index("<Instruct>")]
        self.prefix = self.tokens(prefix)
        self.suffix = self.tokens(SUFFIX)
        self.room = self.max_length - len(self.prefix) - len(self.suffix)
        self.labels = [tok.token_to_id(label) for label in ("no", "yes")]
        if self.room <= 0 or self.labels != [2152, 9693]:
            raise ValueError("Invalid prompt length or Qwen3 labels")
        if model is not None:
            self.projection = model.vocab.weight.detach()[self.labels].to(model.device)

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def document(self, text, plain):
        # The pinned pretokenizer separates the colon in "<Document>:"
        # from the mandatory space. The space belongs with the document.
        ids = self.tokens(" " + text)
        offsets = None
        if plain:
            raw = self.tokenizer.encode(text, add_special_tokens=False)
            offsets = [left for left, _ in raw.offsets]
        return ids, offsets

    def windows(self, qsize, body, header, full, offsets, overlap=64):
        """Re-encode only query-dependent cuts at source character boundaries."""
        available = self.room - qsize
        if len(full) <= available:
            return [full]

        def encode(fragment):
            return self.tokens(" " + header + fragment)

        if not body or len(encode(body[:1])) > available:
            raise BudgetExceededError("No document room after query and context")
        room = available - len(encode(""))
        if room <= 0 or overlap < 0:
            raise BudgetExceededError("Invalid window parameters")
        start, windows = 0, []
        while start < len(offsets):
            left = offsets[start]
            end = min(len(offsets), start + room)
            while end > start:
                right = offsets[end] if end < len(offsets) else len(body)
                if right > left and len(ids := encode(body[left:right])) <= available:
                    break
                end -= 1
            if end == start:
                raise BudgetExceededError("No complete character fits in window")
            windows.append(ids)
            if end == len(offsets):
                break
            start = end - min(overlap, (end - start) // 2)
            while start < end and offsets[start] <= left:
                start += 1
        return windows

    def score_turns(self, query, raw, context, tokens):
        """Batch both views together, then pool each turn and view separately."""
        if raw.keys() != context.keys():
            raise ValueError("Mismatched documents")
        ids = sorted(raw)
        qids = self.tokens(format_pair(query, "")[:-1])
        inputs, nw, nc = [], {}, {}
        for view, sizes in (("plain", nw), ("context", nc)):
            for tid in ids:
                body = raw[tid]
                if not body or not context[tid].endswith("[Turn] " + body):
                    raise ValueError(f"Invalid contextual body for {tid}")
                header = context[tid][:-len(body)] if view == "context" else ""
                docs = self.windows(len(qids), body, header, tokens[tid, view][0], tokens[tid, "plain"][1])
                sizes[tid] = len(docs)
                inputs.extend(docs)
        scores = iter(self.score(qids, inputs))

        def maxima(sizes):
            return {i: max(next(scores) for _ in range(sizes[i])) for i in ids}

        direct, enriched = maxima(nw), maxima(nc)
        fused = {i: .75 * max(direct[i], enriched[i]) + .25 * min(direct[i], enriched[i]) for i in ids}
        return dict(raw=direct, context=enriched, fused=fused, raw_windows=nw, context_windows=nc)

    def score(self, qids, inputs) -> list[float]:
        """Return P(yes | no, yes) in caller order. Never duplicate a batch tail."""
        import torch

        if not inputs:
            return []
        order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
        if len(qids) + len(inputs[order[0]]) > self.room:
            raise BudgetExceededError("Oversized reranker input")
        scores = []
        with torch.inference_mode():
            cache = query_cache(self.model, self.prefix + qids)
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start+self.batch_size]
                ids = [inputs[i] + self.suffix for i in chunk]
                # Causal attention cannot see right padding. Select each last
                # real token, so no padding mask or padded output head is needed.
                end = [len(row) - 1 for row in ids]
                batch = torch.tensor([row + [0] * (end[0] - pos) for row, pos in zip(ids, end)])
                hidden = self.model(batch, past_key_values=cache, use_cache=True).last_hidden_state
                last = hidden[range(len(ids)), end]
                binary = torch.nn.functional.linear(last, self.projection).float()
                scores.append(binary.log_softmax(dim=-1)[:, 1].exp())
        result = [0.] * len(order)
        for i, p in zip(order, torch.cat(scores).tolist(), strict=True):
            if not 0 <= p <= 1:
                raise ValueError("Invalid relevance probability")
            result[i] = p
        return result
