"""Append-only memory with bare and local A2 profiles."""
import os
import warnings
from pathlib import Path

from .factory import DEFAULTS, TOP_N, resolve, local
from .framing import Bare, framing, pack
from .reader import CPUReader, HTTPReader, dispatch
from .store import Store, xdg
from .types import (Answer, BudgetExceededError, CapabilityError, Context,
                    IdempotencyConflictError, Message, Reader, Request, Trace, Usage)

__version__ = "0.2.0.dev0"

__all__ = ["Memory", "Answer", "Context", "Message", "Reader", "HTTPReader", "Request", "Trace", "Usage",
           "BudgetExceededError", "CapabilityError", "IdempotencyConflictError"]


def _positive(limit):
    if type(limit) is not int or limit <= 0:
        raise ValueError("Budget must be a positive integer")


class Memory:
    """Append literal turns, retrieve a budgeted packet or ask a one-shot reader.

    Local retrieval can fill derived SQLite features on first use. Inspect
    manifest and config_hash for the effective retrieval and reader settings.
    """

    def __init__(self, path: str | Path | None = None, *, namespace: str = "default",
                 reader: Reader | None = None, multi_step: bool = False, device: str = "auto",
                 rerank_top_n: int | None = TOP_N) -> None:
        if multi_step:
            raise CapabilityError("Multi-step reading is not implemented")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Expected device='auto', 'cpu' or 'cuda'")
        if rerank_top_n is not None and (type(rerank_top_n) is not int or rerank_top_n <= 0):
            raise ValueError("Expected a positive integer rerank_top_n or None for all")
        self._top_n = rerank_top_n
        self._auto = device == "auto"
        self._device, self._dtype = "cpu", None
        root = xdg("CACHE", ".cache") / "local-v1"
        self._retrieval = None
        self._reader = reader
        if os.path.lexists(root):
            from . import models

            models.validate(root)
            self._frame = framing(root / "reader")
            if reader is None:
                self._reader = CPUReader(root, self._frame)
            elif (not isinstance(getattr(reader, "identity", None), str) or not reader.identity.strip()
                  or not callable(getattr(reader, "complete", None))):
                raise CapabilityError("Expected a verified reader with identity and complete")
            self._root = root
            self._backend = self._reader.identity if reader is None else "supplied:" + reader.identity
            resolved = models.resolve_device(device)
            try:
                self._configure(resolved)
            except CapabilityError as e:
                if not (self._auto and resolved == "cuda" and models.allocation_error(e)):
                    raise
            if self._retrieval is None:
                self._fallback()
        elif reader is not None or device == "cuda":
            raise CapabilityError("Supplied readers and CUDA require the verified local profile")
        else:
            self._frame = Bare()
            warnings.warn("No local assets. Using bare-lexical retrieval and extractive answers "
                          "with UTF-8 byte budgets.", UserWarning)
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Expected a nonempty namespace")
        if path is None:
            path = os.getenv("MEMCOMPILE_DB_PATH") or xdg("DATA", ".local/share") / "memory-v2.sqlite"
        self._store = Store(path, namespace)
        if self._retrieval is None:
            self._manifest, self._hash = resolve(self._store.fts)
        elif not self._store.fts:
            self._store.db.close()
            raise CapabilityError("Local A2 requires SQLite FTS5")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._store.db.close()

    def _configure(self, device):
        from . import models

        dtype = "bfloat16" if device == "cuda" else "float32"
        self._retrieval = models.retrieval(self._root, device, dtype, self._top_n, self._frame)
        self._manifest, self._hash = local(self._backend, device, dtype, self._top_n)
        self._device, self._dtype = device, dtype

    def _fallback(self):
        from .models import release_cuda

        warnings.warn("Insufficient CUDA memory. Retrying retrieval on CPU float32.", RuntimeWarning)
        self._retrieval = None
        release_cuda()
        self._configure("cpu")

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str | None:
        return self._dtype

    @property
    def profile(self) -> str:
        return "local-a2" if self._retrieval else DEFAULTS["profile"]

    @property
    def config_hash(self) -> str:
        return self._hash

    @property
    def manifest(self) -> str:
        return self._manifest

    def add(self, text: str, *, id: str | None = None, thread: str = "default",
            parent: str | None = None, title: str = "", role: str = "user",
            key: str | None = None) -> str:
        if not all(isinstance(v, str) for v in (text, thread, title, role)):
            raise TypeError("Turn text, thread, title and role must be strings")
        if not all(v is None or isinstance(v, str) for v in (id, parent, key)):
            raise TypeError("ID, parent and key must be strings when supplied")
        return self._store.append(text, id, thread, parent, title, role, key)

    def _search(self, query):
        if self._retrieval:
            return self._retrieval.search(self._store, query)
        return self._store.search(query)

    def _pack(self, query, limit):
        try:
            return pack(self._frame, query, limit, self._search, self.profile, self.config_hash)
        except CapabilityError as e:
            from .models import allocation_error

            if not (self._auto and self.device == "cuda" and allocation_error(e)):
                raise
        # Release the failing traceback before freeing device allocations.
        # Retry only retrieval. No reader request has been dispatched.
        self._fallback()
        return pack(self._frame, query, limit, self._search, self.profile, self.config_hash)

    def context(self, query: str, budget_tokens: int) -> Context:
        return self._pack(query, budget_tokens)[0]

    def ask(self, query: str, budget_tokens: int = DEFAULTS["physical"], *,
            seed: int = DEFAULTS["seed"]) -> Answer:
        _positive(budget_tokens)
        if type(seed) is not int:
            raise ValueError("Expected an integer seed")
        reserve = DEFAULTS["reserve"]
        if budget_tokens <= reserve:
            raise BudgetExceededError("No input allowance after output reservation")
        allowance = min(DEFAULTS["physical"], budget_tokens) - reserve
        ctx, ranked = self._pack(query, min(DEFAULTS["input"], allowance))
        ids = tuple(t["id"] for t in ranked)
        if not ids:
            trace = Trace(seed, budget_tokens, (), None)
            return Answer("", ctx, "insufficient", (), 0, 0, 0, trace)
        if self._retrieval:
            return dispatch(self._reader, self._frame, ctx, Trace(seed, budget_tokens, ids, None))
        for t in ranked:
            body = t["body"]
            if t["id"] in ctx.ids and len(body) <= reserve:
                total = ctx.input_tokens + len(body)
                usage = Usage(ctx.input_tokens, len(body), total)
                trace = Trace(seed, budget_tokens, ids, t["id"])
                return Answer(body.decode(), ctx, "extractive", (usage,), total, total,
                              ctx.input_tokens + reserve, trace)
        raise BudgetExceededError("No admitted literal answer fits the output reserve")
