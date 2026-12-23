"""Optional installed-wheel tests with the verified local-v1 assets."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from development import FIX, fixtures
from memcompile import Memory, HTTPReader, BudgetExceededError, CapabilityError, Trace
from memcompile import models, reader, retrieval, store

ROOT = store.xdg("CACHE", ".cache") / "local-v1"
EDGES = json.loads((FIX / "edges.json").read_bytes())


def response(n):
    return dict(model="Qwen/Qwen3.5-9B", id="r1",
                choices=[dict(message=dict(role="assistant", content="OK"), finish_reason="stop")],
                usage=dict(prompt_tokens=n, completion_tokens=2, total_tokens=n + 2))


class Counting:
    identity = "test-counting"

    def complete(self, request):
        self.requests.append(request)
        return self.result


class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Counting()
        with patch.object(models, "retrieval", return_value=object()):
            cls.memory = Memory(":memory:", reader=cls.reader)
        cls.addClassCleanup(cls.memory.__exit__, None, None, None)
        cls.tok = Tokenizer.from_file(str(ROOT / "reader/tokenizer.json"))
        cls.system = fixtures()["system"]
        cls.memory.add("北京 e\u0301🚲  ", id="i")
        cls.db = cls.memory._store.db
        cls.db.execute("PRAGMA query_only=ON")
        cls.rows = cls.db.execute("SELECT * FROM turns").fetchall()

    def setUp(self):
        self.reader.requests = []
        self.writes = self.db.total_changes
        search = patch.object(self.memory, "_search", return_value=(1, self.rows))
        self.search = search.start()
        self.addCleanup(search.stop)

    def tearDown(self):
        self.assertEqual(self.writes, self.db.total_changes)

    def count(self, query, packet="[i] 北京 e\u0301🚲  "):
        wire = (f"<|im_start|>system\n{self.system}<|im_end|>\n<|im_start|>user\n"
                f"Question: {query}\n\nVerified Evidence:\n{packet}\n\nAnswer concisely:"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return len(self.tok.encode(wire, add_special_tokens=False).ids)

    def test_exact_and_one_over(self):
        query = "中文" + " x" * (3328 - self.count("中文"))
        self.assertEqual(self.count(query), 3328)
        self.reader.result = response(3328)
        answer = self.memory.ask(query, 16000)
        self.assertEqual(answer.context, self.memory.context(query, 3328))
        self.assertEqual(answer.peak_reserved, 4096)
        self.assertEqual(answer.peak_actual, 3330)
        self.assertEqual(answer.trace.request.max_tokens, 768)
        self.assertEqual(len(self.reader.requests), 1)
        self.assertEqual(answer.context.text, "[i] 北京 e\u0301🚲  ")
        with self.assertRaises(BudgetExceededError):
            self.memory.ask(query, 4095)
        with self.assertRaises(BudgetExceededError):
            self.memory.ask(query + " x")
        mandatory = "Q" + " x" * (3329 - self.count("Q", ""))
        self.assertEqual(self.count(mandatory, ""), 3329)
        self.search.reset_mock()
        with self.assertRaises(BudgetExceededError):
            self.memory.ask(mandatory)
        self.search.assert_not_called()
        self.assertEqual(len(self.reader.requests), 1)

    def test_final_guard(self):
        ctx = self.memory.context("q", 3328)
        trace = Trace(101, ctx.input_tokens + 767, ("i",), None)
        for bad in (ctx, replace(ctx, counter="other"), replace(ctx, input_tokens=1),
                    replace(ctx, rendered="shorter")):
            with self.assertRaises(BudgetExceededError):
                reader.dispatch(self.reader, self.memory._frame, bad,
                                trace if bad is ctx else replace(trace, budget_tokens=4096))
        for reserve in (0, -1, 769, True, 1.0):
            with patch.object(reader, "DEFAULTS", dict(reader.DEFAULTS, reserve=reserve)):
                with self.assertRaises(BudgetExceededError):
                    reader.dispatch(self.reader, self.memory._frame, ctx, replace(trace, budget_tokens=4096))
        self.assertFalse(self.reader.requests)

    def test_empty_and_backfill(self):
        self.search.return_value = 1, []
        self.assertEqual(self.memory.ask("Q").finish_reason, "insufficient")
        self.assertFalse(self.reader.requests)
        large = [dict(id=str(i), body=b" x" * 4000, thread="t", offset=i) for i in range(65)]
        self.search.return_value = 1, large + self.rows * 2
        ctx = self.memory.context("Q", 3328)
        self.assertEqual(ctx.ids, ("i",))
        self.assertEqual(len(ctx.skipped), 65)

    def test_telemetry(self):
        n = self.count("Q")
        for field, value in [("id", ""), ("model", "other"), ("choices", []), ("usage", None),
                             ("prompt_tokens", n+1), ("completion_tokens", 0), ("completion_tokens", True),
                             ("completion_tokens", 769), ("total_tokens", float(n+2)),
                             ("total_tokens", n), ("finish_reason", "error"), ("content", " ")]:
            r = self.reader.result = response(n)
            choice = r["choices"][0]
            next(d for d in (r, r["usage"], choice, choice["message"]) if field in d)[field] = value
            with self.assertRaises(CapabilityError, msg=field):
                self.memory.ask("Q")
        self.reader.result = response(n)
        self.reader.result["choices"][0]["finish_reason"] = "length"
        result = self.memory.ask("Q")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.total_tokens, n+2)

    def test_http_transport(self):
        requests = []
        n = self.count("Q")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200 if len(requests) == 1 else 503)
                self.end_headers()
                self.wfile.write(json.dumps(response(n)).encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                client = HTTPReader(f"http://127.0.0.1:{server.server_port}/v1")
                with patch.object(self.memory, "_reader", client):
                    result = self.memory.ask("Q", seed=202)
                    with self.assertRaises(BudgetExceededError):
                        self.memory.ask("Q", n+767)
                    with self.assertRaises(CapabilityError):
                        self.memory.ask("Q")
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(len(requests), 2)
        path, payload = requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload, result.trace.request.payload())
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["max_tokens"], 768)
        self.assertEqual(payload["seed"], 202)

    def test_assets_and_capabilities(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, XDG_CACHE_HOME=tmp):
            root = Path(tmp) / "memcompile/local-v1"
            root.mkdir(parents=True)
            for data in (b"{", b"{}", (ROOT / "manifest.json").read_bytes()):
                (root / "manifest.json").write_bytes(data)
                with self.assertRaises(CapabilityError):
                    Memory(":memory:")
            (root / "embedding").mkdir()
            (root / "embedding/config.json").write_bytes(b"{}")
            with self.assertRaisesRegex(CapabilityError, "digest mismatch"):
                Memory(":memory:")
        with patch.object(models, "retrieval", return_value=object()), patch.object(
                store, "has_fts", return_value=False), self.assertRaises(CapabilityError):
            Memory(":memory:")

    def test_order_and_invalid_features(self):
        tie = EDGES["tie"]
        self.assertEqual(retrieval.order(tie["fused"], tie["votes"]), tie["order"])
        for v in ([np.nan] * 1024, [0] * 1023):
            with self.assertRaises(CapabilityError):
                retrieval.widen([np.array(v, dtype="<f2").tobytes()])
        ranker = models.Ranker(ROOT / "reranker", None)
        with self.assertRaises(BudgetExceededError):
            ranker.windows(600, "whole", "", *ranker.document("whole", True))


if __name__ == "__main__":
    unittest.main()
