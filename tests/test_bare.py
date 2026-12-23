import hashlib
import json
import os
import tempfile
import unittest
import warnings
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

from memcompile import BudgetExceededError, CapabilityError, Memory

EDGES = json.loads((Path(__file__).parent / "fixtures/edges.json").read_text())


class Bare(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        env = patch.dict(os.environ, XDG_CACHE_HOME=temp.name, XDG_DATA_HOME=temp.name,
                         MEMCOMPILE_DB_PATH="")
        env.start()
        self.addCleanup(env.stop)
        with self.assertWarnsRegex(UserWarning, "bare-lexical"):
            self.m = Memory()
        self.addCleanup(self.m.__exit__, None, None, None)

    def test_factory(self):
        m = self.m
        self.assertTrue((self.home / "memcompile/memory-v2.sqlite").exists())
        spec = json.loads(m.manifest)
        canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.assertEqual(m.config_hash, hashlib.sha256(canonical.encode()).hexdigest())
        self.assertEqual(spec["profile"], m.profile)
        self.assertEqual((spec["device"], spec["dtype"]), (m.device, m.dtype))
        self.assertEqual((m.device, m.dtype), ("cpu", None))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Memory(":memory:", namespace="other") as other:
                self.assertEqual(m.config_hash, other.config_hash)
        for attr in ("config_hash", "profile", "manifest", "device", "dtype"):
            with self.assertRaises(AttributeError):
                setattr(m, attr, "tampered")
        m.add("one")
        ctx = m.context("one", 512)
        self.assertEqual(ctx.config_hash, m.config_hash)
        self.assertEqual(ctx.counter, "utf8-byte-v1")
        with self.assertRaises(FrozenInstanceError):
            ctx.messages[0].content = ""

    def test_capability_errors(self):
        with self.assertRaises(CapabilityError):
            Memory(device="cuda")
        with self.assertRaises(CapabilityError):
            Memory(reader=object())
        with self.assertRaises(CapabilityError):
            Memory(multi_step=True)
        with self.assertRaises(CapabilityError):
            import memcompile.adapters
        (self.home / "memcompile/local-v1").mkdir()
        with self.assertRaises(CapabilityError):
            Memory()

    def test_exact_boundary(self):
        text = "needle 中文\n  e\u0301🚲  "
        self.m.add(text, id="ñ")
        q = "needle?"
        wire = f"user\nQuestion: {q}\n\nVerified Evidence:\n[ñ] {text}\nassistant\n"
        n = len(wire.encode())
        ctx = self.m.context(q, n)
        self.assertEqual(ctx.rendered, wire)
        self.assertEqual(ctx.input_tokens, n)
        result = self.m.ask(q, n + 768)
        self.assertEqual(result.context, ctx)
        self.assertEqual(result.peak_reserved, n + 768)
        self.assertEqual(result.peak_actual, result.total_tokens)
        self.assertEqual(result.total_tokens, n + len(text.encode()))
        self.assertEqual(result.text, text)
        self.assertEqual(result.finish_reason, "extractive")
        with self.assertRaises(BudgetExceededError):
            self.m.context(q, n - 1)
        with self.assertRaises(BudgetExceededError):
            self.m.ask(q, n + 767)
        self.assertEqual(ctx, self.m.context(q, n))

    def test_invalid_and_mandatory_limits(self):
        for bad in (None, 1.5, True, False, 0, -1, "4096"):
            for operation in (self.m.context, self.m.ask):
                with self.assertRaises(ValueError):
                    operation("?", bad)
        with self.assertRaises(BudgetExceededError):
            self.m.context("?", 3329)
        with self.assertRaises(BudgetExceededError):
            self.m.ask("?", 768)
        frame = "user\nQuestion: \n\nVerified Evidence:\n\nassistant\n"
        q = "a" * (3328 - len(frame))
        self.assertEqual(self.m.context(q, 3328).input_tokens, 3328)
        with self.assertRaises(BudgetExceededError):
            self.m.ask(q + "a", 16000)
        with self.assertRaises(BudgetExceededError):
            self.m.context(q + "a", 3328)

    def test_empty(self):
        edge = EDGES["empty"]
        result = self.m.ask(edge["query"])
        self.assertEqual(result.finish_reason, "insufficient")
        self.assertEqual(list(result.context.ids), edge["ids"])
        self.assertEqual(result.context.text, "")
        self.assertEqual(result.usage, ())
        self.assertEqual(result.total_tokens, 0)
        self.assertEqual(result.peak_reserved, 0)
        self.assertEqual(result.profile, "bare-lexical")

    def test_late_backfill(self):
        edge = EDGES["backfill"]
        for i in range(edge["nonfits"]):
            self.m.add(edge["body"], id="x" * 130 + str(i))
        self.m.add(edge["body"], id="last")
        ctx = self.m.context(edge["body"], edge["budget_bytes"])
        self.assertEqual(list(ctx.ids), edge["expected"])
        self.assertEqual(len(ctx.skipped), 64)
        self.assertEqual(ctx.text, "[last] needle")

    def test_rank_vs_render_order(self):
        self.m.add("first", id="b", thread="z")
        self.m.add("second", id="a", thread="a")
        result = self.m.ask("first second", 16000, seed=303)
        self.assertEqual(result.context.ids, ("a", "b"))
        self.assertEqual(result.trace.ranked, ("b", "a"))
        self.assertEqual(result.text, "first")
        self.assertEqual(result.trace.seed, 303)
        self.assertEqual(result.context, self.m.context("first second", 3328))
        self.assertLessEqual(result.peak_reserved, 4096)

    def test_output_reserve(self):
        literal = "hit " + "🚲" * 191
        self.assertEqual(len(literal.encode()), 768)
        self.m.add(literal + "!", id="1")
        with self.assertRaises(BudgetExceededError):
            self.m.ask("hit", 12000)
        self.m.add(literal, id="2")
        result = self.m.ask("hit")
        self.assertEqual(result.text, literal)
        self.assertEqual(result.usage[0].completion_tokens, 768)
        self.assertEqual(result.trace.source_id, "2")
