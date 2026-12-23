"""Optional local cache contracts. No network or model weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from memcompile import retrieval, store
from memcompile.framing import Bare
from memcompile.store import Store
from memcompile.retrieval import Retrieval


class Encoder:
    def __init__(self):
        self.docs, self.queries = [], []
        self.on_build = None

    def encode(self, texts, is_query=False):
        (self.queries if is_query else self.docs).extend(texts)
        if not is_query and self.on_build:
            self.on_build()
            self.on_build = None
        return np.ones((len(texts), 1024), dtype=np.float32) / 32


class Ranker:
    def __init__(self):
        self.documents = []

    def document(self, text, plain):
        self.documents.append(text)
        return [ord(c) for c in text], list(range(len(text))) if plain else None

    def score_turns(self, query, raw, context, tokens):
        assert all(tokens[i, "plain"][0] == list(map(ord, raw[i])) for i in raw)
        assert all(tokens[i, "context"][0] == list(map(ord, context[i])) for i in raw)
        self.raw, self.context = raw, context
        return {"fused": dict.fromkeys(raw, 0.5)}


class Cache(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name) / "memory.sqlite"
        self.s = self.open("a")
        self.encoder, self.ranker = Encoder(), Ranker()
        self.r = Retrieval(self.encoder, self.ranker, Bare())

    def open(self, ns):
        s = Store(self.path, ns)
        self.addCleanup(s.db.close)
        return s

    def add(self, text, tid, parent=None, handle=None):
        return (handle or self.s).append(text, tid, "d", parent, "", "user", None)

    def query(self, handle=None, engine=None):
        self.encoder.docs.clear()
        self.ranker.documents.clear()
        seq, rows = (engine or self.r).search(handle or self.s, "needle")
        return seq, [r["id"] for r in rows]

    def test_reopen_and_incremental(self):
        self.add("needle", "d:t1")
        self.query()
        self.assertEqual(len(self.encoder.docs), 2)
        self.query()
        self.assertFalse(self.encoder.docs)
        self.assertFalse(self.ranker.documents)
        self.s.db.close()
        before = self.path.read_bytes()
        with patch.object(store, "words", side_effect=AssertionError("indexed twice")):
            self.s = self.open("a")
            self.s.db.execute("PRAGMA query_only=ON")
            self.r = Retrieval(self.encoder, self.ranker, Bare())
            self.assertEqual(self.query(), (1, ["d:t1"]))
            self.assertFalse(self.encoder.docs)
            self.assertFalse(self.ranker.documents)
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual([self.path], list(self.path.parent.iterdir()))
        self.s.db.execute("PRAGMA query_only=OFF")
        self.add("next", "d:t2")
        self.query()
        self.assertEqual(len(self.encoder.docs), 2)
        self.assertTrue(all("next" in doc for doc in self.encoder.docs))
        self.assertEqual(len(self.encoder.queries), 4)

    def test_ancestor_and_source_hash(self):
        self.add("needle", "d:t2", "d:t1")
        self.query()
        self.add("parent", "d:t1")
        self.query()
        self.assertEqual(len(self.encoder.docs), 3)
        self.assertEqual(len(self.ranker.documents), 3)
        self.assertIn("[Root: ] [Parent: parent] [Turn] needle", self.encoder.docs)
        self.add("root", "d:t0")
        self.query()
        self.assertEqual(len(self.encoder.docs), 4)
        self.assertIn("[Root: root] [Parent: parent] [Turn] needle", self.encoder.docs)
        self.s.db.execute("UPDATE features SET source_hash='stale' WHERE seq=1 AND view='plain'")
        self.query(engine=Retrieval(self.encoder, self.ranker, Bare()))
        self.assertEqual(self.encoder.docs, ["[Thread d] [d:t2] needle"])

    def test_index_hash_and_namespace(self):
        other = self.open("b")
        self.add("needle", "d:t2")
        self.add("secret", "d:t2", handle=other)
        self.assertEqual(self.query(), (1, ["d:t2"]))
        r = Retrieval(self.encoder, self.ranker, Bare(), "cuda", "bfloat16")
        self.assertNotEqual(r.index_hash, self.r.index_hash)
        self.query(engine=r)
        self.assertEqual(len(self.encoder.docs), 2)
        self.assertEqual(r.token_hash, self.r.token_hash)
        self.assertFalse(self.ranker.documents)
        self.query(engine=Retrieval(self.encoder, self.ranker, Bare()))
        self.assertFalse(self.encoder.docs)
        self.assertFalse(self.ranker.documents)
        self.query(handle=other, engine=Retrieval(self.encoder, self.ranker, Bare()))
        self.assertEqual(len(self.encoder.docs), 2)
        self.assertTrue(all("secret" in d for d in self.encoder.docs))
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM features").fetchone()[0], 6)

    def test_token_hash_and_rerank_limit(self):
        self.add("needle", "d:t1")
        self.query()
        self.query(engine=Retrieval(self.encoder, self.ranker, Bare(), top_n=16))
        self.assertFalse(self.encoder.docs)
        self.assertFalse(self.ranker.documents)
        with patch.object(retrieval, "token_hash", return_value="changed"):
            self.query(engine=Retrieval(self.encoder, self.ranker, Bare()))
            self.assertEqual(len(self.ranker.documents), 2)
            self.assertFalse(self.encoder.docs)
            self.s.db.execute("UPDATE token_features SET source_hash='stale' "
                              "WHERE index_hash='changed' AND view='plain'")
            self.query(engine=Retrieval(self.encoder, self.ranker, Bare()))
            self.assertEqual(self.ranker.documents, ["needle"])
            self.assertFalse(self.encoder.docs)
        self.query(engine=Retrieval(self.encoder, self.ranker, Bare()))
        self.assertFalse(self.ranker.documents)
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM token_features").fetchone()[0], 4)

    def test_lexical_hash(self):
        self.add("needle", "d:t1")
        self.s.db.execute("UPDATE lexical_meta SET index_hash='old'")
        self.s.db.execute("UPDATE term_features SET terms='[]'")
        restored = self.open("a")
        self.assertEqual(restored.db.execute("SELECT terms FROM term_features").fetchone()[0], '["needle"]')
        self.assertEqual(restored.db.execute("SELECT index_hash FROM lexical_meta").fetchone()[0],
                         store.LEXICAL_HASH)

    def test_write_during_encoding(self):
        self.add("needle", "d:t1")
        writer = self.open("a")
        self.encoder.on_build = lambda: self.add("late", "d:t0", handle=writer)
        self.assertEqual(self.query(), (1, ["d:t1"]))
        self.assertNotIn("late", self.ranker.context["d:t1"])
        self.assertFalse(self.s.db.execute("SELECT * FROM features").fetchall())
        self.assertEqual(self.query()[0], 2)
        self.assertIn("late", self.ranker.context["d:t1"])

    def test_missing_derived_tables(self):
        self.add("needle", "d:t1")
        self.query()
        db = self.s.db
        before = list(map(tuple, db.execute("SELECT * FROM turns")))
        db.execute("DROP TABLE term_features")
        db.execute("DROP TABLE token_features")
        db.execute(f"DROP TABLE {self.s.context}")
        reopened = self.open("a")
        self.assertEqual(self.query(reopened, Retrieval(self.encoder, self.ranker, Bare())), (1, ["d:t1"]))
        self.assertEqual(len(self.ranker.documents), 2)
        self.assertFalse(self.encoder.docs)
        self.assertEqual(before, list(map(tuple, db.execute("SELECT * FROM turns"))))

    def test_failure_is_atomic(self):
        self.add("needle", "d:t1")
        self.s.db.execute("""CREATE TRIGGER reject BEFORE INSERT ON features WHEN new.view='context'
                           BEGIN SELECT RAISE(ABORT,'test'); END""")
        with self.assertRaises(retrieval.CapabilityError):
            self.query()
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM features").fetchone()[0], 0)
        self.s.db.execute("DROP TRIGGER reject")
        self.assertEqual(self.query(), (1, ["d:t1"]))
        self.assertEqual(len(self.encoder.docs), 2)

    def test_fused_shortlist_and_tail(self):
        for tid in "abcde":
            self.add("needle", tid)
        # Deliberately put the highest vote last in the expansion list.
        pool = dict(candidates=list("abcde"),
                    votes=[dict(a=0., b=0., c=.1, d=.2, e=.3), dict.fromkeys("abcde", .1)])
        self.r.top_n = 2
        with patch.object(retrieval.TurnViews, "retrieve", return_value=pool), patch.object(
            retrieval.TurnViews, "views", return_value=list("1234567")
        ):
            seq, ids = self.query()
        self.assertEqual(seq, 5)
        self.assertEqual(self.encoder.queries, list("1234"))
        self.assertEqual(list(self.ranker.raw), ["e", "d"])
        self.assertEqual(ids, list("edcab"))


if __name__ == "__main__":
    unittest.main()
