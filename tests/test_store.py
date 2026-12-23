import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memcompile import CapabilityError, IdempotencyConflictError, Memory
from memcompile import store

EDGES = json.loads((Path(__file__).parent / "fixtures/edges.json").read_text())


class Storage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "memory.sqlite"
        self._enter(patch.dict(os.environ, XDG_CACHE_HOME=temp.name))
        self._enter(warnings.catch_warnings())
        warnings.simplefilter("ignore", UserWarning)

    def _enter(self, cm):
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def test_restart_and_bytes(self):
        literal = "needle\r\n  Café e\u0301\x00🚲 中文  "
        with Memory(self.path) as m:
            tid = m.add(literal, thread="a", key="k")
            self.assertEqual(m._store.db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        self.assertEqual([self.path], list(self.path.parent.iterdir()))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (1,))
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("delete",))
            self.assertEqual(db.execute("SELECT body,sha256 FROM turns").fetchone(),
                             (literal.encode(), hashlib.sha256(literal.encode()).hexdigest()))
        with Memory(self.path) as m:
            self.assertEqual(m.add(literal, thread="a", key="k"), tid)
            self.assertEqual(m.ask("needle").text, literal)
            self.assertEqual(m.context("needle", 512).snapshot, 1)

    def test_retries_and_isolation(self):
        with Memory(self.path) as a, Memory(self.path, namespace="two") as b:
            fields = dict(thread="thread", parent="p", title="subject", role="assistant")
            a.add("apple", id="1", key="k", **fields)
            self.assertEqual(a.add("apple", id="1", **fields), "1")
            self.assertEqual(a.add("apple", key="k", **fields), "1")
            a.add("orange", id="2", key="k2", **fields)
            for change in [dict(text="apple "), dict(id="2"), dict(key="k2"), dict(id="3"),
                           dict(key="k3"), *({k: "changed"} for k in fields)]:
                with self.assertRaises(IdempotencyConflictError):
                    a.add(**(dict(text="apple", id="1", key="k", **fields) | change))
            before = a.ask("apple orange")
            b.add("orange only", id="1", key="k")
            for _ in range(5):
                b.add("apple")
            self.assertEqual(a.ask("apple orange"), before)
            self.assertEqual(b.ask("orange").text, "orange only")
            self.assertEqual(before.context.offsets, (0, 1))
            self.assertEqual(before.context.snapshot, 2)

    def test_rollback(self):
        with Memory(self.path) as m:
            db = m._store.db
            db.execute("""CREATE TRIGGER fail AFTER INSERT ON turns BEGIN
                       SELECT RAISE(ABORT,'test'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                m.add("failed", key="k")
            db.execute("DROP TRIGGER fail")
            if m._store.fts:
                with patch.object(store.Store, "_index", side_effect=RuntimeError):
                    with self.assertRaises(RuntimeError):
                        m.add("failed", key="k")
            self.assertEqual(m.context("failed", 512).snapshot, 0)
            m.add("success", key="k")
            self.assertEqual(m.context("success", 512).offsets, (0,))

    def test_namespace_indexes_and_late_dependencies(self):
        with Memory(self.path) as m:
            child, parent, root = EDGES["late_parent"]
            m.add(**child)
            db = m._store.db
            for view in ("plain", "context"):
                db.execute("INSERT INTO features VALUES (1,?,'index','source',zeroblob(2048))", (view,))
            m.add(**parent)
            self.assertEqual([r[0] for r in db.execute("SELECT view FROM features")], ["plain"])
            m.add(**root)
            self.assertEqual(m.context("hello", 512).ids, (child["id"], parent["id"]))
            if m._store.fts:
                doc, = db.execute(f"SELECT body FROM {m._store.context} WHERE rowid=1").fetchone()
                self.assertEqual(doc, f"[Root: {root['text']}] [Parent: {parent['text']}] [Turn] {child['text']}")
                self.assertEqual(m.context("original", 512).ids, (root["id"],))

    def test_without_fts_and_reopen(self):
        with Memory(self.path) as m:
            m.add("one", id="a")
            initial = m.config_hash
            fts = m._store.fts
        with patch.object(store, "has_fts", return_value=False), Memory(self.path) as m:
            self.assertEqual(json.loads(m.manifest)["backend"], "distinct-term-overlap")
            if fts:
                self.assertNotEqual(initial, m.config_hash)
            m.add("ONE Straße", id="b")
            m.add("One", id="c")
            self.assertEqual(m.ask("STRASSE one").trace.ranked, ("b", "a", "c"))
        with Memory(self.path) as m:
            self.assertEqual(m.context("one", 512).ids, ("a", "b", "c"))

    def test_concurrent_writers(self):
        def write(i):
            with Memory(self.path) as m:
                m.add("same", key="once")
                m.add("same", id=str(i), thread=str(i % 2))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(write, range(24)))
        with Memory(self.path) as m:
            ctx = m.context("same", 2048)
            self.assertEqual(len(ctx.ids), 25)
            self.assertEqual(ctx.offsets, (*range(12), *range(12), 0))

    def test_snapshot_during_write(self):
        started = threading.Event()
        staged = threading.Event()

        def writer():
            with Memory(self.path) as other:
                ready.set()
                self.assertTrue(started.wait(5))
                other._store.db.set_trace_callback(
                    lambda sql: staged.set() if sql == "COMMIT" else None)
                other.add("new needle", id="b")

        def after_snapshot(text):
            started.set()
            self.assertTrue(staged.wait(5))
            self.assertTrue(m._store.db.in_transaction)
            self.assertFalse(future.done())
            return {"needle"}

        ready = threading.Event()
        with Memory(self.path) as m, ThreadPoolExecutor(1) as pool:
            m.add("old needle", id="a")
            initial = m.context("needle", 512)
            future = pool.submit(writer)
            self.assertTrue(ready.wait(5))
            with patch.object(store, "terms", after_snapshot):
                self.assertEqual(m.context("needle", 512), initial)
            future.result()
            self.assertEqual(initial.ids, ("a",))
            self.assertEqual(m.context("needle", 512).ids, ("a", "b"))

    def test_legacy_migration(self):
        with patch.object(sys, "path", [str(Path(__file__).parents[1] / "tools"), *sys.path]):
            from migrate_events import migrate

        old = self.path.with_name("legacy.sqlite")
        with closing(sqlite3.connect(old)) as db, db:
            db.execute("""CREATE TABLE events(stream_id,seq,event_id,source_id,role,
                payload_bytes,content_hash,idempotency_key,event_time,recorded_at,metadata_json)""")
            for seq, body in [(2, b"needle two"), (1, b"needle one")]:
                db.execute("""INSERT INTO events VALUES ('stream',?,?,'chat','agent',
                    ?,?,?,NULL,'now','{}')""",
                    (seq, str(seq), body, hashlib.sha256(body).hexdigest(), str(seq)))
        before = old.read_bytes()
        migrate(old, self.path)
        with self.assertRaises(FileExistsError):
            migrate(old, self.path)
        self.assertEqual(before, old.read_bytes())
        with Memory(self.path, namespace="stream") as m:
            self.assertEqual(m.context("needle", 512).ids, ("1", "2"))
            self.assertEqual(m.add("needle one", key="1", role="agent", thread="chat"), "1")
            self.assertEqual(m._store.db.execute("SELECT count(*) FROM legacy_events").fetchone()[0], 2)
        with closing(sqlite3.connect(old)) as db, db:
            db.execute("UPDATE events SET content_hash='' WHERE seq=2")
        bad = old.with_name("bad.sqlite")
        with self.assertRaises(ValueError):
            migrate(old, bad)
        self.assertFalse(bad.exists())

    def test_refuse_foreign_database(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE events(payload_bytes BLOB)")
            for version in (0, 1, 2):
                db.execute(f"PRAGMA user_version={version}")
                with self.assertRaises(CapabilityError):
                    Memory(self.path)
