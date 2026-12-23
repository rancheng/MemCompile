import json
import os
import re
import sqlite3
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .factory import DEFAULTS, canonical
from .types import CapabilityError, IdempotencyConflictError

TURNS = """CREATE TABLE turns(
    seq INTEGER PRIMARY KEY, namespace TEXT NOT NULL, id TEXT NOT NULL,
    thread TEXT NOT NULL, offset INTEGER NOT NULL CHECK(offset >= 0), parent TEXT,
    title TEXT NOT NULL, role TEXT NOT NULL, body BLOB NOT NULL CHECK(typeof(body)='blob'),
    sha256 TEXT NOT NULL, key TEXT,
    UNIQUE(namespace,id), UNIQUE(namespace,thread,offset), UNIQUE(namespace,key))"""
FEATURES = """CREATE TABLE features(
    seq INTEGER NOT NULL REFERENCES turns(seq), view TEXT NOT NULL, index_hash TEXT NOT NULL,
    source_hash TEXT NOT NULL, vector BLOB NOT NULL CHECK(typeof(vector)='blob' AND length(vector)=2048),
    PRIMARY KEY(seq,view,index_hash))"""
LEXICAL_HASH = canonical([DEFAULTS["index"], "unicode casefold words and speaker v1"])[1]


def xdg(kind, fallback):
    return Path(os.environ.get(f"XDG_{kind}_HOME") or Path.home() / fallback) / "memcompile"


def has_fts(db):
    return db.execute("SELECT 1 FROM pragma_module_list WHERE name='fts5'").fetchone() is not None


def terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def words(text):
    return re.findall(r"\w+", text.casefold())


class Store:
    def __init__(self, path, namespace):
        self.ns = namespace
        suffix = sha256(namespace.encode()).hexdigest()
        self.plain, self.context = "plain_fts_" + suffix, "context_fts_" + suffix
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        try:
            self._initialize()
        except BaseException:
            self.db.close()
            raise

    def _initialize(self):
        db = self.db
        db.execute("PRAGMA foreign_keys=ON")
        if db.execute("PRAGMA journal_mode").fetchone()[0] not in ("delete", "memory"):
            raise CapabilityError("Expected a separate DELETE journal database")
        self.fts = has_fts(db)
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.execute(TURNS)
                db.execute(FEATURES)
                db.execute(f"PRAGMA user_version={DEFAULTS['schema']}")
            elif version != DEFAULTS["schema"] or db.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('turns','features')"
            ).fetchone()[0] != 2:
                raise CapabilityError("Unsupported database. Migrate into a new file.")
            if self.fts:
                db.execute("""CREATE TABLE IF NOT EXISTS token_features(
                    seq INTEGER NOT NULL REFERENCES turns(seq), view TEXT NOT NULL, index_hash TEXT NOT NULL,
                    source_hash TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(seq,view,index_hash))""")
                db.execute("""CREATE TABLE IF NOT EXISTS lexical_meta(
                    namespace TEXT PRIMARY KEY, index_hash TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS term_features(
                    seq INTEGER PRIMARY KEY REFERENCES turns(seq), terms TEXT, speakers TEXT)""")
                for table in (self.plain, self.context):
                    db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} "
                               "USING fts5(body, tokenize='porter unicode61')")
                # A previous installation without FTS may have appended turns.
                current = db.execute("SELECT 1 FROM lexical_meta WHERE namespace=? AND index_hash=?",
                                     (self.ns, LEXICAL_HASH)).fetchone()
                size = db.execute("SELECT count(*) FROM turns WHERE namespace=?", (self.ns,)).fetchone()[0]
                indexed = db.execute("""SELECT count(*) FROM turns JOIN term_features USING(seq)
                                        WHERE namespace=?""", (self.ns,)).fetchone()[0]
                if not current or indexed != size or any(
                        db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] != size
                        for t in (self.plain, self.context)):
                    db.execute(f"DELETE FROM {self.plain}")
                    db.execute(f"DELETE FROM {self.context}")
                    for turn in db.execute("SELECT * FROM turns WHERE namespace=?", (self.ns,)):
                        self._index(turn)
                    db.execute("INSERT OR REPLACE INTO lexical_meta VALUES (?,?)", (self.ns, LEXICAL_HASH))

    def _last(self):
        return self.db.execute("SELECT max(seq) FROM turns WHERE namespace=?", (self.ns,)).fetchone()[0]

    def _index(self, turn):
        def lookup(tid):
            row = self.db.execute("SELECT body FROM turns WHERE namespace=? AND id=?",
                                  (self.ns, tid)).fetchone()
            return row[0].decode() if row else ""

        root = turn["thread"] + ":t0"
        title = turn["title"]
        if turn["id"] != root and (body := lookup(root)):
            title = (title + " " + body).strip()
        text = f"[Root: {title[:200]}] "
        if turn["parent"] != root and (parent := lookup(turn["parent"])):
            text += f"[Parent: {parent[:160]}] "
        body = turn["body"].decode()
        speaker = body.partition("] ")[2].partition(":")[0][:60]
        self.db.execute("INSERT OR REPLACE INTO term_features VALUES (?,?,?)",
                        (turn["seq"], json.dumps(sorted(set(words(body)))), json.dumps(words(speaker))))
        for table, doc in ((self.plain, body), (self.context, text + "[Turn] " + body)):
            self.db.execute(f"INSERT OR REPLACE INTO {table}(rowid,body) VALUES(?,?)",
                            (turn["seq"], doc))

    def append(self, text, id, thread, parent, title, role, key):
        db, ns = self.db, self.ns
        body = text.encode()
        with db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("""SELECT id,key,thread,parent,title,role,body FROM turns
                WHERE namespace=? AND (id=? OR key=?)""", (ns, id, key)).fetchall()
            if rows:
                old = rows[0]
                if (len(rows) != 1 or (id is not None and id != old["id"])
                        or (key is not None and key != old["key"])
                        or old[2:] != (thread, parent, title, role, body)):
                    raise IdempotencyConflictError("Conflicting ID or key in this namespace")
                return old["id"]
            tid = uuid4().hex if id is None else id
            seq = db.execute("""INSERT INTO turns(namespace,id,thread,offset,parent,title,role,body,sha256,key)
                SELECT ?,?,?,coalesce(max(offset)+1,0),?,?,?,?,?,? FROM turns
                WHERE namespace=? AND thread=?""",
                (ns, tid, thread, parent, title, role, body, sha256(body).hexdigest(), key,
                 ns, thread)).lastrowid
            # New parents and thread roots change the contextual document of earlier turns.
            affected = db.execute("""SELECT * FROM turns WHERE namespace=? AND
                (seq=? OR parent=? OR thread || ':t0'=?)""", (ns, seq, tid, tid))
            for turn in affected:
                db.execute("DELETE FROM features WHERE seq=? AND view='context'", (turn["seq"],))
                if self.fts:
                    db.execute("DELETE FROM token_features WHERE seq=? AND view='context'", (turn["seq"],))
                    self._index(turn)
            return tid

    def search(self, query):
        with self.db:
            self.db.execute("BEGIN")
            snapshot = self._last() or 0
            words = terms(query)
            if not words:
                return snapshot, []
            if self.fts:
                expr = " OR ".join(f'"{w}"' for w in sorted(words))
                rows = self.db.execute(f"""SELECT t.* FROM {self.plain} AS p
                    JOIN turns AS t ON t.seq=p.rowid WHERE {self.plain} MATCH ?
                    AND t.namespace=? ORDER BY p.rank,t.seq""", (expr, self.ns))
                return snapshot, list(rows)
            rows = self.db.execute("SELECT * FROM turns WHERE namespace=? ORDER BY seq", (self.ns,))
            scored = [(len(words & terms(t["body"].decode())), t) for t in rows]
            return snapshot, [t for n, t in sorted(scored, key=lambda x: -x[0]) if n]
