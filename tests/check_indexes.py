"""Inspect closed sweep databases without opening a Memory or loading the models."""
import argparse
from contextlib import closing, ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from curve import DEVICES, GRID, digest, name
from development import inputs, turns


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))


def check(path, env, manifest):
    assert all(not Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
    with readonly(path) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        suffix = digest("default")
        rows = db.execute(f"""SELECT t.id,t.thread,t.parent,t.title,t.body,t.sha256,p.body,c.body
            FROM turns t JOIN plain_fts_{suffix} p ON t.seq=p.rowid
            JOIN context_fts_{suffix} c ON t.seq=c.rowid JOIN term_features f USING(seq)
            WHERE namespace='default' ORDER BY t.seq""")
        sources = {}
        for i, (row, raw) in enumerate(zip(rows, turns(env), strict=True), 1):
            tid, thread, parent, title, body, checksum, plain, context = row
            assert (tid, thread, parent, title) == tuple(raw[k] for k in ("id", "thread", "parent", "title"))
            assert body.decode() == plain == raw["text"] and digest(plain) == checksum
            assert context.endswith("[Turn] " + plain)
            sources[i, "plain"] = digest(f"[Thread {thread}] [{tid}] {plain}")
            sources[i, "context"] = digest(context)
        for table, key in (("features", "index_hash"), ("token_features", "token_hash")):
            stored = db.execute(f"SELECT seq,view,index_hash,source_hash FROM {table}").fetchall()
            assert len(stored) == len(sources)
            assert {(i, v): s for i, v, h, s in stored if h == manifest[key]} == sources
    return sha256(path.read_bytes()).hexdigest()


def compare_devices(folder, env):
    """Device-specific embeddings can differ. Their sources and token caches must agree."""
    suffix = digest("default")
    with ExitStack() as stack:
        dbs = [stack.enter_context(readonly(folder / name(d, None) / f"{env}.sqlite")) for d in DEVICES]
        for query in ("SELECT * FROM turns ORDER BY seq",
                      "SELECT * FROM term_features ORDER BY seq",
                      f"SELECT rowid,body FROM plain_fts_{suffix} ORDER BY rowid",
                      f"SELECT rowid,body FROM context_fts_{suffix} ORDER BY rowid",
                      "SELECT * FROM token_features ORDER BY seq,view",
                      "SELECT seq,view,source_hash FROM features ORDER BY seq,view"):
            for a, b in zip(*(db.execute(query) for db in dbs), strict=True):
                assert a == b, (env, query, a[0])


def run(root, folder, devices, panel):
    _, corpus = inputs(root)
    for device in devices:
        by_env = {env: set() for env in corpus}
        builds = copies = 0
        for n in GRID:
            dest = folder / name(device, n)
            manifest = json.loads((dest / "meta.json").read_bytes())["manifest"]
            assert manifest["device"] == device and manifest["reranker"]["top_n"] == n
            for env, history in corpus.items():
                obs = json.loads((dest / f"{env}.json").read_bytes())
                path = dest / f"{env}.sqlite"
                checksum = check(path, history, manifest)
                by_env[env].add(checksum)
                if "source_sha256" in obs:
                    reference = folder / "cpu-all" / path.name
                    assert checksum == obs["source_sha256"] == sha256(reference.read_bytes()).hexdigest()
                    copies += 1
                    if obs["cold"]:
                        extra = check(dest / "additional" / path.name, history, manifest)
                        assert obs["cold_sha256"] == extra
                        by_env[env].add(extra)
                builds += obs["cold"] is not None
        print(device, len(GRID)*len(corpus), "closed stores verified, distinct files per history",
              sorted(set(map(len, by_env.values()))))
        print(device, builds, "independent builds,", copies, "verified copies for indexed timing")
        if panel and device == "cuda":
            spec = json.loads((panel / "meta.json").read_bytes())["manifest"]
            matches = sum(check(panel / "stores" / f"{env}.sqlite", h, spec) in by_env[env]
                          for env, h in corpus.items())
            print("Public answer panel", matches, "/", len(corpus), "byte-identical to sweep")
    if set(devices) == set(DEVICES):
        for env in corpus:
            compare_devices(folder, env)
        print("Identical CPU and CUDA turns, lexical indexes, document tokens and vector sources", len(corpus))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--devices", nargs="+", choices=DEVICES, default=DEVICES)
    parser.add_argument("--panel", type=Path)
    run(**vars(parser.parse_args()))
