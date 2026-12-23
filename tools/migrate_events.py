"""Copy a closed legacy database to a new file. Never update the input in place."""
import os
import sqlite3
import sys
from contextlib import closing
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from memcompile import Memory


def migrate(source: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(destination)
    uri = source.resolve().as_uri() + "?mode=ro"
    with TemporaryDirectory(dir=destination.parent) as tmp, closing(sqlite3.connect(uri, uri=True)) as old:
        old.row_factory = sqlite3.Row
        old.execute("BEGIN")
        path = Path(tmp) / "new.sqlite"
        count = 0
        with closing(sqlite3.connect(path)) as new:
            rows = old.execute("SELECT * FROM events ORDER BY stream_id,seq")
            for namespace, events in groupby(rows, key=lambda e: e["stream_id"]):
                with Memory(path, namespace=namespace) as memory:
                    for e in events:
                        body = e["payload_bytes"]
                        if sha256(body).hexdigest() != e["content_hash"]:
                            raise ValueError("Legacy content hash mismatch")
                        memory.add(body.decode(), id=e["event_id"], thread=e["source_id"],
                                   role=e["role"], key=e["idempotency_key"])
                        saved = new.execute("SELECT body,sha256 FROM turns WHERE namespace=? AND id=?",
                                            (namespace, e["event_id"])).fetchone()
                        if saved != (body, e["content_hash"]):
                            raise ValueError("Migrated event differs")
                        count += 1
            if not count:
                with Memory(path):
                    pass
            if count != new.execute("SELECT count(*) FROM turns").fetchone()[0]:
                raise ValueError("Migrated event count differs")
            with new:
                new.execute("""CREATE TABLE legacy_events(event_id TEXT PRIMARY KEY, source_id TEXT,
                    seq INTEGER, event_time TEXT, recorded_at TEXT, metadata_json TEXT)""")
                new.executemany("INSERT INTO legacy_events VALUES (?,?,?,?,?,?)", old.execute(
                    "SELECT event_id,source_id,seq,event_time,recorded_at,metadata_json FROM events"))
        os.link(path, destination)
    print(f"Copied {count} events. Used source IDs as threads. Parent ancestry unavailable. "
          "Skipped spans, graph/KV and derived features.")


if __name__ == "__main__":
    migrate(*map(Path, sys.argv[1:]))
