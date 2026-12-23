"""Verify the new code using the frozen inputs at the two inference boundaries."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from development import checked, fixtures, inputs, turns
from memcompile.models import Ranker, validate, format_pair
from memcompile.retrieval import snapshot, order, widen
from memcompile.store import Store, xdg


def matrices(root, env, sources):
    list_ids = list(sources)
    for cache, pin in [
        ("xbench_turn_cache_v1", "9a39e976d0c9206d976692874fd67ec1b894dd8477708227cc6aa6c6b3fd1a44"),
        ("xbench_turn_ctx_cache_v1", "d3d975a48320b38566c1175823b4712807e5cea84b7712958368898fa82f5d85"),
    ]:
        folder = root / "outputs" / cache
        manifest = json.loads(checked(folder / "manifest.json", pin))
        path = folder / (env + ".sqlite")
        checked(path, manifest["envs"][env]["sha256"])
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            vectors = []
            for tid, body, doc, blob in db.execute("""SELECT t.tid,t.body,l.body,t.vec FROM turns t
                    JOIN lexical l ON t.rowid=l.rowid ORDER BY t.rowid"""):
                row = sources[tid]
                assert row["body"].decode() == body
                assert doc == (body if "ctx" not in cache else row["enriched"])
                assert tid == list_ids[len(vectors)]
                vectors.append(blob)
            assert len(vectors) == len(sources)
            yield widen(vectors)


def main(root):
    assert __debug__
    assets = xdg("CACHE", ".cache") / "local-v1"
    validate(assets)
    ranker = Ranker(assets / "reranker", None)
    questions, corpus = inputs(root)
    saved = {row["qid"]: row for row in fixtures()["questions"]}
    n = windows = 0
    for env in sorted(corpus):
        store = Store(":memory:", "default")
        for t in turns(corpus[env]):
            store.append(**t, role="user", key=None)
        pair = None
        for q in questions:
            if q["conv"] != env:
                continue
            record = saved.pop(q["qid"])
            question = q["question"]
            _, rows, engine, queries = snapshot(store, question)
            if pair is None:
                pair = tuple(matrices(root, env, rows))
            engine.base.matrix, engine.context.matrix = pair
            vectors = np.frombuffer(bytes.fromhex(record["vectors_f32le_hex"]), "<f4").reshape(-1, 1024)
            pool = engine.retrieve(queries, vectors)
            assert pool == record["search"], q["qid"]
            raw = {i: rows[i]["body"].decode() for i in pool["candidates"]}
            stream = record["windows"]["raw"]["stream"] + record["windows"]["context"]["stream"]

            def score(qids, windows):
                assert len(windows) == len(stream)
                assert qids == ranker.tokens(format_pair(question, "")[:-1])
                assert all(len(qids) + len(w) <= ranker.room for w in windows)
                return stream

            ranker.score = score
            context = {i: rows[i]["enriched"] for i in raw}
            tokens = {(i, name): ranker.document(doc, name == "plain")
                      for name, data in (("plain", raw), ("context", context)) for i, doc in data.items()}
            scores = ranker.score_turns(question, raw, context, tokens)
            for view in ("raw", "context"):
                data = record["windows"][view]
                assert scores[view + "_windows"] == data["counts"]
                windows += len(data["stream"])
                cursor = 0
                for tid in sorted(raw):
                    end = cursor + data["counts"][tid]
                    assert scores[view][tid] == max(data["stream"][cursor:end])
                    cursor = end
            assert scores["fused"] == record["fused"]
            assert order(scores["fused"], pool["votes"]) == record["order"]
            n += 1
        store.db.close()
    assert not saved and n == 107 and windows == 35148
    print(f"Exact searches, maxima, fusion and full orders: {n}/107, {windows} windows")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Replay requires assertions")
    main(Path(sys.argv[1]).resolve())
