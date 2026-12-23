"""CPU development measurement from empty stores, no historical inference inputs."""
import json
import logging
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter

from development import inputs, turns
from memcompile import Memory


def main(root):
    start = perf_counter()
    questions, corpus = inputs(root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for env in sorted(corpus, key=lambda e: len(corpus[e]["corpus"])):
        begin = perf_counter()
        with Memory(":memory:", device="cpu") as memory:
            assert memory.profile == "local-a2"
            loaded = perf_counter()
            for t in turns(corpus[env]):
                memory.add(**t)
            ingested = perf_counter()
            db = memory._store.db
            before = list(map(tuple, db.execute("SELECT * FROM turns ORDER BY seq")))
            for index, q in enumerate(q for q in questions if q["conv"] == env):
                t = perf_counter()
                ctx, ranked = memory._pack(q["question"], 3328)
                end = perf_counter()
                assert before == list(map(tuple, db.execute("SELECT * FROM turns ORDER BY seq")))
                db.execute("PRAGMA query_only=ON")
                print(json.dumps(dict(env=env, qid=q["qid"], order=[r["id"] for r in ranked],
                                      chosen=ctx.ids, prompt=ctx.input_tokens, config=ctx.config_hash,
                                      load_s=loaded-begin if not index else 0,
                                      ingest_s=ingested-loaded if not index else 0, seconds=end-t,
                                      elapsed=end-start, rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)),
                      flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(Path(sys.argv[1]))
