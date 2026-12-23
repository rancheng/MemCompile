"""Matched retrieval measurements on the first question of the closest 100K history."""
import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter

from development import inputs, turns
from memcompile import Memory


def stats(m, ctx, phase, start, writes, load, ingest):
    r = m._retrieval
    elapsed = perf_counter() - start
    db = m._store.db
    account = {}
    profile = json.loads(m.manifest)
    if profile["device"] == "cuda":
        import torch
        account = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    print(json.dumps(dict(phase=phase, config=m.config_hash, index=r.index_hash, profile=m.profile,
                          device=profile["device"], dtype=profile["dtype"], load_s=load, ingest_s=ingest,
                          seconds=elapsed, changes=db.total_changes-writes, prompt=ctx.input_tokens,
                          rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, chosen=ctx.ids,
                          packet=sha256(ctx.text.encode()).hexdigest(), **account)), flush=True)


def main(root, path, reuse, options):
    from tokenizers import Tokenizer
    from memcompile.store import xdg

    questions, corpus = inputs(root)
    env = "CONVX066"
    q = next(q for q in questions if q["conv"] == env)
    rows = list(turns(corpus[env]))
    tok = Tokenizer.from_file(str(xdg("CACHE", ".cache") / "local-v1/reader/tokenizer.json"))
    assert len(rows) == 923 and sum(len(tok.encode(t["text"], add_special_tokens=False).ids)
                                    for t in rows) == 103508
    assert q["qid"] == "x3-CONVX066-p237-0" and path.exists() == reuse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    first = None
    for phases in (("indexed" if reuse else "cold", "warm"), ("reopened",)):
        start = perf_counter()
        with Memory(path, **options) as m:
            opened = perf_counter()
            assert m.profile == "local-a2"
            db = m._store.db
            if phases[0] == "cold":
                for t in rows:
                    m.add(**t)
            assert db.execute("SELECT count(*) FROM turns").fetchone()[0] == len(rows)
            before = list(map(tuple, db.execute("SELECT * FROM turns ORDER BY seq")))
            load, ingest = opened-start, perf_counter()-opened
            for phase in phases:
                if phase != "cold":
                    db.execute("PRAGMA query_only=ON")
                writes = db.total_changes
                start = perf_counter()
                ctx = m.context(q["question"], 3328)
                stats(m, ctx, phase, start, writes, load, ingest)
                assert first is None or ctx == first
                assert list(map(tuple, db.execute("SELECT * FROM turns ORDER BY seq"))) == before
                first = ctx
                load = ingest = 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--options", type=json.loads, default={})
    main(**vars(parser.parse_args()))
