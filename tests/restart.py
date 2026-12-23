"""Check a fresh process, an append and optionally a second device on a copy."""
from hashlib import sha256
import json
import logging
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from memcompile import HTTPReader, Memory
from memcompile.models import Ranker
from check_indexes import readonly
from development import inputs
from sweep import Capture, READER, timed


def features(path):
    with readonly(path) as db:
        return (list(db.execute("SELECT * FROM token_features ORDER BY seq,view")),
                set(db.execute("SELECT * FROM features")))


def switch_device(original, other, expected, first, capture, count):
    """Move an indexed store to a different device, then reopen with both sets present."""
    tokens, vectors = features(original)
    previous, old_vectors = features(other)
    assert tokens == previous and len(tokens) == len(vectors) == len(old_vectors) == 2*count
    assert {r[2] for r in vectors}.isdisjoint(r[2] for r in old_vectors)
    before = sha256(other.read_bytes()).hexdigest()
    with TemporaryDirectory() as tmp, patch.object(
            Ranker, "document", side_effect=AssertionError("Retokenized a cached document")):
        target = copyfile(other, Path(tmp) / other.name)
        result = dict(source_sha256=before)
        for phase in ("cold", "reopen"):
            with Memory(target, reader=HTTPReader(READER), device=expected["device"]) as m:
                ctx, row = timed(m, first, phase, capture, count)
                assert ctx.snapshot == count and list(ctx.ids) == expected["chosen"]
                assert all(row[k] == expected[k] for k in ("qid", "packet", "rendered", "prompt", "config"))
                result[phase] = row
            if phase == "cold":
                assert features(target) == (tokens, old_vectors | vectors)
                result.update(combined_sha256=sha256(target.read_bytes()).hexdigest(),
                              token_rows=len(tokens), vector_rows=len(vectors)+len(old_vectors))
        assert result["combined_sha256"] == sha256(target.read_bytes()).hexdigest()
    assert before == sha256(other.read_bytes()).hexdigest()
    return result


def restart(root, run, other=None):
    questions, _ = inputs(root)
    first = next(q for q in questions if q["conv"] == "CONVX066")
    saved = json.loads((run / "CONVX066.json").read_bytes())
    assert saved["tokens"] == 103508 and saved["turns"] == 923
    path = run / "CONVX066.sqlite"
    before = sha256(path.read_bytes()).hexdigest()
    log = logging.getLogger("memcompile")
    log.setLevel(logging.INFO)
    capture = Capture()
    log.addHandler(capture)
    start = perf_counter()
    with Memory(path, reader=HTTPReader(READER)) as m:
        ready = perf_counter()
        assert m.config_hash == saved["cold"]["config"]
        ctx, row = timed(m, first, "reopen", capture, saved["turns"])
        finished = perf_counter()
        assert ctx.snapshot == saved["turns"] and ctx.profile == "local-a2"
        row["chosen"] = list(ctx.ids)
        assert all(row[k] == saved["cold"][k] for k in ("qid", "config", "packet", "rendered", "chosen", "prompt"))
        row.update(device=m.device, dtype=m.dtype, open_s=ready-start, open_context_s=finished-start,
                   store_sha256=before)
    assert before == sha256(path.read_bytes()).hexdigest()
    with TemporaryDirectory() as tmp:
        copy = copyfile(path, Path(tmp) / path.name)
        with Memory(copy, reader=HTTPReader(READER)) as m:
            start = perf_counter()
            tid = m.add("Project Linden moved to Bergen.", id="linden:t0", thread="linden")
            added = perf_counter()
            capture.clear()
            ctx = m.context("Which city did Project Linden move to?", 3328)
            elapsed = perf_counter() - added
            assert ctx.config_hash == row["config"] and ctx.snapshot == saved["turns"] + 1
            assert capture.docs == 2 and len(capture.phases) == 1
            row.update(append=dict(id=tid, add_s=added-start, docs=capture.docs,
                                   build_s=capture.phases[0][0], context_s=elapsed,
                                   included=tid in ctx.ids))
    if other is not None:
        row["switch"] = switch_device(path, other / path.name, row, first, capture, saved["turns"])
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(restart(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
