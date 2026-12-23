"""Offline equivalence to literal pre-cache tokenization. Supply models.py from 7351f686."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from development import checked, fixtures, inputs, turns
from memcompile import models
from memcompile.store import Store, xdg


def compare(root, source):
    checked(source, "044ebbf1fc6f8371cf98a1abcb09f28f496fc0be92758550312144473fcd919b")
    spec = spec_from_file_location("memcompile.before", source)
    before = module_from_spec(spec)
    spec.loader.exec_module(before)
    path = xdg("CACHE", ".cache") / "local-v1"
    models.validate(path)
    old, new = before.Ranker(path / "reranker", None), models.Ranker(path / "reranker", None)
    hf, tok = before.tokenizer(path / "embedding"), models.tokenizer(path / "embedding")
    _, corpus = inputs(root)
    saved = fixtures()["questions"]
    docs = windows = 0
    for env in sorted(corpus):
        store = Store(":memory:", "default")
        for t in turns(corpus[env]):
            store.append(**t, role="user", key=None)
        rows = {i: (b.decode(), ctx) for i, b, ctx in store.db.execute(
            f"SELECT t.id,t.body,c.body FROM turns t JOIN {store.context} c ON c.rowid=t.seq ORDER BY seq")}
        store.db.close()
        for i, (body, context) in rows.items():
            for text in (f"[Thread {i.split(':')[0]}] [{i}] {body}", context):
                assert hf.encode(text) == tok.encode(text).ids
                docs += 1
        for q in saved:
            if q["env"] != env:
                continue
            query = q["search"]["queries"][0]
            qids = new.tokens(models.format_pair(query, "")[:-1])
            for i in q["search"]["candidates"]:
                body, context = rows[i]
                ids, offsets = new.document(body, True)
                for header, data in [("", ids), (context[:-len(body)], new.document(context, False)[0])]:
                    original = old.windows(query, body, header)
                    cached = new.windows(len(qids), body, header, data, offsets)
                    for literal, piece in zip(original, cached, strict=True):
                        pair = before.format_pair(query, literal)
                        assert old.tokenizer.encode(pair, add_special_tokens=False) == qids + piece
                        windows += 1
    assert (docs, windows) == (28564, 35148)
    print("Exact token IDs for", docs, "embedding inputs and", windows, "reranker windows")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    compare(**vars(parser.parse_args()))
