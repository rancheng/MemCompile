"""Inputs for optional local development tests. No imports from historical trees."""
import json
import lzma
import re
from hashlib import sha256
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed input {path}")
    return data


def fixtures():
    manifest = json.loads((FIX / "manifest.json").read_bytes())
    return json.loads(lzma.decompress(checked(FIX / "a2.json.xz", manifest["sha256"])))


def inputs(root):
    qs = checked(root / "data/xbench/cross_thread_bench_v3_test.jsonl",
                 "6e3d9cdace7acda591d235d02555f3ab251b65fc77da3119e2ee4ab963852188")
    questions = list(map(json.loads, qs.splitlines()))
    envs = {q["conv"] for q in questions}
    data = checked(root / "data/conv_corpus_v5_spk.jsonl",
                   "cc80b44a0ec70005c1b262a6b20dcd1d85d788d570139d6e73c7e5e46cb5acd7")
    corpus = {r["env_id"]: r for r in map(json.loads, data.splitlines()) if r["env_id"] in envs}
    assert len(corpus) == 19 and sum(len(c["corpus"]) for c in corpus.values()) == 14282
    return questions, corpus


def turns(env):
    titles = {d["doc_id"]: d["title"] for d in env["meta"]["docs"]}
    for row in env["corpus"]:
        tid, body = row["turn_id"], row["text"]
        thread = tid.split(":")[0]
        reply = re.match(r"^\[t\d+(?:\.\d+)? -> (t\d+(?:\.\d+)?)\]", body)
        yield dict(text=body, id=tid, thread=thread, title=titles.get(thread, ""),
                   parent=thread + ":" + reply[1] if reply else None)
