"""Development-only text and provenance checks shared across both sources."""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from xbench_l.dev_sources import PILOT, P, read, write
from xbench_l.prepare import content, reason, render

OLD = Path("data/conv_corpus_v5_spk.jsonl")
BASES = {"old": OLD, "pilot": PILOT / "corpus.jsonl"}


def lines(path):
    if path.exists():
        with path.open() as f:
            yield from map(json.loads, f)


def key(url):
    return (
        url.replace("community.brave.com/", "community.brave.app/")
        .replace("discourse.ros.org/", "discourse.openrobotics.org/")
        .rstrip("/")
    )


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def body(u):
    return re.sub(r"^\[[^\]]+\]\s*" + re.escape(u["speaker"]) + r":\s*", "", u["text"])


def registry(path):
    reg = defaultdict(set)
    for row in lines(path):
        docs = defaultdict(list)
        for d in row["meta"]["docs"]:
            reg["source"].add(key(d["url"]))
            reg["id"].add(d["doc_id"])
        for u in row["corpus"]:
            docs[u["turn_id"].split(":")[0]].append(u)
            for label, s in (("turn", u["text"]), ("body", body(u))):
                reg[label].add(digest(s))
                reg[label + "_norm"].add(digest(norm(s)))
        for units in docs.values():
            for label, s in (
                ("thread", " ".join(u["text"] for u in units)),
                ("plain", " ".join(map(body, units))),
            ):
                reg[label].add(digest(s))
                reg[label + "_norm"].add(digest(norm(s)))
        text = " ".join(u["text"] for u in row["corpus"])
        reg["env"].add(digest(text))
        reg["env_norm"].add(digest(norm(text)))
    return reg


def build_registry():
    regs = [registry(f) for f in BASES.values()]
    blocked = set.union(*(r["source"] for r in regs))
    blocked.update(key(r["url"]) for r in lines(PILOT / "inventory.jsonl"))
    write(
        P / "deny.json",
        dict(
            source=sorted(blocked),
            hashes=sorted(set.union(*(r["body_norm"] for r in regs))),
        ),
    )


def deny():
    r = read(P / "deny.json")
    return set(r["source"]), set(r["hashes"])


def assess(t, blocked, hashes):
    if key(t["url"]) in blocked:
        return "prior source", 0
    why = reason(t)
    if why:
        return why, 0
    if not t["posts"][0]["parent"] is None or not all(
        p["handle"].strip() and p["display"].strip() for p in t["posts"]
    ):
        return "root or name", 0
    if any(
        re.search(
            r"not a contribution|do not distribute|no (?:ai|llm) (?:training|use)|not for redistribution",
            p["body"],
            re.I,
        )
        for p in t["posts"]
    ):
        return "rights review", 0
    row, _ = render("inventory", [t])
    if any(
        digest(norm(s)) in hashes
        for s in [body(u) for u in row["corpus"]] + [content(p) for p in t["posts"]]
    ):
        return "prior body", 0
    n = row["meta"]["tokens"]
    if not 500 <= n <= 22000:
        return "length", 0
    return None, n


if __name__ == "__main__":
    build_registry()
