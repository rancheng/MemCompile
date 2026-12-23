"""Offline replay of the prepared corpus, attribution and reply checks. No network."""

import re
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from xbench_l.fetch import SITES, D, P
from xbench_l.prepare import GROUPS, discourse, reason, render, save
from xbench_l.run import lines


def check():
    inv = {t["doc_id"]: t for t in lines(D / "inventory.jsonl")}
    private = {t["doc_id"]: t for t in lines(P / "DO_NOT_RELEASE_authors.jsonl")}
    assert len(inv) == len(private) == 112 and private.keys() == inv.keys()
    old = {d["url"] for r in lines(Path("data/conv_corpus_v5_spk.jsonl")) for d in r["meta"]["docs"]}
    assert all(t["url"] not in old for t in inv.values())
    groups = [lines(P / (s + ".jsonl")) for s in SITES]
    with patch("requests.get", side_effect=AssertionError("cache miss")):
        groups.extend([discourse(s, c, theme, n) for n in ids[:7]] for s, c, theme, ids in GROUPS)
    bench = lines(D / "bench.jsonl")
    corpus = lines(D / "corpus.jsonl")
    n, seen = 0, set()
    for env, threads in zip(corpus, groups, strict=True):
        e = env["env_id"]
        selected = [t for t in threads if not reason(t)][:6]
        assert env == render(e, selected)[0]
        assert env["meta"]["split"] == "development"
        authors = defaultdict(set)
        aliases = {}
        names = set()
        for t in threads:
            key = t["doc_id"]
            assert key not in seen
            seen.add(key)
            assert inv[key]["env"] == e and inv[key]["selected"] == (t in selected)
            assert inv[key]["rejection"] == reason(t)
            for p in private[key]["posts"]:
                assert p["date"] and p["url"] and p["license"] == t["license"]
                if t in selected:
                    assert p["display"] and p["alias"] and p["user_id"]
                    authors[p["user_id"]].add(p["alias"])
                    aliases[p["turn_id"]] = p["alias"]
                    names.update([p["handle"], p["display"]])
        assert len(authors) == len(set(aliases.values())) and all(len(v) == 1 for v in authors.values())
        assert len(aliases) == len(env["corpus"])
        text = []
        for t in env["corpus"]:
            assert t["speaker"] == aliases[t["turn_id"]]
            assert re.match(r"^\[t\d+(?: -> t\d+)?\] " + t["speaker"] + ": ", t["text"])
            text.append(t["text"])
            n += 1
        text.extend(
            q[k] for q in bench if q["conv"] == e for k in ["question", "answer", "needs_both_because"]
        )
        body = "\n".join(text)
        assert not any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", body, re.I) for k in names)
        assert not re.search(r"[\w.-]+@[\w.-]+\.\w+", body)
        # Julia's @trace macro is rendered as '@ trace' by the source.
        assert set(re.findall(r"(?<!\w)@[\w.-]+", body)) <= ({"@trace"} if e == "DC2" else set())
    assert seen == set(inv)
    if bench and all(q["certification"].get("x5", {}).get("verdict") == "OK" for q in bench):
        save(
            D / "questions.jsonl", [{k: v for k, v in q.items() if k != "certification"} for q in bench]
        )
    print(
        f"{len(seen)} candidate records, {len(corpus)} environments, {n} turns, {len(bench)} bench rows checked"
    )


if __name__ == "__main__":
    check()
