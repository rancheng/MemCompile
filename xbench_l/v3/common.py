"""Use the v2 renderer and development corpus read-only. All writes are v3-local."""

import os
from collections import defaultdict

from xbench_l.diagnosis.common import OPUS, STRONG, encode, rows
from xbench_l.v2.common import (
    ORACLE,
    READER,
    WRITER,
    Environment,
    count,
    now,
    read,
)
from xbench_l.v3.sample import DEV, OUT, locked, sha

SECOND = "claude-haiku-5-5"
assert len({OPUS, STRONG, READER, ORACLE, WRITER, SECOND}) == 6
REVIEW_SEED = 20261218
BOOT_SEED = 20261219


def record(name, obj, *, lines=False):
    """Never overwrite a changed checkpoint, including during offline replay."""
    path = OUT / name
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(encode(r) + "\n" for r in obj) if lines else encode(obj) + "\n"
    if path.exists():
        if path.read_text() != raw:
            raise RuntimeError(f"Changed checkpoint {name}")
        return
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def pin(phase, paths, execute):
    target = OUT / (phase + "_pins.json")
    hashes = {str(p): sha(p) for p in paths}
    if not target.exists():
        if not execute:
            raise RuntimeError(f"Missing pin {target}")
        record(target.name, {"time": now(), "hashes": hashes})
    previous = read(target)["hashes"]
    diff = [
        k for k in hashes.keys() | previous.keys() if hashes.get(k) != previous.get(k)
    ]
    if diff:
        raise RuntimeError(f"Changed pin {phase} {diff}")


def environments():
    sample = locked()
    selected = sample["pairs"]
    plans = defaultdict(list)
    for fp in sorted((DEV / "private/batches").glob("*/plan.json")):
        plan = read(fp)
        assert plan["split"] == "development" and plan["seed"] == 20260920
        # The historical 'test' key enumerates pairs in a development-only plan.
        for idx, item in enumerate(plan["test"]):
            if item["conv"] in selected:
                plans[item["conv"]].append((idx, item["pair"]))
    cores = read(DEV / "cores.json")
    result = {}
    seen = set()
    seen_urls = set()
    for r in rows(DEV / "corpus.jsonl"):
        env = r["env_id"]
        meta = r["meta"]
        assert meta["split"] == "development"
        for d in meta["docs"]:
            assert d["doc_id"] not in seen and d["url"] not in seen_urls
            seen.add(d["doc_id"])
            seen_urls.add(d["url"])
        if env not in selected:
            continue
        assert sorted(pair for _, pair in plans[env]) == selected[env]
        assert len(cores[env]) in (4, 5) and env not in result
        assert len({d["host"] for d in meta["docs"]}) == 1
        core_topics = {d["topic"] for d in meta["docs"] if d["doc_id"] in cores[env]}
        assert len(core_topics) == 1
        by = defaultdict(list)
        for u in r["corpus"]:
            by[u["turn_id"].split(":")[0]].append(u)
        turns = {u["turn_id"]: u["text"] for u in r["corpus"]}
        assert len(turns) == len(r["corpus"]) and set(cores[env]) < by.keys()
        assert {d["doc_id"] for d in meta["docs"]} == by.keys()
        costs = {
            d: sum(count(f"[{u['turn_id']}] {u['text']}\n") for u in units)
            for d, units in by.items()
        }
        assert 100000 <= sum(costs.values()) == meta["tokens"] <= 150000
        assert sum(costs[d] for d in cores[env]) == meta["core_tokens"]
        result[env] = Environment(
            env, meta["docs"][0]["host"], cores[env], plans[env], dict(by), turns, costs
        )
    assert result.keys() == selected.keys()
    return {k: result[k] for k in sample["development"]}


def jobs(envs):
    return [
        (e, i, pair)
        for j in range(max(len(e.pairs) for e in envs.values()))
        for e in envs.values()
        for i, pair in e.pairs[j : j + 1]
    ]
