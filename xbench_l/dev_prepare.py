"""Make append-only dev batches in private staging. No reader sees core flags."""

import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

from scripts.build_v3_pair_plan import round_robin
from xbench_l.dev_common import body, deny, digest, key, norm, render
from xbench_l.dev_dc import GROUPS
from xbench_l.dev_sources import CC, SITES, P, read, write
from xbench_l.fetch import FORUMS
from xbench_l.prepare import cost, save
from xbench_l.topics import GROUPS as PILOT_GROUPS

SEED = 20260920
BATCH = P / "batches"
BATCH.mkdir(exist_ok=True)
STOP = set(
    "does using what when will there from these should have that with this about which would possible more than help your after before into without between different instead make some other need over like error problem issues issue same best".split()
)


def sources(family):
    if family == "SE":
        for site in SITES:
            f = P / (site + ".se")
            if not f.exists():
                continue
            for topic, ts in read(f)["candidates"].items():
                yield site, topic, ts
    else:
        for h in GROUPS:
            for cat in GROUPS[h]:
                f = P / f"{h}.{cat}.dc"
                if f.exists():
                    rows = read(f)["rows"]
                    ts = [
                        t["thread"] | {"proxy": t["proxy"]}
                        for t in rows.values()
                        if t["thread"]
                    ]
                    if sum(t["proxy"] for t in ts) >= 100000:
                        yield h, str(cat), ts


def core(ts, n):
    pool = [t for t in ts if 1050 <= t["proxy"] <= 6800]
    if len(pool) < n:
        pool = sorted(ts, key=lambda t: abs(t["proxy"] - 2800))[:n]

    # Pick a recurrent title term, tag or author, then grow the group using shared anchors.
    def features(t):
        words = set(re.findall(r"[a-z][a-z0-9+-]{3,}", t["title"].lower())) - STOP
        return (
            words
            | {"#" + k for k in t.get("tags", []) if k != t["topic"]}
            | {"@" + str(p["user_id"]) for p in t["posts"]}
        )

    fs = {t["doc_id"]: features(t) for t in pool}
    freq = Counter(x for f in fs.values() for x in f)

    def weight(x):
        return 1 if x.startswith("@") else 3

    def score(t):
        return sum(weight(x) * min(n - 1, freq[x] - 1) for x in fs[t["doc_id"]])

    chosen = [max(pool, key=score)]
    while len(chosen) < n:
        pool.remove(chosen[-1])

        def match(t):
            return (
                sum(
                    weight(x) for c in chosen for x in fs[t["doc_id"]] & fs[c["doc_id"]]
                ),
                score(t),
            )

        chosen.append(max(pool, key=match))
    return chosen


def make(env, ts, blocked, hashes):
    ts = [t for t in ts if key(t["url"]) not in blocked]
    if sum(t["proxy"] for t in ts) < 97500 or len(ts) < 7:
        return
    n = 4 if int(env[-2:]) % 6 == 0 else 5
    cs = core(ts, n)
    ids = {t["doc_id"] for t in cs}
    seq = cs + [t for t in ts if t["doc_id"] not in ids]
    selected = []
    total = 0
    while seq or total >= 100000:
        while seq and total < 100000:
            t = seq.pop(0)
            selected.append(t)
            total += t["proxy"]
        shuffled = sorted(selected, key=lambda t: digest(env + "|" + t["doc_id"]))
        row, authors = render(env, shuffled)
        bad = {
            u["turn_id"].split(":")[0]
            for u in row["corpus"]
            if digest(norm(body(u))) in hashes
        }
        if bad:
            return make(env, [t for t in ts if t["doc_id"] not in bad], blocked, hashes)
        total = row["meta"]["tokens"]
        if total >= 100000:
            break
    if total < 100000:
        return
    assert total <= 150000 and len(shuffled) > n
    assert (
        len({t["host"] for t in selected}) == len({t["topic"] for t in selected}) == 1
    )
    assert len({t["doc_id"] for t in selected}) == len(selected)
    assert len(
        {
            digest(
                norm(
                    " ".join(
                        body(u)
                        for u in row["corpus"]
                        if u["turn_id"].startswith(t["doc_id"] + ":")
                    )
                )
            )
            for t in selected
        }
    ) == len(selected)
    for d in row["meta"]["docs"]:
        del d["proxy"]
    mapping = [
        dict(
            env=env,
            doc_id=t["doc_id"],
            title=t["title"],
            posts=[
                dict(
                    {
                        k: v
                        for k, v in p.items()
                        if k not in ("body", "plain", "license")
                    },
                    license=p["license"] or CC,
                    alias=authors[str(p["user_id"])],
                    turn_id=t["doc_id"] + ":t" + str(i),
                )
                for i, p in enumerate(t["posts"], 1)
            ],
        )
        for t in shuffled
    ]
    row["meta"]["core_tokens"] = sum(
        cost(u) for u in row["corpus"] if u["turn_id"].split(":")[0] in ids
    )
    return row, mapping, sorted(ids)


def stage(family, count):
    assert family in ("SE", "DC")
    blocked, hashes = deny()
    for s, _, _, ids in PILOT_GROUPS:
        blocked.update(f"https://{FORUMS[s][0]}/t/{i}" for i in ids)
    prior = [read(f) for f in sorted(BATCH.glob("*/plan.json"))]
    used = {tuple(x) for p in prior for x in p["groups"]}
    offset = sum(len(p["cores"]) for p in prior if p["family"] == family)
    assert offset + count <= 30
    candidates = list(sources(family))
    ranked = defaultdict(int)
    indexed = []
    for site, topic, ts in candidates:
        indexed.append((ranked[site], site, topic, ts))
        ranked[site] += 1
    rows, attribution, groups, cores, pairs = [], [], [], {}, {}
    for _, site, topic, ts in sorted(indexed, key=lambda r: r[0]):
        if (site, topic) in used:
            continue
        env = f"DEV{family}{offset + len(rows) + 1:02d}"
        item = make(env, ts, blocked, hashes)
        if not item:
            print("short", site, topic, flush=True)
            continue
        row, mapping, ids = item
        cores[env] = ids
        rows.append(row)
        attribution.extend(mapping)
        groups.append([site, topic])
        pairs[env] = [list(t) for t in combinations(ids, 2)]
        random.Random(f"{SEED}:{env}").shuffle(pairs[env])
        print(
            env,
            site,
            topic,
            len(mapping),
            row["meta"]["tokens"],
            row["meta"]["core_tokens"],
            flush=True,
        )
        if len(rows) == count:
            break
    if len(rows) != count:
        raise SystemExit(f"only {len(rows)} ready, nothing staged")
    base = BATCH / f"{family}{offset + 1:02d}"
    base.mkdir(exist_ok=True)
    assert not (base / "plan.json").exists()
    save(base / "corpus.jsonl", rows)
    save(base / "authors.jsonl", attribution)
    plan = round_robin(pairs, random.Random(f"{SEED}:order:test"))
    write(
        base / "plan.json",
        dict(
            split="development",
            family=family,
            groups=groups,
            cores=cores,
            seed=SEED,
            corpus_sha256=digest((base / "corpus.jsonl").read_text()),
            test=plan,
        ),
    )


if __name__ == "__main__":
    stage(sys.argv[1], int(sys.argv[2]))
