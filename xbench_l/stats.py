"""Recompute descriptive results from files. No model or network calls."""

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from xbench_l.fetch import D
from xbench_l.prepare import cost
from xbench_l.run import lines

OLD = Path("data/xbench")
OUT = D / "measurements.json"


def quant(values):
    return [round(float(x), 1) for x in np.percentile(values, [0, 10, 25, 50, 75, 90, 100])]


def structure(rows):
    totals, sizes, turns, depths = [], [], [], []
    speakers, orphans = [], 0
    for r in rows:
        u = defaultdict(list)
        for t in r["corpus"]:
            u[t["turn_id"].split(":")[0]].append(t)
        total = 0
        links = Counter()
        for thread in u.values():
            links.update(set(t["speaker"] for t in thread))
            size = sum(map(cost, thread))
            total += size
            sizes.append(size)
            turns.append(len(thread))
            parents = {}
            for t in thread:
                m = re.match(r"\[t(\d+)(?: -> t(\d+)| root)?\]", t["text"])
                parents[m[1]] = m[2]
            lengths = []
            for a, b in parents.items():
                n = 0
                seen = set()
                while b is not None:
                    assert b not in seen
                    seen.add(b)
                    if b not in parents:
                        orphans += 1
                        break
                    n += 1
                    b = parents[b]
                lengths.append(n)
            depths.append(max(lengths))
        if "tokens" in r["meta"] and r["env_id"].startswith(("DC", "SE")):
            assert total == r["meta"]["tokens"] <= 100000 and len(u) == 6
        totals.append(total)
        speakers.append(sum(n > 1 for n in links.values()))
    return dict(
        envs=len(rows),
        docs=len(turns),
        total_tokens=sum(totals),
        total_turns=sum(turns),
        env_tokens=quant(totals),
        thread_tokens=quant(sizes),
        turns=quant(turns),
        max_depth=quant(depths),
        broken_chains=orphans,
        recurring=quant(speakers),
        above_32k=sum(n > 32768 for n in totals),
        above_100k=sum(n > 100000 for n in totals),
    )


def funnel(ids, path):
    take = lambda suffix: [r for r in lines(Path(str(path) + suffix)) if r["conv"] in ids]
    ok, rej, pairs = take(""), take(".rejects.jsonl"), take(".pairs.jsonl")
    rows = ok + rej
    assert len(rows) == len(set(r["qid"] for r in rows))
    wins = Counter(c for c, p in {(r["conv"], tuple(sorted(r["pair"]))) for r in ok})
    assert len(pairs) == len({(r["conv"], tuple(r["pair"])) for r in pairs})
    by_env = {
        e: [
            sum(p["conv"] == e for p in pairs),
            sum(r["conv"] == e for r in rows),
            sum(r["conv"] == e for r in ok),
            wins[e],
        ]
        for e in sorted(ids)
    }
    x2 = [r["certification"]["evidence"] for r in rows if "x2" in r["certification"]["evidence"]]
    fail = Counter()
    for r in rej:
        v = r["rejected"]
        fail[
            "single"
            if v.startswith("X2 answerable")
            else "joint"
            if v.startswith("X2 not")
            else v.split()[0]
            if v.startswith(("X0", "X1", "DEGRADED"))
            else v
        ] += 1
    return dict(
        hosts=len(ids),
        pairs=len(pairs),
        proposals=len(rows),
        empty=sum(not p["n_candidates"] for p in pairs),
        X2=len(x2),
        both_pass=sum(e.get("x2all", {}).get("verdict") is True for e in x2),
        rejects=fail,
        certified=len(ok),
        distinct=sum(wins.values()),
        ge5=sum(n >= 5 for n in wins.values()),
        by_env=by_env,
        kinds=Counter(r["kind"] for r in ok),
    )


def summarize():
    old_ids = set(json.loads((OLD / "test21_envs.json").read_text()))
    hn = [
        r
        for r in lines(Path("data/conv_corpus_v5_spk.jsonl"))
        if r["env_id"] in old_ids
        and all(d["source"].split(":")[0] == "hackernews" for d in r["meta"]["docs"])
    ]
    pilot = lines(D / "corpus.jsonl")
    summary = {}
    for family, rows in [("HN", hn), ("SE", pilot[:6]), ("DC", pilot[6:]), ("all", pilot)]:
        ids = {r["env_id"] for r in rows}
        s = summary[family] = dict(structure=structure(rows))
        if family == "HN":
            s.update(funnel=funnel(ids, OLD / "cross_thread_bench_v3_test.jsonl"))
            continue
        inv = [r for r in lines(D / "inventory.jsonl") if r["env"] in ids]
        s.update(
            fetched=len(inv),
            eligible=sum(not t["rejection"] for t in inv),
            excluded=Counter(t["rejection"] for t in inv if t["rejection"]),
            dates=quant_dates([t["created"] for t in inv if t["selected"]]),
        )
        if (D / "grades.jsonl").exists():
            s["funnel"] = funnel(ids, D / "bench.jsonl")
    if (D / "grades.jsonl").exists():
        audit(summary, pilot)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")


def quant_dates(dates):
    return [min(dates), max(dates)]


def iso(s):
    return datetime.fromisoformat(s).timestamp()


def audit(summary, pilot):
    bench = lines(D / "bench.jsonl")
    by_q = {q["question"]: q["conv"] for q in lines(D / "pre_x5.jsonl")}
    plan = json.loads((D / "pilot.json").read_text())["test"]
    calls = lines(D / "calls.jsonl")
    responses = {r["id"]: r for r in lines(D / "responses.jsonl")}
    assert len(calls) == len(responses) <= 600 and [r["id"] for r in calls] == list(
        range(1, len(calls) + 1)
    )
    assert all(
        r.get("error") or (r["turns"] == 1 and r["model"] == c["model"])
        for c in calls
        for r in [responses[c["id"]]]
    )
    assert len(bench) == sum(len(r["verdicts"]) for r in lines(D / "grades.jsonl"))
    grades = {
        q: v for r in lines(D / "grades.jsonl") for q, v in zip(r["ids"], r["verdicts"], strict=True)
    }
    assert set(grades) == {q["qid"] for q in bench}
    for f in ["floor", "floor_calls"]:
        assert sorted(grades) == sorted(r["qid"] for r in lines(D / (f + ".jsonl")))
    turns = {r["env_id"]: {t["turn_id"] for t in r["corpus"]} for r in pilot}
    for c in calls:
        j = c["job"]
        c["host"] = plan[j]["conv"] if type(j) == int else by_q[j] if type(j) == str else "grade"

    def charge(cs):
        return sum(max(1, responses[c["id"]].get("turns", 1)) for c in cs)

    assert charge(calls) <= 600
    b = [c for c in calls if c["host"] != "grade"]
    end = lambda c: iso(responses[c["id"]]["end"])
    secs = lambda cs: max(map(end, cs)) - min(iso(c["start"]) for c in cs)
    for fam in ["SE", "DC", "all"]:
        s = summary[fam]
        hosts = s["funnel"]["by_env"]
        qs = [q for q in bench if q["conv"] in hosts]
        assert all(q["certification"]["x5"]["verdict"] == "OK" for q in qs)
        s["unresolved"] = [q["qid"] for q in qs if set(q["support_turns"]) - turns[q["conv"]]]
        cs = [c for c in calls if c["host"] in hosts]
        s.update(
            calls=charge(cs),
            invocations=len(cs),
            errors=sum(bool(responses[c["id"]].get("error")) for c in cs),
            stages=Counter(c["tag"].split(":")[1] for c in cs),
            floor=sum(grades[q["qid"]] for q in qs),
            per_cert=charge(cs) / len(qs) if qs else None,
        )
        s["pair_attempts"] = len({c["job"] for c in cs if type(c["job"]) == int})
        s["per_host_calls"] = Counter(c["host"] for c in cs)
    active = [c for c in b if responses[c["id"]].get("route") == "cli"]
    summary["timing"] = dict(
        paid=charge(calls),
        invocations=len(calls),
        grade=charge(calls) - charge(b),
        build_seconds=secs(b),
        cli_seconds=secs(active),
        elapsed=secs(calls),
        generation=secs([c for c in active if ":x5:" not in c["tag"]]),
        x5=secs([c for c in b if ":x5:" in c["tag"]]),
        summed_seconds=sum(r["seconds"] for r in responses.values()),
        stops=Counter(r.get("stop") for r in responses.values()),
        cost_basis_list=sum(r.get("cost_usd") or 0 for r in responses.values()),
    )
    requests = lines(D / "http.jsonl")
    summary["timing"]["collection_seconds"] = iso(requests[-1]["end"]) - iso(requests[0]["start"])
    summary["timing"]["floor_seconds"] = max(iso(r["end"]) for r in lines(D / "floor.jsonl")) - min(
        iso(r["start"]) for r in lines(D / "floor_calls.jsonl")
    )
    summary["timing"]["floor_finish"] = Counter(
        r["reply"]["choices"][0]["finish_reason"] for r in lines(D / "floor.jsonl")
    )
    summary["timing"]["ledger_errors"] = Counter(
        "403"
        if r.get("status") == 403
        else "multiple turns"
        if r.get("turns", 1) > 1
        else "reset"
        if "ECONNRESET" in r["error"]
        else "other"
        for r in responses.values()
        if r.get("error")
    )
    for family in ["SE", "DC", "all"]:
        s = summary[family]
        f = s["funnel"]
        p = f["distinct"] / s["pair_attempts"]
        prob = sum(math.comb(15, i) * p**i * (1 - p) ** (15 - i) for i in range(5, 16))
        s["rate"] = p
        s["p5_iid"] = prob
        if not prob:
            continue
        count = 380 if family == "all" else 190
        n = math.ceil(count / prob)
        n_calls = math.ceil(n * 15 * s["calls"] / s["pair_attempts"])
        s["scale"] = dict(
            target=count,
            hosts=n,
            fetch=math.ceil(n * s["fetched"] / f["hosts"]),
            calls=n_calls,
            wall_hours=n_calls * secs(b) / charge(b) / 3600,
            collection_hours=n * summary["timing"]["collection_seconds"] / 12 / 3600,
            no_context_upper_if_zero=1 - 0.05 ** (1 / f["certified"]) if not s["floor"] else None,
        )

    s = summary["all"]
    summary["sensitivity"] = {}
    for rate in [1, 0.75, 0.5, 0.25]:
        hosts = math.ceil(380 / rate)
        calls = math.ceil(hosts * 15 * s["calls"] / s["pair_attempts"])
        summary["sensitivity"][str(rate)] = dict(
            hosts=hosts,
            calls=calls,
            fetch=math.ceil(hosts * s["fetched"] / 12),
            hours=calls * secs(b) / charge(b) / 3600,
        )


if __name__ == "__main__":
    summarize()
