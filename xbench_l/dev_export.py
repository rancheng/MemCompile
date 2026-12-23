"""Atomic local dev exports. Never infer successful certification from a pair ledger."""

import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

from xbench_l.dev_common import BASES, body, digest, lines, norm, registry
from xbench_l.dev_prepare import BATCH
from xbench_l.dev_sources import PILOT, D, P, read, write
from xbench_l.dev_validate import _parse_opus_verdicts, request
from xbench_l.prepare import cost


def emit(file, rows):
    tmp = file.with_suffix(file.suffix + ".tmp")
    with tmp.open("w") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    tmp.replace(file)


def export(full=False):
    rows, authors, bench, rejects, grades = [], [], [], [], []
    pairs, cores = [], {}
    finished = []
    for path in sorted(BATCH.glob("*/plan.json")):
        base = path.parent
        plan = read(path)
        assert plan["corpus_sha256"] == digest((base / "corpus.jsonl").read_text())
        rows.extend(lines(base / "corpus.jsonl"))
        authors.extend(lines(base / "authors.jsonl"))
        for env, ids in plan["cores"].items():
            assert env not in cores and 4 <= len(ids) <= 6
            planned = {tuple(p["pair"]) for p in plan["test"] if p["conv"] == env}
            assert planned == set(combinations(sorted(ids), 2))
            cores[env] = ids
        batchpairs = list(lines(base / "pre_x5.jsonl.pairs.jsonl"))
        # The raw v3 counter is scoped to the process that wrote the pair
        # completion. Add cumulative counts without changing the raw ledger.
        counts = Counter(
            (q["conv"], tuple(q["pair"])) for q in lines(base / "pre_x5.jsonl")
        )
        for result in batchpairs:
            key = result["conv"], tuple(result["pair"])
            result["n_pre_x5"] = counts[key]
            assert result["n_admitted"] <= counts[key] <= result["n_candidates"]
            planned = plan["test"][result["plan_index"]]
            assert key == (planned["conv"], tuple(planned["pair"]))
        pairs.extend(batchpairs)
        keep = list(lines(base / "bench.jsonl"))
        bench.extend(keep)
        rejected = list(lines(base / "rejects.jsonl"))
        rejects.extend(rejected)
        if (base / "done.json").exists():
            assert len(batchpairs) == len(plan["test"])
            assert len(keep) + len(rejected) == sum(
                1
                for fn in ("pre_x5.jsonl", "pre_x5.jsonl.rejects.jsonl")
                for _ in lines(base / fn)
            )
            assert len(keep) == read(base / "done.json")["n"]
            finished.extend(plan["cores"])
        if full:
            assert (base / "done.json").exists()
        grades.extend(lines(base / "grades.jsonl"))
    assert len(rows) == len(cores) == len({r["env_id"] for r in rows})
    assert len({q["qid"] for q in bench + rejects}) == len(bench + rejects)
    assert len({(r["conv"], *r["pair"]) for r in pairs}) == len(pairs)
    turns = {r["env_id"]: {u["turn_id"]: u["text"] for u in r["corpus"]} for r in rows}
    ids = {q["qid"]: q for q in bench}
    for e, ts in turns.items():
        docs = {t.split(":")[0] for t in ts}
        assert set(cores[e]) < docs
        selected = []
        for q in (q for q in bench if q["conv"] == e):
            c = q["certification"]
            assert set(q["pair"]) == set(q["docs"]) <= set(cores[e])
            assert set(q["support_turns"]) <= ts.keys()
            assert {t.split(":")[0] for t in q["support_turns"]} == set(q["docs"])
            ev = c["evidence"]
            assert {a["thread"] for a in ev["x2"] if a["verdict"] is False} == set(
                q["docs"]
            )
            assert ev["x2all"]["verdict"] is True and ev["x3"]["verdict"] is False
            assert c["audit"]["verdict"] == c["x5"]["verdict"] == "OK"
            checks = c["independence"]["checks"]
            assert (
                checks.keys()
                == docs - set(q["docs"])
                == set(c["x5"]["complement_threads"])
            )
            assert all(
                v == "NO" and t in ts and t.startswith(d + ":")
                for d, (v, t) in checks.items()
            )
            assert q["extra"] == (q["pair"] in selected or len(selected) >= 3)
            if not q["extra"]:
                selected.append(q["pair"])
    verdicts = {}
    for g in grades:
        for k, v in zip(g["keys"], g["verdicts"], strict=True):
            assert k not in verdicts and v in (0, 1)
            verdicts[k] = v
    scored = []
    for f in sorted(BATCH.glob("*/answers/*.json")):
        a = read(f)
        q = ids[a["qid"]]
        if a["key"] not in verdicts:
            continue
        if full:
            req, n = request(q, turns[q["conv"]], a["mode"], a["seed"])
            assert req == a["body"] and n == a["reply"]["usage"]["prompt_tokens"]
        scored.append(
            {
                k: a[k]
                for k in ("key", "qid", "mode", "seed", "over_draft", "prompt_tokens")
            }
            | dict(
                grade=verdicts[a["key"]],
                finish=a["reply"]["choices"][0]["finish_reason"],
            )
        )
    if full:
        assert len(rows) == len(finished) == 60 and len(pairs) == 560
        assert len(scored) == len(verdicts) == len(bench) * 4
        assert set(verdicts) == {
            q + "_" + s
            for q in ids
            for s in ("floor_101", "gold_101", "gold_202", "gold_303")
        }
        calls = list(lines(D / "calls.jsonl"))
        res = {r["id"]: r for r in lines(D / "responses.jsonl")}
        assert set(res) == set(range(1, len(calls) + 1))
        assert sum(max(r.get("turns") or 1, 1) for r in res.values()) <= 9000
        jobs = {
            r["job"]: res[r["id"]]
            for r in calls
            if r["tag"] == "blind:grade" and res[r["id"]]["valid"]
        }
        for g in grades:
            ans = jobs[g["job"]]
            assert ans["model"] == "claude-opus-5-5"
            assert g["verdicts"] == _parse_opus_verdicts(
                ans["content"][0]["text"], len(g["keys"])
            )
    emit(D / "corpus.jsonl", rows)
    emit(P / "DO_NOT_RELEASE_authors.jsonl", authors)
    write(D / "cores.json", cores)
    write(
        D / "split.json",
        dict(
            development=sorted(cores),
            fully_processed=finished,
            never_use_for_test=True,
            legacy_development={
                "path": str(PILOT),
                "include_in_recipe_estimates": False,
                "sha256": {
                    f: digest((PILOT / f).read_text())
                    for f in ("bench.jsonl", "corpus.jsonl")
                },
            },
        ),
    )
    emit(D / "pairs.jsonl", pairs)
    emit(D / "bench.jsonl", bench)
    emit(
        D / "questions.jsonl",
        ({k: v for k, v in q.items() if k != "certification"} for q in bench),
    )
    emit(D / "rejects.jsonl", rejects)
    emit(D / "scores.jsonl", scored)
    return rows, authors, bench


def item_hashes(rows, questions):
    texts = {r["env_id"]: {u["turn_id"]: body(u) for u in r["corpus"]} for r in rows}
    hashes = defaultdict(set)
    for q in questions:
        us = texts[q["conv"]]
        ids = set(q["support_turns"])
        assert ids and ids <= us.keys()
        evidence = " ".join(s for t, s in us.items() if t in ids)
        for k, s in (("question", q["question"]), ("evidence", evidence)):
            hashes[k].add(digest(s))
            hashes[k + "_norm"].add(digest(norm(s)))
    return hashes


def audit(rows, authors, bench):
    docs = {d["doc_id"]: d for r in rows for d in r["meta"]["docs"]}
    assert len(docs) == len(authors) == len({d["url"] for d in docs.values()})
    by = {t["doc_id"]: t for t in authors}
    assert docs.keys() == by.keys()
    texts = set()
    privacy = Counter()
    for r in rows:
        e = r["env_id"]
        ts = r["corpus"]
        assert 100000 <= sum(map(cost, ts)) == r["meta"]["tokens"] <= 150000
        assert len({(d["host"], d["topic"]) for d in r["meta"]["docs"]}) == 1
        aliases = {}
        speakers = {}
        batches = defaultdict(list)
        names = set()
        for d in r["meta"]["docs"]:
            for p in by[d["doc_id"]]["posts"]:
                assert p["license"] == d["license"] and p["url"] and p["date"]
                assert p["alias"] == aliases.setdefault(str(p["user_id"]), p["alias"])
                speakers[p["turn_id"]] = p["alias"]
                names.update([p["handle"], p["display"]])
        assert len(set(aliases.values())) == len(aliases)
        assert len(ts) == len(speakers)
        for u in ts:
            assert speakers[u["turn_id"]] == u["speaker"]
            assert re.match(
                r"^\[t\d+(?: -> t\d+)?\] " + u["speaker"] + r": ", u["text"]
            )
            batches[u["turn_id"].split(":")[0]].append(body(u))
        for parts in batches.values():
            h = digest(norm(" ".join(parts)))
            assert h not in texts
            texts.add(h)
        rx = re.compile(
            r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I
        )
        for field, s in [
            ("body", "\n".join(body(u) for u in ts)),
            (
                "generated",
                "\n".join(
                    q[k]
                    for q in bench
                    if q["conv"] == e
                    for k in ("question", "answer", "needs_both_because")
                ),
            ),
        ]:
            privacy[field + "_lexical_name_hits"] += len(rx.findall(s))
            privacy[field + "_emails"] += len(re.findall(r"[\w.+-]+@[\w.-]+\.\w+", s))
            privacy[field + "_mentions"] += len(re.findall(r"(?<!\w)@[\w.-]+", s))
    here = registry(D / "corpus.jsonl")
    matches = {}
    for label, f in BASES.items():
        other = registry(f)
        matches[label] = {k: len(here[k] & other[k]) for k in here}
    matches["pilot"]["all_fetched_sources"] = len(
        here["source"] & {r["url"] for r in lines(PILOT / "inventory.jsonl")}
    )
    selected = item_hashes(rows, bench)
    pilot = item_hashes(lines(PILOT / "corpus.jsonl"), lines(PILOT / "bench.jsonl"))
    matches["pilot"].update({k: len(selected[k] & pilot[k]) for k in pilot})
    write(
        P / "development_text_hashes.json",
        {
            k: sorted(v)
            for k, v in (dict(here) | dict(selected)).items()
            if k not in ("source", "id")
        },
    )
    write(
        D / "audit.json",
        dict(
            matches=matches,
            privacy=privacy,
            envs=len(rows),
            threads=len(docs),
            turns=sum(len(r["corpus"]) for r in rows),
            questions=len(bench),
            corpus_sha256=digest((D / "corpus.jsonl").read_text()),
        ),
    )
    assert not any(n for m in matches.values() for n in m.values()), matches


if __name__ == "__main__":
    packet = export("--final" in sys.argv)
    audit(*packet)
    if "--final" in sys.argv:
        from xbench_l.dev_replay import rebuild, replay

        write(D / "replay_audit.json", replay() | {"rebuilt_threads": rebuild()})
    print(read(D / "audit.json"))
