"""Offline replay from request bodies, raw deliveries and the locked development sample."""

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

from memos_infinite.eval_instrument import _parse_opus_verdicts
from scripts.build_cross_thread_bench import ASK, ASK_BLIND, x0_dup
from xbench_l.diagnosis.common import (
    OPUS,
    RUBRIC,
    SEEDS,
    STRONG,
    SYSTEM,
    encode,
    keyed,
    rows,
)
from xbench_l.v2.common import FLOOR, ORACLE, READER, WRITER, digest, read, request
from xbench_l.v2.ledger import charge, load_log, usage
from xbench_l.v3.build import build
from xbench_l.v3.common import REVIEW_SEED, SECOND, environments, record
from xbench_l.v3.evaluate import FLOOR_SYSTEM, Q_CALLS, Q_REPLIES, evaluate
from xbench_l.v3.gate_transport import GateLedger
from xbench_l.v3.gate_transport import pins as gate_pins
from xbench_l.v3.gates import HINT_ASK
from xbench_l.v3.ledger import (
    BUILD_LIMIT,
    EVAL,
    LIMIT,
    Ledger,
    expected_model,
    load_request,
    validate,
)
from xbench_l.v3.overflow import ExtractionLedger
from xbench_l.v3.overflow import pins as transport_pins
from xbench_l.v3.sample import DEV, FAMILIES, N_PAIRS, OUT, family, locked, sha


def originals():
    reports = {}
    for name in ("checksums.sha256", "diagnosis/manifest.sha256", "v2/manifest.sha256"):
        entries = (DEV / name).read_text().splitlines()
        for line in entries:
            h, path = line.split("  ", 1)
            assert sha(Path(path)) == h, path
        reports[name] = {"files": len(entries), "sha256": sha(DEV / name)}
    return reports


def ledger_metrics(book, membership, preflight):
    seen = set()
    aggregates = defaultdict(Counter)
    failures = defaultdict(list)
    assert book.spent <= LIMIT and book.replies.keys() == book.calls.keys()
    assert book.spent == sum(charge(r) for r in book.replies.values())
    boundary = datetime.fromisoformat(membership["time"])
    ids = {i for i, c in book.calls.items() if c["phase"] not in EVAL or not preflight}
    assert book.used == ids
    for i in sorted(ids):
        c, r = book.calls[i], book.replies[i]
        phase = c["phase"]
        assert expected_model(phase) == c["model"] != READER
        start, end = (
            datetime.fromisoformat(c["time"]),
            datetime.fromisoformat(r["time"]),
        )
        assert start <= end
        if phase in EVAL:
            assert start >= boundary
        else:
            assert end <= boundary
        h = c["sha256"]
        if h not in seen:
            body = load_request(h)
            assert (
                body["model"] == c["model"] and len(encode(body).encode()) == c["bytes"]
            )
            assert (
                body["max_tokens"] == c["max_tokens"]
                and body["output_config"]["effort"] == c["effort"]
            )
            seen.add(h)
        issue = validate(r, phase, c["expected_input"])
        if issue:
            failures[issue].append(i)
        assert not any(((r.get("usage") or {}).get("server_tool_use") or {}).values())
        values = {
            "attempts": 1,
            "charged": charge(r),
            "unusable": bool(issue),
            "reported_usd": r.get("cost_usd") or 0,
            "seconds": r["seconds"],
            "input_with_cache": usage(r),
            "output": (r.get("usage") or {}).get("output_tokens") or 0,
            "missing_cost": r.get("cost_usd") is None,
            "multiple_models": "," in (r.get("model") or ""),
        }
        for k in ("all", "evaluation" if phase in EVAL else "build", phase):
            aggregates[k].update(values)
    assert (
        aggregates["build"]["charged"]
        == read(OUT / "search.json")["build_charges"]
        <= BUILD_LIMIT
    )
    if not preflight:
        assert len(list((OUT / "requests").glob("*.json.gz"))) == len(seen)
    return dict(aggregates), dict(failures)


def paid(book, num, model):
    c = book.calls[num]
    assert c["model"] == book.replies[num]["model"] == model
    assert not validate(book.replies[num], c["phase"], c["expected_input"])
    return load_request(c["sha256"])["messages"]


def exact_messages(e, q):
    ids = set(q["support_turns"])
    assert ids == {f["id"] for f in q["required"]}.union(q["context"])
    assert q["support_turns"] == [tid for tid in e.turns if tid in ids]
    assert q["pair"] == q["docs"] and set(q["pair"]) <= set(e.cores)
    assert 2 <= len(q["required"]) <= 4
    assert {f["id"].split(":")[0] for f in q["required"]} == set(q["pair"])
    assert q["answer"] == "\n".join(f["claim"] for f in q["required"])
    for f in q["required"]:
        assert e.turns[f["id"]][f["start"] : f["end"]] == f["span"] != ""
    evidence = "\n".join(f"[{tid}] {t}" for tid, t in e.turns.items() if tid in ids)
    body, n = request(q, e.turns)
    user = f"Question: {q['question']}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    assert messages == body["messages"] and q["message_sha256"] == digest(
        encode(messages)
    )
    assert n == q["prompt_tokens"] <= 3328
    return messages


def gate_evidence(e, q, topics, book):
    cert = q["certification"]
    assert q["split"] == "development"
    pair = q["pair"]
    messages = exact_messages(e, q)
    v = cert["verify"]
    text = paid(book, v["call"], ORACLE)[1]["content"]
    assert all(m["content"] in text for m in messages)
    assert not v["value"]["failures"] and all(
        f["hidden"] is True for f in v["value"]["facts"]
    )
    x4 = cert["x4"]["value"]
    assert x4["verdict"] == "OK" and not x4["failures"]
    assert x4["topics_ok"] and x4["no_stem_leak"] and x4["kind_valid"]
    if q["kind"] == "divergence":
        assert v["value"]["incompatible"] is True and x4["incompatible"] is True
    assert [
        q["required"][w["lost"] - 1]["id"].split(":")[0] for w in x4["removals"]
    ] == pair

    def probe(proof, model, given, ask, expected):
        assert proof["verdict"] == proof["grade"]["value"]["verdict"] == expected
        actual = paid(book, proof["answer"]["call"], model)[1]["content"]
        assert actual == given + "QUESTION: " + q["question"] + "\n\n\n" + ask
        judge = paid(book, proof["grade"]["call"], OPUS)[1]["content"]
        prefix = f"QUESTION: {q['question']}\nGOLD: {q['answer']}\nPREDICTION: {proof['answer']['value']}\n"
        assert judge.startswith(prefix)

    probe(cert["x3"]["x3"], ORACLE, "", ASK_BLIND, "NO")
    probe(cert["x3"]["x3_second"], SECOND, "", ASK_BLIND, "NO")
    probe(cert["joint"], ORACLE, e.full(pair) + "\n\n", ASK, "YES")
    assert [p["doc"] for p in cert["x2"]] == pair * 2
    for j, p in enumerate(cert["x2"]):
        other = topics[pair[1 - j % 2]]["sentence"]
        assert p["hint"] == (other if j >= 2 else None)
        shown = e.show(p["doc"]) + "\n\n" + ((other + "\n\n") if j >= 2 else "")
        probe(p, ORACLE, shown, HINT_ASK if j >= 2 else ASK, "NO")
    assert cert["x5"]["value"]["verdict"] == "OK"
    other = [d for d in e.by if d not in pair]
    assert cert["x5"]["docs"] == other
    ind = cert["independence"]
    assert sorted(d for part in ind["parts"] for d in part) == sorted(other)
    assert ind["checks"].keys() == set(other) and ind["verdict"] == "NO"
    assert all(not a["warnings"] for a in ind["attempts"])
    assert all(len(part) <= 16 and e.weight(part) <= 40000 for part in ind["parts"])
    for d, (value, tid) in ind["checks"].items():
        assert value == "NO" and tid in {u["turn_id"] for u in e.by[d]}
    return Counter("unused_core" if d in e.cores else "filler" for d in other)


def verify_population(envs, book, membership):
    sample = locked()
    pairs = list(rows(OUT / "pairs.jsonl"))
    found = {(p["conv"], tuple(p["pair"])) for p in pairs}
    assert len(found) == N_PAIRS and found == {
        (e.env, p) for e in envs.values() for p in combinations(sorted(e.cores), 2)
    }
    assert not envs.keys() & set(sample["excluded_pilot"])
    assert (
        len(envs) == 40 and set(read(OUT / "split.json")["development"]) == envs.keys()
    )
    certs = keyed(OUT / "bench.jsonl")
    primary = keyed(OUT / "questions.jsonl")
    extras = keyed(OUT / "extras.jsonl")
    assert certs.keys() == primary.keys() | extras.keys()
    assert list(primary) == membership["ids"] and list(extras) == membership["extras"]
    assert not primary.keys() & extras.keys()
    assert all(not q["extra"] and q["rank"] <= 3 for q in primary.values())
    assert all(q["extra"] for q in extras.values())
    assert len({(q["conv"], tuple(q["pair"])) for q in certs.values()}) == len(certs)
    assert all(n <= 3 for n in Counter(q["conv"] for q in primary.values()).values())
    topics = keyed(OUT / "topics.jsonl", "doc")
    assert topics.keys() == {d for e in envs.values() for d in e.cores}
    outside = Counter()
    prequota = Counter()
    passed_ids = set()
    support = defaultdict(list)
    for p in pairs:
        qid = p["passed"]
        if not qid:
            assert not p["accepted"] and not p["retained"]
            continue
        (q,) = [r for r in p["dispositions"] if r["qid"] == qid]
        assert q["conv"] == p["conv"] and q["pair"] == p["pair"]
        assert qid not in passed_ids
        passed_ids.add(qid)
        assert not x0_dup(q["support_turns"], support[q["conv"]])
        support[q["conv"]].append((q["qid"], set(q["support_turns"])))
        coverage = gate_evidence(envs[q["conv"]], q, topics, book)
        prequota.update(coverage)
        if qid in certs:
            assert q["certified"] and "rejected" not in q
            assert q == certs[qid] and p["accepted"] == qid
            public = {k: v for k, v in q.items() if k != "certification"}
            assert public == (extras if q["extra"] else primary)[qid]
            assert p["retained"] == (None if q["extra"] else qid)
            outside.update(coverage)
        else:
            assert not q["certified"] and q["kind"] == "collection"
            assert q["rejected"] == "family collection quota"
            assert p["accepted"] is None and p["retained"] is None
    assert certs.keys() <= passed_ids
    assert passed_ids - certs.keys() == set(membership["quota_rejects"])
    for f in FAMILIES:
        for panel in (primary, certs):
            group = [q for q in panel.values() if family(q["conv"]) == f]
            assert 5 * sum(q["kind"] == "collection" for q in group) <= 3 * len(group)
    # Structural integrity only. Do not review the sampled items or import reviewer labels.
    ids = random.Random(REVIEW_SEED).sample(sorted(primary), min(len(primary), 40))
    assert membership["review_ids"] == ids and membership["review_seed"] == REVIEW_SEED
    for i, r in zip(ids, rows(OUT / "review_packet.jsonl"), strict=True):
        q = primary[i]
        assert (
            r["qid"] == i
            and r["question"] == q["question"]
            and r["reference"] == q["answer"]
        )
        assert set(r) == {
            "qid",
            "question",
            "reference",
            "required_facts",
            "core_threads",
        }
        assert r["required_facts"] == [
            {"claim": f["claim"], "turn_id": f["id"]} for f in q["required"]
        ]
        assert r["core_threads"] == [
            {"doc_id": d, "text": envs[q["conv"]].show(d)} for d in q["pair"]
        ]
    return {
        "pairs": len(found),
        "all_gates_before_quota": len(passed_ids),
        "prequota_outside_slots": dict(prequota),
        "certified": len(certs),
        "retained": len(primary),
        "extras": len(extras),
        "review": len(ids),
        "outside_slots": dict(outside),
    }


def verify_grades(envs, book):
    qs = keyed(OUT / "questions.jsonl") | keyed(OUT / "extras.jsonl")
    answers = keyed(OUT / "answers.jsonl", "key")
    scores = keyed(OUT / "scores.jsonl", "key")
    local = load_log(Q_CALLS)
    responses = load_log(Q_REPLIES)
    assert local.keys() == responses.keys() and scores.keys() == answers.keys()
    t0 = read(OUT / "evaluation_pins.json")["time"]
    assert t0 >= read(OUT / "membership.json")["time"]
    assert all(
        c["time"] >= t0
        for c in list(local.values()) + list(book.calls.values())
        if c.get("phase") in EVAL or "key" in c
    )
    conditions = defaultdict(list)
    for key, a in answers.items():
        q = qs[a["qid"]]
        env = envs[q["conv"]]
        conditions[a["qid"]].append((a["mode"], a["seed"]))
        if a["model"] == READER:
            c, r = local[a["call"]], responses[a["call"]]
            assert c["key"] == r["key"] == key and r["status"] == 200
            mode = a["mode"]
            body, n = request(q, env.turns, mode, a["seed"])
            assert c["body"] == body and n == a["prompt_tokens"] <= 3328
            response = json.loads(r["reply"])
            (choice,) = response["choices"]
            assert (choice["message"]["content"] or "") == a["answer"]
            assert response["usage"]["prompt_tokens"] == n
        else:
            messages = paid(book, a["call"], a["model"])
            assert book.replies[a["call"]]["content"][0]["text"] == a["answer"]
            if a["mode"] == "sonnet":
                assert a["model"] == STRONG and messages == exact_messages(env, q)
            else:
                assert a["model"] == OPUS and a["mode"] == "opus_floor"
                assert messages == [
                    {"role": "system", "content": FLOOR_SYSTEM},
                    {"role": "user", "content": FLOOR + "\n\n" + q["question"]},
                ]
    required = [
        ("floor", 101),
        *(("gold", seed) for seed in SEEDS),
        ("sonnet", None),
        ("opus_floor", None),
    ]
    assert all(v == required for v in conditions.values())
    plan = read(OUT / "evaluation_plan.json")
    assert set(conditions) == set(plan["primary"] + plan["extras"])
    seen = set()
    for g in rows(OUT / "grades.jsonl"):
        keys = g["keys"]
        assert 1 <= len(keys) <= 8 and not seen.intersection(keys)
        seen.update(keys)
        raw = paid(book, g["call"], OPUS)[1]["content"]
        prefix = RUBRIC.format(count=len(keys)) + "\n"
        assert raw.startswith(prefix)
        triples = json.loads(raw[len(prefix) :])
        assert len(triples) == len(keys)
        grades = _parse_opus_verdicts(
            book.replies[g["call"]]["content"][0]["text"], len(keys)
        )
        assert grades == g["verdicts"]
        for i, k in enumerate(keys):
            a, s = answers[k], scores[k]
            q = qs[a["qid"]]
            assert triples[i] == {
                "Question": q["question"],
                "Reference Answer": q["answer"],
                "Candidate Answer": a["answer"],
            }
            assert (s["judge_call"], s["index"], s["grade"]) == (
                g["call"],
                i,
                grades[i],
            )
    assert seen == scores.keys()
    return {
        "grades": len(seen),
        "local_attempts": len(local),
        "eval_items": len(conditions),
    }


def audit(preflight=False, check_original=True):
    assert (OUT / "membership.json").is_file()
    if not preflight:
        assert (OUT / "done.json").is_file()
    if (OUT / "before_fallback.json").is_file():
        book = GateLedger(False)
        gate_pins(False)
    elif (OUT / "before_overflow.json").is_file():
        book = ExtractionLedger(False)
        transport_pins(False)
    else:
        book = Ledger(False)
    envs = environments()
    membership = read(OUT / "membership.json")
    for name, h in membership["sha256"].items():
        assert sha(OUT / name) == h, name
    build(book, envs, workers=4)
    result = verify_population(envs, book, membership)
    if not preflight:
        evaluate(book, envs)
        result.update(verify_grades(envs, book))
    phases, bad = ledger_metrics(book, membership, preflight)
    result.update(
        membership_sha256=sha(OUT / "membership.json"),
        phases=phases,
        unusable_transport=bad,
        originals=originals() if check_original else {},
        models={
            "writer": WRITER,
            "oracle": ORACLE,
            "second": SECOND,
            "reader": READER,
            "control": STRONG,
            "judge": OPUS,
        },
    )
    record("preflight.json" if preflight else "audit.json", result)
    print(
        "Offline replay verified",
        result["pairs"],
        "pairs,",
        result["retained"],
        "retained,",
        result["review"],
        "packet rows,",
        result.get("grades", 0),
        "grades",
    )
    book.handle.close()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-only", action="store_true")
    audit(p.parse_args().build_only)
