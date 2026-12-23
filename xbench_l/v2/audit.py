"""Offline replay of every proposal, gate, membership decision, reader request and grade."""

import ast
import random
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations

from xbench_l.diagnosis.common import OPUS, SEEDS, STRONG, encode, keyed, rows
from xbench_l.v2.baseline import manifests
from xbench_l.v2.build import build
from xbench_l.v2.common import (
    CODE,
    ORACLE,
    OUT,
    READER,
    WRITER,
    digest,
    environments,
    read,
    record,
    request,
    sha,
)
from xbench_l.v2.evaluate import Q_CALLS, Q_REPLIES, evaluate
from xbench_l.v2.ledger import (
    BUILD_LIMIT,
    LIMIT,
    Ledger,
    charge,
    load_request,
    usage,
    validate,
)


def certified(e, q, book):
    pair = q["pair"]
    assert set(pair) <= set(e.cores) and len(pair) == len(set(pair)) == 2
    facts = q["required"]
    ts = set(q["support_turns"])
    assert q["answer"] == "\n".join(f["claim"] for f in facts) and 2 <= len(facts) <= 4
    assert {f["id"].split(":")[0] for f in facts} == set(pair)
    assert {f["id"] for f in facts}.union(q["context"]) == ts
    assert [i for i in e.turns if i in ts] == q["support_turns"]
    for f in facts:
        assert e.turns[f["id"]][f["start"] : f["end"]] == f["span"]
    body, n = request(q, e.turns)
    assert digest(encode(body["messages"])) == q["message_sha256"]
    assert n == q["prompt_tokens"] <= 3328
    cert = q["certification"]
    check = cert["verify"]
    message = load_request(book.calls[check["call"]]["sha256"])
    assert message["model"] == ORACLE != WRITER
    prompt = message["messages"][0]["content"][0]["text"]
    for m in body["messages"]:
        assert m["content"] in prompt
    assert not check["value"]["failures"] and len(check["value"]["facts"]) == len(facts)
    assert [r["doc"] for r in cert["x2"]] == pair
    probes = [*cert["x2"], cert["joint"], cert["x3"]]
    assert [p["pass"] for p in probes] == [False, False, True, False]
    for probe in probes:
        assert book.replies[probe["answer"]["call"]]["model"] == ORACLE
        assert book.replies[probe["grade"]["call"]]["model"] == OPUS
    assert cert["x4"]["value"]["verdict"] == cert["x5"]["value"]["verdict"] == "OK"
    docs = set(e.by) - set(pair)
    assert cert["x5"]["docs"] == [d for d in e.by if d in docs]
    ind = cert["independence"]
    assert {d for group in ind["parts"] for d in group} == docs == ind["checks"].keys()
    assert sum(map(len, ind["parts"])) == len(docs)
    assert all(len(p) <= 16 and e.weight(p) <= 40000 for p in ind["parts"])
    assert ind["verdict"] == "NO"
    assert all(not a["warnings"] for a in ind["attempts"])
    for d, (v, tid) in ind["checks"].items():
        assert v == "NO" and tid in {u["turn_id"] for u in e.by[d]}
    return len(docs)


def ledger_metrics(book, lock):
    assert book.spent <= LIMIT and book.calls.keys() == book.replies.keys() == book.used
    assert book.spent == sum(map(charge, book.replies.values()))
    met = defaultdict(Counter)
    bad = defaultdict(list)
    seen = set()
    boundary = datetime.fromisoformat(lock["time"])
    for i, c in book.calls.items():
        r = book.replies[i]
        phase = c["phase"]
        start = datetime.fromisoformat(c["time"])
        end = datetime.fromisoformat(r["time"])
        assert start <= end
        if phase in ("blind", "sonnet"):
            assert start >= boundary
        else:
            assert end <= boundary
        assert c["model"] == (
            {
                "extract": WRITER,
                "write": WRITER,
                "blind": OPUS,
                "gate_judge": OPUS,
                "sonnet": STRONG,
            }.get(phase, ORACLE)
        )
        h = c["sha256"]
        if h not in seen:
            body = load_request(h)
            assert (
                body["model"] == c["model"] and len(encode(body).encode()) == c["bytes"]
            )
            seen.add(h)
        issue = validate(r, c["model"], c["expected_input"])
        if issue:
            bad[issue].append(i)
        assert not any(((r.get("usage") or {}).get("server_tool_use") or {}).values())
        values = {
            "attempts": 1,
            "charged": charge(r),
            "unusable_transport": int(bool(issue)),
            "cost_usd": r.get("cost_usd") or 0,
            "seconds": r["seconds"],
            "input_with_cache": usage(r),
            "output": (r.get("usage") or {}).get("output_tokens") or 0,
            "missing_cost": int(r.get("cost_usd") is None),
        }
        for tag in (
            phase,
            "all",
            "evaluation" if phase in ("blind", "sonnet") else "build",
        ):
            met[tag].update(values)
    assert met["build"]["charged"] <= BUILD_LIMIT
    assert len(list((OUT / "requests").glob("*.json.gz"))) == len(seen)
    return dict(met), dict(bad)


def correction(book):
    """Verify that the writer checkpoint correction kept the attempt history and prompts."""
    archive = OUT / "pre_parser"
    if not archive.exists():
        return None
    old = read(archive / "archive.json")
    n = old["attempts"]
    for name, key in (
        ("calls", "call_log_sha256"),
        ("responses", "response_log_sha256"),
    ):
        with (OUT / (name + ".jsonl")).open() as f:
            assert digest("".join(next(f) for _ in range(n))) == old[key]
    assert all(book.calls[i]["phase"] in ("extract", "write") for i in range(1, n + 1))
    assert sum(charge(book.replies[i]) for i in range(1, n + 1)) == old["charges"]
    pins = read(archive / "build_pins.json")["hashes"]

    def constants(text):
        return {
            stmt.targets[0].id: stmt.value.value
            for stmt in ast.parse(text).body
            if isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        }

    for p, source in old["source_snapshot"].items():
        assert digest(source) == pins[p]
        assert constants(source) == constants((CODE / p.split("/")[-1]).read_text())
    corrections = [read(p) for p in (OUT / "envelopes").glob("*.json")]
    old_attempts = [i for row in corrections for i in row["obsolete_attempts"]]
    for row in corrections:
        job = row["job"]
        assert (
            row["accepted"]
            == read(OUT / "written" / (job.split("/")[0] + ".json"))["write"]
        )
        assert all(
            row["accepted"] < i <= n and book.calls[i]["job"] == job
            for i in row["obsolete_attempts"]
        )
    return {
        "before_calls": n,
        "before_charged": old["charges"],
        "initial_checkpoints": len(list((archive / "written").glob("*.json"))),
        "superseded": sorted(old_attempts),
        "affected_jobs": len(corrections),
    }


def audit():
    manifests()
    book = Ledger(False)
    envs = environments()
    admitted = build(book, envs, workers=4)
    lock = read(OUT / "membership.json")
    assert lock["ids"] == [q["qid"] for q in admitted]
    assert lock["review_ids"] == random.Random(20261217).sample(
        sorted(lock["ids"]), min(len(admitted), 30)
    )
    found = {(p["conv"], tuple(p["pair"])) for p in rows(OUT / "pairs.jsonl")}
    assert found == {
        (e.env, pair)
        for e in envs.values()
        for pair in combinations(sorted(e.cores), 2)
    }
    outside = sum(
        certified(envs[q["conv"]], q, book) for q in rows(OUT / "bench.jsonl")
    )
    scores = evaluate(book, envs)
    local = keyed(Q_CALLS, "id")
    local_r = keyed(Q_REPLIES, "id")
    assert local.keys() == local_r.keys() and all(
        c["time"] >= lock["time"] for c in local.values()
    )
    for s in scores:
        assert s["grade"] in (0, 1)
        assert s["model"] != OPUS == book.replies[s["judge_call"]]["model"]
        if s["model"] == READER:
            assert s["seed"] in SEEDS and s["completion_tokens"] <= 768
        else:
            assert s["model"] == STRONG and s["seed"] is None
    evaluation_start = read(OUT / "evaluation_pins.json")["time"]
    assert evaluation_start >= lock["time"]
    assert all(c["time"] >= evaluation_start for c in local.values())
    assert all(
        c["time"] >= evaluation_start
        for c in book.calls.values()
        if c["phase"] in ("sonnet", "blind")
    )
    phases, bad = ledger_metrics(book, lock)
    result = {
        "pairs": len(found),
        "questions": len(admitted),
        "certified_outside_checks": outside,
        "review": len(lock["review_ids"]),
        "scores": len(scores),
        "membership_sha256": sha(OUT / "membership.json"),
        "local_attempts": len(local),
        "phases": phases,
        "unusable_transport": bad,
        "roles": {
            "writer": WRITER,
            "verifier_oracle": ORACLE,
            "reader": READER,
            "control": STRONG,
            "blind": OPUS,
        },
    }
    result["parser_correction"] = correction(book)
    record("audit.json", result)
    print(
        "Verified development-only replay",
        len(found),
        "pairs,",
        len(admitted),
        "certifications,",
        len(scores),
        "grades",
    )


if __name__ == "__main__":
    audit()
