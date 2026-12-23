"""Offline checks on the frozen builder outputs, pair ledger, and final floor."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from xbench_l.fetch import D
from xbench_l.floor import PROMPT
from xbench_l.run import lines


def verify():
    plan = json.loads((D / "pilot.json").read_text())["test"]
    pairs = lines(D / "bench.jsonl.pairs.jsonl")
    done = {j["plan_index"] for j in pairs}
    assert len(pairs) == len(done)
    qs = lines(D / "bench.jsonl")
    exposed = lines(D / "questions.jsonl")
    pre = lines(D / "pre_x5.jsonl")
    rejects = lines(D / "bench.jsonl.rejects.jsonl")
    assert [{k: v for k, v in q.items() if k != "certification"} for q in qs] == exposed
    assert {q["qid"] for q in pre} == {q["qid"] for q in qs + rejects if "x5" in q["certification"]}
    assert all("rejected" in q for q in rejects)
    ids = {u["turn_id"] for r in lines(D / "corpus.jsonl") for u in r["corpus"]}
    assert len({q["qid"] for q in qs + rejects}) == len(qs + rejects)
    proposals = Counter()
    for q in qs + rejects:
        index = int(re.search(r"-p(\d+)-", q["qid"])[1])
        assert index in done and q["pair"] == plan[index]["pair"] and q["conv"] == plan[index]["conv"]
        proposals[index] += 1
        if "rejected" in q:
            continue
        assert set(q["support_turns"]) <= ids
        cert = q["certification"]
        ev = cert["evidence"]
        assert [p["verdict"] for p in ev["x2"]] == [False, False]
        assert ev["x2all"]["verdict"] and ev["x3"]["verdict"] is False
        assert cert["audit"]["verdict"] == cert["x5"]["verdict"] == "OK"
        assert len(cert["x5"]["complement_threads"]) == 4
    assert all(p["n_candidates"] == proposals[p["plan_index"]] for p in pairs)
    floor = lines(D / "floor.jsonl")
    # Grade every observed response, including explicit length stops, once.
    for r in floor:
        finish = r["reply"]["choices"][0]["finish_reason"]
        assert r["status"] == 200 and finish in ("stop", "length")
        if finish == "length":
            assert r["reply"]["usage"]["completion_tokens"] == 768
            print("Truncated Qwen answer", r["qid"])
    assert len(floor) == len(qs)
    for r in lines(D / "floor_calls.jsonl"):
        q = next(q for q in qs if q["qid"] == r["qid"])

        assert r["body"]["messages"] == [dict(role="user", content=PROMPT + "\n\n" + q["question"])]
    results = json.loads((D / "measurements.json").read_text())
    assert results["all"]["funnel"]["certified"] == len(qs)
    attempts = lines(D / "calls.jsonl")
    replies = lines(D / "responses.jsonl")
    assert len(attempts) == len(replies) and {r["id"] for r in replies} == set(
        range(1, len(attempts) + 1)
    )
    assert {r["job"] for r in attempts if isinstance(r["job"], int)} == done
    assert len(qs) == sum(len(g["verdicts"]) for g in lines(D / "grades.jsonl"))
    assert all(type(v) == int and v in (0, 1) for g in lines(D / "grades.jsonl") for v in g["verdicts"])
    for r in replies:
        if r.get("error"):
            continue
        assert r["turns"] == 1 and r["stop"] == "end_turn"
        assert r["model"] == attempts[r["id"] - 1]["model"]
        assert not any(r["usage"].get("server_tool_use", {}).values())
    files = [p for p in sorted(D.glob("*.json*")) if p.is_file()]
    files += sorted(Path("xbench_l").glob("*.py"))
    files += [
        Path(p)
        for p in [
            "scripts/build_cross_thread_bench.py",
            "scripts/xbench_x5_complement.py",
            "scripts/build_v3_pair_plan.py",
            "ram/client.py",
            "ram/judge_pass.py",
        ]
    ]
    (D / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files)
    )
    print(
        len(pairs),
        "completed pairs,",
        sum(proposals.values()),
        "proposals,",
        len(qs),
        "certified and scored",
    )


if __name__ == "__main__":
    verify()
