"""Offline replay from frozen dev membership, never re-fetch or invoke any model."""

import json
from collections import defaultdict

from ram.client import parse_json
from scripts.xbench_x5_complement import X5
from xbench_l.dev_common import body, deny, digest, key, lines, norm
from xbench_l.dev_prepare import BATCH, sources
from xbench_l.dev_sources import D, P, read, write
from xbench_l.dev_validate import INDEPENDENCE, RUBRIC, prefix, units_by_doc
from xbench_l.prepare import render


def rebuild():
    raw = {
        t["doc_id"]: t
        for fam in ("SE", "DC")
        for _, _, group in sources(fam)
        for t in group
    }
    blocked, hashes = deny()
    never = {r["url"] for r in lines(P / "never_test.jsonl")}
    mapped = {r["doc_id"]: r for r in lines(P / "DO_NOT_RELEASE_authors.jsonl")}
    docs = set()
    for env in lines(D / "corpus.jsonl"):
        selected = [raw[d["doc_id"]] for d in env["meta"]["docs"]]
        row, users = render(env["env_id"], selected)
        assert row["corpus"] == env["corpus"]
        assert all(digest(norm(body(u))) not in hashes for u in row["corpus"])
        for d, t in zip(row["meta"]["docs"], selected, strict=True):
            assert key(d["url"]) in never and key(d["url"]) not in blocked
            assert d["doc_id"] not in docs
            docs.add(d["doc_id"])
            del d["proxy"]
            for p, m in zip(t["posts"], mapped[d["doc_id"]]["posts"], strict=True):
                assert all(
                    p[k] == m[k]
                    for k in ("user_id", "display", "handle", "date", "url")
                )
                assert users[str(p["user_id"])] == m["alias"]
        assert row["meta"]["docs"] == env["meta"]["docs"]
        assert row["meta"]["tokens"] == env["meta"]["tokens"]
    assert len(docs) == len(mapped)
    return len(docs)


def native_hash(task, cap, effort, prefix_text="", model="claude-opus-5"):
    blocks = []
    if prefix_text:
        blocks.append(
            dict(type="text", text=prefix_text, cache_control=dict(type="ephemeral"))
        )
    blocks.append(dict(type="text", text=task))
    obj = dict(
        model=model,
        max_tokens=cap,
        messages=[dict(role="user", content=blocks)],
        thinking=dict(type="adaptive"),
        output_config=dict(effort=effort),
    )
    return digest(json.dumps(obj))


def replay():
    calls = {r["id"]: r for r in lines(D / "calls.jsonl")}
    verified = defaultdict(list)
    for r in lines(D / "responses.jsonl"):
        if r["valid"]:
            c = calls[r["id"]]
            verified[c["job"], c["sha256"]].append(r["content"][0]["text"])
    by_env = {e["env_id"]: units_by_doc(e) for e in lines(D / "corpus.jsonl")}
    questions = {q["qid"]: q for q in lines(D / "bench.jsonl")}
    coverage = 0
    for qid, q in questions.items():
        by = by_env[q["conv"]]
        c = q["certification"]
        docs = [d for d in by if d not in q["docs"]]
        sha = native_hash(X5, 3000, "high", prefix(q, by, docs))
        assert any(
            isinstance(obj, dict) and str(obj.get("verdict")).upper() == "OK"
            for t in verified[qid + "/x5", sha]
            for obj in [parse_json(t)]
        )
        for n, ds in enumerate(c["independence"]["parts"]):
            sha = native_hash(INDEPENDENCE, 6500, "high", prefix(q, by, ds))
            expected = [[d, *c["independence"]["checks"][d]] for d in ds]
            assert any(
                isinstance(obj, dict) and obj.get("checks") == expected
                for attempt in range(2)
                for t in verified[qid + f"/ind{n}/{attempt}", sha]
                for obj in [parse_json(t)]
            )
            coverage += len(ds)
    scored = 0
    for f in BATCH.glob("*/grades.jsonl"):
        for g in lines(f):
            payload = []
            for k in g["keys"]:
                ans = read(f.parent / "answers" / (k + ".json"))
                q = questions[ans["qid"]]
                payload.append(
                    {
                        "Question": q["question"],
                        "Reference Answer": q["answer"],
                        "Candidate Answer": ans["reply"]["choices"][0]["message"][
                            "content"
                        ]
                        or "",
                    }
                )
            prompt = (
                RUBRIC.read_text().format(count=len(payload))
                + "\n"
                + json.dumps(payload, ensure_ascii=False)
            )
            sha = native_hash(prompt, 4000, "low", model="claude-opus-5-5")
            assert verified[g["job"], sha]
            scored += len(payload)
    assert scored == len(questions) * 4
    return dict(questions=len(questions), outside_thread_checks=coverage, scored=scored)


if __name__ == "__main__":
    metrics = replay()
    print(metrics, flush=True)
    metrics["rebuilt_threads"] = rebuild()
    write(D / "replay_audit.json", metrics)
    print(metrics)
