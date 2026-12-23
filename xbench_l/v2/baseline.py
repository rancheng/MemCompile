"""Reconstruct matched v1 development evidence, grades, dispositions and charged attempts."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from memos_infinite.eval_instrument import _parse_opus_verdicts
from xbench_l.diagnosis.common import (
    OPUS,
    STRONG,
    dev_data,
    encode,
    grade_prompt,
    keyed,
    native,
    rows,
)
from xbench_l.v2.common import DEV, digest, read, request, sha
from xbench_l.v2.ledger import charge

PRIOR = DEV / "diagnosis"


def manifests():
    for p in (DEV / "checksums.sha256", PRIOR / "manifest.sha256"):
        for line in p.read_text().splitlines():
            h, name = line.split(maxsplit=1)
            assert sha(Path(name)) == h, name


def controls(questions, messages):
    """Check the original strong reader and batch indices against delivered text and judge arrays."""
    records = keyed(PRIOR / "strong_grades.jsonl")
    calls = keyed(PRIOR / "control_calls.jsonl", "id")
    replies = keyed(PRIOR / "control_replies.jsonl", "id")
    assert records.keys() == questions.keys() and calls.keys() == replies.keys()
    for c in calls.values():
        assert digest(encode(c["request"])) == c["sha256"]
    for qid, r in records.items():
        c = calls[r["call_id"]]
        a = replies[r["call_id"]]["response"]
        assert c["keys"] == [qid] and c["request"] == {
            "model": STRONG,
            "max_tokens": 4096,
            "output_config": {"effort": "medium"},
            "messages": messages[qid],
        }
        assert a["model"] == STRONG and a["content"][0]["text"] == r["answer"]
    seen = set()
    for idx in sorted({r["judge_call"] for r in records.values()}):
        c = calls[idx]
        ids = c["keys"]
        assert len(ids) <= 8 and not seen.intersection(ids)
        seen.update(ids)
        prompt = grade_prompt(questions, ids, [records[k]["answer"] for k in ids])
        assert c["request"] == native(OPUS, 4000, "low", prompt)
        reply = replies[idx]["response"]
        assert reply["model"] == OPUS and not reply["error"]
        verdicts = _parse_opus_verdicts(reply["content"][0]["text"], len(ids))
        for j, (qid, v) in enumerate(zip(ids, verdicts, strict=True)):
            r = records[qid]
            assert (r["judge_call"], r["judge_index"], r["grade"]) == (idx, j, v)
    assert seen == questions.keys()
    return records


def plan_order(q):
    return tuple(map(int, q["qid"].rsplit("-p", 1)[1].split("-")))


def historical(envs):
    manifests()
    qs, messages, _ = dev_data()
    strong = controls(qs, messages)
    calls = keyed(DEV / "local_calls.jsonl", "key")
    sc = keyed(DEV / "scores.jsonl", "key")
    feats = keyed(PRIOR / "dev_features.jsonl")
    paid = keyed(DEV / "calls.jsonl", "id")
    replies = keyed(DEV / "responses.jsonl", "id")
    assert paid.keys() == replies.keys()
    charges = Counter()
    usd = Counter()
    for num, c in paid.items():
        m = re.search(r"DEV(?:DC|SE)\d\d", c["job"])
        if m and m[0] in envs:
            charges[m[0]] += charge(replies[num])
            usd[m[0]] += replies[num].get("cost_usd") or 0
    reported = read(DEV / "measurements.json")["charges"]
    for env in envs:
        assert charges[env] == reported[env]
    group = defaultdict(list)
    for q in qs.values():
        if q["conv"] in envs:
            group[q["conv"]].append(q)
    rejects = [q for q in rows(DEV / "rejects.jsonl") if q["conv"] in envs]
    attempts = [r for r in rows(DEV / "pairs.jsonl") if r["conv"] in envs]
    assert len(attempts) == 180
    subjects = []
    per_env = {}
    for env, e in envs.items():
        seen = set()
        hosts = [r for r in attempts if r["conv"] == env]
        assert sorted((r["plan_index"], r["pair"]) for r in hosts) == e.pairs
        rejected = Counter(r["rejected"] for r in rejects if r["conv"] == env)
        n = len(group[env])
        lost = sum(v for k, v in rejected.items() if k.startswith("independence "))
        unusable = rejected["independence UNUSABLE"]
        before = sum(r["n_pre_x5"] for r in hosts)
        assert before == n + lost + sum(
            v for k, v in rejected.items() if k.startswith("X5 ")
        )
        per_env[env] = {
            "build": charges[env],
            "usd": usd[env],
            "offered": sum(r["n_candidates"] for r in hosts),
            "pre_x5": before,
            "screen": n + lost,
            "unusable": unusable,
            "conflicts": lost - unusable,
        }
        for q in sorted(group[env], key=plan_order):
            k = q["qid"]
            pair = tuple(q["pair"])
            assert (plan_order(q)[0], q["pair"]) in e.pairs
            first = pair not in seen
            assert (not q["extra"]) == (first and len(seen) < 3)
            seen.add(pair)
            results = []
            for mode, seed in (
                ("floor", 101),
                ("gold", 101),
                ("gold", 202),
                ("gold", 303),
            ):
                name = f"{k}_{mode}_{seed}"
                b, size = request(q, e.turns, mode, seed)
                assert calls[name]["body"] == b and sc[name]["prompt_tokens"] == size
                results.append(sc[name]["grade"])
            a = feats[k]
            assert a["prompt"] == size and a["ids"] == [
                tid for tid in e.turns if tid in q["support_turns"]
            ]
            subjects.append(
                {
                    "qid": k,
                    "env": env,
                    "kind": q["kind"],
                    "pair": list(pair),
                    "first": first,
                    "primary": not q["extra"],
                    "floor": results[0],
                    "gold": results[1:],
                    "sonnet": strong[k]["grade"],
                    "prompt": size,
                    "support": len(q["support_turns"]),
                    "n_core": a["n_core"],
                    "n_facts": a["n_facts"],
                    "material": a["material"],
                    "question_tokens": a["question_tokens"],
                    "reference_tokens": a["reference_tokens"],
                }
            )
    return subjects, per_env


if __name__ == "__main__":
    from xbench_l.v2.common import environments

    q, h = historical(environments())
    print(
        len(q),
        "matched questions,",
        sum(sum(s["gold"]) for s in q),
        "gold correct,",
        sum(e["build"] for e in h.values()),
        "development build charges",
    )
