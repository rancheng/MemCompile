"""Audit input, candidate, verdict, review and call joins before analysis."""

from collections import Counter, defaultdict
from itertools import combinations

from xbench_l.diagnosis.common import (
    DEV,
    OPUS,
    OUT,
    SEEDS,
    STRONG,
    dev_data,
    encode,
    keyed,
    rows,
    save,
    sha,
)
from xbench_l.diagnosis.features import extract, tokens
from xbench_l.diagnosis.historical import legacy_answers, legacy_inputs, legacy_messages
from xbench_l.diagnosis.sheets import facts, legacy_reviews, reviews, summarize


def checksums():
    import hashlib
    from pathlib import Path

    for listing in [DEV / "checksums.sha256", *sorted(OUT.glob("*_lock.sha256"))]:
        for line in listing.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            with Path(name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name


def call_accounting():
    """Attempts, reported turns and errors, including failures and extra turns."""
    strong = keyed(OUT / "strong_grades.jsonl")
    pre = keyed(OUT / "prelabels.jsonl")
    out = {}
    control = []
    for name, ids in (
        ("control", {x[k] for x in strong.values() for k in ("call_id", "judge_call")}),
        ("preclass", {x["call_id"] for x in pre.values()}),
    ):
        calls = keyed(OUT / f"{name}_calls.jsonl", "id")
        replies = keyed(OUT / f"{name}_replies.jsonl", "id")
        assert calls.keys() == replies.keys() == set(range(1, len(calls) + 1))
        attempts = defaultdict(list)
        for i, c in calls.items():
            assert sha(encode(c["request"])) == c["sha256"]
            r = replies[i]["response"]
            model = c["request"]["model"]
            ok = i in ids
            assert not any(r["usage"]["server_tool_use"].values())
            if ok:
                assert r["model"] == model and r["stop_reason"] == "end_turn"
                issue = "extra_turn" if r["turns"] > 1 else "none"
            elif r["error"].startswith("API Error: Connection"):
                assert r["usage"]["output_tokens"] == 0
                issue = "connection"
            else:
                assert name == "preclass"
                issue = "extra_turn_rejected" if r["turns"] > 1 else "malformed"
            attempts[model].append(
                {
                    "id": i,
                    "issue": issue,
                    "accepted": ok,
                    "turns": max(1, r["turns"] or 0),
                    "keys": c["keys"],
                    "reported_cost_usd": r["cost_usd"],
                    "output_tokens": r["usage"]["output_tokens"],
                    "thinking_tokens": r["usage"]["output_tokens_details"][
                        "thinking_tokens"
                    ],
                }
            )
        for model, vv in attempts.items():
            accepted = [v for v in vv if v["accepted"]]
            out[model] = {
                "attempts": len(vv),
                "reported_turns": sum(v["turns"] for v in vv),
                "accepted": len(accepted),
                "cases": sum(len(v["keys"]) for v in accepted),
                "usage_usd": sum(v["reported_cost_usd"] for v in vv),
                "flags": {
                    i: [v["id"] for v in vv if v["issue"] == i]
                    for i in sorted({v["issue"] for v in vv} - {"none"})
                },
                "accepted_output": sum(v["output_tokens"] for v in accepted),
                "accepted_thinking": sum(v["thinking_tokens"] for v in accepted),
            }
        if name == "control":
            control = attempts[STRONG]
    assert out[STRONG]["cases"] == out[OPUS]["cases"] == len(strong) == 217
    assert out["claude-opus-5"]["cases"] == len(pre) == 88
    assert {x["keys"][0] for x in control if x["accepted"]} == strong.keys()
    save("usage.json", out)
    return out


def join(features, qs, messages, answers, old):
    era = "old" if old else "dev"
    strong = {} if old else keyed(OUT / "strong_grades.jsonl")
    pre = {} if old else keyed(OUT / "prelabels.jsonl")
    if old:
        labels = legacy_reviews(answers, final=True)
    else:
        assert strong.keys() == qs.keys()
        labels = reviews(answers, strong, final=True)
        assert labels.keys() == pre.keys()
    assert len(labels) == (21 if old else 88)
    results, audit, repeated = [], [], []
    for f in features:
        k = f["qid"]
        aa = answers[k]
        assert [x["seed"] for x in aa] == list(SEEDS)
        assert all(
            x["finish"] == "stop" and x["prompt_tokens"] == f["prompt"] for x in aa
        )
        grades = [int(a["grade"]) for a in aa]
        info = {
            "qid": k,
            "grades": grades,
            "passes": sum(grades),
            "output": [x["output_tokens"] for x in aa],
            "messages_sha256": sha(encode(messages[k])),
            "candidate_sha256": [sha(x["text"]) for x in aa],
        }
        if old:
            info.update(judge_keys=[x["judge_cache_key"] for x in aa])
        else:
            sonnet = strong[k]
            assert sonnet["message_sha256"] == info["messages_sha256"]
            info.update(
                sonnet=sonnet["grade"],
                visible=tokens(sonnet["answer"]),
                cli_turns=sonnet["cli_turns"],
                call_id=sonnet["call_id"],
                judge_call=sonnet["judge_call"],
                judge_index=sonnet["judge_index"],
            )
        for a, b in combinations(aa, 2):
            if a["text"] == b["text"]:
                repeated.append(
                    {
                        "qid": k,
                        "seeds": [a["seed"], b["seed"]],
                        "grades": [a["grade"], b["grade"]],
                        "same": a["grade"] == b["grade"],
                    }
                )
        code = labels.get(k, {}).get("code", "---" if old else "----")
        assert [int(c == "-") for c in code[:3]] == grades
        if not old:
            assert int(code[3] == "-") == sonnet["grade"]
        info.update(code=code, **summarize(code if not old else code + "-"))
        if k in labels:
            record = f | info | labels[k]
            if old:
                # Keep old forum text and handles in their originals.
                record.update(source="v2.1 Stage 0 V2_ExactOracle_768")
            else:
                auto = pre[k]
                assert [x == "-" for x in auto["code"]] == [x == "-" for x in code]
                info.update(precode=auto["code"])
                record.update(
                    prelabel=auto | summarize(auto["code"]),
                    question=qs[k]["question"],
                    reference=qs[k]["answer"],
                    gold_messages=messages[k],
                    qwen=aa,
                    strong_candidate=sonnet,
                )
            audit.append(record)
        else:
            assert sum(grades) == 3 and (old or sonnet["grade"])
        results.append(info)
    save(f"{era}_outcomes.jsonl", results, jsonl=True)
    save(
        f"{era}_cases.jsonl", sorted(audit, key=lambda v: v["review_index"]), jsonl=True
    )
    save(f"{era}_duplicates.jsonl", repeated, jsonl=True)
    return [f | r for f, r in zip(features, results, strict=True)]


def build():
    checksums()
    facts(final=True)
    usage = call_accounting()
    qs, messages, answers = dev_data()
    features, hosts, docs = extract(
        qs, keyed(DEV / "corpus.jsonl", "env_id"), messages, old=False
    )
    dev = join(features, qs, messages, answers, old=False)
    qs, envs = legacy_inputs()
    messages = legacy_messages(qs, envs)
    features, oh, od = extract(qs, envs, messages, old=True)
    old = join(features, qs, messages, legacy_answers(qs, messages), old=True)
    assert sum(x["passes"] for x in dev) == 457 and sum(x["passes"] for x in old) == 272
    assert sum(x["sonnet"] for x in dev) == 202
    assert Counter(x["passes"] for x in dev) == {3: 132, 2: 19, 1: 23, 0: 43}
    checksums()
    return {
        "dev": dev,
        "old": old,
        "hosts": hosts + oh,
        "docs": docs + od,
        "usage": usage,
    }


def cached(era):
    outcomes = keyed(OUT / f"{era}_outcomes.jsonl")
    return [f | outcomes[f["qid"]] for f in rows(OUT / f"{era}_features.jsonl")]


if __name__ == "__main__":
    data = build()
    print(
        "Verified",
        len(data["dev"]),
        "development and",
        len(data["old"]),
        "historical items",
    )
