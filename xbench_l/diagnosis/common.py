"""Read frozen source files. All new data stays in the private diagnosis directory."""

import hashlib
import json
import os
from pathlib import Path

from memos_infinite.eval_instrument import _parse_opus_verdicts, verified

DEV = Path("data/xbench_l_dev")
OUT = DEV / "diagnosis"
HN = Path("data/xbench/cross_thread_bench_v3_test.jsonl")
HN_DIR = Path("outputs/xbench_v2_1/stage0")
INST = Path("experiments/instruments/xbench_v2_1")
CONTRACT = json.loads((INST / "contract.json").read_text())
SYSTEM = (
    verified(INST / "reader_prompt.txt", CONTRACT["reader"]["prompt_sha256"])
    .read_text()
    .rstrip()
)
RUBRIC = verified(
    INST / "judge_rubric.txt", CONTRACT["judge"]["rubric_sha256"]
).read_text()
STRONG = "claude-sonnet-5-5"
OPUS = CONTRACT["judge"]["model"]
SEEDS = (101, 202, 303)
assert OPUS == "claude-opus-5-5" and STRONG != OPUS
if not __debug__:
    raise RuntimeError("Replay requires Python assertions. Disable optimized mode.")
os.umask(0o077)


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def keyed(path, field="qid"):
    result = {}
    for r in rows(path):
        assert r[field] not in result, (path, r[field])
        result[r[field]] = r
    return result


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save(name, obj, *, jsonl=False):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    if jsonl:
        data = "".join(encode(x) + "\n" for x in obj)
    else:
        data = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() == data:
            return
        assert name not in {
            "reviews.jsonl",
            "prelabels.jsonl",
            "legacy_reviews.jsonl",
        }, name
    tmp.write_text(data)
    tmp.replace(path)


def grade_prompt(questions, keys, answers):
    triples = [
        {
            "Question": questions[k]["question"],
            "Reference Answer": questions[k]["answer"],
            "Candidate Answer": a,
        }
        for k, a in zip(keys, answers, strict=True)
    ]
    return RUBRIC.format(count=len(triples)) + "\n" + encode(triples)


def dev_data(audit=True):
    """Rebuild exact reader messages in *corpus* order and verify saved grades."""
    qs = keyed(DEV / "questions.jsonl")
    calls = keyed(DEV / "local_calls.jsonl", "key")
    replies = keyed(DEV / "local_responses.jsonl", "key")
    scores = keyed(DEV / "scores.jsonl", "key")
    assert (
        len(qs) == 217
        and len(calls) == 868
        and calls.keys() == replies.keys() == scores.keys()
    )
    turns = {
        r["env_id"]: {u["turn_id"]: u["text"] for u in r["corpus"]}
        for r in rows(DEV / "corpus.jsonl")
    }
    assert len(turns) == 60
    answers = {}
    messages = {}
    for qid, q in qs.items():
        ids = set(q["support_turns"])
        ts = turns[q["conv"]]
        assert len(ids) == len(q["support_turns"]) and ids <= ts.keys()
        assert {i.split(":")[0] for i in ids} == set(q["docs"]) and len(q["docs"]) == 2
        evidence = "\n".join(f"[{i}] {s}" for i, s in ts.items() if i in ids)
        prompt = f"Question: {q['question']}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
        expected = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        answers[qid] = []
        for seed in SEEDS:
            k = f"{qid}_gold_{seed}"
            body = calls[k]["body"]
            sc = scores[k]
            assert body == {
                "model": CONTRACT["reader"]["model"],
                "temperature": 0.1,
                "top_p": 0.95,
                "seed": seed,
                "max_tokens": 768,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": expected,
            }
            assert (sc["qid"], sc["mode"], sc["seed"]) == (qid, "gold", seed)
            assert replies[k]["status"] == 200
            r = json.loads(replies[k]["reply"])
            (choice,) = r["choices"]
            assert (
                r["model"] == body["model"] and choice["finish_reason"] == sc["finish"]
            )
            assert r["usage"]["prompt_tokens"] == sc["prompt_tokens"]
            answers[qid].append(
                {
                    "seed": seed,
                    "text": choice["message"]["content"] or "",
                    "grade": sc["grade"],
                    "finish": sc["finish"],
                    "prompt_tokens": sc["prompt_tokens"],
                    "output_tokens": r["usage"]["completion_tokens"],
                }
            )
            if seed == 101:
                messages[qid] = body["messages"]
    if audit:
        audit_qwen_grades(qs, replies, scores)
    assert sum(a["grade"] for aa in answers.values() for a in aa) == 457
    return qs, messages, answers


def audit_qwen_grades(qs, replies, scores):
    """Join all 868 verdicts, including floor items present in mixed blind batches."""
    calls = {r["id"]: r for r in rows(DEV / "calls.jsonl") if r["tag"] == "blind:grade"}
    by_job = {}
    for r in rows(DEV / "responses.jsonl"):
        if r["id"] in calls and r["valid"]:
            c = calls[r["id"]]
            assert r["model"] == c["model"] == OPUS
            by_job[c["job"]] = c, r
    seen = set()
    for f in sorted((DEV / "private/batches").glob("*/grades.jsonl")):
        for g in rows(f):
            c, r = by_job[g["job"]]
            keys = g["keys"]
            ids = [scores[k]["qid"] for k in keys]
            aa = [
                json.loads(replies[k]["reply"])["choices"][0]["message"]["content"]
                or ""
                for k in keys
            ]
            assert (
                sha(json.dumps(native(OPUS, 4000, "low", grade_prompt(qs, ids, aa))))
                == c["sha256"]
            )
            vs = _parse_opus_verdicts(r["content"][0]["text"], len(keys))
            assert g["verdicts"] == vs == [scores[k]["grade"] for k in keys]
            assert not seen.intersection(keys)
            seen.update(keys)
    assert seen == scores.keys()


def native(model, cap, effort, prompt):
    """The native single-block CLI request convention in xbench_l/dev_replay.py."""
    return {
        "model": model,
        "max_tokens": cap,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
    }
