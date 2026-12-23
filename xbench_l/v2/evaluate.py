"""Replay or execute the locked cohort. No result flows back to certification."""

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from memos_infinite.eval_instrument import _parse_opus_verdicts
from xbench_l.diagnosis.common import (
    OPUS,
    SEEDS,
    STRONG,
    encode,
    grade_prompt,
    keyed,
    native,
)
from xbench_l.diagnosis.control import EFFORT, READER_CAP
from xbench_l.v2 import build
from xbench_l.v2.common import (
    CODE,
    OUT,
    READER,
    URL,
    append,
    digest,
    environments,
    pin,
    read,
    record,
    request,
    sha,
)
from xbench_l.v2.ledger import Halt, Ledger, load_log

Q_TASKS = (("floor", 101), *(("gold", seed) for seed in SEEDS))
Q_CALLS = OUT / "local_calls.jsonl"
Q_REPLIES = OUT / "local_responses.jsonl"
SHUFFLE = 20261214


def pinned(execute):
    build.pins(execute)
    membership = read(OUT / "membership.json")
    for name, h in membership["sha256"].items():
        assert sha(OUT / name) == h, name
    qs = keyed(OUT / "questions.jsonl")
    assert list(qs) == membership["ids"] and membership["pairs"] == 180
    assert membership["split"] == "development" and all(
        q["split"] == "development" and q["prompt_tokens"] <= 3328 for q in qs.values()
    )
    pin("evaluation", [CODE / "evaluate.py", OUT / "membership.json"], execute)
    return qs


class Local:
    """Log every local attempt. A delivered answer or length stop is final."""

    def __init__(self, book):
        self.book = book
        self.lock = threading.Lock()
        self.calls = load_log(Q_CALLS)
        self.responses = load_log(Q_REPLIES)
        assert self.calls.keys() == set(range(1, len(self.calls) + 1))
        if self.responses.keys() != self.calls.keys():
            raise Halt("Inspect unmatched local call before proceeding")
        self.by_key = {}
        for num, c in self.calls.items():
            self.by_key.setdefault(c["key"], []).append(num)
        self.used = set()

    def send(self, key, body, i):
        with self.lock:
            if (
                not self.book.execute
                or self.book.stop.is_set()
                or (OUT / "PAUSE").exists()
                or not (OUT / "membership.json").exists()
            ):
                raise Halt(f"Local pause or missing cache for {key}")
            num = len(self.calls) + 1
            c = {"id": num, "key": key, "attempt": i + 1, "url": URL, "body": body}
            append(Q_CALLS, c)
            self.calls[num] = c
            self.by_key.setdefault(key, []).append(num)
        start = time.monotonic()
        try:
            r = requests.post(URL, json=body, timeout=300, allow_redirects=False)
            reply = {"status": r.status_code, "reply": r.text}
        except requests.RequestException as ex:
            reply = {"status": None, "error": str(ex)[:300]}
        reply.update(id=num, key=key, seconds=round(time.monotonic() - start, 3))
        with self.lock:
            append(Q_REPLIES, reply)
            self.responses[num] = reply
            if num % 50 == 0:
                print("Local requests", num, flush=True)
        return num

    def answer(self, q, turns, mode, seed):
        key = f"{q['qid']}_{mode}_{seed}"
        body, n = request(q, turns, mode, seed)
        assert n <= 3328
        if mode == "gold":
            assert (
                n == q["prompt_tokens"]
                and digest(encode(body["messages"])) == q["message_sha256"]
            )
        with self.lock:
            past = self.by_key.get(key, []).copy()
        for i in range(max(4, len(past) + 1)):
            if i < len(past):
                num = past[i]
                c = self.calls[num]
                assert (c["body"], c["attempt"], c["url"]) == (body, i + 1, URL)
            else:
                if i and self.book.execute:
                    self.book.stop.wait(min(5 * i, 15))
                num = self.send(key, body, i)
            with self.lock:
                self.used.add(num)
            r = self.responses[num]
            assert r["key"] == key
            if r["status"] in (None, 408, 429, 500, 502, 503, 504):
                continue
            assert r["status"] == 200
            resp = json.loads(r["reply"])
            assert resp["model"] == READER
            (choice,) = resp["choices"]
            msg = choice["message"]
            assert not msg.get("reasoning") and not msg.get("reasoning_content")
            assert choice["finish_reason"] in ("stop", "length")
            assert (
                resp["usage"]["prompt_tokens"] == n
                and resp["usage"]["completion_tokens"] <= 768
            )
            assert len(past) <= i + 1
            obj = {
                "key": key,
                "qid": q["qid"],
                "model": READER,
                "mode": mode,
                "seed": seed,
                "call": num,
                "prompt_tokens": n,
                "completion_tokens": resp["usage"]["completion_tokens"],
                "finish": choice["finish_reason"],
                "answer": msg["content"] or "",
            }
            record("answers/" + key + ".json", obj)
            return obj
        self.book.stop.set()
        raise Halt(f"Local transport failed for {key}")


def strong(q, turns, ledger):
    body, n = request(q, turns)
    assert n == q["prompt_tokens"] <= 3328
    assert digest(encode(body["messages"])) == q["message_sha256"]
    job = q["qid"] + "/sonnet"
    r = ledger.ask(
        job,
        "sonnet",
        {
            "model": STRONG,
            "max_tokens": READER_CAP,
            "output_config": {"effort": EFFORT},
            "messages": body["messages"],
        },
    )
    response = ledger.replies[r["call"]]
    obj = {
        "key": q["qid"] + "_sonnet",
        "qid": q["qid"],
        "model": STRONG,
        "mode": "sonnet",
        "seed": None,
        "call": r["call"],
        "prompt_tokens": n,
        "finish": response["stop_reason"],
        "answer": r["value"],
    }
    record("answers/" + obj["key"] + ".json", obj)
    return obj


def grade(items, qs, ledger):
    keys = [a["key"] for a in items]
    name = digest(encode(keys))
    task = grade_prompt(qs, [a["qid"] for a in items], [a["answer"] for a in items])
    r = ledger.ask(
        "blind/" + name,
        "blind",
        native(OPUS, 4000, "low", task),
        lambda raw: _parse_opus_verdicts(raw, len(items)),
        formats=4,
    )
    batch = {"keys": keys, "call": r["call"], "verdicts": r["value"]}
    record("grades/" + name + ".json", batch)
    return batch


def batches(answers):
    # Match the development runs' separation of the Qwen and strong-reader panels.
    for sonnet in (False, True):
        panel = [a for a in answers if (a["mode"] == "sonnet") == sonnet]
        random.Random(SHUFFLE).shuffle(panel)
        for i in range(0, len(panel), 8):
            yield panel[i : i + 8]


def evaluate(book, envs, local_workers=4, workers=5):
    qs = pinned(book.execute)
    local = Local(book)
    qjobs = [
        (q, envs[q["conv"]].turns, mode, seed)
        for q in qs.values()
        for mode, seed in Q_TASKS
    ]
    with (
        ThreadPoolExecutor(local_workers) as qpool,
        ThreadPoolExecutor(workers) as pool,
    ):
        qiter = qpool.map(lambda j: local.answer(*j), qjobs)
        strong_iter = pool.map(
            lambda q: strong(q, envs[q["conv"]].turns, book), qs.values()
        )
        answers = list(qiter) + list(strong_iter)
        assert len(answers) == len(qs) * 5 == len({a["key"] for a in answers})
        assert local.used == local.calls.keys()
        record("answers.jsonl", answers, lines=True)
        grades = list(pool.map(lambda batch: grade(batch, qs, book), batches(answers)))
    record("grades.jsonl", grades, lines=True)
    index = {}
    for g in grades:
        for j, (key, v) in enumerate(zip(g["keys"], g["verdicts"], strict=True)):
            assert key not in index
            index[key] = {"grade": v, "judge_call": g["call"], "index": j}
    assert index.keys() == {a["key"] for a in answers}
    scores = [
        {**{k: v for k, v in a.items() if k != "answer"}, **index[a["key"]]}
        for a in answers
    ]
    record("scores.jsonl", scores, lines=True)
    record(
        "done.json",
        {
            "n": len(qs),
            "scored": len(scores),
            "charges": book.spent,
            "membership": sha(OUT / "membership.json"),
            "scores": sha(OUT / "scores.jsonl"),
        },
    )
    print(
        "Evaluation complete",
        len(qs),
        "items",
        len(scores),
        "verdicts",
        book.spent,
        "charges",
        flush=True,
    )
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    evaluate(Ledger(args.execute), environments())
