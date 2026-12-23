"""Validate locked membership only. No reader output can modify build or review files."""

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
from xbench_l.v2.common import READER, URL, append, digest, read, request
from xbench_l.v2.ledger import Halt, load_log, usage
from xbench_l.v3 import build
from xbench_l.v3.common import environments, pin, record
from xbench_l.v3.ledger import LIMIT, Ledger
from xbench_l.v3.sample import CODE, N_PAIRS, OUT, sha

Q_TASKS = (("floor", 101), *(("gold", seed) for seed in SEEDS))
Q_CALLS = OUT / "local_calls.jsonl"
Q_REPLIES = OUT / "local_responses.jsonl"
SHUFFLE = 20261214
FLOOR_SYSTEM = "You are a helpful assistant."


def pinned(execute):
    build.pins(execute)
    membership = read(OUT / "membership.json")
    for name, h in membership["sha256"].items():
        assert sha(OUT / name) == h, name
    primary = keyed(OUT / "questions.jsonl")
    extras = keyed(OUT / "extras.jsonl")
    assert list(primary) == membership["ids"] and list(extras) == membership["extras"]
    assert not primary.keys() & extras.keys()
    assert membership["pairs"] == N_PAIRS and membership["split"] == "development"
    assert membership["never_use_for_test"] and all(
        q["split"] == "development"
        and q["certified"]
        and q["prompt_tokens"] <= 3328
        and q["extra"] == (qid in extras)
        for qid, q in (primary | extras).items()
    )
    # Include certified extras on a separately identified panel if affordable before reading.
    remaining = LIMIT - read(OUT / "search.json")["build_charges"]
    assert len(primary) <= 120 and remaining >= 4 * len(primary) + 40
    include = remaining >= 4 * (len(primary) + len(extras)) + 40
    qs = primary | extras if include else primary
    plan = {
        "primary": list(primary),
        "extras": list(extras) if include else [],
        "remaining": remaining,
        "seeds": SEEDS,
        "shuffle": SHUFFLE,
        "panels": 3,
    }
    record("evaluation_plan.json", plan)
    extra_pins = []
    if (OUT / "before_overflow.json").is_file():
        from xbench_l.v3.overflow import pins as transport_pins

        transport_pins(False)
        extra_pins = [
            OUT / "transport_pins.json",
            *sorted((OUT / "overflow").glob("*.json")),
        ]
    if (OUT / "before_fallback.json").is_file():
        from xbench_l.v3.gate_transport import pins as gate_pins

        gate_pins(False)
        extra_pins += [
            OUT / "gate_transport_pins.json",
            *sorted((OUT / "fallback").glob("*.json")),
        ]
    pin(
        "evaluation",
        [
            CODE / "evaluate.py",
            OUT / "membership.json",
            OUT / "evaluation_plan.json",
            *extra_pins,
        ],
        execute,
    )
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


def control(q, turns, phase, book):
    assert phase in ("sonnet", "opus_floor")
    gold = phase == "sonnet"
    body, n = request(q, turns, "gold" if gold else "floor")
    if gold:
        assert n == q["prompt_tokens"] <= 3328
        assert digest(encode(body["messages"])) == q["message_sha256"]
        messages = body["messages"]
    else:
        assert len(body["messages"]) == 1
        messages = [{"role": "system", "content": FLOOR_SYSTEM}, *body["messages"]]
    model = STRONG if gold else OPUS
    job = q["qid"] + "/" + phase
    r = book.ask(
        job,
        phase,
        {
            "model": model,
            "max_tokens": READER_CAP,
            "output_config": {"effort": EFFORT},
            "messages": messages,
        },
    )
    response = book.replies[r["call"]]
    obj = {
        "key": q["qid"] + "_" + phase,
        "qid": q["qid"],
        "model": model,
        "mode": phase,
        "seed": None,
        "call": r["call"],
        "qwen_input_equivalent": n,
        "prompt_tokens": usage(response),
        "completion_tokens": (response.get("usage") or {}).get("output_tokens"),
        "finish": response["stop_reason"],
        "answer": r["value"],
    }
    record("answers/" + obj["key"] + ".json", obj)
    return obj


def grade(items, qs, book):
    keys = [a["key"] for a in items]
    name = digest(encode(keys))
    task = grade_prompt(qs, [a["qid"] for a in items], [a["answer"] for a in items])
    r = book.ask(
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
    for model in (READER, STRONG, OPUS):
        panel = [a for a in answers if a["model"] == model]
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
    controls = [
        (q, envs[q["conv"]].turns, mode)
        for q in qs.values()
        for mode in ("sonnet", "opus_floor")
    ]
    with (
        ThreadPoolExecutor(local_workers) as qpool,
        ThreadPoolExecutor(workers) as pool,
    ):
        qiter = qpool.map(lambda j: local.answer(*j), qjobs)
        external = pool.map(lambda j: control(*j, book), controls)
        answers = list(qiter) + list(external)
        assert len(answers) == len(qs) * 6 == len({a["key"] for a in answers})
        assert local.used == local.calls.keys()
        record("answers.jsonl", answers, lines=True)
        grades = list(pool.map(lambda batch: grade(batch, qs, book), batches(answers)))
    record("grades.jsonl", grades, lines=True)
    index = {}
    for g in grades:
        for j, (k, v) in enumerate(zip(g["keys"], g["verdicts"], strict=True)):
            assert k not in index
            index[k] = {"grade": v, "judge_call": g["call"], "index": j}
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
