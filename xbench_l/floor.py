"""One Qwen request per post-X5 question, then external blind batch grading."""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from memos_infinite.eval_instrument import _parse_opus_verdicts
from xbench_l import run
from xbench_l.fetch import D, append, iso

RUBRIC = Path("experiments/instruments/xbench_v2_1/judge_rubric.txt")
URL = "http://127.0.0.1:8023/v1/chat/completions"
PROMPT = (
    "Give your single best complete answer to the question. You have no source material. Do not decline."
)


def answer(q):
    body = dict(
        model="Qwen/Qwen3.5-9B",
        temperature=0,
        seed=101,
        max_tokens=768,
        chat_template_kwargs={"enable_thinking": False},
        messages=[dict(role="user", content=PROMPT + "\n\n" + q["question"])],
    )
    append(D / "floor_calls.jsonl", dict(qid=q["qid"], url=URL, body=body, start=iso(time.time())))
    r = requests.post(URL, json=body, timeout=120)
    reply = r.json()
    append(
        D / "floor.jsonl", dict(qid=q["qid"], reply=reply, status=r.status_code, end=iso(time.time()))
    )
    r.raise_for_status()


def main():
    _lock = run.acquire()
    rows = sorted(run.lines(run.BENCH), key=lambda q: q["qid"])
    assert rows and all(q["certification"]["x5"]["verdict"] == "OK" for q in rows)
    started = {r["qid"] for r in run.lines(D / "floor_calls.jsonl")}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(answer, [q for q in rows if q["qid"] not in started]))
    predictions = {}
    for r in run.lines(D / "floor.jsonl"):
        (c,) = r["reply"]["choices"]
        assert r["reply"]["model"] == "Qwen/Qwen3.5-9B" and c["message"]["content"].strip()
        predictions[r["qid"]] = c["message"]["content"]
    assert len(predictions) == len(rows)
    random.Random(20261214).shuffle(rows)
    graded = {tuple(r["ids"]) for r in run.lines(D / "grades.jsonl")}
    os.environ["MAAS_API_KEY"] = "local-cli-unused"
    run.urllib.request.urlopen = run.transport
    for k in range(0, len(rows), 8):
        batch = rows[k : k + 8]
        ids = [r["qid"] for r in batch]
        if tuple(ids) in graded:
            continue
        payload = [
            {
                "Question": q["question"],
                "Reference Answer": q["answer"],
                "Candidate Answer": predictions[q["qid"]],
            }
            for q in batch
        ]
        run.ctx.job = ids
        prompt = (
            RUBRIC.read_text().format(count=len(batch)) + "\n" + json.dumps(payload, ensure_ascii=False)
        )
        r = run.logged(
            log_tag="floor:grade",
            task=prompt,
            model="claude-opus-5-5",
            max_tokens=4000,
            want_json=False,
            effort="low",
        )
        assert r.usable and r.model_echoed == "claude-opus-5-5"
        verdicts = _parse_opus_verdicts(r.raw_text, len(batch))
        append(D / "grades.jsonl", dict(ids=ids, verdicts=verdicts))
        print(k, len(verdicts), sum(verdicts), flush=True)


if __name__ == "__main__":
    main()
