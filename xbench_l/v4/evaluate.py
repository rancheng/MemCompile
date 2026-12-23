"""Lock membership, then validate both tracks. No result here can change membership.

Settings follow xbench_l/v2/evaluate.py: Qwen3.5-9B on the running local server with thinking
disabled (floor: seed 101, temperature 0; gold: seeds 101/202/303, temperature 0.1), one
claude-sonnet-5-5 gold answer, one claude-opus-5-5 no-context answer (as v3), and blind
claude-opus-5-5 grades in shuffled batches of eight with the frozen rubric. Track B also gets a
one-shot BM25 top-12 diagnostic for the 9B reader.
"""

import argparse
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor

from xbench_l.diagnosis.common import rows
from xbench_l.diagnosis.control import EFFORT, READER_CAP
from xbench_l.v2.common import CHAT, SYSTEM
from xbench_l.v3.evaluate import FLOOR_SYSTEM
from xbench_l.v4.common import (
    BM25,
    OPUS,
    OUT,
    READER,
    SEEDS,
    SHUFFLE,
    STRONG,
    Book,
    Local,
    _parse_opus_verdicts,
    count,
    digest,
    encode,
    environments,
    free_gb,
    grade_prompt,
    native,
    now,
    read,
    request,
    save,
)

SOURCES = {
    "M": ("M/existing_questions.jsonl", "M/fresh_questions.jsonl"),
    "B": ("B/questions.jsonl",),
}
TOP = 12
BM25_BUDGET = 26000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock():
    target = OUT / "membership.json"
    files = [f for fs in SOURCES.values() for f in fs]
    if not target.exists():
        ids = {t: [q["qid"] for f in fs for q in rows(OUT / f)] for t, fs in SOURCES.items()}
        save(
            "membership.json",
            {"time": now(), "split": "development", "ids": ids,
             "sha256": {f: sha(OUT / f) for f in files}},
        )
    m = read(target)
    for f, h in m["sha256"].items():
        assert sha(OUT / f) == h, f"{f} changed after membership lock"
    qs = {}
    for t, fs in SOURCES.items():
        for f in fs:
            for q in rows(OUT / f):
                assert q["split"] == "development" and q["prompt_tokens"] <= 3328
                qs[q["qid"]] = {**q, "track": t}
    assert [k for t in SOURCES for k in m["ids"][t]] == list(qs)
    return qs


def retrieval(q, e, index):
    """Top-12 BM25 turns for the question text, shown in corpus order like gold evidence."""
    order = index.rank(q["question"])
    top = order[:TOP]
    while True:
        ids = set(top)
        evidence = "\n".join(f"[{i}] {t}" for i, t in e.turns.items() if i in ids)
        prompt = f"Question: {q['question']}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        n = count(CHAT.render(messages=messages, add_generation_prompt=True, enable_thinking=False))
        if n <= BM25_BUDGET or len(top) == 1:
            break
        top = top[:-1]  # drop the lowest-ranked turn until the prompt fits
    body = {
        "model": READER, "temperature": 0.1, "top_p": 0.95, "seed": 101, "max_tokens": 768,
        "chat_template_kwargs": {"enable_thinking": False}, "messages": messages,
    }
    a, b = (f["id"] for f in q["required"][:2])
    info = {
        "shown": len(top), "prompt_tokens": n,
        "b_in_top12": b in order[:TOP], "a_in_top12": a in order[:TOP],
        "b_shown": b in top, "a_shown": a in top,
        "b_in_top20": b in order[:20],
        "b_rank": order.index(b) + 1 if b in order else None,
        "a_rank": order.index(a) + 1 if a in order else None,
    }
    return body, info


def evaluate(book, local, qs, envs, workers):
    indexes = {}
    local_jobs, control_jobs, meta = [], [], {}
    for q in qs.values():
        e = envs[q["conv"]]
        for mode, seed in (("floor", 101), *(("gold", s) for s in SEEDS)):
            body, n = request(q, e.turns, mode, seed)
            if mode == "gold":
                assert n == q["prompt_tokens"]
            local_jobs.append((f"{q['qid']}_{mode}_{seed}", q, mode, body))
        if q["track"] == "B":
            if e.env not in indexes:
                indexes[e.env] = BM25(e.turns)
            body, info = retrieval(q, e, indexes[e.env])
            key = f"{q['qid']}_bm25_101"
            meta[key] = info
            local_jobs.append((key, q, "bm25", body))
        gold, _ = request(q, e.turns)
        floor, _ = request(q, e.turns, "floor")
        control_jobs.append((q, "sonnet", STRONG, gold["messages"]))
        control_jobs.append(
            (q, "opus_floor", OPUS, [{"role": "system", "content": FLOOR_SYSTEM}, *floor["messages"]])
        )

    def run_local(job):
        key, q, mode, body = job
        r = local.answer(key, body)
        return {"key": key, "qid": q["qid"], "track": q["track"], "mode": mode,
                "finish": r["finish"], "answer": r["answer"], **meta.get(key, {})}

    def run_control(job):
        q, phase, model, messages = job
        r = book.ask(
            q["qid"] + "/" + phase, phase,
            {"model": model, "max_tokens": READER_CAP, "output_config": {"effort": EFFORT},
             "messages": messages},
        )
        return {"key": f"{q['qid']}_{phase}", "qid": q["qid"], "track": q["track"],
                "mode": phase, "finish": book.replies[r["call"]]["stop_reason"],
                "answer": r["value"]}

    with ThreadPoolExecutor(4) as lp, ThreadPoolExecutor(workers) as cp:
        li = lp.map(run_local, local_jobs)
        ci = cp.map(run_control, control_jobs)
        answers = list(li) + list(ci)
    save("eval/answers.jsonl", answers, lines=True)
    panels = []
    for track in SOURCES:
        for group in (("floor", "gold"), ("sonnet", "opus_floor"), ("bm25",)):
            panel = [a for a in answers if a["track"] == track and a["mode"] in group]
            random.Random(SHUFFLE).shuffle(panel)
            panels += [panel[i : i + 8] for i in range(0, len(panel), 8)]

    def grade(batch):
        keys = [a["key"] for a in batch]
        task = grade_prompt(qs, [a["qid"] for a in batch], [a["answer"] for a in batch])
        r = book.ask(
            "blind/" + digest(encode(keys)), "blind", native(OPUS, 4000, "low", task),
            lambda raw: _parse_opus_verdicts(raw, len(batch)), formats=4,
        )
        return dict(zip(keys, r["value"], strict=True))

    with ThreadPoolExecutor(workers) as pool:
        verdicts = {k: v for d in pool.map(grade, panels) for k, v in d.items()}
    assert verdicts.keys() == {a["key"] for a in answers}
    scores = [{**{k: v for k, v in a.items() if k != "answer"}, "grade": verdicts[a["key"]]}
              for a in answers]
    save("eval/scores.jsonl", scores, lines=True)
    print("Evaluated", len(qs), "questions,", len(scores), "grades;", book.spent, "charged")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    print("free GB", round(free_gb(), 1), flush=True)
    book = Book(args.execute, args.limit or 10**9, building=False)
    qs = lock()
    evaluate(book, Local(args.execute), qs, environments(only={q["conv"] for q in qs.values()}), args.workers)
