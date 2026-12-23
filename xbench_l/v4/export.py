"""Blind review packets: no model outcomes, no gate notes, no analysis fields."""

import random

from xbench_l.diagnosis.common import rows
from xbench_l.v4.common import OUT, REVIEW_SEED, environments, read, save

FILES = {
    "M": ("M/existing_questions.jsonl", "M/fresh_questions.jsonl"),
    "B": ("B/questions.jsonl",),
}


def packets():
    members = read(OUT / "membership.json")["ids"]
    for track, files in FILES.items():
        qs = {q["qid"]: q for f in files for q in rows(OUT / f)}
        assert list(qs) == members[track]
        ids = random.Random(REVIEW_SEED).sample(sorted(qs), min(40, len(qs)))
        envs = environments(only={qs[i]["conv"] for i in ids})
        for n, qid in enumerate(ids):
            q = qs[qid]
            e = envs[q["conv"]]
            facts = []
            for f in q["required"]:
                row = {"fact": f["claim"], "turn_id": f["id"], "span": f["span"]}
                if track == "B":
                    row["role"] = {"a": "identifying fact a(E), thread A",
                                   "b": "target fact b(E), thread B"}[f["role"]]
                    if f["role"] == "a":
                        row["description_used_in_question"] = f["description"]
                facts.append(row)
            item = {
                "item": n, "track": track, "qid": qid, "environment": q["conv"],
                "question": q["question"], "reference": q["answer"],
                "required_facts": facts, "context_turns": q.get("context", []),
                "support_turns": q["support_turns"],
            }
            if track == "B":
                item["bridge_entity"] = q["entity"]
                item["thread_a"], item["thread_b"] = q["pair"]
            item["threads"] = {d: e.show(d) for d in q["pair"]}
            save(f"review_{track}/item_{n:02d}.json", item)
        save(f"review_{track}/index.json", {"seed": REVIEW_SEED, "qids": ids})
        print(track, len(ids), "packets")


if __name__ == "__main__":
    packets()
