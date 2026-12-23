"""Check structural properties of illustrative dev rewrites. Never certifies an item."""

from collections import defaultdict

from scripts.build_cross_thread_bench import LAYOUT_LEAK
from xbench_l.diagnosis.common import DEV, OUT, encode, keyed, rows, save, sha
from xbench_l.diagnosis.features import INPUT_LIMIT, prompt_length
from xbench_l.diagnosis.repair import messages
from xbench_l.diagnosis.stats import KINDS


def structural_check(sample, texts, docs):
    """Check this example format only. Substring presence cannot establish entailment."""
    question = sample["question"]
    assert sample["kind"] in KINDS and len(docs) == 2
    assert question.strip() and all(d not in question for d in docs)
    assert not LAYOUT_LEAK.search(question)
    required = sample["required"]
    assert 2 <= len(required) <= 4
    assert len({c["field"] for c in required}) == len(required)
    assert all(c["field"] and c["claim"].strip() for c in required)
    assert all(link["purpose"] for link in sample["links"])

    used, bindings = set(), []
    by_doc = defaultdict(list)

    def locate(s):
        k, span = s["id"], s["span"]
        assert k in texts and k.split(":")[0] in docs and span.strip()
        start = texts[k].index(span)
        used.add(k)
        return {
            "id": k,
            "start": start,
            "end": start + len(span),
            "turn_sha256": sha(texts[k]),
        }

    for c in required:
        refs = [locate(x) for x in (c, *c.get("also", []))]
        bindings.append({"field": c["field"], "support": refs})
        sides = {s["id"].split(":")[0] for s in refs}
        if len(sides) == 1:
            (doc,) = sides
            by_doc[doc].append(c["field"])
    assert set(by_doc) == set(docs)
    links = [locate(x) for x in sample["links"]]
    msg = messages(question, texts, used)
    size = prompt_length(msg)
    assert size <= INPUT_LIMIT
    return {
        "status": "illustration_only_requires_full_recertification",
        "original": sample["original"],
        "question": question,
        "answer": " ".join(c["claim"] for c in required),
        "support_turns": [i for i in texts if i in used],
        "fields": bindings,
        "links": links,
        "fields_citing_one_side": by_doc,
        "messages_sha256": sha(encode(msg)),
        "prompt": size,
        "n_core": len(required),
    }


def examples():
    # Isolated files. Never write to the build or production ledgers.
    ts = {
        e["env_id"]: {t["turn_id"]: t["text"] for t in e["corpus"]}
        for e in rows(DEV / "corpus.jsonl")
    }
    qs = keyed(DEV / "questions.jsonl")
    samples = keyed(OUT / "rewrites.jsonl", "original")
    output = []
    for k, sample in samples.items():
        q = qs[k]
        output.append(structural_check(sample, ts[q["conv"]], q["docs"]))
    save("rewrite_checks.jsonl", output, jsonl=True)
    return output


if __name__ == "__main__":
    for record in examples():
        print(
            record["original"],
            record["n_core"],
            "fields,",
            record["prompt"],
            "input tokens",
        )
