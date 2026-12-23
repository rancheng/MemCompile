"""Deterministic family quotas and outcome-free packet exported before any evaluation."""

import random
from collections import Counter, defaultdict

from xbench_l.v2.common import digest, now, read
from xbench_l.v3.common import REVIEW_SEED, record
from xbench_l.v3.sample import FAMILIES, N_PAIRS, OUT, family, sha


def quota(rows):
    """Return pinned labels for successful pairs. Inputs are in certification priority order."""
    labels = {}
    for group in FAMILIES:
        by = defaultdict(list)
        for q in rows:
            if family(q["conv"]) == group:
                by[q["conv"]].append(q)
        # Non-collections get priority even if a later targeted pass found them.
        required = 0
        total_relations = 0
        collections = []
        for env, items in by.items():
            relations = [q for q in items if q["kind"] != "collection"]
            required += min(3, len(relations))
            total_relations += len(relations)
            ordinary = [q for q in items if q["kind"] == "collection"]
            for rank, q in enumerate(relations + ordinary, 1):
                labels[q["qid"]] = {"rank": rank, "extra": rank > 3, "certified": True}
                if q["kind"] == "collection":
                    collections.append((rank, digest("v3-coverage|" + env), q["qid"]))
        # Equal slot numbers use a fixed hash of the host, independent of answers or timings.
        for i, (rank, _, qid) in enumerate(sorted(collections), 1):
            if i > (3 * total_relations) // 2:
                labels[qid].update(
                    extra=True, certified=False, rejected="family collection quota"
                )
            elif i > (3 * required) // 2:
                labels[qid].update(extra=True, extra_reason="retained family quota")
            elif rank > 3:
                labels[qid]["extra_reason"] = "environment cap"
        for items in by.values():
            for q in items:
                lab = labels[q["qid"]]
                if lab["extra"] and lab["certified"]:
                    lab.setdefault("extra_reason", "environment cap")
    assert len(labels) == len(rows)
    for group in FAMILIES:
        for extras in (False, True):
            subset = [
                q
                for q in rows
                if family(q["conv"]) == group
                and labels[q["qid"]]["certified"]
                and (extras or not labels[q["qid"]]["extra"])
            ]
            assert 5 * sum(q["kind"] == "collection" for q in subset) <= 3 * len(subset)
            if not extras:
                assert all(v <= 3 for v in Counter(q["conv"] for q in subset).values())
    return labels


def packet(e, q):
    """Allowlist only. Both complete core threads include every original ID, speaker and text."""
    return {
        "qid": q["qid"],
        "question": q["question"],
        "reference": q["answer"],
        "required_facts": [
            {"claim": f["claim"], "turn_id": f["id"]} for f in q["required"]
        ],
        "core_threads": [{"doc_id": d, "text": e.show(d)} for d in q["pair"]],
    }


def lock(envs, pairs, passed, execute):
    labels = quota(passed)
    admitted = [{**q, **labels[q["qid"]]} for q in passed]
    approved = [q for q in admitted if q["certified"]]
    questions = [{k: v for k, v in q.items() if k != "certification"} for q in approved]
    retained = {q["qid"]: q for q in questions if not q["extra"]}
    extras = [q for q in questions if q["extra"]]
    assert len({(q["conv"], tuple(q["pair"])) for q in passed}) == len(passed)
    assert len(pairs) == N_PAIRS == len({(p["conv"], tuple(p["pair"])) for p in pairs})
    assert {p["passed"] for p in pairs if p["passed"]} == labels.keys()
    for p in pairs:
        qid = p["passed"]
        p["accepted"] = qid if qid and labels[qid]["certified"] else None
        p["retained"] = qid if qid in retained else None
        for row in p["dispositions"]:
            if row["qid"] in labels:
                row.update(labels[row["qid"]])
        record("pairs/" + p["code"] + ".json", p)
    ids = list(retained)
    sample = random.Random(REVIEW_SEED).sample(sorted(ids), min(40, len(ids)))
    packet_rows = [packet(envs[retained[i]["conv"]], retained[i]) for i in sample]
    record("review_packet.jsonl", packet_rows, lines=True)
    record(
        "split.json",
        {
            "development": list(envs),
            "fully_processed": list(envs),
            "never_use_for_test": True,
            "retained_questions": ids,
        },
    )
    record("cores.json", {k: e.cores for k, e in envs.items()})
    record("pairs.jsonl", pairs, lines=True)
    record("bench.jsonl", approved, lines=True)
    record("questions.jsonl", retained.values(), lines=True)
    record("extras.jsonl", extras, lines=True)
    record(
        "rejects.jsonl",
        [r for p in pairs for r in p["dispositions"] if "rejected" in r],
        lines=True,
    )
    names = (
        "sample.json",
        "route.json",
        "split.json",
        "cores.json",
        "corpus.jsonl",
        "extract_pins.json",
        "build_pins.json",
        "extracted.jsonl",
        "topics.jsonl",
        "written.jsonl",
        "search.json",
        "pairs.jsonl",
        "bench.jsonl",
        "questions.jsonl",
        "extras.jsonl",
        "rejects.jsonl",
        "review_packet.jsonl",
    )
    frozen = {
        "split": "development",
        "never_use_for_test": True,
        "pairs": len(pairs),
        "ids": ids,
        "extras": [q["qid"] for q in extras],
        "quota_rejects": [k for k, v in labels.items() if not v["certified"]],
        "review_seed": REVIEW_SEED,
        "review_ids": sample,
        "sha256": {name: sha(OUT / name) for name in names},
    }
    target = OUT / "membership.json"
    if not target.exists():
        if not execute:
            raise RuntimeError("No locked membership")
        assert (
            not (OUT / "local_calls.jsonl").exists()
            and not (OUT / "evaluation_pins.json").exists()
        )
        record(target.name, {"time": now(), **frozen})
    assert {k: v for k, v in read(target).items() if k != "time"} == frozen
    print(
        "Locked",
        len(ids),
        "retained,",
        len(extras),
        "certified extras,",
        len(sample),
        "for independent review",
    )
    return retained
