"""Private direct review of the presampled items. Packet flags locked before answer review."""

import argparse
from collections import Counter

from xbench_l.diagnosis.common import keyed
from xbench_l.v2.common import OUT, now, read, record, request, sha

PACKETS = OUT / "review_packets.tsv"
ERRORS = OUT / "review_errors.tsv"
PACKET_LOCK = OUT / "review_packets.lock.json"


def notes(path, labels):
    """Tab-separated ordinal, flags, semantic fact count, note (or ordinal, miss codes, note)."""
    result = {}
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        j = int(parts[0])
        assert j not in result and j in labels and parts[-1].strip(), line
        result[j] = parts[1:]
    assert result.keys() == set(labels), (
        "incomplete review",
        sorted(set(labels) - result.keys()),
    )
    return result


def order(lock):
    # Preserve the presampled 30 and review the remainder separately.
    return lock["review_ids"] + sorted(set(lock["ids"]) - set(lock["review_ids"]))


def packet_lock(extra=False):
    lock = read(OUT / "membership.json")
    start = len(lock["review_ids"]) + 1 if extra else 1
    ids = order(lock)[start - 1 :] if extra else lock["review_ids"]
    sheet = OUT / "remainder_packets.tsv" if extra else PACKETS
    seal = OUT / "remainder_packets.lock.json" if extra else PACKET_LOCK
    entries = notes(sheet, range(start, start + len(ids)))
    reviewed = {}
    for j, k in enumerate(ids, start):
        flags, count, note = entries[j]
        assert flags == "-" or (flags and set(flags) <= set("abfmuqxlkn"))
        assert 1 <= int(count) <= 20
        reviewed[k] = {
            "qid": k,
            "index": j,
            "flags": flags,
            "count": int(count),
            "note": note,
            "material": bool(set(flags) & set("abf")),
            "defect": bool(set(flags) & set("abfxn")),
        }
    if not seal.exists():
        record(
            seal.name,
            {
                "time": now(),
                "membership": sha(OUT / "membership.json"),
                "packets": sha(sheet),
                "ids": ids,
            },
        )
    saved = read(seal)
    assert (
        saved["packets"] == sha(sheet)
        and saved["membership"] == sha(OUT / "membership.json")
        and saved["ids"] == ids
    )
    return reviewed


def keys(qid):
    return [f"{qid}_gold_{s}" for s in (101, 202, 303)] + [qid + "_sonnet"]


def error_lock(extra=False):
    reviewed = packet_lock(extra)
    sheet = OUT / "remainder_errors.tsv" if extra else ERRORS
    scores = keyed(OUT / "scores.jsonl", "key")
    missed = [
        r["index"]
        for k, r in reviewed.items()
        if any(not scores[key]["grade"] for key in keys(k))
    ]
    annotations = notes(sheet, missed) if missed else {}
    for k, r in reviewed.items():
        grades = [scores[key]["grade"] for key in keys(k)]
        codes, note = annotations.get(r["index"], ("----", ""))
        assert len(codes) == 4 and set(codes) <= set("abcdefg-")
        assert [int(c == "-") for c in codes] == grades, k
        r.update(grades=grades, codes=codes, miss_note=note)
    record(
        "remainder.jsonl" if extra else "review.jsonl", reviewed.values(), lines=True
    )
    cause = Counter(c for r in reviewed.values() for c in r["codes"] if c != "-")
    print(
        "Reviewed",
        len(reviewed),
        "items with",
        sum(x["defect"] for x in reviewed.values()),
        "defects. Rejection causes (both readers)",
        dict(cause),
    )
    return reviewed


def display(mode, start, end):
    ids = order(read(OUT / "membership.json"))
    qs = keyed(OUT / "questions.jsonl")
    # Viewing a sheet needs no token counts for unrelated outside threads.
    from xbench_l.diagnosis.common import DEV, rows

    envs = {
        r["env_id"]: r["corpus"]
        for r in rows(DEV / "corpus.jsonl")
        if r["env_id"] in {qs[k]["conv"] for k in ids[start - 1 : end]}
    }
    if mode == "errors":
        packet_lock()
        if end > 30 and len(ids) > 30:
            packet_lock(True)
        scores = keyed(OUT / "scores.jsonl", "key")
        answers = keyed(OUT / "answers.jsonl", "key")
    for j, k in enumerate(ids, 1):
        if not start <= j <= end:
            continue
        q = qs[k]
        corpus = envs[q["conv"]]
        turns = {u["turn_id"]: u["text"] for u in corpus}
        if mode == "errors" and all(scores[key]["grade"] for key in keys(k)):
            continue
        print(f"\n=== {j} ===")
        print(request(q, turns)[0]["messages"][1]["content"])
        print("REFERENCE")
        for i, f in enumerate(q["required"], 1):
            print(f"{i}. [{f['id']}] {f['claim']}")
        if mode == "pair":
            for u in corpus:
                if u["turn_id"].split(":")[0] in q["pair"]:
                    print(f"[{u['turn_id']}] {u['text']}")
        if mode == "errors":
            for key in keys(k):
                a = answers[key]
                print(a["mode"], a["seed"], a["finish"], "grade", scores[key]["grade"])
                print(a["answer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "packets",
            "pair",
            "lock",
            "lock-extra",
            "errors",
            "final",
            "final-extra",
        ),
    )
    p.add_argument("start", nargs="?", type=int, default=1)
    p.add_argument("end", nargs="?", type=int, default=30)
    args = p.parse_args()
    if args.mode in ("lock", "lock-extra"):
        print(
            "Locked", len(packet_lock(args.mode == "lock-extra")), "packet assessments"
        )
    elif args.mode in ("final", "final-extra"):
        error_lock(args.mode == "final-extra")
    else:
        display(args.mode, args.start, args.end)
