"""Check all declared dev pairs, keep the first eligible option, lock before evaluation."""

import argparse
import random
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from scripts.build_cross_thread_bench import x0_dup
from xbench_l.v2 import extract
from xbench_l.v2.common import CODE, OUT, environments, key, now, pin, read, record, sha
from xbench_l.v2.ledger import Ledger, Malformed
from xbench_l.v2.outside import outside
from xbench_l.v2.questions import write
from xbench_l.v2.verify import core_checks


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def certify(e, option, admitted, ledger):
    row = option.copy()
    if "rejected" in row:
        return row
    prior = [(q["qid"], set(q["support_turns"])) for q in admitted]
    dup = x0_dup(row["support_turns"], prior)
    if dup or any(norm(q["question"]) == norm(row["question"]) for q in admitted):
        row["rejected"] = "X0 duplicate"
        return row
    cert = {}
    row["certification"] = cert
    try:
        reason = core_checks(e, row, ledger, cert) or outside(e, row, ledger, cert)
    except Malformed as ex:
        reason = "DEGRADED " + str(ex).split(" ")[0].split("/")[1]
    if reason:
        row["rejected"] = reason
    else:
        row["rank"] = len(admitted) + 1
        row["extra"] = row["rank"] > 3
    return row


def check_environment(e, written, ledger):
    processed = []
    admitted = []
    for idx, pair in e.pairs:
        code = key(e, idx)
        w = written[e.env, idx]
        assert pair == w["pair"]
        result = {
            "conv": e.env,
            "pair": pair,
            "plan_index": idx,
            "n_sets": len(w["options"]),
            "dispositions": [],
            "accepted": None,
        }
        for option in w["options"]:
            if result["accepted"] is not None:
                row = {"qid": option["qid"], "skipped": "earlier option certified"}
            else:
                row = certify(e, option, admitted, ledger)
                if "rejected" not in row:
                    admitted.append(row)
                    result["accepted"] = row["qid"]
            result["dispositions"].append(row)
        record("pairs/" + code + ".json", result)
        processed.append(result)
        if ledger.execute:
            print(
                "Pair",
                code,
                "certified",
                int(bool(result["accepted"])),
                "host",
                len(admitted),
                flush=True,
            )
    return processed, admitted


def admission(pairs, admitted, execute):
    qs = [{k: v for k, v in q.items() if k != "certification"} for q in admitted]
    assert (
        len({q["qid"] for q in qs})
        == len(qs)
        == sum(r["accepted"] is not None for r in pairs)
    )
    assert len({(p["conv"], tuple(p["pair"])) for p in pairs}) == len(pairs) == 180
    assert len({norm(q["question"]) for q in qs}) == len(qs)
    record("pairs.jsonl", pairs, lines=True)
    record("bench.jsonl", admitted, lines=True)
    record("questions.jsonl", qs, lines=True)
    record(
        "rejects.jsonl",
        [r for p in pairs for r in p["dispositions"] if "rejected" in r],
        lines=True,
    )
    complete = {q["conv"] for q in qs if q["rank"] == 3}
    ids = [q["qid"] for q in qs]
    hand = random.Random(20261217).sample(sorted(ids), min(30, len(ids)))
    files = (
        "extract_pins.json",
        "build_pins.json",
        "sample.json",
        "extracted.jsonl",
        "written.jsonl",
        "pairs.jsonl",
        "bench.jsonl",
        "questions.jsonl",
        "rejects.jsonl",
    )
    frozen = {
        "split": "development",
        "pairs": len(pairs),
        "ids": ids,
        "eligible_envs": sorted(complete),
        "first_three": [
            q["qid"] for q in qs if not q["extra"] and q["conv"] in complete
        ],
        "review_ids": hand,
        "sha256": {name: sha(OUT / name) for name in files},
    }
    target = OUT / "membership.json"
    if not target.exists():
        if not execute:
            raise RuntimeError("No locked membership")
        assert not (OUT / "local_calls.jsonl").exists()
        record(target.name, {"time": now(), **frozen})
    locked = read(target)
    assert {k: v for k, v in locked.items() if k != "time"} == frozen
    print(
        "Locked",
        len(ids),
        "questions",
        len(complete),
        "qualifying environments",
        flush=True,
    )
    return qs


def pins(execute):
    extract.pins(execute)
    files = [CODE / f for f in ("questions.py", "verify.py", "outside.py", "build.py")]
    if (OUT / "pre_parser").exists():
        files.extend(
            OUT / "pre_parser" / name
            for name in ("notice.md", "archive.json", "build_pins.json")
        )
    pin("build", files + [OUT / "extract_pins.json"], execute)


def build(ledger, envs, workers=10):
    pins(ledger.execute)
    groups = extract.extract(ledger, envs, workers=min(workers, 8))
    with ThreadPoolExecutor(workers) as pool:
        raw = list(pool.map(lambda g: write(envs[g["conv"]], g, ledger), groups))
        record("written.jsonl", raw, lines=True)
        pairs = []
        approved = []
        written = {(w["conv"], w["plan_index"]): w for w in raw}
        # Preserve within-environment order for the overlap check. Interleave
        # short and long hosts across workers to avoid a source-dependent prefix.
        env_order = [
            e
            for i in range(10)
            for e in (list(envs.values())[i], list(envs.values())[i + 10])
        ]
        for processed, items in pool.map(
            lambda e: check_environment(e, written, ledger), env_order
        ):
            pairs.extend(processed)
            approved.extend(items)
    assert ledger.pending == 0
    return admission(pairs, approved, ledger.execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    args = p.parse_args()
    book = Ledger(args.execute)
    build(book, environments(), args.workers)
