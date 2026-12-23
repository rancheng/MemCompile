"""Compare completed fresh CPU outputs to recorded development data after inference."""
import json
import math
import lzma
import re
from pathlib import Path
from statistics import mean, median
import sys

from development import fixtures, inputs


def spearman(a, b):
    common = set(a) & set(b)
    ranks = {i: j for j, i in enumerate(i for i in a if i in common)}
    n = len(common)
    squared = sum((ranks[i] - j)**2 for j, i in enumerate(i for i in b if i in common))
    return 1 - 6 * squared / (n * (n*n - 1))


def compare(row, saved, q):
    a, b = saved["order"], row["order"]
    old, new = set(saved["chosen"]), set(row["chosen"])
    gold = set(q["support_turns"])
    assert q["question"] == saved["search"]["queries"][0]
    assert q["conv"] == row["env"] == saved["env"]
    assert len(b) == len(set(b)) and new <= set(b) and 0 < row["prompt"] <= 3328
    return dict(rho=spearman(a, b), overlap=len(set(a) & set(b)), old_n=len(a), new_n=len(b),
                changed_order=a != b, changed_candidates=set(a) != set(b),
                changed_packet=old != new, removed=len(old-new), added=len(new-old),
                support=len(gold), old_hits=len(gold & old), new_hits=len(gold & new),
                lost=len(gold & (old-new)), gained=len(gold & (new-old)),
                changed_support=(old & gold) != (new & gold),
                old_complete=gold <= old, new_complete=gold <= new,
                lost_complete=gold <= old and not gold <= new,
                gained_complete=gold <= new and not gold <= old)


def stats(data):
    return dict(min=min(data), mean=mean(data), median=median(data),
                p95=sorted(data)[math.ceil(.95*len(data))-1], max=max(data))


def read(path):
    return lzma.open(path, "rt") if path.suffix == ".xz" else path.open()


def main(root, path, timing=None):
    questions, _ = inputs(root)
    qs = {q["qid"]: q for q in questions}
    saved = {q["qid"]: q for q in fixtures()["questions"]}
    with read(path) as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == len({r["qid"] for r in rows}) == 107
    assert len({r["config"] for r in rows}) == 1
    values = [compare(r, saved[r["qid"]], qs[r["qid"]]) for r in rows]
    print(rows[0]["config"], len(rows), "questions")
    print("Spearman", stats([v["rho"] for v in values]))
    print("Totals", {k: sum(v[k] for v in values) for k in values[0] if k != "rho"})
    print("All s", stats([r["seconds"] for r in rows]))
    for cold in (True, False):
        times = [r["seconds"] for r in rows if bool(r["load_s"]) == cold]
        print("Cold s" if cold else "Warm s", len(times), stats(times))
    print("Load s", sum(r["load_s"] for r in rows), "ingest s", sum(r["ingest_s"] for r in rows),
          "elapsed s", rows[-1]["elapsed"], "peak KiB", max(r["rss_kib"] for r in rows))

    if timing:
        with read(timing) as stream:
            phases = re.findall(r"build=([.0-9]+) search=([.0-9]+) rerank=([.0-9]+)", stream.read())
        assert len(phases) == len(rows)
        for name, times in zip(("index", "query", "rerank"), zip(*phases), strict=True):
            print(name, "s", round(sum(map(float, times)), 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(*map(Path, sys.argv[1:]))
