"""Read-only progress. No model, network or lock acquisition."""

import json
from collections import Counter
from pathlib import Path

from xbench_l.v2.sample import OUT


def items(path):
    if path.exists():
        with path.open() as f:
            for s in f:
                if s.endswith("\n"):
                    yield json.loads(s)


def status():
    # Read outcomes first so concurrent replies cannot make the open count negative.
    r = {x["id"]: x for x in items(OUT / "responses.jsonl")}
    c = list(items(OUT / "calls.jsonl"))
    hits = Counter(x["phase"] for x in c)
    extra = sum(max(0, (x.get("turns") or 1) - 1) for x in r.values())
    print(
        "Paid invocations",
        len(c),
        "extra turns",
        extra,
        "open",
        len(c) - len(r),
        "upper charge incl. open reserves",
        len(c) + extra + len(c) - len(r),
        "/ 4500",
    )
    print(
        "Returned errors",
        sum(bool(x.get("error")) for x in r.values()),
        "by stage (all calls)",
        dict(hits),
    )
    by_phase = Counter()
    for call in c:
        outcome = r.get(call["id"])
        tag = "panel" if call["phase"] in ("sonnet", "blind") else "build"
        by_phase[tag] += max(1, outcome.get("turns") or 1) if outcome else 2
    print(
        "With reserves",
        dict(by_phase),
        "reported USD so far",
        round(sum(x.get("cost_usd") or 0 for x in r.values()), 2),
    )
    for folder in ("extracted", "written", "pairs"):
        paths = list((OUT / folder).glob("*.json"))
        print(folder, len(paths), "/ 180")
        if folder == "pairs":
            qs = [json.loads(p.read_text()) for p in paths]
            by_env = Counter(q["conv"] for q in qs if q.get("accepted"))
            print(
                "Admitted",
                sum(by_env.values()),
                "hosts at three or more",
                sum(n >= 3 for n in by_env.values()),
            )
            reasons = Counter(
                d["rejected"] for q in qs for d in q["dispositions"] if "rejected" in d
            )
            if reasons:
                print("Rejected", dict(reasons.most_common()))
        if folder == "extracted":
            records = [json.loads(p.read_text()) for p in paths]
            valid = sum("invalid" not in s for row in records for s in row["sets"])
            print("Resolved fact tables", valid)
        if folder == "written":
            records = [json.loads(p.read_text()) for p in paths]
            print(
                "Structurally viable options",
                sum("rejected" not in s for row in records for s in row["options"]),
            )
    print(
        "Locked",
        (OUT / "membership.json").exists(),
        "local requests",
        sum(1 for _ in items(OUT / "local_calls.jsonl")),
        "scored",
        sum(1 for _ in items(OUT / "scores.jsonl")),
    )
    for p in sorted(OUT.glob("*.pid")):
        if p.name.startswith("offline_"):
            continue
        pid = p.read_text().strip()
        stat = Path(f"/proc/{pid}/stat")
        print(p.stem, pid, stat.read_text().split()[2] if stat.exists() else "exited")


if __name__ == "__main__":
    status()
