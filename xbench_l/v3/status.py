"""Read-only aggregate status. No model or human-review content is displayed."""

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from xbench_l.v3.sample import N_PAIRS, OUT


def rows(name):
    path = OUT / name
    if not path.exists():
        return
    with path.open() as fp:
        for line in fp:
            if line.endswith("\n"):
                yield json.loads(line)


def main():
    for path in sorted(OUT.glob("*.pid")):
        pid = int(path.read_text())
        proc = Path(f"/proc/{pid}")
        if proc.exists() and proc.stat().st_uid == os.getuid():
            print(path.stem, pid, (proc / "stat").read_text().split()[2])
    calls = list(rows("calls.jsonl"))
    replies = {r["id"]: r for r in rows("responses.jsonl")}
    phases = Counter()
    missing = []
    now = datetime.now(timezone.utc)
    stops = Counter()
    for c in calls:
        r = replies.get(c["id"])
        if r is None:
            age = (now - datetime.fromisoformat(c["time"])).total_seconds()
            missing.append((c["id"], c["phase"], c["attempt"], round(age)))
        elif r.get("transport") or r.get("error") or r.get("returncode"):
            stops[r.get("transport") or "CLI error"] += 1
        elif r.get("turns") != 1:
            stops["multiple turns"] += 1
        phases[c["phase"]] += max(1, (r or {}).get("turns") or 1)
    print(
        len(calls),
        "CLI attempts,",
        phases.total(),
        "charges +",
        len(missing),
        "reserves, USD",
        round(sum(r.get("cost_usd") or 0 for r in replies.values()), 2),
    )
    print(dict(phases))
    if missing:
        print("Open requests (ID, phase, attempt, seconds)", missing)
    if stops:
        print("Transport flags across all attempts", dict(stops))
    for name in (
        "extracted",
        "topics",
        "written",
        "decisions",
        "pairs",
        "answers",
        "grades",
    ):
        files = sorted((OUT / name).glob("*.json"))
        if not files:
            continue
        values = Counter()
        if name in ("extracted", "written"):
            counts = Counter()
            outcomes = {"initial": Counter(), "targeted": Counter()}
            field = "sets" if name == "extracted" else "options"
            for p in files:
                phase = "targeted" if p.stem.endswith("-r") else "initial"
                counts[phase] += 1
                outcomes[phase].update(
                    g.get("rejected") or g.get("invalid") or g.get("kind")
                    for g in json.loads(p.read_text())[field]
                )
            for phase, data in outcomes.items():
                if counts[phase]:
                    limit = f"of {N_PAIRS}" if phase == "initial" else "pairs"
                    print(name, phase, counts[phase], limit, dict(data))
            continue
        elif name == "decisions":
            for p in files:
                obj = json.loads(p.read_text())
                values[obj.get("rejected", "passed " + str(obj.get("kind")))] += 1
        print(
            name,
            len(files),
            f"of {N_PAIRS}" if name == "pairs" else "",
            dict(values) if values else "",
        )
    for name in ("membership", "done", "audit"):
        if (OUT / (name + ".json")).is_file():
            print(name, "present")
    print("Local requests", sum(1 for _ in rows("local_calls.jsonl")))


if __name__ == "__main__":
    main()
