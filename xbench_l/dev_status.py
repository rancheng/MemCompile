"""Read-only status of active private work. No paid or reader calls."""

import json
from pathlib import Path

D = Path("data/xbench_l_dev")


def entries(path):
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def count(path):
    return sum(1 for _ in entries(path))


if __name__ == "__main__":
    n = count(D / "calls.jsonl")
    responses = list(entries(D / "responses.jsonl"))
    extra = sum(max(0, (r.get("turns") or 1) - 1) for r in responses)
    print(
        f"{n + extra}/9000 charged, {n - len(responses)} awaiting a response, {sum(not r['valid'] for r in responses)} failed attempts"
    )
    for p in sorted((D / "private/batches").glob("*/plan.json")):
        b = p.parent
        print(
            b.name,
            "done" if (b / "done.json").exists() else "pending",
            "pairs",
            count(b / "pre_x5.jsonl.pairs.jsonl"),
            "/",
            len(json.loads(p.read_text())["test"]),
            "pre-X5",
            count(b / "pre_x5.jsonl"),
            "checked",
            len(list((b / "checks").glob("*.json"))),
            "certified at checkpoint",
            count(b / "bench.jsonl"),
            "local answers",
            len(list((b / "answers").glob("*.json"))),
            "graded",
            sum(
                len(json.loads(f.read_bytes())["keys"])
                for f in (b / "grades").glob("*.json")
            ),
        )
