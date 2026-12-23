"""Development only. Select the exact complement of the fixed v2 sample."""

import json
import os
from itertools import combinations
from pathlib import Path

from xbench_l.v2.sample import DEV, sha

os.umask(0o077)
if not __debug__:
    raise RuntimeError("Assertions required")
CODE = Path("xbench_l/v3")
OUT = DEV / "v3"
PILOT = DEV / "v2/sample.json"
FAMILIES = ("SE", "DC")
N_PAIRS = 380
PINS = {
    "v2/sample.json": "3b1dd99e11ce9ffc4023a5f85490ad541fd8a8ca992bd92dcb968ed0713ed55b",
    "split.json": "b90f2c5db21875cfcb72e05a258189d6198172cbbb05338f442b961542d43d44",
    "cores.json": "8df6d47cbe20cda323cd175c745b45830969c9e0aa92ef705b289829d8eec2f5",
    "corpus.jsonl": "b256a3cc910e5f8cc93d6676509e6f82d0f221bfb41787246cca0919ef955f8e",
}


def family(env):
    assert env.startswith(("DEVSE", "DEVDC")) and len(env) == 7
    return env[3:5]


def sample():
    for path, h in PINS.items():
        assert sha(DEV / path) == h, path
    ids = json.loads((DEV / "split.json").read_text())["development"]
    cores = json.loads((DEV / "cores.json").read_text())
    pilot = json.loads(PILOT.read_text())
    assert pilot["split"] == "development" and len(ids) == len(set(ids)) == 60
    assert len(pilot["pairs"]) == 20 and pilot["pairs"].keys() < set(ids)
    keep = set(ids).difference(pilot["pairs"])
    by_family = {f: sorted(e for e in keep if family(e) == f) for f in FAMILIES}
    assert all(len(group) == 20 for group in by_family.values())
    # Interleave families and never use job completion time to order items.
    selected = [e for pair in zip(*by_family.values(), strict=True) for e in pair]
    pairs = {e: [list(p) for p in combinations(sorted(cores[e]), 2)] for e in selected}
    assert sum(map(len, pairs.values())) == N_PAIRS
    return {
        "split": "development",
        "development": selected,
        "family": by_family,
        "excluded_pilot": sorted(pilot["pairs"]),
        "pairs": pairs,
        "inputs": PINS,
    }


def locked():
    out = json.loads((OUT / "sample.json").read_text())
    assert out == sample()
    return out


if __name__ == "__main__":
    OUT.mkdir(mode=0o700, exist_ok=True)
    if not (OUT / "sample.json").exists():
        data = sample()
        with (OUT / "sample.json").open("x") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")
    s = locked()
    print(sha(OUT / "sample.json"), len(s["pairs"]), "development starts")
    for f, envs in s["family"].items():
        print(f, sum(len(s["pairs"][e]) for e in envs), "pairs", *envs)
