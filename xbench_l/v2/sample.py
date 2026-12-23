"""Lock the stratified development draw using only the split and the core inventory."""

import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

DEV = Path("data/xbench_l_dev")
OUT = DEV / "v2"
SEED = 20261215


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample():
    ids = json.loads((DEV / "split.json").read_text())["development"]
    cores = json.loads((DEV / "cores.json").read_text())
    rng = random.Random(SEED)
    draw = {}
    for prefix in ("DEVSE", "DEVDC"):
        population = sorted(e for e in ids if e.startswith(prefix))
        assert len(set(population)) == len(population) == 30
        draw[prefix] = rng.sample(population, 10)
    pairs = {
        e: list(map(list, combinations(sorted(cores[e]), 2)))
        for group in draw.values()
        for e in group
    }
    return {
        "seed": SEED,
        "split": "development",
        "draw": draw,
        "pairs": pairs,
        "inputs": {f: sha(DEV / f) for f in ("split.json", "cores.json")},
    }


def locked():
    manifest = json.loads((OUT / "sample.json").read_text())
    if manifest != sample():
        raise ValueError("Development sample / inputs differ from the locked draw")
    return manifest["pairs"]


if __name__ == "__main__":
    OUT.mkdir(mode=0o700, exist_ok=True)
    if not (OUT / "sample.json").exists():
        with (OUT / "sample.json").open("x") as f:
            json.dump(sample(), f, indent=2)
            f.write("\n")
    pairs = locked()
    print(sha(OUT / "sample.json"), list(pairs), sum(map(len, pairs.values())))
