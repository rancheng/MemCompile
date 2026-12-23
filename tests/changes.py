"""Archive and summarize the matched 103,508-token development measurements."""
import argparse
import json
import lzma
from pathlib import Path
import re

from development import fixtures

RUNS = {"cache-cpu": "4c4f712f", "cache-gpu": "cd2e729b", "cap-gpu": "4fbf9f1c",
        "batch-gpu": "7351f686", "token-gpu": "0cae2874", "prefix-gpu": "3e1e3247"}


def summary(path, archive):
    if path.is_dir():
        runs = {name: dict(commit=commit, rows=list(map(json.loads, (path / (name+".jsonl")).read_bytes().splitlines())),
                           log=(path / (name+".log")).read_text()) for name, commit in RUNS.items()}
    else:
        runs = json.loads(lzma.decompress(path.read_bytes()))
    old = next(q for q in fixtures()["questions"] if q["qid"] == "x3-CONVX066-p237-0")
    print("name config first-phase first-s warm-s reopen-s open-s reopen-handle-s docs-s rerank-warm-s "
          "RSS-GiB alloc-MiB reserved-MiB exact packet")
    for name, commit in RUNS.items():
        run = runs[name]
        assert run["commit"] == commit
        rows = run["rows"]
        timings = re.findall(r"build=([.0-9]+) search=([.0-9]+) rerank=([.0-9]+)", run["log"])
        assert len(timings) == len(rows) == 3 and len({r["packet"] for r in rows}) == 1
        assert len({r["config"] for r in rows}) == 1 and len({r["index"] for r in rows}) == 1
        first, warm, reopen = rows
        assert first["phase"] in ("cold", "indexed") and warm["phase"] == "warm" and reopen["phase"] == "reopened"
        assert first["changes"] == (3692 if name == "token-gpu" else 1846 if first["phase"] == "cold" else 0)
        assert warm["changes"] == reopen["changes"] == 0
        print(name, first["config"][:8], first["phase"], *(round(r["seconds"], 3) for r in rows),
              round(first["load_s"], 3), round(reopen["load_s"], 3), timings[0][0], timings[1][2],
              round(max(r["rss_kib"] for r in rows)/2**20, 2),
              *(round(max(r.get(k, 0) for r in rows)/2**20) for k in ("allocated", "reserved")),
              first["packet"] == old["packet_hash"], first["packet"][:8])
    if archive:
        archive.write_bytes(lzma.compress(json.dumps(runs, sort_keys=True, allow_nan=False).encode()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--archive", type=Path)
    summary(**vars(parser.parse_args()))
