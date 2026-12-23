"""Import v3 unchanged. Bound physical paid requests including retries and blind grading."""

import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from ram import client
from scripts import build_cross_thread_bench as build
from scripts import xbench_x5_complement as x5
from xbench_l.claude_transport import invoke
from xbench_l.fetch import D, append, iso

LIMIT = 600
WORKERS = 16
BENCH = D / "bench.jsonl"
LOG = D / "calls.jsonl"
cv = threading.Condition()
ctx = threading.local()
reserved = {}
spent = 0
extra = 0


def lines(path):
    return list(map(json.loads, path.read_text().splitlines())) if path.exists() else []


def acquire():
    global spent, extra
    lock = (D / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spent = len(lines(LOG))
    extra = sum(max(0, r.get("turns", 1) - 1) for r in lines(D / "responses.jsonl"))
    assert not os.getenv("RAM_OPENAI_BASE")
    client.assert_no_model_force()
    return lock


def transport(req, **kw):
    global spent, extra
    with cv:
        # Protect the external no-context grade batches even during transient errors.
        hold = math.ceil(len(lines(D / "pre_x5.jsonl")) / 8) if ctx.tag.startswith("xbench:x5:") else 0
        if spent + extra >= LIMIT - 2 - hold:
            raise RuntimeError("paid ceiling")
        spent += 1
        num = spent
        body = json.loads(req.data)
        start = time.time()
        append(
            LOG,
            dict(
                id=num,
                start=iso(start),
                tag=ctx.tag,
                job=ctx.job,
                model=body["model"],
                cap=body["max_tokens"],
                sha256=hashlib.sha256(req.data).hexdigest(),
            ),
        )
    result = dict(id=num)
    try:
        decoded = invoke(body)
        result.update(route="cli", **{k: decoded[k] for k in ["turns", "cost_usd", "models", "error"]})
        if decoded["error"]:
            print("inference error", decoded["error"], flush=True)
        data = json.dumps(decoded).encode()
        result.update(
            model=decoded.get("model"),
            usage=decoded.get("usage"),
            stop=decoded.get("stop_reason"),
            raw="".join(b.get("text", "") for b in decoded.get("content", [])),
        )
        return io.BytesIO(data)
    except Exception as e:
        print(type(e).__name__, str(e)[:250], flush=True)
        result.update(status=getattr(e, "code", None), error=type(e).__name__)
        raise
    finally:
        with cv:
            extra += max(0, result.get("turns", 1) - 1)
            append(
                D / "responses.jsonl", dict(**result, end=iso(time.time()), seconds=time.time() - start)
            )


def logged(**kw):
    ctx.tag = kw["log_tag"]
    # Each pair needs at most 19 generation/X0-X4 calls before retries.
    # Keep a small retry pool independent of the original per-call retry cap.
    with cv:
        if isinstance(ctx.job, int) and ctx.job in reserved:
            reserved[ctx.job] -= 1
        slack = LIMIT - spent - extra - sum(max(0, v) for v in reserved.values())
    result = client.call(**kw, max_retries=min(2, max(0, slack - 10)))
    if result.error:
        print(result.error[:170], flush=True)
    with cv:
        append(
            D / "logical.jsonl",
            dict(
                job=ctx.job,
                tag=ctx.tag,
                end=iso(time.time()),
                attempts=result.attempts,
                usable=result.usable,
                reason=result.degraded_reason,
            ),
        )
    return result


class SchedulingPool(ThreadPoolExecutor):
    def map(self, fn, jobs):
        def run(job):
            k, j = job
            ctx.job = k
            try:
                fn(job)
            finally:
                with cv:
                    reserved.pop(k)
                    cv.notify_all()

        futures = []
        with cv:
            for job in jobs:
                # Reserve two X5 calls per active pair plus actual X4 survivors,
                # one grade per eight, and a retry margin. No partial pairs by design.
                while True:
                    n = len(reserved) + 1
                    x = len(lines(BENCH)) + 2 * n
                    budget = (
                        spent
                        + extra
                        + sum(max(0, v) for v in reserved.values())
                        + 19
                        + x
                        + math.ceil(x / 8)
                        + 10
                    )
                    if budget <= LIMIT and n <= WORKERS:
                        break
                    if not reserved:
                        return (f.result() for f in futures)
                    cv.wait()
                reserved[job[0]] = 19
                futures.append(self.submit(run, job))
        return (f.result() for f in futures)


def plan():
    src = json.loads((D / "all_pairs.json").read_text())
    pairs = src["test"]
    # One pair per host first, then full coverage of one fixed host per source.
    order = [p["conv"] for p in pairs[:12]]
    priority = [s + "1" for s in ["SE", "DC"]]
    new = pairs[:12]
    for group in [priority, [c for c in order if c not in priority]]:
        new.extend(p for p in pairs[12:] if p["conv"] in group)
    assert len({(p["conv"], *p["pair"]) for p in new}) == len(pairs) == 180
    (D / "pilot.json").write_text(json.dumps(dict(split="development", test=new), indent=1))


def audit(**kw):
    ctx.job = kw["prefix"].split("\n\nQUESTION: ")[-1].split("\nGOLD: ")[0]
    return logged(**kw)


def main():
    os.environ["MAAS_API_KEY"] = "local-cli-unused"
    os.environ.pop("MAAS_API_KEYS", None)
    _lock = acquire()
    urllib.request.urlopen = transport
    args = ["pilot", "--corpus", str(D / "corpus.jsonl"), "--workers", str(WORKERS)]
    if sys.argv[1] == "x5":
        if not (D / "pre_x5.jsonl").exists():
            shutil.copyfile(BENCH, D / "pre_x5.jsonl")
        x5.call = audit
        sys.argv = args + ["--bench", str(BENCH)]
        return x5.main()
    if (D / "pre_x5.jsonl").exists():
        raise RuntimeError("X5 has already started")
    if not LOG.exists():
        plan()
    build.call = logged
    build.ThreadPoolExecutor = SchedulingPool
    sys.argv = (
        args
        + [
            "--thread-pairs",
            str(D / "pilot.json"),
            "--kinds",
            "carry_over,collection,divergence",
            "--per-pair",
            "2",
            "--qid-prefix",
            "x3-",
            "--dedup-against",
            "data/xbench/cross_thread_bench_v2.jsonl",
            "--out",
            str(BENCH),
            "--stop-at",
            "160",
        ]
        + sys.argv[2:]
    )
    return build.main()


if __name__ == "__main__":
    sys.exit(main())
