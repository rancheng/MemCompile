"""One writer, pre-debit observable external requests, replay successful responses on restart."""

import fcntl
import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from ram import client
from scripts import build_cross_thread_bench as v3
from xbench_l.claude_transport import invoke
from xbench_l.dev_common import digest, lines
from xbench_l.dev_prepare import BATCH
from xbench_l.dev_sources import D, log, read

LIMIT = 9000
WORKERS = 12
local = threading.local()
lock = threading.Lock()
cache = {}
spent = 0
misses = 0
active = 0
stop = threading.Event()


class Halt(BaseException):
    """Must propagate through the historical client's transport exception handler."""


def acquire():
    global spent
    file = (D / "lock").open("a")
    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    client.assert_no_model_force()
    assert not os.getenv("RAM_OPENAI_BASE")
    os.environ["MAAS_API_KEY"] = "local-cli-unused"
    os.environ.pop("MAAS_API_KEYS", None)
    calls = {r["id"]: r for r in lines(D / "calls.jsonl")}
    assert set(calls) == set(range(1, len(calls) + 1))
    spent = len(calls)
    seen = set()
    for r in lines(D / "responses.jsonl"):
        assert r["id"] not in seen
        seen.add(r["id"])
        c = calls[r["id"]]
        spent += max(0, (r.get("turns") or 1) - 1)
        if r.get("valid"):
            cache[c["job"], c["sha256"]] = r
    spent += len(calls) - len(seen)  # also reserve a second turn on unknown outcomes
    urllib.request.urlopen = transport
    return file


def transport(req, **kwargs):
    global active, misses, spent
    h = hashlib.sha256(req.data).hexdigest()
    body = json.loads(req.data)
    with lock:
        if (local.job, h) in cache:
            r = cache[local.job, h]
            log("replay", job=local.job, id=r["id"])
            return io.BytesIO(json.dumps(r).encode())
        if (
            stop.is_set()
            or (D / "PAUSE").exists()
            or misses >= 18
            or spent + active + 2 > LIMIT - 10
        ):
            stop.set()
            raise Halt(
                f"stop: spent={spent}, consecutive errors={misses}, active={active}"
            )
        active += 1
        spent += 1
        transport.num += 1
        num = transport.num
        started = time.time()
        log(
            "calls",
            id=num,
            job=local.job,
            tag=local.tag,
            model=body["model"],
            cap=body["max_tokens"],
            sha256=h,
            bytes=len(req.data),
        )
    result = {"valid": False}
    try:
        result.update(invoke(body))
        valid = (
            not result["error"]
            and result["model"] == body["model"]
            and result["turns"] == 1
            and result["stop_reason"] == "end_turn"
            and bool(result["content"][0]["text"].strip())
        )
        result["valid"] = valid
        if not valid:
            print(
                "unusable",
                num,
                result.get("model"),
                result.get("error", "")[:80],
                flush=True,
            )
            return io.BytesIO(b'{"content":[]}')
        return io.BytesIO(json.dumps(result).encode())
    except Exception as e:
        result["error"] = repr(e)[:300]
        print("error", num, result["error"], flush=True)
        raise
    finally:
        with lock:
            spent += max(0, (result.get("turns") or 1) - 1)
            active -= 1
            misses = 0 if result["valid"] else misses + 1
            log("responses", id=num, seconds=time.time() - started, **result)
            if num % 50 == 0:
                print("charged", spent, flush=True)


def logged(**kw):
    local.tag = kw["log_tag"]
    r = client.call(**kw, max_retries=2)
    log(
        "logical",
        job=local.job,
        tag=local.tag,
        attempts=r.attempts,
        usable=r.usable,
        reason=r.degraded_reason,
    )
    return r


class Pool(ThreadPoolExecutor):
    def map(self, fn, jobs):
        def run(job):
            k, j = job
            local.job = j["conv"] + f"/p{k}"
            if not stop.is_set():
                fn(job)

        return super().map(run, jobs)


def build(base):
    plan = read(base / "plan.json")
    assert plan["corpus_sha256"] == digest((base / "corpus.jsonl").read_text())
    v3.ThreadPoolExecutor = Pool
    v3.call = logged
    out = base / "pre_x5.jsonl"
    ledger = base / "pre_x5.jsonl.pairs.jsonl"
    for i in range(3):
        if len(list(lines(ledger))) == len(plan["test"]):
            break
        sys.argv = [
            "dev",
            "--corpus",
            str(base / "corpus.jsonl"),
            "--workers",
            str(WORKERS),
            "--thread-pairs",
            str(base / "plan.json"),
            "--kinds",
            "carry_over,collection,divergence",
            "--per-pair",
            "2",
            "--qid-prefix",
            "x3-",
            "--dedup-against",
            "data/xbench/cross_thread_bench_v2.jsonl",
            "--out",
            str(out),
            "--done-marker",
            "DEV_DONE",
        ]
        if not v3.main():
            break
        time.sleep(10)
    done = {(x["conv"], tuple(x["pair"])) for x in lines(ledger)}
    if done != {(x["conv"], tuple(x["pair"])) for x in plan["test"]}:
        raise RuntimeError("unresolved generator calls")


def start():
    file = acquire()
    transport.num = sum(1 for r in lines(D / "calls.jsonl"))
    print("prior charges", spent, flush=True)
    return file


if __name__ == "__main__":
    handle = start()
    build(BATCH / sys.argv[1])
