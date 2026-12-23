"""Single-writer, replayable Claude requests with a shared pre-debited ceiling."""

import fcntl
import gzip
import json
import os
import threading
import time
from collections import defaultdict

from ram.client import assert_no_model_force
from xbench_l.claude_transport import invoke
from xbench_l.diagnosis.common import STRONG, encode, rows
from xbench_l.diagnosis.control import read_via_cli
from xbench_l.v2.common import OUT, append, digest

LIMIT = 4500
# 180 is the absolute maximum number of items to read. Reserve room for
# 180 Sonnet + 113 blind calls, retries and multi-turn CLI responses.
BUILD_LIMIT = 4050
CALLS = OUT / "calls.jsonl"
REPLIES = OUT / "responses.jsonl"


class Halt(RuntimeError):
    """Do not convert an outage or a ceiling into evidence against a candidate."""


class Malformed(ValueError):
    """A model returned content without a usable structured result."""


def charge(reply):
    return 2 if reply is None else max(1, reply.get("turns") or 1)


def usage(r):
    return sum(
        (r.get("usage") or {}).get(k) or 0
        for k in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
    )


def acquire(write):
    f = (OUT / "pilot.lock").open("a")
    fcntl.flock(f, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    if write:
        assert_no_model_force()
        if os.getenv("RAM_OPENAI_BASE"):
            raise Halt("Unexpected override")
    return f


def load_log(path):
    if not path.exists():
        return {}
    result = {}
    for r in rows(path):
        assert r["id"] not in result
        result[r["id"]] = r
    return result


def request_path(h):
    return OUT / "requests" / (h + ".json.gz")


def store_request(h, raw):
    p = request_path(h)
    if not p.exists():
        tmp = p.with_suffix(".part")
        with tmp.open("wb") as f:
            f.write(gzip.compress(raw.encode(), compresslevel=2, mtime=0))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(p)
    else:
        assert gzip.decompress(p.read_bytes()).decode() == raw


def load_request(h):
    raw = gzip.decompress(request_path(h).read_bytes()).decode()
    assert digest(raw) == h
    return json.loads(raw)


def validate(r, model, n):
    # Usability is checked before content parsing. A semantic NO is usable.
    if r.get("model") != model:
        return "model or transport"
    if r.get("error") or not r.get("turns") or r.get("returncode"):
        return "transport"
    if any(((r.get("usage") or {}).get("server_tool_use") or {}).values()):
        return "tools"
    if model == STRONG:
        if r.get("subtype") != "success" or r["stop_reason"] not in (
            "end_turn",
            "refusal",
            "max_tokens",
        ):
            return "reader stop"
    elif r.get("turns") != 1 or r.get("stop_reason") != "end_turn":
        return "stop or turns"
    if r.get("stop_reason") == "end_turn" and not r["content"][0]["text"].strip():
        return "empty"
    if n and usage(r) < 0.55 * n:
        return "short input"
    return ""


class Ledger:
    def __init__(self, execute):
        self.handle = acquire(execute)
        self.execute = execute
        self.mutex = threading.Lock()
        self.stop = threading.Event()
        self.calls = load_log(CALLS)
        self.replies = load_log(REPLIES)
        assert self.calls.keys() == set(range(1, len(self.calls) + 1))
        assert self.replies.keys() <= self.calls.keys()
        self.by_job = defaultdict(list)
        self.used = set()
        for i, c in self.calls.items():
            self.by_job[c["job"]].append(i)
        self.spent = sum(charge(self.replies.get(i)) for i in self.calls)
        self.streak = 0
        self.pending = 0
        if execute:
            (OUT / "requests").mkdir(exist_ok=True)
        print(
            "Ledger",
            self.spent,
            "charges,",
            len(self.calls) - len(self.replies),
            "unresolved",
            flush=True,
        )

    def _invoke(self, job, phase, body, n, h, raw, attempt):
        model = body["model"]
        evaluating = phase in ("sonnet", "blind")
        cap = LIMIT if evaluating else BUILD_LIMIT
        with self.mutex:
            if not self.execute:
                raise Halt(f"Missing cached request for {job}")
            if evaluating != (OUT / "membership.json").exists():
                raise Halt(f"Unexpected request across membership boundary {phase}")
            if (
                self.stop.is_set()
                or (OUT / "PAUSE").exists()
                or self.streak >= 15
                or self.spent + self.pending + 2 > cap - 4
            ):
                self.stop.set()
                raise Halt(
                    f"Paused {job}, charged {self.spent}, pending {self.pending}, streak {self.streak}"
                )
            assert (model == STRONG) == (phase == "sonnet")
            store_request(h, raw)
            num = len(self.calls) + 1
            c = {
                "id": num,
                "job": job,
                "phase": phase,
                "attempt": attempt,
                "model": model,
                "sha256": h,
                "max_tokens": body["max_tokens"],
                "effort": body["output_config"]["effort"],
                "expected_input": n,
                "bytes": len(raw.encode()),
            }
            append(CALLS, c)
            self.spent += 1
            self.pending += 1
            self.calls[num] = c
            self.by_job[job].append(num)
        start = time.monotonic()
        try:
            r = read_via_cli(body) if model == STRONG else invoke(body)
        except Exception as ex:  # noqa: BLE001 - debit and record all transport exceptions
            r = {"transport": type(ex).__name__, "error": str(ex)[:300]}
        with self.mutex:
            r.update(id=num, seconds=round(time.monotonic() - start, 3))
            append(REPLIES, r)
            self.replies[num] = r
            self.pending -= 1
            self.spent += charge(r) - 1
            problem = validate(r, model, n)
            self.streak = self.streak + 1 if problem else 0
            if num % 25 == 0 or (problem and self.streak >= 4):
                print(
                    f"paid {self.spent}  pending {self.pending}  {job}  {problem}",
                    flush=True,
                )
            if problem == "tools" or (
                problem and r.get("model") and model not in r["model"].split(",")
            ):
                self.stop.set()
                raise Halt(f"Check model/tool use on call {num}")
        return num

    def ask(self, job, phase, body, parser=str, *, n=0, formats=2):
        """Retry infrastructure failures or broken schema, never an adverse verdict."""
        raw = encode(body)
        h = digest(raw)
        with self.mutex:
            past = self.by_job[job].copy()
        malformed = 0
        for i in range(max(6, len(past) + 1)):
            if i < len(past):
                num = past[i]
                c = self.calls[num]
                assert (c["sha256"], c["attempt"], c["phase"], c["expected_input"]) == (
                    h,
                    i + 1,
                    phase,
                    n,
                ), job
            else:
                if i and self.execute:
                    self.stop.wait(min(12, i * 2))
                num = self._invoke(job, phase, body, n, h, raw, i + 1)
            with self.mutex:
                self.used.add(num)
            r = self.replies.get(num)
            if r is None:
                if phase == "sonnet":
                    raise Halt(f"Inspect unpaired reader request {num}")
                continue
            problem = validate(r, body["model"], n)
            if problem:
                if (
                    phase == "sonnet"
                    and (r.get("content") or [{}])[0].get("text", "").strip()
                ) and not (
                    r.get("returncode")
                    and not (r.get("usage") or {}).get("output_tokens")
                    and r.get("error", "").startswith("API Error:")
                ):
                    raise Halt(f"Inspect reader output {num} without resampling")
                continue
            try:
                value = parser(r["content"][0]["text"])
            except (ValueError, KeyError, TypeError, IndexError) as ex:
                malformed += 1
                if self.execute and i >= len(past):
                    print("schema", job, num, type(ex).__name__, flush=True)
                if malformed >= formats:
                    raise Malformed(
                        f"{job} invalid after {malformed} delivered reports"
                    ) from ex
                continue
            assert len(past) <= i + 1, job
            return {"call": num, "value": value}
        self.stop.set()
        raise Halt(f"Transport could not complete {job}, charged {self.spent}")
