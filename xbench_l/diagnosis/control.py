"""Tool-free strong control and blind grades. Offline unless --execute is given."""

import argparse
import fcntl
import json
import os
import random
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from memos_infinite.eval_instrument import _parse_opus_verdicts
from xbench_l.claude_transport import invoke
from xbench_l.diagnosis.common import (
    OPUS,
    OUT,
    STRONG,
    dev_data,
    encode,
    grade_prompt,
    keyed,
    native,
    save,
    sha,
)

CALLS = OUT / "control_calls.jsonl"
REPLIES = OUT / "control_replies.jsonl"
READER_CAP = 4096
EFFORT = "medium"
SHUFFLE = 20261214


def read_via_cli(body):
    """XBench-L Claude shim with --system-prompt set to the recorded 9B instruction.

    The stock shim hardcodes a generic system prompt. Keep its single-turn
    isolation and controls, changing only the prompt to preserve the two roles.
    Pass neither the item ID nor any other data to the CLI.
    """
    system, user = body["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    args = [
        "claude",
        "-p",
        "--model",
        body["model"],
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--max-turns",
        "1",
        "--effort",
        body["output_config"]["effort"],
        "--system-prompt",
        system["content"],
    ]
    env = dict(
        os.environ,
        CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(body["max_tokens"]),
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK="1",
        CLAUDE_CODE_MAX_RETRIES="0",
    )
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            args,
            env=env,
            cwd=td,
            timeout=360,
            capture_output=True,
            check=False,
            text=True,
            input=user["content"],
        )
    if not proc.stdout.strip():
        raise RuntimeError(f"empty CLI stdout, return code {proc.returncode}")
    obj = json.loads(proc.stdout)
    models = obj.get("modelUsage", {})
    error = proc.returncode or obj.get("is_error")
    return {
        "model": ",".join(models),
        "usage": obj.get("usage"),
        "stop_reason": obj.get("stop_reason"),
        "turns": obj.get("num_turns"),
        "cost_usd": obj.get("total_cost_usd"),
        "models": models,
        "error": obj.get("result", "")[:250] if error else "",
        "returncode": proc.returncode,
        "subtype": obj.get("subtype"),
        "content": [{"text": obj.get("result", "")}],
    }


def append(path, **record):
    with path.open("a") as f:
        print(
            encode(dict(time=datetime.now(timezone.utc).isoformat(), **record)), file=f
        )
        f.flush()
        os.fsync(f.fileno())


def parse(body, r, n):
    if r.get("model") != body["model"] or r.get("returncode"):
        raise ValueError("invalid transport/model")
    reason = r.get("stop_reason")
    text = r["content"][0]["text"]
    if body["model"] == STRONG:
        # Some interrupted streams reported two internal turns despite --max-turns 1.
        # The first logger flagged these with a copy of the returned answer as "error".
        # Keep the sole delivered candidate. Do not resample it. Flag and count all turns.
        if (
            not r["turns"]
            or r["subtype"] != "success"
            or (r["error"] and not (r["turns"] > 1 and r["error"] == text[:250]))
        ):
            raise ValueError("invalid reader result")
        if reason not in ("end_turn", "refusal", "max_tokens") or (
            not text.strip() and reason == "end_turn"
        ):
            raise ValueError("unusable reader response")
        return text
    if reason != "end_turn" or r.get("turns") != 1 or r["error"]:
        raise ValueError("unusable judge response")
    return _parse_opus_verdicts(text, n)


class Ledger:
    """Single process, prelogged invocations, identical retries, replay by request hash."""

    def __init__(self, execute):
        self.execute = execute
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.calls = keyed(CALLS, "id") if CALLS.exists() else {}
        self.replies = keyed(REPLIES, "id") if REPLIES.exists() else {}
        assert (
            self.calls.keys()
            == self.replies.keys()
            == set(range(1, len(self.calls) + 1))
        )
        self.seen = set()

    def run(self, task):
        job, keys, body = task
        digest = sha(encode(body))
        with self.lock:
            self.seen.add(job)
            past = [c for c in self.calls.values() if c["job"] == job]
        for i in range(3):
            if i < len(past):
                c = past[i]
                assert (
                    c["sha256"] == digest and c["request"] == body and c["keys"] == keys
                )
                assert c["attempt"] == i + 1
                r = self.replies[c["id"]]["response"]
                num = c["id"]
            else:
                if not self.execute or self.stop.is_set():
                    raise RuntimeError(f"No cached response for {job}")
                if i:
                    time.sleep(4 * i)
                with self.lock:
                    if self.stop.is_set() or len(self.calls) >= 265:
                        raise RuntimeError("Check ledger before continuing")
                    num = len(self.calls) + 1
                    c = {
                        "id": num,
                        "job": job,
                        "attempt": i + 1,
                        "keys": keys,
                        "request": body,
                        "sha256": digest,
                    }
                    append(CALLS, **c)
                    self.calls[num] = c
                start = time.monotonic()
                try:
                    r = read_via_cli(body) if body["model"] == STRONG else invoke(body)
                except Exception as exc:  # noqa: BLE001 - record all CLI failures against the charge
                    r = {"transport": type(exc).__name__, "error": str(exc)[:250]}
                with self.lock:
                    row = {
                        "id": num,
                        "seconds": round(time.monotonic() - start, 3),
                        "response": r,
                    }
                    self.replies[num] = row
                    append(REPLIES, **row)
                    if num % 10 == 0:
                        print("Returned", len(self.replies), flush=True)
            try:
                result = parse(body, r, len(keys))
            except ValueError:
                print("Unusable", num, r.get("stop_reason"), r.get("model"), flush=True)
                # Never regenerate an answer after seeing it, even on an unexpected stop.
                no_generation = (
                    r.get("returncode")
                    and not (r.get("usage") or {}).get("output_tokens")
                    and r.get("error", "").startswith("API Error:")
                )
                if (
                    body["model"] == STRONG
                    and not no_generation
                    and r.get("content", [{}])[0].get("text", "").strip()
                ):
                    self.stop.set()
                    raise
                continue
            assert len(past) <= i + 1
            return num, result
        self.stop.set()
        raise RuntimeError(f"Failed {job}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument(
        "--first", action="store_true", help="First question only. No grading."
    )
    ap.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    args = ap.parse_args(argv)
    if args.execute:
        assert not os.environ.get("MAAS_MODEL_FORCE")
    OUT.mkdir(exist_ok=True)
    handle = (OUT / "control.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX if args.execute else fcntl.LOCK_SH)
    qs, messages, qwen = dev_data()
    ledger = Ledger(args.execute)
    ids = sorted(qs)
    if args.first:
        ids = ids[:1]
    tasks = [
        (
            k,
            [k],
            {
                "model": STRONG,
                "max_tokens": READER_CAP,
                "output_config": {"effort": EFFORT},
                "messages": messages[k],
            },
        )
        for k in ids
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        answers = {}
        for k, (num, text) in zip(ids, pool.map(ledger.run, tasks), strict=True):
            r = ledger.replies[num]["response"]
            assert not any(r["usage"].get("server_tool_use", {}).values())
            answers[k] = {
                "qid": k,
                "model": STRONG,
                "answer": text,
                "call_id": num,
                "cli_turns": r["turns"],
                "message_sha256": sha(encode(messages[k])),
                "finish": r["stop_reason"],
            }
        print(
            "Readers",
            len(answers),
            Counter(a["finish"] for a in answers.values()),
            flush=True,
        )
        if args.first:
            return
        save("strong_answers.jsonl", answers.values(), jsonl=True)
        random.Random(SHUFFLE).shuffle(ids)
        tasks = []
        for i in range(0, len(ids), 8):
            batch = ids[i : i + 8]
            task = grade_prompt(qs, batch, [answers[k]["answer"] for k in batch])
            tasks.append((f"blind-{i // 8:02}", batch, native(OPUS, 4000, "low", task)))
        for (_, batch, _), (num, verdicts) in zip(
            tasks, pool.map(ledger.run, tasks), strict=True
        ):
            for j, (k, v) in enumerate(zip(batch, verdicts, strict=True)):
                answers[k].update(grade=v, judge_call=num, judge_index=j)
    assert ledger.seen == {c["job"] for c in ledger.calls.values()}
    save("strong_grades.jsonl", answers.values(), jsonl=True)
    counts = Counter(
        (sum(a["grade"] for a in qwen[k]) >= 2, v["grade"]) for k, v in answers.items()
    )
    print(
        "Cross tab (9B majority, strong)",
        counts,
        "Total invocations",
        len(ledger.calls),
    )


if __name__ == "__main__":
    main()
