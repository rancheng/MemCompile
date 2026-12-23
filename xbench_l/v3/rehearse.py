"""Disposable, network-blocked integration run with invented verdicts and no defect review."""

import argparse
import json
import re
import shutil
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xbench_l.v2.common import CHAT, count, encode, read
from xbench_l.v3 import (
    analysis,
    audit,
    build,
    common,
    evaluate,
    extract,
    gate_transport,
    ledger,
    overflow,
    sample,
    selection,
)
from xbench_l.v3.checks import evidence, full


class StubBook(gate_transport.GateLedger):
    current = threading.local()
    wrong_route = None

    def ask(self, job, phase, body, parser=str, **kwargs):
        if job == self.wrong_route and not self.by_job.get(job):
            assert phase == "verify"
            req = ledger.cli_request(body)
            raw = encode(req)
            for i in range(1, 7):
                self._invoke(job, phase, req, kwargs["n"], ledger.digest(raw), raw, i)
        return super().ask(job, phase, body, parser, **kwargs)

    def _invoke(self, job, phase, *args):
        self.current.job = job
        self.current.phase = phase
        self.current.fallback = job == self.wrong_route
        return super()._invoke(job, phase, *args)


def mock_response(envs, body, sparse=False):
    stage, job = StubBook.current.phase, StubBook.current.job
    if StubBook.current.fallback:
        return {
            "model": body["model"] + ",fixture-fallback",
            "turns": 2,
            "subtype": "success",
            "stop_reason": "end_turn",
            "content": [{"text": "Do not use this response."}],
        }
    text = body["messages"][-1]["content"]
    if stage.startswith("route_"):
        data = "READY"
    elif stage == "extract":
        name = job.split("/")[0]
        env, idx = name.removesuffix("-r").split("-p")
        e = envs[env]
        pair = dict(e.pairs)[int(idx)]
        ordinal = list(dict(e.pairs)).index(int(idx))
        rank = list(envs).index(env)
        facts = []
        for d in pair:
            u = min(e.by[d], key=lambda x: len(x["text"]))
            facts.append(
                {
                    "id": u["turn_id"],
                    "claim": "fixture " + d,
                    "field": d,
                    "span": u["text"][:15],
                }
            )
        kind = None
        if rank % 5 and ordinal == 0 and (rank < 8 or name.endswith("-r")):
            kind = "divergence" if rank % 7 == 0 else "carry_over"
        if rank % 5 and 1 <= ordinal <= 3 and not name.endswith("-r"):
            kind = "collection"
        if rank in (1, 2) and 1 <= ordinal <= 4 and not name.endswith("-r"):
            kind = "carry_over"
        if sparse:
            # Only one qualifying relation, on a DC start. No SE certificate is possible.
            kind = None
            if not name.endswith("-r"):
                if ordinal == 1:
                    kind = "collection"
                if rank == 1 and ordinal == 0:
                    kind = "carry_over"
        if rank == 0 and ordinal == 4 and not name.endswith("-r"):
            kind = "collection"
        data = {
            "sets": [{"subject": "invented", "kind": kind, "facts": facts}]
            if kind
            else []
        }
    elif stage == "write":
        name = job.split("/")[0]
        data = {
            "questions": [
                {
                    "question": f"Which two values apply to fixture {name}?",
                    "use": [1, 2],
                    "option": 1,
                }
            ]
        }
    elif stage == "topic":
        data = {"topic": "general fixture subject"}
    elif stage == "verify":
        data = {**evidence(), "incompatible": "Proposed kind: divergence" in text}
    elif stage.startswith(("x2", "x3")):
        data = "ANSWER: fixture"
    elif stage == "gate_judge":
        data = {"verdict": "YES" if "/x2_joint/" in job else "NO"}
    elif stage == "x4":
        data = {**full(), "incompatible": "PROPOSED KIND: divergence" in text}
    elif stage == "x5":
        data = {"verdict": "OK"}
    elif stage == "independence":
        parts = re.findall(
            r"^===== SOURCE (\d+) THREAD (\S+) =====\n\[([^\]]+)\]", text, re.MULTILINE
        )
        data = {"checks": [[int(j), "NO", tid] for j, _, tid in parts]}
    elif stage in ("sonnet", "opus_floor"):
        data = "Mock external answer"
    else:
        assert stage == "blind"
        data = [int(i % 5 != 0) for i in range(len(json.loads(text.splitlines()[-1])))]
    return {
        "model": body["model"],
        "usage": {"input_tokens": 130000, "output_tokens": 20},
        "cost_usd": 0.01,
        "turns": 1,
        "stop_reason": "end_turn",
        "subtype": "success",
        "error": "",
        "content": [{"text": data if isinstance(data, str) else encode(data)}],
    }


def local(_url, **kwargs):
    body = kwargs["json"]
    rendered = CHAT.render(
        messages=body["messages"], add_generation_prompt=True, enable_thinking=False
    )
    return SimpleNamespace(
        status_code=200,
        text=json.dumps(
            {
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": "Mock local answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": count(rendered), "completion_tokens": 3},
            }
        ),
    )


def simulate_overflow(book, extraction):
    """Use the real prompt builder, ledger, usage checks and archive in a temporary tree."""
    with patch.object(book, "ask", side_effect=ledger.Halt) as capture:
        try:
            extract.one(extraction, book)
        except ledger.Halt:
            pass
        assert capture.call_count == 1
        job, phase, original, _ = capture.call_args.args
        n = capture.call_args.kwargs["n"]
    body = ledger.cli_request(original)
    raw = encode(body)
    continuation = {
        "model": body["model"],
        "turns": 2,
        "subtype": "success",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": n},
    }
    with patch.object(
        ledger, "read_via_cli", side_effect=lambda _: continuation.copy()
    ):
        for i in range(overflow.PRIOR):
            book._invoke(job, phase, body, n, ledger.digest(raw), raw, i + 1)
    snap = {
        p.name: {"bytes": p.stat().st_size, "sha256": sample.sha(p)}
        for p in (ledger.CALLS, ledger.REPLIES)
    }
    common.record("before_overflow.json", {**snap, "attempts": len(book.calls)})
    overflow.pins(True)
    common.record("before_fallback.json", {**snap, "attempts": len(book.calls)})
    gate_transport.pins(True)


def run(sparse=False):
    real = sample.OUT
    with (
        tempfile.TemporaryDirectory(dir=real, prefix="offline-") as temp,
        ExitStack() as stack,
    ):
        tmp = Path(temp)
        shutil.copyfile(real / "sample.json", tmp / "sample.json")
        modules = [
            sample,
            common,
            ledger,
            overflow,
            gate_transport,
            extract,
            build,
            selection,
            evaluate,
            audit,
            analysis,
        ]
        for m in modules:
            for name, value in list(vars(m).items()):
                if isinstance(value, Path) and value.is_relative_to(real):
                    stack.enter_context(
                        patch.object(m, name, tmp / value.relative_to(real))
                    )
        assert ledger.CALLS.parent == evaluate.Q_CALLS.parent == common.OUT == tmp
        envs = common.environments()
        stack.enter_context(
            patch.object(
                ledger, "read_via_cli", lambda b: mock_response(envs, b, sparse)
            )
        )
        stack.enter_context(patch.object(evaluate.requests, "post", local))
        stack.enter_context(
            patch("subprocess.run", side_effect=AssertionError("unexpected subprocess"))
        )
        stack.enter_context(
            patch(
                "socket.socket.connect",
                side_effect=AssertionError("unexpected network"),
            )
        )
        stub = StubBook(True)
        extract.pins(True)
        extract.route(stub)
        extract.one(common.jobs(envs)[0], stub)
        assert len(stub.calls) == 2
        simulate_overflow(stub, common.jobs(envs)[1])
        stub.handle.close()
        book = StubBook(True)
        first = next(iter(envs.values()))
        book.wrong_route = f"v3-{first.env}-p{first.pairs[4][0]}-1/verify"
        result = build.build(book, envs)
        assert len(result) == 2 if sparse else len(result) >= 40
        assert read(tmp / "search.json")["targeted"]
        assert sum(c["phase"] == "topic" for c in book.calls.values()) == 195
        assert sum(c["max_tokens"] == overflow.CAP for c in book.calls.values()) == 1
        assert len(list((tmp / "overflow").glob("*.json"))) == 1
        (fallback,) = list((tmp / "fallback").glob("*.json"))
        assert len(read(fallback)["mixed_models"]) == 6
        blocked = tmp / "decisions" / (book.wrong_route.split("/")[0] + ".json")
        assert read(blocked)["rejected"] == "DEGRADED verify"
        book.handle.close()
        audit.audit(preflight=True, check_original=False)
        evaluation_book = StubBook(True)
        evaluate.evaluate(evaluation_book, envs)
        evaluation_book.handle.close()
        summary = audit.audit(check_original=False)
        assert summary["review"] == min(40, len(result))
        assert summary["grades"] == 6 * summary["eval_items"]
        assert summary["retained"] == len(result)
        assert summary["extras"] == 0 if sparse else summary["extras"] > 0
        shutil.copyfile(real / "supply.json", tmp / "supply.json")
        tables = analysis.analysis(envs)
        assert tables["panels"]["all"]["primary"]["questions"] == len(result)
        estimate = read(tmp / "projections.json")
        assert estimate["yields"]["all"]["retained"]["count"] == len(result)
        assert (
            estimate["yields"]["all"]["calls"] == summary["phases"]["build"]["charged"]
        )
        starts = estimate["targets"]["1000"]["construction"]["equal"]["starts"]
        if sparse:
            assert starts["SE"]["point"] == "infinite"
            assert starts["DC"]["point"] == 5000
            assert summary["all_gates_before_quota"] == 41
            assert summary["certified"] == 2
            assert (
                tables["decision"]["independent_review"]["status"]
                == "INSUFFICIENT SAMPLE"
            )
        else:
            assert starts["SE"]["point"] >= 167
        print("Passed disposable mock run, resume, preflight, replay and estimates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse", action="store_true", help="Simulate a quota shortfall")
    run(sparse=p.parse_args().sparse)
