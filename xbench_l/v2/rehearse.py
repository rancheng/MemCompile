"""Network-free integration rehearsal in a disposable private directory. No pilot ledger access."""

import json
import re
import shutil
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xbench_l.v2 import (
    analysis,
    audit,
    build,
    common,
    evaluate,
    extract,
    final,
    ledger,
    sample,
    sensitivity,
)
from xbench_l.v2 import review as sheet
from xbench_l.v2.checks import review
from xbench_l.v2.common import CHAT, count, encode


class StubBook(ledger.Ledger):
    """Expose only the mock transport's current job in each worker."""

    current = threading.local()

    def _invoke(self, job, phase, *args):
        self.current.job = job
        self.current.phase = phase
        return super()._invoke(job, phase, *args)


def mock_response(envs, body):
    stage = StubBook.current.phase
    job = StubBook.current.job
    text = body["messages"][-1]["content"]
    if isinstance(text, list):
        text = text[0]["text"]
    if stage == "extract":
        env, idx = job.split("/")[0].split("-p")
        e = envs[env]
        pair = dict(e.pairs)[int(idx)]
        ordinal = list(dict(e.pairs)).index(int(idx))
        facts = []
        for d in pair:
            u = min(e.by[d], key=lambda x: len(x["text"]))
            facts.append(
                {
                    "id": u["turn_id"],
                    "claim": "test value " + d,
                    "field": d,
                    "span": u["text"][:15],
                }
            )
        # Include a zero-yield host and a partial one in the test fixture.
        cap = 0 if env.endswith("12") else 2 if env.endswith("30") else 3
        data = {
            "sets": [{"subject": "test", "kind": "collection", "facts": facts}]
            if ordinal < cap
            else []
        }
    elif stage == "write":
        name = job.split("/")[0]
        data = {
            "questions": [
                {
                    "question": f"What two sample values are in example {name}?",
                    "use": [1, 2],
                    "option": 1,
                }
            ]
        }
    elif stage == "verify":
        data = review()
    elif stage.startswith("x2") or stage == "x3":
        data = "ANSWER: sample"
    elif stage == "gate_judge":
        data = {"verdict": "YES" if "/x2_joint/" in job else "NO"}
    elif stage in ("x4", "x5"):
        data = {"verdict": "OK"}
    elif stage == "independence":
        parts = re.findall(
            r"^===== SOURCE (\d+) THREAD (\S+) =====\n\[([^\]]+)\]", text, re.MULTILINE
        )
        data = {"checks": [[int(j), "NO", tid] for j, _, tid in parts]}
    elif stage == "sonnet":
        data = "Mock strong answer"
    else:
        assert stage == "blind"
        data = [int(i % 5 != 0) for i in range(len(json.loads(text.splitlines()[-1])))]
    return {
        "model": body["model"],
        "usage": {"input_tokens": 120000, "output_tokens": 20},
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


def run():
    real = sample.OUT
    with (
        tempfile.TemporaryDirectory(dir=real, prefix="offline-") as temp,
        ExitStack() as stack,
    ):
        tmp = Path(temp)
        shutil.copyfile(real / "sample.json", tmp / "sample.json")
        for m in (
            sample,
            common,
            ledger,
            extract,
            final,
            sheet,
            build,
            evaluate,
            audit,
            analysis,
            sensitivity,
        ):
            for name, value in list(vars(m).items()):
                if isinstance(value, Path) and value.is_relative_to(real):
                    stack.enter_context(
                        patch.object(m, name, tmp / value.relative_to(real))
                    )
        assert ledger.CALLS.parent == evaluate.Q_CALLS.parent == tmp
        envs = common.environments()
        for func in ("invoke", "read_via_cli"):
            stack.enter_context(
                patch.object(ledger, func, lambda b: mock_response(envs, b))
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
        book = StubBook(True)
        build.build(book, envs)
        book.handle.close()
        fixture = common.read(tmp / "membership.json")
        keys = sheet.order(fixture)
        for extra, group in ((False, keys[:30]), (True, keys[30:])):
            path = tmp / ("remainder_packets.tsv" if extra else "review_packets.tsv")
            path.write_text(
                "".join(
                    f"{j}\t{'b' if j % 10 == 0 else '-'}\t2\tMock review\n"
                    for j in range(31 if extra else 1, 1 + len(keys) if extra else 31)
                )
            )
            assert list(sheet.packet_lock(extra)) == group
        second = StubBook(True)
        evaluate.evaluate(second, envs)
        second.handle.close()
        audit.audit()
        tables = analysis.analysis()
        assert tables["all"]["by_version"]["v2"]["panels"]["all"]["n"] > 30
        scores = evaluate.keyed(tmp / "scores.jsonl", "key")
        for extra, group in ((False, keys[:30]), (True, keys[30:])):
            rows = []
            for j, k in enumerate(group, 31 if extra else 1):
                codes = "".join(
                    "-" if scores[name]["grade"] else "d" for name in sheet.keys(k)
                )
                if codes != "----":
                    rows.append(f"{j}\t{codes}\tMock discrepancy\n")
            (
                tmp / ("remainder_errors.tsv" if extra else "review_errors.tsv")
            ).write_text("".join(rows))
        assert final.inspection()["all"]["n"] == 30
        quality = common.read(tmp / "quality.json")
        assert quality["v2_sound"]["results"]["n"] == len(keys) - len(keys) // 10
        assert quality["discard_scenario"][0]["build"]["point"] >= 0
        final.export()
        print("Passed disposable mock integration and full offline replay")


if __name__ == "__main__":
    run()
