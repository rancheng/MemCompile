"""Offline tests of selection and blind-panel accounting. No HTTP calls."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from curve import choose, GRID
from verify_panel import compare, dispatch, specs, stage, verdicts, read_panel


def dummy_jobs():
    return [[((str(i), 101), stage.PING) for i in range(j, min(321, j+8))]
            for j in range(0, 321, 8)]


class Client:
    def __init__(self, fail):
        self.fail = fail
        self.calls = []

    def chat(self, messages, **opts):
        assert opts == dict(temperature=0, max_tokens=128)
        content = messages[0]["content"]
        data = json.loads(content.splitlines()[-1])
        assert all(set(item) == {"Question", "Candidate Answer", "Reference Answer"} for item in data)
        self.calls.append(messages)
        text = "[true]" if len(self.calls) <= self.fail else json.dumps([1] * len(data))
        return SimpleNamespace(raw=dict(model="claude-opus-5-5", choices=[
            dict(finish_reason="stop", message=dict(content=text))]))


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "meta.json").write_text("{}")
        (self.folder / "calls").mkdir()
        self.jobs = dummy_jobs()

    def invoke(self, client):
        with patch.object(stage.c, "OpenAICompatProvider", return_value=client), patch(
            "verify_panel.time.sleep"
        ), redirect_stdout(StringIO()):
            dispatch(self.folder, self.jobs)

    def test_budget_retries_and_resume(self):
        client = Client(3)
        self.invoke(client)
        self.assertEqual(len(client.calls), 45)
        self.assertEqual(client.calls[:4], [specs(self.jobs)[0]["messages"]]*4)
        self.invoke(client)
        self.assertEqual(len(client.calls), 45)
        panel = read_panel(self.folder)
        self.assertEqual(len(verdicts(self.jobs, panel["attempts"])), 321)
        panel["attempts"][-1]["keys"] = []
        with self.assertRaises(AssertionError):
            verdicts(self.jobs, panel["attempts"])

    def test_budget_stops_if_remaining_tasks_cannot_fit(self):
        client = Client(4)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                self.invoke(client)
        self.assertEqual(len(client.calls), 4)

    def test_transport_failure_is_charged_before_resume(self):
        client = Client(0)
        with patch.object(client, "chat", side_effect=TimeoutError) as chat:
            with self.assertRaisesRegex(RuntimeError, "transport"):
                self.invoke(client)
            chat.assert_called_once()
        first, = read_panel(self.folder)["attempts"]
        self.assertEqual(first["error"], "TimeoutError()")
        self.invoke(client)
        self.assertEqual(client.calls[0], first["messages"])
        self.assertEqual(len(read_panel(self.folder)["attempts"]), 43)

    def test_exact_proxy_boundaries(self):
        rows = [dict(n=n, hits=hits, complete=complete) for n, hits, complete in zip(
            GRID, [285, 295, 290, 286, 290, 290], [54, 55, 53, 54, 55, 55], strict=True)]
        self.assertEqual(choose(rows)["n"], 64)
        rows[0].update(hits=294)
        self.assertEqual(choose(rows)["n"], 16)

    def test_accuracy_override_requires_both_conditions(self):
        qs = [dict(qid=str(i), conv=str(i % 19)) for i in range(107)]
        keys = [(q["qid"], seed) for q in qs for seed in stage.SEEDS]
        base = {k: int(i < 196) for i, k in enumerate(keys)}
        self.assertEqual(compare(qs, base, base, 16)["ci95_pp"], [0., 0.])
        for lost, lower, expected in [(6, -6., 16), (7, -5., 16), (7, -5.01, 32)]:
            scores = dict(base)
            scores.update(dict.fromkeys(keys[:lost], 0))
            with patch("verify_panel.audit.interval", return_value=dict(lb95_pp=lower)):
                result = compare(qs, scores, base, 16)
                self.assertEqual(result["default"], expected)


if __name__ == "__main__":
    unittest.main()
