"""Offline regression and fault-injection checks. Never touches a model or a v1 file for writing."""

import copy
import json
import unittest
from collections import Counter

from memos_infinite.eval_instrument import _parse_opus_verdicts
from xbench_l.diagnosis.common import encode, keyed, rows
from xbench_l.v2.build import certify
from xbench_l.v2.common import (
    DEV,
    OPUS,
    ORACLE,
    Environment,
    environments,
    jobs,
    request,
)
from xbench_l.v2.extract import resolve
from xbench_l.v2.ledger import charge, validate
from xbench_l.v2.outside import coverage, independent, partition
from xbench_l.v2.questions import assemble, structured
from xbench_l.v2.verify import FACT_KEYS, PACKET_KEYS, parse_check, verification_input


def make_fixture():
    labels = [
        "garden-001",
        "garden-002",
        "garden-003",
        "garden-004",
        "garden-005",
        "garden-006",
    ]
    pair = labels[:2]
    color = ["ruby", "teal", "gold", "salmon", "pink", "olive"]
    by = {
        d: [
            {
                "turn_id": d + ":t1",
                "speaker": f"User{j:03d}",
                "text": f"[t1] User{j:03d}: My {j + 1} acre plot had {color[j]} markers.",
            }
        ]
        for j, d in enumerate(labels)
    }
    turns = {
        u["turn_id"]: u["text"] for units in reversed(list(by.values())) for u in units
    }
    e = Environment(
        "DEVFAKE",
        "fiction",
        labels[:4],
        [(0, pair)],
        by,
        turns,
        {d: 20 for d in labels},
    )
    group = {
        "kind": "collection",
        "subject": "plot markers",
        "context": [],
        "facts": [
            {
                "field": "1 acre",
                "id": pair[0] + ":t1",
                "claim": "One acre — ruby.",
                "span": "ruby",
            },
            {
                "field": "2 acres",
                "id": pair[1] + ":t1",
                "claim": "Two acres — teal.",
                "span": "teal",
            },
        ],
    }
    w = {
        "question": "Which two marker colours did the one- and two-acre plots have respectively?",
        "context": [],
        "use": [1, 2],
    }
    return e, group, w, pair


def review():
    return {
        "facts": [{"number": j, **dict.fromkeys(FACT_KEYS, True)} for j in (1, 2)],
        **dict.fromkeys(PACKET_KEYS, True),
        "note": "Both colours explicitly stated.",
        "lost": [1, 2],
    }


class Simulation:
    """No network. Simulate a clean pass or one named fault using the real parsers."""

    def __init__(self, fault=None):
        self.fault = fault
        self.n = 0
        self.phases = []

    def ask(self, job, phase, body, parser, **_kw):
        self.phases.append(phase)
        self.n += 1
        assert body["model"] == (OPUS if phase == "gate_judge" else ORACLE)
        if phase == "verify":
            obj = review()
            if self.fault in PACKET_KEYS:
                obj[self.fault] = False
            if self.fault in FACT_KEYS:
                obj["facts"][0][self.fault] = False
        elif phase.startswith("x2") or phase == "x3":
            obj = None
        elif phase == "gate_judge":
            label = job.split("/")[-2]
            obj = {
                "verdict": "YES"
                if ((label == "x2_joint") != (label == self.fault))
                else "NO"
            }
        elif phase == "x4":
            obj = {"verdict": "SINGLE_THREAD" if self.fault == "x4" else "OK"}
        elif phase == "x5":
            obj = {"verdict": "ADDS" if self.fault == "x5" else "OK"}
        else:
            assert phase == "independence"
            part = parser.args[1]
            obj = {"checks": [[j, "NO", d + ":t1"] for j, d in enumerate(part, 1)]}
            if self.fault == "uncertain":
                obj["checks"][0][1] = "UNCERTAIN"
            if self.fault == "missing" or (
                self.fault in ("split", "partialyes") and len(part) > 1
            ):
                obj["checks"].pop()
                if self.fault == "partialyes":
                    obj["checks"][0][1] = "YES"
        return {
            "call": self.n,
            "value": parser(encode(obj) if obj is not None else "ANSWER: ruby"),
        }


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        self.e, self.g, self.w, self.p = make_fixture()
        self.group = resolve(self.e, self.p, self.g)
        self.q = assemble(self.e, self.group, self.w, self.p, "v2-DEVFAKE-p0-1")

    def test_valid(self):
        book = Simulation()
        result = certify(self.e, self.q, [], book)
        self.assertEqual(result["rank"], 1)
        self.assertEqual(result["answer"], "One acre — ruby.\nTwo acres — teal.")
        self.assertEqual(Counter(book.phases)["gate_judge"], 4)
        self.assertIn(
            "X0 duplicate", certify(self.e, self.q, [result], book)["rejected"]
        )

    def test_questions(self):
        for bad in (
            {"question": "Which colours?"},
            {"question": "What two threads?"},
            {"use": [2]},
            {"use": [1, 1]},
            {"use": [1, 2, 3]},
            {"context": ["garden-003:t1"]},
        ):
            with self.subTest(bad=bad):
                row = assemble(self.e, self.group, {**self.w, **bad}, self.p, "id")
                self.assertIn("rejected", row)
        self.e.turns["garden-001:t1"] += " unreachable" * 4000
        self.assertEqual(
            assemble(self.e, self.group, self.w, self.p, "id")["rejected"],
            "X1 oversize",
        )

    def test_redundant_context_and_fences(self):
        writer = {**self.w, "context": self.q["support_turns"] * 2}
        self.assertEqual(
            assemble(self.e, self.group, writer, self.p, self.q["qid"]), self.q
        )
        self.assertEqual(structured('```json\n{"x":1}'), {"x": 1})
        for bad in (
            '```json\n{"x":1',
            '```json\n{"x":1}{"y":2}',
            '```json\n{"x":2,"x":1}',
        ):
            with self.assertRaises(ValueError):
                structured(bad)

    def test_ids(self):
        for bad in (
            {"id": "garden-003:t1"},
            {"id": "garden-001:t6"},
            {"span": "Ruby"},
            {"span": "not stated"},
        ):
            group = copy.deepcopy(self.g)
            group["facts"][0].update(bad)
            self.assertIn("invalid", resolve(self.e, self.p, group))
        self.assertIn(
            "invalid", resolve(self.e, self.p, {**self.g, "facts": self.g["facts"] * 3})
        )

    def test_packet(self):
        text = verification_input(self.q, self.e.turns)
        user = request(self.q, self.e.turns)[0]["messages"][1]["content"]
        self.assertIn(user, text)
        self.assertLess(user.index("teal"), user.index("ruby"))
        self.assertNotIn("garden-003", text)
        self.assertNotIn("One acre — ruby.", user)
        self.assertEqual(
            parse_check(self.q, encode({**review(), "lost": [1, 1]}))["failures"],
            ["necessity witnesses"],
        )
        with self.assertRaises(ValueError):
            parse_check(self.q, encode({**review(), "facts": []}))

    def test_rejections(self):
        for fault in (
            *FACT_KEYS,
            *PACKET_KEYS,
            "x2_single_0",
            "x2_single_1",
            "x2_joint",
            "x3",
            "x4",
            "x5",
            "uncertain",
            "missing",
            "partialyes",
        ):
            with self.subTest(fault=fault):
                self.assertIn(
                    "rejected", certify(self.e, self.q, [], Simulation(fault))
                )

    def test_bad_coverage(self):
        good = [[1, "NO", self.p[0] + ":t1"], [2, "NO", self.p[1] + ":t1"]]
        for bad in (
            good[:1],
            good * 2,
            good[::-1],
            [[True, "NO", good[0][2]], good[1]],
            [[1, "NO", self.p[0]], good[1]],
            [[1, "NO", good[1][2]], good[1]],
        ):
            self.assertFalse(
                coverage(self.e, self.p, json.dumps({"checks": bad}))["complete"]
            )
        docs = list(self.e.by)[2:]
        result = independent(self.e, self.q, Simulation("split"), docs)
        self.assertEqual(result["verdict"], "NO")
        self.assertEqual(set(result["checks"]), set(docs))
        self.assertEqual(sum(not v["complete"] for v in result["attempts"]), 2)
        self.assertEqual(
            independent(self.e, self.q, Simulation("missing"), docs)["verdict"],
            "UNUSABLE",
        )
        self.assertEqual(
            independent(self.e, self.q, Simulation("partialyes"), docs)["verdict"],
            "YES",
        )

    def test_transport(self):
        self.assertEqual(
            list(map(charge, [None, {}, {"turns": 0}, {"turns": 2}])), [2, 1, 1, 2]
        )
        good = {
            "model": ORACLE,
            "turns": 1,
            "stop_reason": "end_turn",
            "usage": {"cache_read_input_tokens": 110},
            "content": [{"text": "pass"}],
        }
        self.assertFalse(validate(good, ORACLE, 100))
        for bad in (
            {"turns": 2},
            {"model": OPUS},
            {"usage": {}},
            {"stop_reason": "max_tokens"},
            {"content": [{"text": ""}]},
        ):
            self.assertTrue(validate({**good, **bad}, ORACLE, 100))
        with self.assertRaises(ValueError):
            _parse_opus_verdicts("[0, true]", 2)


def reference_check():
    envs = environments()
    qs = {r["qid"]: r for r in rows(DEV / "questions.jsonl") if r["conv"] in envs}
    scores = keyed(DEV / "scores.jsonl", "key")
    n = 0
    for c in rows(DEV / "local_calls.jsonl"):
        s = scores[c["key"]]
        if s["qid"] not in qs:
            continue
        q = qs[s["qid"]]
        body, cost = request(q, envs[q["conv"]].turns, s["mode"], s["seed"])
        assert body == c["body"] and cost == s["prompt_tokens"]
        n += 1
    assert n == 4 * len(qs)
    parts = [
        (e, p)
        for e, _, pair in jobs(envs)
        for p in partition(e, [d for d in e.by if d not in pair])
    ]
    assert (
        max(len(p) for _, p in parts) <= 16
        and max(e.weight(p) for e, p in parts) <= 40000
    )
    print(
        "Verified",
        n,
        "matched v1 request bodies and input counts, plus",
        len(parts),
        "hypothetical outside partitions",
    )


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(OfflineChecks)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    reference_check()
