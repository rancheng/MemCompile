"""Offline fixtures for changes from v2. No reader stores or model calls."""

import copy
import json
import random
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from xbench_l.diagnosis.common import encode, native
from xbench_l.v2.checks import make_fixture, review
from xbench_l.v2.common import OPUS, ORACLE, READER, WRITER, digest, request
from xbench_l.v2.extract import resolve
from xbench_l.v2.outside import partition
from xbench_l.v2.questions import assemble
from xbench_l.v3.analysis import relation_limits
from xbench_l.v3.build import certify, novel
from xbench_l.v3.common import SECOND, environments, jobs
from xbench_l.v3.extract import parse_topic
from xbench_l.v3.gates import parse_packet, parse_x4
from xbench_l.v3.ledger import cli_request, expected_model
from xbench_l.v3.overflow import PRIOR, eligible
from xbench_l.v3.project import forecasts, pooled_starts, pooled_yield
from xbench_l.v3.sample import N_PAIRS
from xbench_l.v3.selection import packet, quota
from xbench_l.v3.statistics import decision, weights
from xbench_l.v3.supply import dc_capacity, pack_site


def evidence():
    report = review()
    for f in report["facts"]:
        f["hidden"] = True
    return {**report, "premises": True, "kind_valid": True, "incompatible": False}


def full():
    return {
        "verdict": "OK",
        "topics_ok": True,
        "kind_valid": True,
        "incompatible": False,
        "no_stem_leak": True,
        "premises": True,
        "note": "Each value only on its own plot.",
        "removals": [
            {"lost": 1, "why": "Missing ruby"},
            {"lost": 2, "why": "Missing teal"},
        ],
    }


class Fixture:
    def __init__(self, fault=None):
        self.fault = fault
        self.data = {}

    def ask(self, job, phase, body, parser, **_kw):
        assert body["model"] == expected_model(phase) != READER
        assert job not in self.data
        self.data[job] = cli_request(body)
        if phase == "verify":
            obj = evidence()
            if self.fault in obj:
                obj[self.fault] = False
            if self.fault in obj["facts"][0]:
                obj["facts"][0][self.fault] = False
        elif phase == "x4":
            obj = full()
            if self.fault == "x4":
                obj["verdict"] = "SINGLE_THREAD"
            if self.fault in obj:
                obj[self.fault] = False
        elif phase == "x5":
            obj = {"verdict": "ADDS" if self.fault == "x5" else "OK"}
        elif phase in ("x3", "x3_second") or phase.startswith("x2_"):
            obj = None
        elif phase == "gate_judge":
            k = job.split("/")[-2]
            v = "YES" if (k == "x2_joint") != (k == self.fault) else "NO"
            obj = {"verdict": "ABSTAIN" if self.fault == "refusal" else v}
        else:
            assert phase == "independence"
            part = parser.args[1]
            obj = {"checks": [[idx, "NO", d + ":t1"] for idx, d in enumerate(part, 1)]}
            if self.fault in ("uncertain", "yes"):
                obj["checks"][0][1] = self.fault.upper()
            if self.fault == "missing":
                obj["checks"].pop()
        raw = (
            encode(obj)
            if obj
            else "I cannot verify attribution.\nANSWER: ruby and teal."
        )
        return {"call": len(self.data), "value": parser(raw)}


class Offline(unittest.TestCase):
    def setUp(self):
        e, group, w, pair = make_fixture()
        e.env = "DEVSE01"
        self.e = e
        self.group = resolve(e, pair, group)
        self.q = assemble(e, self.group, w, pair, "v3-DEVSE01-p0-1")
        self.p = pair
        self.hints = {
            d: parse_topic(encode({"topic": f"neutral garden subject {i}"}))
            for i, d in enumerate(pair)
        }

    def test_new_gates_and_message_isolation(self):
        mock = Fixture()
        result = certify(self.e, self.q, [], self.hints, mock)
        self.assertNotIn("rejected", result)
        cert = result["certification"]
        self.assertEqual(cert["joint"]["verdict"], "YES")
        self.assertEqual(len(cert["x2"]), 4)
        ads = {k.split("/", 1)[1]: v for k, v in mock.data.items()}
        text = {k: v["messages"][-1]["content"] for k, v in ads.items()}
        for m in request(self.q, self.e.turns)[0]["messages"]:
            self.assertIn(m["content"], text["verify"])
        self.assertNotIn("garden-003", text["verify"])
        self.assertNotIn("neutral garden subject", text["verify"])
        for i, d in enumerate(self.p):
            other = self.p[1 - i]
            for kind in ("single", "hint"):
                prompt = text[f"x2_{kind}_{i}"]
                self.assertIn(self.q["question"], prompt)
                self.assertIn(self.e.show(d), prompt)
                self.assertNotIn(other, prompt)
                self.assertNotIn(self.hints[d], prompt)
                self.assertEqual(self.hints[other] in prompt, kind == "hint")
        self.assertEqual(ads["x3"]["model"], ORACLE)
        self.assertEqual(ads["x3_second"]["model"], SECOND)
        self.assertEqual(text["x3"], text["x3_second"])
        self.assertIn(self.q["question"], text["x3"])
        self.assertNotIn("garden-", text["x3"])
        self.assertNotIn("teal", text["x3"])
        self.assertIn("cannot verify attribution", text["x2_single_0/judge"])
        self.assertEqual(sum(k.endswith("/judge") for k in ads), 7)
        self.assertTrue(
            all(v["model"] == OPUS for k, v in ads.items() if k.endswith("/judge"))
        )
        self.assertIn(
            "duplicate",
            certify(self.e, self.q, [result], self.hints, Fixture())["rejected"],
        )

    def test_each_failure_blocks(self):
        for fault in (
            "stated",
            "atomic",
            "requested",
            "hidden",
            "both",
            "sufficient",
            "unique",
            "scoped",
            "minimal",
            "linked",
            "stable",
            "kind_valid",
            "premises",
            "no_stem_leak",
            "topics_ok",
            "x3",
            "x3_second",
            "refusal",
            "x2_single_0",
            "x2_single_1",
            "x2_hint_0",
            "x2_hint_1",
            "x2_joint",
            "x4",
            "x5",
            "uncertain",
            "yes",
            "missing",
        ):
            with self.subTest(fault=fault):
                row = certify(self.e, self.q, [], self.hints, Fixture(fault))
                self.assertIn("rejected", row)

    def test_divergence_and_witnesses(self):
        q = {**self.q, "kind": "divergence"}
        for fn, obj in ((parse_packet, evidence()), (parse_x4, full())):
            for bad in (False, None, 1, "true"):
                self.assertIn(
                    "compatible",
                    fn(q, encode({**obj, "incompatible": bad}))["failures"],
                )
            self.assertFalse(fn(q, encode({**obj, "incompatible": True}))["failures"])
        for w in ([], [{"lost": 1, "why": "a"}] * 2, full()["removals"][::-1]):
            self.assertIn(
                "necessity witnesses",
                parse_x4(self.q, encode({**full(), "removals": w}))["failures"],
            )

    def test_packet_is_allowlisted(self):
        built = certify(self.e, self.q, [], self.hints, Fixture())
        p = packet(self.e, {**built, "scores": "FORBIDDEN"})
        self.assertEqual(
            set(p), {"qid", "question", "reference", "required_facts", "core_threads"}
        )
        self.assertNotIn("FORBIDDEN", encode(p))
        self.assertEqual(
            [u["turn_id"] for u in p["required_facts"]],
            [f["id"] for f in self.q["required"]],
        )
        self.assertEqual(
            [d["text"] for d in p["core_threads"]], [self.e.show(d) for d in self.p]
        )

    def test_no_repeat(self):
        old = {"sets": [self.group]}
        self.assertFalse(novel(self.q, old))
        revised = copy.deepcopy(self.q)
        revised["required"][0].update(id="new:t1", claim="different")
        self.assertFalse(novel(revised, old))
        revised["required"][1].update(id="other:t1", claim="different second")
        self.assertTrue(novel(revised, old))

    def test_topic(self):
        for bad in (
            "",
            "a",
            "A. B",
            "two ideas?",
            "x\ny",
            "User123 says",
            "AB:t42 turn",
        ):
            with self.assertRaises(ValueError):
                parse_topic(json.dumps({"topic": bad}))
        self.assertEqual(
            parse_topic('{"topic":"plant gardens."}'),
            "The other discussion concerns plant gardens.",
        )

    def test_quota_property(self):
        rng = random.Random(20261220)
        for _ in range(500):
            rows = []
            for family in ("SE", "DC"):
                for k in range(5):
                    env = f"DEV{family}{k + 1:02}"
                    for j in range(rng.randint(0, 10)):
                        kind = rng.choice(
                            ["carry_over", "divergence"] + ["collection"] * 7
                        )
                        rows.append({"conv": env, "qid": f"{env}-{j}", "kind": kind})
            labels = quota(rows)
            for f in ("SE", "DC"):
                part = [r for r in rows if r["conv"][3:5] == f]
                relations = Counter(
                    r["conv"] for r in part if r["kind"] != "collection"
                )
                ordinary = Counter(r["conv"] for r in part if r["kind"] == "collection")
                required = sum(min(v, 3) for v in relations.values())
                available = sum(
                    min(max(0, 3 - relations[k]), v) for k, v in ordinary.items()
                )
                target = required + min(3 * required // 2, available)
                self.assertEqual(
                    sum(not labels[r["qid"]]["extra"] for r in part), target
                )
                self.assertEqual(
                    sum(labels[r["qid"]]["certified"] for r in part),
                    relations.total()
                    + min(ordinary.total(), 3 * relations.total() // 2),
                )

    def test_exact_integer_thresholds(self):
        def measured(hits, trials):
            return {"hits": hits, "trials": trials}

        metrics = {
            "floor": measured(2, 40),
            "opus_floor": measured(2, 40),
            "gold": measured(96, 120),
        }
        good = decision({"accuracy": metrics}, 40)
        self.assertEqual(good["overall"], "PENDING")
        for k in metrics:
            self.assertEqual(good[k]["status"], "PASS")
            change = -1 if k == "gold" else 1
            bad = decision(
                {
                    "accuracy": {
                        **metrics,
                        k: measured(metrics[k]["hits"] + change, metrics[k]["trials"]),
                    }
                },
                40,
            )
            self.assertEqual(bad[k]["status"], "FAIL")
            self.assertEqual(bad["overall"], "FAIL")
        self.assertEqual(
            decision({"accuracy": metrics}, 39)["independent_review"]["status"],
            "INSUFFICIENT SAMPLE",
        )
        self.assertEqual(
            decision({"accuracy": metrics}, 39)["overall"], "INSUFFICIENT SAMPLE"
        )

    def test_no_double_spending(self):
        one = pack_site([[3000] * 5, [1000] * 85])
        self.assertEqual(
            (one["starts"], one["cross_tag_fillers"], one["packed_tokens"]),
            (1, 85, 100000),
        )
        self.assertEqual(pack_site([[3000] * 4, [3000] * 4, [1000] * 80])["starts"], 0)
        self.assertEqual(pack_site([[3000] * 5, [1000] * 84])["starts"], 0)
        self.assertEqual(dc_capacity(np.array([4, 4, 4]), 1, 20000)["starts"], 0)
        self.assertEqual(dc_capacity(np.array([6, 4]), 1, 10000)["starts"], 1)
        self.assertEqual(dc_capacity(np.array([5]), 1, 20000)["starts"], 0)

    def test_projected_variable_yield_and_zero(self):
        profiles = {}
        for f in ("SE", "DC"):
            for i in range(20):
                # Ten zero starts and ten starts each contributing a relation and a collection.
                n = i % 2
                profiles[f"DEV{f}{i:02}"] = {
                    "noncollection_pass": n,
                    "collection_pass": n,
                    "certified": 2 * n,
                    "retained": 2 * n,
                    "build_calls": 50,
                    "build_usd": 2.5,
                }
        caps = {"starts": 700, "target105": 500, "conversion50": 300}
        inv = {
            "SE": {"targets": {"100000": caps, "105000": caps}},
            "DC": {"leaf": caps, "residual": caps},
        }

        def project():
            return forecasts(
                profiles, weights(profiles), inv, {"calls": 1, "usd": 0.01}, {}, 0, 0
            )

        p = project()
        equal = p["targets"]["1000"]["construction"]["equal"]
        self.assertEqual(equal["calls"]["point"], 50001)
        self.assertAlmostEqual(equal["usd"]["point"], 2500.01)
        self.assertEqual(equal["starts"]["DC"]["point"], 500)
        for row in profiles.values():
            row.update(noncollection_pass=0, retained=0, certified=0)
        empty = project()
        self.assertEqual(
            empty["targets"]["1000"]["construction"]["equal"]["calls"]["point"],
            "infinite",
        )
        encode(empty)

    def test_quota_coverage_and_zero(self):
        rows = [
            {"qid": k, "kind": kind, "conv": "DEVSE0" + env}
            for k, kind, env in (
                ("a", "carry_over", "1"),
                ("b", "collection", "1"),
                ("c", "collection", "2"),
            )
        ]
        labels = quota(rows)
        self.assertFalse(labels["c"]["extra"])
        self.assertFalse(labels["b"]["certified"])
        self.assertFalse(quota(rows[1:])["c"]["certified"])

    def test_relation_bound_counts_distinct_pairs_then_caps_starts_and_families(self):
        check = {"verify": {"value": {"kind_valid": True, "failures": []}}}
        opts = [
            {
                "conv": "DEVSE01",
                "pair": ["a", k],
                "certification": check,
                "kind": "carry_over",
            }
            for k in ("b", "c", "d", "e", "e")
        ]
        opts.append({**opts[0], "conv": "DEVDC01", "kind": "divergence"})
        starts = {"DEVSE01", "DEVSE02", "DEVSE03", "DEVDC01"}
        bounds = relation_limits(opts, starts)
        self.assertEqual(
            bounds["support"],
            {
                "options": 6,
                "pairs": 5,
                "starts": 2,
                "relation_slots": 4,
                "max_with_unlimited_collections": 9,
            },
        )
        self.assertEqual(bounds["x4"]["pairs"], 0)
        self.assertEqual(
            relation_limits(opts, {"DEVSE01", "DEVDC01"})["support"][
                "max_with_unlimited_collections"
            ],
            5,
        )

    def test_pooled_quota_rounds_once_and_respects_limited_collections(self):
        x = {
            "starts": np.array([20, 20, 20, 20]),
            "relations_after_start_cap": np.array([1, 0, 1, 2]),
            "available_collections": np.array([2, 20, 1, 0]),
        }
        np.testing.assert_array_equal(pooled_yield(x, 20), [2, 0, 2, 2])
        np.testing.assert_array_equal(pooled_yield(x, 40), [5, 0, 4, 4])
        np.testing.assert_array_equal(
            pooled_starts(x, 1000), [8000, np.inf, 10000, 10000]
        )
        np.testing.assert_array_equal(pooled_starts(x, 0), [0, 0, 0, 0])

    def test_only_undelivered_extractions_can_get_more_output_room(self):
        body = native(WRITER, 9000, "high", "Synthetic pair")
        h = digest(encode(cli_request(body)))
        book = SimpleNamespace(calls={}, replies={})
        ids = list(range(1, PRIOR + 1))
        for i in ids:
            book.calls[i] = {
                "sha256": h,
                "attempt": i,
                "model": WRITER,
                "phase": "extract",
                "expected_input": 200,
            }
            book.replies[i] = {"error": "timeout"}
        self.assertFalse(eligible(book, ids, body, 200))
        reply = {
            "model": WRITER,
            "subtype": "success",
            "stop_reason": "end_turn",
            "turns": 2,
            "usage": {"input_tokens": 220},
            "content": [{"text": '{"sets":[]}'}],
        }
        book.replies[1] = reply
        self.assertFalse(eligible(book, ids, body, 200))
        book.replies[2] = reply
        self.assertFalse(eligible(book, ids[:-1], body, 200))
        self.assertTrue(eligible(book, ids, body, 200))
        with self.assertRaises(AssertionError):
            eligible(book, ids, {**body, "max_tokens": 10000}, 200)
        with self.assertRaises(AssertionError):
            eligible(book, ids, native(WRITER, 9000, "high", "Changed"), 200)
        book.replies[3] = {**reply, "turns": 1}
        self.assertFalse(eligible(book, ids, body, 200))


def check_inputs():
    envs = environments()
    assert len(envs) == 40 and len(jobs(envs)) == N_PAIRS
    groups = 0
    for e, _, pair in jobs(envs):
        docs = [d for d in e.by if d not in pair]
        parts = partition(e, docs)
        assert sorted(d for part in parts for d in part) == sorted(docs)
        assert all(len(part) <= 16 and e.weight(part) <= 40000 for part in parts)
        groups += len(parts)
    print("Checked all", N_PAIRS, "possible complement partitions,", groups, "groups")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Offline)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    check_inputs()
