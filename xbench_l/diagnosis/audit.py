"""Offline cross-checks on the published dossier. No requests and no file writes."""

import csv
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

from xbench_l.diagnosis.common import DEV, HN, OPUS, OUT, SEEDS, STRONG, keyed, rows
from xbench_l.diagnosis.examples import structural_check
from xbench_l.diagnosis.records import checksums
from xbench_l.diagnosis.scenarios import Input

REPORT = Path("experiments/ram_vnext/g20261214/WS_A4_DIAGNOSIS.md")


def audit_index():
    """Recompute coverage and the cross-tab directly from source and exported scores."""
    qs = keyed(DEV / "questions.jsonl")
    scores = keyed(DEV / "scores.jsonl", "key")
    cases = keyed(OUT / "dev_cases.jsonl")
    strong = keyed(OUT / "strong_grades.jsonl")
    calls = keyed(OUT / "control_calls.jsonl", "id")
    with (OUT / "dev_index.tsv").open() as f:
        index = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert len(index) == len(qs) == 217
    assert set(qs) == {r["qid"] for r in index} == set(strong)
    seen, chart, agree = set(), Counter(), 0
    majority, union, sonnet = Counter(), Counter(), Counter()
    for r in index:
        k = r["qid"]
        g = [scores[f"{k}_gold_{seed}"]["grade"] for seed in SEEDS]
        a = strong[k]
        assert g == [int(r[f"seed{seed}"]) for seed in SEEDS]
        assert int(r["sonnet"]) == a["grade"]
        assert a["model"] == calls[a["call_id"]]["request"]["model"] == STRONG != OPUS
        batch = calls[a["judge_call"]]
        assert (
            batch["request"]["model"] == OPUS and batch["keys"][a["judge_index"]] == k
        )
        assert set(g + [a["grade"]]) <= {0, 1}
        assert sum(g) == int(r["passes"])
        m, s = sum(g) >= 2, a["grade"]
        chart[m, s] += 1
        assert bool(r["majority"]) == (not m)
        assert bool(r["strong"]) == (not s)
        assert r["union"] == (r["majority"] or r["strong"])
        assert re.fullmatch("[a-g-]{4}", r["code"])
        assert [int(c == "-") for c in r["code"]] == [*g, s]
        if r["majority"]:
            majority[r["majority"]] += 1
        if r["strong"]:
            sonnet[r["strong"]] += 1
        if r["union"]:
            union[r["union"]] += 1
            agree += r["union"] == cases[k]["prelabel"]["union"]
        if not all(g) or not s:
            c = cases[k]
            seen.add(k)
            assert r["code"] == c["code"] and r["reason"] == c["reason"] and r["reason"]
            assert r["precode"] == c["prelabel"]["code"]
            assert c["strong_candidate"] == a
            assert (
                c["question"] == qs[k]["question"] and c["reference"] == qs[k]["answer"]
            )
            assert c["grades"] == [candidate["grade"] for candidate in c["qwen"]] == g
        else:
            assert not (r["reason"] or r["precode"] or r["review_index"])
    assert seen == cases.keys() and len(seen) == 88
    assert (chart[True, 1], chart[True, 0], chart[False, 1], chart[False, 0]) == (
        148,
        3,
        54,
        12,
    )
    assert majority == Counter(a=5, b=5, c=1, d=39, e=14, f=2)
    assert sonnet == Counter(a=7, b=4, d=2, f=2)
    assert union == Counter(a=5, b=6, c=1, d=39, e=14, f=4) and agree == 45
    return cases


def audit_membership():
    """Check population boundaries, absence of outcome fields, and pair allocation."""
    qs = keyed(DEV / "questions.jsonl")
    older = keyed(HN)
    for dataset in ("anchors", "facts"):
        assert keyed(OUT / f"{dataset}.jsonl").keys() == qs.keys() | older.keys()
    answers = {
        "grades",
        "passes",
        "sonnet",
        "majority",
        "code",
        "precode",
        "candidate",
        "grade",
        "union",
    }
    assert not answers.intersection(Input.__annotations__)
    eligible = {}
    for r in rows(OUT / "dev_features.jsonl"):
        assert r.keys().isdisjoint(answers)
        if (
            r["n_core"] <= 4
            and r["n_facts"] <= 6
            and r["prompt"] <= 3328
            and set(r["flags"]).isdisjoint("abf")
        ):
            eligible[r["qid"]] = r
    pairs = {(r["env"], r["plan"]) for r in eligible.values()}
    assert len(eligible) == 106 and len(pairs) == 95
    selected = []
    for d in rows(OUT / "allocations.jsonl"):
        if d["rule"] != "main":
            continue
        env = d["env"]
        choices = sorted(
            (r["plan"], r["option"], k) for k, r in eligible.items() if r["env"] == env
        )
        assert d["eligible"] == [k for _, _, k in choices]
        first = {}
        for plan, _, k in choices:
            first.setdefault(plan, k)
        assert d["selected"] == (list(first.values())[:3] if len(first) >= 3 else [])
        selected.extend(d["selected"])
    assert len(set(selected)) == len(selected) == 42
    rejects = keyed(OUT / "rescreen.jsonl")
    assert rejects.keys().isdisjoint(qs.keys() | older.keys())
    assert set(rejects) == {
        r["qid"]
        for r in rows(DEV / "rejects.jsonl")
        if r["rejected"] == "independence UNUSABLE"
    }
    assert all(r.keys().isdisjoint(answers) for r in rejects.values())
    assert sum("packet_index" in r for r in rejects.values()) == 65
    extra = {(r["env"], r["plan"]) for r in rejects.values() if r["possible"]} - pairs
    assert len(extra) == 34
    assert sum(n >= 3 for n in Counter(env for env, _ in pairs | extra).values()) == 24


def audit_report(cases):
    """Check internal links, tables, verbatim excerpts and their already-recorded grades."""
    report = REPORT.read_text()
    for table in json.loads((OUT / "tables.json").read_text()).values():
        assert report.count(table) == 1
    for link in re.findall(r"\]\((.*?)\)", report):
        path, _, fragment = link.partition("#")
        target = REPORT.parent / path
        assert target.exists(), target
        if fragment.startswith("L"):
            assert 0 < int(fragment[1:]) <= len(target.read_text().splitlines())
    examples = set()
    for line in report.splitlines():
        if not line.startswith("| `x3-"):
            continue
        _, qid, grades, notes, _ = line.split("|")
        k = qid.strip(" `")
        examples.add(k)
        case = cases[k]
        assert case["union"]
        assert grades.strip() == "".join(map(str, case["grades"])) + " / " + str(
            case["sonnet"]
        )
        texts = [
            case["question"],
            case["reference"],
            case["gold_messages"][1]["content"],
            case["strong_candidate"]["answer"],
            *[a["text"] for a in case["qwen"]],
        ]
        excerpts = re.findall("“(.*?)”", notes)
        assert excerpts and all(
            any(s.strip("`") in t for t in texts) for s in excerpts
        ), k
    assert len(examples) == 8
    assert set(keyed(OUT / "rewrites.jsonl", "original")) <= examples


def audit_examples():
    """Positive and negative checks of the mechanical guard on the five illustrations."""
    original = keyed(DEV / "questions.jsonl")
    samples = keyed(OUT / "rewrites.jsonl", "original")
    verified = keyed(OUT / "rewrite_checks.jsonl", "original")
    envs = keyed(DEV / "corpus.jsonl", "env_id")
    assert samples.keys() == verified.keys() and len(samples) == 5
    for k, item in samples.items():
        q = original[k]
        ts = {t["turn_id"]: t["text"] for t in envs[q["conv"]]["corpus"]}
        assert structural_check(item, ts, q["docs"]) == verified[k]
    k, example = next(iter(samples.items()))
    q = original[k]
    ts = {t["turn_id"]: t["text"] for t in envs[q["conv"]]["corpus"]}
    for defect in (
        "nonexistent",
        "unknown",
        "outside",
        "empty",
        "overlong",
        "single",
        "duplicate",
    ):
        bad = deepcopy(example)
        first = bad["required"][0]
        if defect == "nonexistent":
            first["span"] = "span not in this passage"
        elif defect == "unknown":
            first["id"] = "another-document:t1"
        elif defect == "outside":
            other = next(t for t in ts if t.split(":")[0] not in q["docs"])
            first.update(id=other, span=ts[other])
        elif defect == "empty":
            first["span"] = ""
        elif defect == "overlong":
            bad["question"] += " length" * 4500
        elif defect == "single":
            second = first | {"field": "second on the same side"}
            bad.update(required=[first, second], links=[])
        elif defect == "duplicate":
            bad["required"][1]["field"] = first["field"]
        try:
            structural_check(bad, ts, q["docs"])
        except (AssertionError, ValueError):
            continue
        raise AssertionError(f"Unexpected acceptance of fixture {defect}")


if __name__ == "__main__":
    checksums()
    audit_report(audit_index())
    audit_membership()
    audit_examples()
    print(
        "Verified the 217-item index, 88 reviews, 324-item comparison, exclusions, tables, 8 examples and 5 rewrites."
    )
