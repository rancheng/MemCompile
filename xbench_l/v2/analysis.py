"""Compute matched environment, yield, accuracy, failure and expense summaries offline."""

import re
from collections import Counter, defaultdict

from xbench_l.diagnosis.common import SEEDS, keyed, rows
from xbench_l.v2.baseline import historical
from xbench_l.v2.common import OUT, count, environments, read, record
from xbench_l.v2.ledger import CALLS, REPLIES, charge, load_log
from xbench_l.v2.project import scenarios, throughput
from xbench_l.v2.sensitivity import forecast_stability, source_sensitivity
from xbench_l.v2.stats import compare, fraction, results


def measured(envs, calls, replies):
    states = {
        e: {
            "build": 0,
            "usd": 0.0,
            "offered": 0,
            "pre_x5": 0,
            "screen": 0,
            "unusable": 0,
            "conflicts": 0,
        }
        for e in envs
    }
    for i, c in calls.items():
        if c["phase"] in ("blind", "sonnet"):
            continue
        env = re.search(r"DEV(?:DC|SE)\d\d", c["job"])[0]
        states[env]["build"] += charge(replies[i])
        states[env]["usd"] += replies[i].get("cost_usd") or 0
    for p in rows(OUT / "pairs.jsonl"):
        state = states[p["conv"]]
        state["offered"] += p["n_sets"]
        for r in p["dispositions"]:
            cert = r.get("certification", {})
            state["pre_x5"] += (
                cert.get("x4", {}).get("value", {}).get("verdict") == "OK"
            )
            ind = cert.get("independence")
            if ind:
                state["screen"] += 1
                state["unusable"] += ind["verdict"] == "UNUSABLE"
                state["conflicts"] += ind["verdict"] in ("YES", "UNCERTAIN")
    sc = keyed(OUT / "scores.jsonl", "key")
    subjects = []
    for q in rows(OUT / "questions.jsonl"):
        k = q["qid"]
        subjects.append(
            {
                "qid": k,
                "env": q["conv"],
                "kind": q["kind"],
                "pair": q["pair"],
                "first": True,
                "primary": not q["extra"],
                "floor": sc[k + "_floor_101"]["grade"],
                "gold": [sc[k + f"_gold_{seed}"]["grade"] for seed in SEEDS],
                "sonnet": sc[k + "_sonnet"]["grade"],
                "prompt": q["prompt_tokens"],
                "support": len(q["support_turns"]),
                "n_core": len(q["required"]),
                "n_facts": len(q["required"]),
                "question_tokens": count(q["question"]),
                "reference_tokens": count(q["answer"]),
            }
        )
    assert sum(
        h["screen"] - h["unusable"] - h["conflicts"] for h in states.values()
    ) == len(subjects)
    return subjects, states


def funnel(envs):
    raw = list(rows(OUT / "extracted.jsonl"))
    written = list(rows(OUT / "written.jsonl"))
    pairs = list(rows(OUT / "pairs.jsonl"))
    sets = [s for g in raw for s in g["sets"]]
    options = [x for w in written for x in w["options"]]
    attempted = [x for p in pairs for x in p["dispositions"] if not x.get("skipped")]
    attempted_ids = {x["qid"] for x in attempted}
    failures = Counter(r["rejected"] for r in attempted if "rejected" in r)
    failures_all = Counter(r["rejected"] for r in options if "rejected" in r)
    verdicts = [r["certification"] for r in attempted if "certification" in r]
    tables = [c["verify"]["value"] for c in verdicts if "verify" in c]
    reasons = Counter(
        label
        for t in tables
        for label in sorted({r.split("@")[0] for r in t["failures"]})
    )
    ind = [
        (p["conv"], r["certification"]["independence"])
        for p in pairs
        for r in p["dispositions"]
        if "independence" in r.get("certification", {})
    ]
    filler = Counter()
    parts, redone, bad = 0, 0, 0
    bad_questions = 0
    for env, t in ind:
        parts += len(t["parts"])
        redone += len(t["attempts"]) - len(t["parts"])
        bad += sum(not a["complete"] for a in t["attempts"])
        bad_questions += any(not a["complete"] for a in t["attempts"])
        for d, (v, _) in t["checks"].items():
            filler[("core_" if d in envs[env].cores else "filler_") + v] += 1
    counts = Counter()
    for p in pairs:
        counts["no_sets"] += not p["n_sets"]
        counts["pairs_two_options"] += p["n_sets"] == 2
        counts["second_considered"] += p["n_sets"] == 2 and not p["dispositions"][
            1
        ].get("skipped")
        if p["accepted"]:
            counts["passed_option_" + p["accepted"].split("-")[-1]] += 1
    counts.update(
        {
            "pairs": len(pairs),
            "sets": len(sets),
            "valid_sets": sum("invalid" not in s for s in sets),
            "written": sum(
                not x.get("rejected", "").startswith(("extraction ", "writer "))
                for x in options
            ),
            "structurally_valid": sum("rejected" not in r for r in options),
            "unused_valid": sum(
                "rejected" not in r and r["qid"] not in attempted_ids for r in options
            ),
            "dispositions": len(attempted),
            "verify": len(tables),
            "support_pass": sum(not t["failures"] for t in tables),
            "x2_reached": sum(bool(c.get("x2")) for c in verdicts),
            "x2_joint": sum("joint" in c for c in verdicts),
            "x3": sum("x3" in c for c in verdicts),
            "x4": sum("x4" in c for c in verdicts),
            "x5": sum(
                c.get("x4", {}).get("value", {}).get("verdict") == "OK"
                for c in verdicts
            ),
            "independence": len(ind),
            "ind_parts": parts,
            "ind_rechecks": redone,
            "ind_malformed": bad,
            "ind_affected": bad_questions,
            "certified": sum(bool(r["accepted"]) for r in pairs),
        }
    )
    assert counts["certified"] + sum(failures.values()) == counts["dispositions"]
    return {
        "counts": dict(counts),
        "rejected": dict(failures),
        "precheck_all": dict(failures_all),
        "support_flags": dict(reasons),
        "outside": dict(filler),
    }


def details(v1, v2):
    scores = list(rows(OUT / "scores.jsonl"))
    answers = list(rows(OUT / "answers.jsonl"))
    by = defaultdict(list)
    grade = {r["key"]: r["grade"] for r in scores}
    for r in answers:
        if r["mode"] == "gold":
            by[r["qid"], r["answer"]].append(grade[r["key"]])
    identical = sum(len(x) * (len(x) - 1) // 2 for x in by.values())
    split = sum(sum(x) * (len(x) - sum(x)) for x in by.values())
    finishes = Counter(r["mode"] + "_" + r["finish"] for r in scores)
    # Standardize only on represented cells. Never assume an unrepresented category scored zero.
    common = {q["kind"] for q in v1} & {q["kind"] for q in v2}
    standard = {}
    for label, ref in (("v1", v1), ("v2", v2)):
        mix = Counter(q["kind"] for q in ref if q["kind"] in common)
        if mix:
            standard[label] = {
                "weights": dict(mix),
                "den": sum(mix.values()),
                "rates": [
                    sum(
                        n * results([q for q in items if q["kind"] == kind])["rate"]
                        for kind, n in mix.items()
                    )
                    / sum(mix.values())
                    for items in (v1, v2)
                ],
            }
    return {
        "finishes": dict(finishes),
        "identical": identical,
        "inconsistent": split,
        "kind_standardized": standard,
        "v1_fits": results([q for q in v1 if q["prompt"] <= 3328]),
        "v1_material": fraction(sum(r["material"] for r in v1), len(v1)),
        "v2_fact_mix": dict(Counter(q["n_facts"] for q in v2)),
        "v2_by_facts": {
            str(n): results([q for q in v2 if q["n_facts"] == n]) for n in (2, 3, 4)
        },
    }


def analysis():
    envs = environments()
    audit = read(OUT / "audit.json")
    v1, s1 = historical(envs)
    calls, replies = load_log(CALLS), load_log(REPLIES)
    v2, s2 = measured(envs, calls, replies)
    overview = compare(envs, v1, v2, s1, s2)
    assert (
        overview["all"]["by_version"]["v2"]["screen"]["build"]
        == audit["phases"]["build"]["charged"]
    )
    assert sum(q["complete"] for q in v2) == len(
        read(OUT / "membership.json")["first_three"]
    )
    record("matched_v1.jsonl", v1, lines=True)
    record("matched_v2.jsonl", v2, lines=True)
    record("estimates.json", overview)
    record("funnel.json", funnel(envs))
    record("details.json", details(v1, v2))
    record(
        "sensitivity.json",
        {**source_sensitivity(envs, v1, v2), **forecast_stability(envs, overview)},
    )
    projections = scenarios(envs, overview, audit["phases"])
    projections["windows"] = throughput(calls, replies)
    record("projections.json", projections)
    for family, info in overview.items():
        print(family, info["qualified"], info["contrasts"]["all"]["gold"])
    return overview


if __name__ == "__main__":
    analysis()
