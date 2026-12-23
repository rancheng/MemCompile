"""Post-lock sensitivity checks for composition, missing coverage and generalization."""

from collections import Counter

import numpy as np

from xbench_l.diagnosis.common import keyed, rows
from xbench_l.v2.common import DEV, OUT
from xbench_l.v2.stats import draws, paired, ratio, results, summary


def distinct(q):
    return q["conv"], tuple(q["pair"])


def reach(pairs):
    counts = Counter(e for e, p in pairs)
    return {
        "pairs": len(pairs),
        "qualified": sum(n >= 3 for n in counts.values()),
        "se": sum(n >= 3 and e.startswith("DEVSE") for e, n in counts.items()),
        "dc": sum(n >= 3 and e.startswith("DEVDC") for e, n in counts.items()),
    }


def overlap(envs):
    v1 = [q for q in rows(DEV / "questions.jsonl") if q["conv"] in envs]
    v2 = list(rows(OUT / "bench.jsonl"))
    p1 = {distinct(q) for q in v1}
    p2 = {distinct(q) for q in v2}
    unavailable = [
        q
        for q in rows(DEV / "rejects.jsonl")
        if q["conv"] in envs and q["rejected"] == "independence UNUSABLE"
    ]
    masked = {distinct(q) for q in unavailable}
    all_sets = Counter()
    for q in v2:
        turnsets = [set(x["support_turns"]) for x in v1 if distinct(x) == distinct(q)]
        t = set(q["support_turns"])
        if turnsets:
            j = max(len(t & v) / len(t | v) for v in turnsets)
            all_sets[
                "same" if j == 1 else "at_least_half" if j >= 0.5 else "below_half"
            ] += 1
        else:
            all_sets["new_pair"] += 1
    texts = {q["question"].casefold().strip() for q in v1}
    return {
        "v1": reach(p1),
        "v2": reach(p2),
        "v1_impossible_best_case": reach(p1 | masked),
        "v1_missing_screens": len(unavailable),
        "v2_only_v1_unusable": len((p2 - p1) & masked),
        "v2_only_no_v1_unusable": len(p2 - (p1 | masked)),
        "support_overlap": dict(all_sets),
        "same_question": sum(q["question"].casefold().strip() in texts for q in v2),
    }


def earlier_gates(envs):
    raw = [
        q
        for f in ("bench.jsonl", "rejects.jsonl")
        for q in rows(DEV / f)
        if q["conv"] in envs
    ]
    statuses = Counter(q.get("rejected", "OK").split()[0] for q in raw)
    evidence = [q["certification"]["evidence"] for q in raw]
    guessed = [e["x3"] for e in evidence if "x3" in e]
    return {
        "all": len(raw),
        "first_loss": dict(statuses),
        "x2_started": sum("x2" in e for e in evidence),
        "joint_started": sum("x2all" in e for e in evidence),
        "x3_started": len(guessed),
        "x3_grades": sum(g["verdict"] is not None for g in guessed),
        "x3_pass": sum(g["verdict"] is True for g in guessed),
    }


def source_sensitivity(envs, v1, v2):
    w = draws(envs)
    old = keyed(DEV / "diagnosis/dev_features.jsonl")
    by_source = {}
    for site in sorted({e.site for e in envs.values()}):
        by_source[site] = {}
        for panel in ("all", "complete"):
            sub = [r for r in v2 if envs[r["env"]].site != site and r[panel]]
            by_source[site][panel] = results(sub)["rate"]
    out = {
        "leave_one_site_out": by_source,
        "composition": overlap(envs),
        "v1_gates": earlier_gates(envs),
        "v1_flagged": results([r for r in v1 if old[r["qid"]]["material"]]),
    }
    for panel in ("all", "complete"):
        estimates = {}
        per_reader = []
        for version, data in (("v1", v1), ("v2", v2)):
            groups = [[r for r in data if r["env"] == e and r[panel]] for e in envs]
            equal = [
                sum(sum(q["gold"]) for q in g) / (3 * len(g)) if g else 0
                for g in groups
            ]
            per_reader.append((equal, [int(bool(g)) for g in groups]))
            # Paired grade difference between both gold readers on the same questions.
            diffs = [sum(3 * q["sonnet"] - sum(q["gold"]) for q in g) for g in groups]
            point, dist = ratio(diffs, [3 * len(g) for g in groups], w)
            estimates[version] = {
                "sonnet_minus_pooled": {"point": point, **summary(dist)}
            }
        out[panel] = {"equal_env": paired(*per_reader, w), **estimates}
        rates = [x[panel] for x in by_source.values() if x[panel] is not None]
        if rates:
            out[panel]["site_range"] = [min(rates), max(rates)]
    return out


def forecast_stability(envs, overview):
    """Distribution-free change budget in pooled 9B passes. Absolute A4, no multiple testing."""
    profiles = overview["all"]["by_version"]["v2"]["profiles"]
    panel = [r["panels"]["complete"] for r in profiles if r["eligible"]]
    counts = np.asarray([p["gold"] for p in panel])
    by_size = {}
    for n in (4, 5):
        a = [r for r in profiles if len(envs[r["env"]].cores) == n]
        by_size[str(n)] = {
            "starts": len(a),
            "qualified": sum(r["eligible"] for r in a),
            "questions": sum(r["panels"]["all"]["n"] for r in a),
            "calls": sum(r["build"] for r in a),
        }
    return {
        "by_core_count": by_size,
        "envs": len(envs),
        "complete_gold_hist": dict(Counter(int(x) for x in counts)),
        "qualified_at_least_eight_of_nine": int((counts >= 8).sum()),
    }
