"""Derive the report tables from a completed replay, without changing membership."""

import math
import re
from collections import Counter, defaultdict

from xbench_l.diagnosis.common import keyed, rows
from xbench_l.v2.common import KINDS, read
from xbench_l.v2.ledger import charge
from xbench_l.v3.common import BOOT_SEED, record
from xbench_l.v3.ledger import CALLS, EVAL, REPLIES
from xbench_l.v3.project import forecasts
from xbench_l.v3.sample import FAMILIES, OUT, family
from xbench_l.v3.statistics import (
    CONDITIONS,
    DRAWS,
    decision,
    describe,
    grades_by_question,
    group_names,
    lengths,
    panel,
    site_sensitivity,
    weights,
)


def cost_by_start(envs):
    values = {k: {"build_calls": 0, "build_usd": 0.0} for k in envs}
    route = {"calls": 0, "usd": 0.0}
    replies = keyed(REPLIES, "id")
    for c in rows(CALLS):
        if c["phase"] in EVAL:
            continue
        r = replies[c["id"]]
        usd = r.get("cost_usd") or 0
        if c["phase"].startswith("route_"):
            route["calls"] += charge(r)
            route["usd"] += usd
        else:
            name = re.match(r"(?:v3-)?(DEV(?:SE|DC)\d\d)(?:-|/)", c["job"])[1]
            values[name]["build_calls"] += charge(r)
            values[name]["build_usd"] += usd
    return route, values


def profiles(envs, pairs, certified, retained, grades, totals):
    result = {}
    route, costs = cost_by_start(envs)
    assert (
        sum(c["build_calls"] for c in costs.values()) + route["calls"]
        == totals["charged"]
    )
    assert math.isclose(
        sum(c["build_usd"] for c in costs.values()) + route["usd"],
        totals["reported_usd"],
    )
    for k in sorted(envs):
        e = envs[k]
        raw = [
            r
            for p in pairs
            if p["conv"] == k
            for r in p["dispositions"]
            if r["qid"] == p["passed"]
        ]
        qs = [q for q in retained if q["conv"] == k]
        n = sum(q["conv"] == k for q in certified)
        row = {
            "env": k,
            "family": family(k),
            "site": e.site,
            "cores": len(e.cores),
            "fillers": len(e.by) - len(e.cores),
            "pairs": len(e.pairs),
            "tokens": sum(e.costs.values()),
            "core_tokens": e.weight(e.cores),
            "noncollection_pass": sum(q["kind"] != "collection" for q in raw),
            "collection_pass": sum(q["kind"] == "collection" for q in raw),
            "raw": len(raw),
            "quota_rejected": len(raw) - n,
            "certified": n,
            "extra": n - len(qs),
            "retained": len(qs),
            **{kind: sum(q["kind"] == kind for q in qs) for kind in KINDS},
            **costs[k],
            **{
                mode + "_hits": sum(grades[q["qid"]][mode] for q in qs)
                for mode in CONDITIONS
            },
        }
        assert 0 <= len(qs) <= n <= len(raw) and len(qs) <= 3
        result[k] = row
    return result, route


def relation_limits(options, starts):
    """Count distinct pairs behind the non-collection options at each check.

    Give every surviving relation credit, allow unlimited collections in the
    other starts and ignore duplicate supports. This is an upper bound on the
    retained sample from these proposals, without consulting reader grades.
    """
    steps = ("checked", "kind", "support", "x4", "x3", "four_reductions", "all_gates")
    passed = {step: [] for step in steps}
    capacities = Counter(family(e) for e in starts)
    for q in options:
        if q.get("kind") not in ("carry_over", "divergence"):
            continue
        c = q.get("certification", {})
        if "verify" not in c:
            continue
        passed["checked"].append(q)
        v = c["verify"]["value"]
        if v.get("kind_valid") is not True:
            continue
        passed["kind"].append(q)
        if v["failures"]:
            continue
        passed["support"].append(q)
        if "x4" not in c or c["x4"]["value"]["failures"]:
            continue
        passed["x4"].append(q)
        if not all(
            c.get("x3", {}).get(k, {}).get("verdict") == "NO"
            for k in ("x3", "x3_second")
        ):
            continue
        passed["x3"].append(q)
        probes = c.get("x2", [])
        if len(probes) != 4 or any(x["verdict"] != "NO" for x in probes):
            continue
        passed["four_reductions"].append(q)
        if q.get("certified") is True:
            passed["all_gates"].append(q)
    out = {}
    for step, qs in passed.items():
        pairs = {(q["conv"], tuple(q["pair"])) for q in qs}
        per_start = Counter(e for e, pair in pairs)
        slots = Counter()
        for e, n in per_start.items():
            slots[family(e)] += min(3, n)
        out[step] = {
            "options": len(qs),
            "pairs": len(pairs),
            "starts": len(per_start),
            "relation_slots": slots.total(),
            "max_with_unlimited_collections": sum(
                min(3 * capacities[f], 5 * v // 2) for f, v in slots.items()
            ),
        }
    return out


def funnel(pairs):
    opts = [r for p in pairs for r in p["dispositions"]]
    loss = Counter()
    counts = Counter()
    kind_counts = defaultdict(Counter)
    guesses = Counter()
    all_issues = Counter()
    outside = Counter()
    breakdown = defaultdict(Counter)
    for q in opts:
        kind = q.get("kind") or "invalid"
        cert = q.get("certification", {})
        reason = q.get("rejected")
        stage = "targeted" if "-r-" in q["qid"] else "initial"
        row = breakdown[stage + "/" + kind]
        row["proposed"] += 1
        row["considered"] += int("skipped" not in q)
        if "verify" in cert:
            v = cert["verify"]["value"]
            row["verified"] += 1
            row["kind_confirmed"] += int(v.get("kind_valid") is True)
            row["verify_pass"] += int(not v["failures"])
            row["leak_flag"] += int(
                any(f.get("hidden") is not True for f in v["facts"])
            )
        if "x4" in cert:
            row["x4_pass"] += int(not cert["x4"]["value"]["failures"])
        if q.get("certified") is not None:
            row["all_gates"] += 1
            row["certified"] += int(q["certified"])
            row["retained"] += int(q["certified"] and not q["extra"])
        kind_counts["proposed"][kind] += 1
        if q.get("skipped"):
            loss["skip " + q["skipped"]] += 1
        elif reason:
            loss[reason] += 1
        else:
            loss["certified extra" if q["extra"] else "retained"] += 1
        for key in ("verify", "x4"):
            if key in cert:
                counts[key + "_checked"] += 1
                issues = cert[key]["value"]["failures"]
                counts[key + "_passed"] += int(not issues)
                # Count options, even if a single flaw affects several facts.
                all_issues.update(sorted({key + " " + k.split("@")[0] for k in issues}))
                if kind == "divergence":
                    counts[key + "_divergences"] += 1
                    counts[key + "_failed_incompatibility"] += int(
                        "compatible" in issues
                    )
        if "x3" in cert:
            a, b = (cert["x3"][k]["verdict"] for k in ("x3", "x3_second"))
            guesses[a + "/" + b] += 1
            counts["x3_checked"] += 1
            counts["x3_passed"] += int(a == b == "NO")
        if "x2" in cert:
            counts["x2_checked"] += 1
            counts["entered_hints"] += int(any(s["hint"] for s in cert["x2"]))
            counts["x2_passed"] += int(
                len(cert["x2"]) == 4 and all(s["verdict"] == "NO" for s in cert["x2"])
            )
            for s in cert["x2"]:
                label = "hint" if s["hint"] else "single"
                counts[label + "_checked"] += 1
                counts[label + "_" + s["verdict"]] += 1
        if "joint" in cert:
            counts["joint_checked"] += 1
            counts["joint_passed"] += int(cert["joint"]["verdict"] == "YES")
        if "x5" in cert:
            counts["x5_checked"] += 1
            counts["x5_passed"] += int(cert["x5"]["value"]["verdict"] == "OK")
        if "independence" in cert:
            ind = cert["independence"]
            outside[ind["verdict"]] += 1
            outside["attempts"] += len(ind["attempts"])
            outside["slots"] += len(ind["checks"])
            outside["malformed_groups"] += sum(
                not a["complete"] for a in ind["attempts"]
            )
        if q.get("certified") is not None:
            kind_counts["all_gates"][kind] += 1
            if q["certified"]:
                kind_counts["certified"][kind] += 1
                if not q["extra"]:
                    kind_counts["retained"][kind] += 1
    assert loss.total() == len(opts)
    assert sum(
        r["proposed"] for k, r in breakdown.items() if k.startswith("initial/")
    ) == sum(p["n_sets"] for p in pairs)
    return {
        "pairs": len(pairs),
        "first_sets": sum(p["n_sets"] for p in pairs),
        "pairs_without_sets": sum(not p["n_sets"] for p in pairs),
        "targeted_pairs": sum(p["targeted"] is not None for p in pairs),
        "all_options": len(opts),
        "dispositions": dict(loss),
        "round_and_kind": {k: dict(v) for k, v in sorted(breakdown.items())},
        "relation_bounds": relation_limits(opts, {p["conv"] for p in pairs}),
        "gate_progress": dict(counts),
        "kind_counts": {k: dict(v) for k, v in kind_counts.items()},
        "guess_cross_tab_opus_haiku": dict(guesses),
        "recorded_failures": dict(all_issues),
        "outside": dict(outside),
    }


def analysis(envs):
    audit = read(OUT / "audit.json")
    phases = audit["phases"]
    inventory = read(OUT / "supply.json")
    pairs = list(rows(OUT / "pairs.jsonl"))
    qs = list(rows(OUT / "questions.jsonl"))
    certs = list(rows(OUT / "bench.jsonl"))
    answers = list(rows(OUT / "answers.jsonl"))
    grades = grades_by_question(rows(OUT / "scores.jsonl"))
    w = weights(envs)
    profiles_by_env, route = profiles(envs, pairs, certs, qs, grades, phases["build"])
    record("environments.jsonl", profiles_by_env.values(), lines=True)
    projections = forecasts(
        profiles_by_env,
        w,
        inventory,
        route,
        phases,
        len(grades),
        sum(1 for _ in rows(OUT / "grades.jsonl")),
    )
    record("projections.json", projections)
    panels = {}
    tokens = {}
    gates = {}
    for f in ("all", *FAMILIES):
        names = group_names(envs, f)
        primary = [q for q in qs if q["conv"] in names]
        cert = [q for q in certs if q["conv"] in names]
        all_scored = all(q["qid"] in grades for q in cert)
        ps = [profiles_by_env[k] for k in names]
        panels[f] = {
            "starts": len(names),
            "sites": len({e["site"] for e in ps}),
            "cores": sum(e["cores"] for e in ps),
            "fillers": sum(e["fillers"] for e in ps),
            "histogram": {
                k: dict(Counter(str(e[k]) for e in ps))
                for k in ("raw", "certified", "retained")
            },
            "primary": panel(primary, grades, names, w),
            "omit_one_site": site_sensitivity(ps),
            "all_certified": panel(cert, grades, names, w) if all_scored else None,
            "by_kind": {
                k: panel([q for q in primary if q["kind"] == k], grades, names, w)
                for k in KINDS
            },
        }
        tokens[f] = {
            **lengths(envs, primary, answers),
            "environment": describe(e["tokens"] for e in ps),
            "cores": describe(e["core_tokens"] for e in ps),
            "fillers": describe(e["tokens"] - e["core_tokens"] for e in ps),
            "active_environment": describe(e["tokens"] for e in ps if e["retained"]),
        }
        gates[f] = funnel([p for p in pairs if p["conv"] in names])
    record("funnel.json", gates)
    record("lengths.json", tokens)
    criteria = decision(panels["all"]["primary"], audit["review"])
    report = {
        "panels": panels,
        "decision": criteria,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOT_SEED,
    }
    record("measurements.json", report)
    print(
        "Recomputed", audit["retained"], "retained,", audit["certified"], "certified."
    )
    print("Development criteria", criteria)
    return report


if __name__ == "__main__":
    from xbench_l.v3.common import environments

    analysis(environments())
