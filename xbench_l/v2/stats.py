"""Whole-environment paired estimates. All repeated seeds travel with their question."""

import math
from collections import Counter
from statistics import NormalDist

import numpy as np

from xbench_l.v2.common import KINDS, SEEDS

B = 20000
BOOT = 20261216
FAMILIES = ("SE", "DC")
PANELS = ("all", "first", "complete", "common_pair", "common_host", "complete_both")


def wilson(x, n):
    if not n:
        return [None, None]
    z = NormalDist().inv_cdf(0.975)
    p = x / n
    a, b = 1 + z * z / n, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        max(0, (p + z * z / (2 * n) - b) / a),
        min(1, (p + z * z / (2 * n) + b) / a),
    ]


def fraction(x, n):
    return {
        "x": int(x),
        "n": int(n),
        "rate": x / n if n else None,
        "wilson": wilson(x, n),
    }


def summary(x):
    live = x[np.isfinite(x)]
    return {
        "ci": np.quantile(live, [0.025, 0.975]).tolist() if len(live) else [None, None],
        "draws": len(live),
    }


def draws(envs, site=False):
    """Draw whole matched clusters by family and count occurrences of each environment."""
    rng = np.random.default_rng(BOOT)
    names = list(envs)
    w = np.zeros((B, len(names)), dtype=np.int16)
    for fam in FAMILIES:
        ii = [i for i, n in enumerate(names) if n.startswith("DEV" + fam)]
        labels = [envs[names[i]].site for i in ii] if site else [names[i] for i in ii]
        levels = sorted(set(labels))
        m = len(levels)
        counts = rng.multinomial(m, np.full(m, 1 / m), size=B)
        w[:, ii] = counts[:, [levels.index(k) for k in labels]]
    return w


def ratio(values, den, w):
    # einsum avoids multithreaded BLAS overhead for 20-column cluster sums
    top = np.einsum("ij,j->i", w, np.asarray(values, dtype=float))
    bottom = np.einsum("ij,j->i", w, np.asarray(den, dtype=float))
    ans = np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)
    return (float(sum(values) / sum(den)) if sum(den) > 0 else None), ans


def paired(a, b, w):
    estimates = []
    buf = {}
    for label, (values, den) in zip(("v1", "v2"), (a, b), strict=True):
        point, sim = ratio(values, den, w)
        buf[label] = {
            "num": float(sum(values)),
            "den": int(sum(den)),
            "point": point,
            **summary(sim),
        }
        estimates.append(sim)
    delta = (
        None
        if any(buf[k]["point"] is None for k in ("v1", "v2"))
        else buf["v2"]["point"] - buf["v1"]["point"]
    )
    buf["delta"] = {"point": delta, **summary(estimates[1] - estimates[0])}
    return buf


def annotate(qs):
    count = Counter(q["env"] for q in qs if q["first"])
    for q in qs:
        q["complete"] = q["primary"] and count[q["env"]] >= 3
    return {(q["env"], tuple(q["pair"])) for q in qs}, {
        e for e, n in count.items() if n >= 3
    }


def comparisons(v1, v2):
    old, h1 = annotate(v1)
    new, h2 = annotate(v2)
    for q in v1 + v2:
        q["all"] = True
        q["common_pair"] = q["first"] and (q["env"], tuple(q["pair"])) in old & new
        q["common_host"] = q["env"] in {r["env"] for r in v1} & {r["env"] for r in v2}
        q["complete_both"] = q["complete"] and q["env"] in h1 & h2
    return old, new


def results(qs):
    n = len(qs)
    correct = [sum(q["gold"]) for q in qs]
    return {
        "n": n,
        "observations": 3 * n,
        "gold": sum(correct),
        "rate": sum(correct) / (3 * n) if n else None,
        "majority": sum(k >= 2 for k in correct),
        "floor": sum(q["floor"] for q in qs),
        "sonnet": sum(q["sonnet"] for q in qs),
        "seed_correct": [sum(q["gold"][j] for q in qs) for j in range(len(SEEDS))],
        "seed_hist": [correct.count(k) for k in range(4)],
        "sonnet_recovers": sum(q["sonnet"] and sum(q["gold"]) <= 1 for q in qs),
        "both_miss": sum(not q["sonnet"] and sum(q["gold"]) <= 1 for q in qs),
        "kinds": dict(Counter(q["kind"] for q in qs)),
        "envs": len({q["env"] for q in qs}),
        "shortfall": math.ceil(12 * n / 5) - sum(correct),
        "oversize": sum(q["prompt"] > 3328 for q in qs),
    }


def characteristics(qs):
    detail = {}
    for f in (
        "prompt",
        "support",
        "n_core",
        "n_facts",
        "question_tokens",
        "reference_tokens",
    ):
        vals = [q[f] for q in qs]
        if vals:
            detail[f] = {
                "mean": float(np.mean(vals)),
                "min": min(vals),
                "median": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)),
                "max": max(vals),
            }
    return detail


def profiles(qs, names, states):
    data = []
    for e in names:
        items = [q for q in qs if q["env"] == e]
        status = states[e]
        d = {
            "env": e,
            **status,
            "eligible": int(sum(q["first"] for q in items) >= 3),
            "one": 1,
            "panels": {p: results([q for q in items if q[p]]) for p in PANELS},
        }
        data.append(d)
    return data


def metric(profiles, numerator, denominator, panel=None):
    def field(r, k):
        return r[k] if k in r else r["panels"][panel][k]

    return tuple([field(r, k) for r in profiles] for k in (numerator, denominator))


def compare(envs, v1, v2, states1, states2):
    old, new = comparisons(v1, v2)
    ws = draws(envs)
    by_site = draws(envs, True)
    overview = {}
    for family in (*FAMILIES, "all"):
        indices = [i for i, k in enumerate(envs) if family == "all" or k[3:5] == family]
        names = [list(envs)[i] for i in indices]
        w = ws[:, indices]
        sw = by_site[:, indices]
        groups = [[r for r in qs if r["env"] in names] for qs in (v1, v2)]
        reps = [
            profiles(q, names, s)
            for q, s in zip(groups, (states1, states2), strict=True)
        ]

        def contrast(x, y, sub=None, weight=w, reps=reps):
            return paired(*(metric(rr, x, y, sub) for rr in reps), weight)

        d = {
            "clusters": len(names),
            "sites": len({envs[e].site for e in names}),
            "qualified": [
                fraction(sum(r["eligible"] for r in rr), len(names)) for rr in reps
            ],
            "contrasts": {
                "yield": contrast("n", "one", "all"),
                "pairs": contrast("n", "one", "first"),
                "qualified": contrast("eligible", "one"),
                "build_per_question": contrast("build", "n", "all"),
                "build_per_distinct": contrast("build", "n", "first"),
                "usd_per_question": contrast("usd", "n", "all"),
                "build_per_start": contrast("build", "one"),
                "unusable": contrast("unusable", "screen"),
                "gold_by_site": contrast("gold", "observations", "all", sw),
                "complete_by_site": contrast("gold", "observations", "complete", sw),
            },
            "by_version": {},
        }
        for p in PANELS:
            d["contrasts"][p] = {
                k: contrast(k, "observations" if k == "gold" else "n", p)
                for k in ("gold", "majority", "floor", "sonnet")
            }
        for v, qs, rr in zip(("v1", "v2"), groups, reps, strict=True):
            d["by_version"][v] = {
                "panels": {p: results([q for q in qs if q[p]]) for p in PANELS},
                "by_kind": {
                    kind: results([q for q in qs if q["kind"] == kind])
                    for kind in KINDS
                },
                "lengths": characteristics(qs),
                "screen": {
                    k: sum(x[k] for x in rr)
                    for k in (
                        "screen",
                        "unusable",
                        "conflicts",
                        "pre_x5",
                        "build",
                        "usd",
                        "offered",
                    )
                },
                "usable_conflict": fraction(
                    sum(x["conflicts"] for x in rr),
                    sum(x["screen"] - x["unusable"] for x in rr),
                ),
                "profiles": rr,
            }
        universe = {(e, tuple(p)) for e in names for _, p in envs[e].pairs}
        d["pair_table"] = {
            "both": len(universe & old & new),
            "v1_only": len((universe & old) - new),
            "v2_only": len((universe & new) - old),
            "neither": len(universe - (old | new)),
        }
        d["host_table"] = dict(
            Counter(
                str(a["eligible"]) + str(b["eligible"])
                for a, b in zip(*reps, strict=True)
            )
        )
        overview[family] = d
    return overview
