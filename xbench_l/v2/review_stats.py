"""Secondary estimates using the locked packet review. Nothing here updates membership."""

from collections import Counter

import numpy as np

from xbench_l.v2.stats import draws, fraction, paired, ratio, results, summary


def diagnostic(names, x1, x2, full, review_ids):
    """Compute grade and yield sensitivity with all zero-yield starts included."""
    w = draws(names)
    assert {q["qid"] for q in x2} == full.keys() and set(review_ids) <= full.keys()
    for q in x2:
        r = full[q["qid"]]
        assert q["gold"] + [q["sonnet"]] == r["grades"]

    def totals(items, field):
        return [sum(field(q) for q in items if q["env"] == e) for e in names]

    def counts(items):
        return totals(items, lambda _: 1)

    def eval_vec(items):
        return totals(items, lambda q: sum(q["gold"])), [3 * k for k in counts(items)]

    def measure(num, den):
        pt, sim = ratio(num, den, w)
        return {"point": pt, **summary(sim)}

    def group(items):
        ev = counts(items)
        unique = [
            len({tuple(q["pair"]) for q in items if q["env"] == e}) for e in names
        ]
        return {
            "results": results(items),
            "yield": measure(ev, [1] * len(ev)),
            "qualified": fraction(sum(n >= 3 for n in unique), len(ev)),
            "by_source": {
                family: {
                    "questions": sum(
                        v for v, e in zip(ev, names, strict=True) if e[3:5] == family
                    ),
                    "qualified": sum(
                        v >= 3
                        for v, e in zip(unique, names, strict=True)
                        if e[3:5] == family
                    ),
                }
                for family in ("SE", "DC")
            },
            "pooled": measure(*eval_vec(items)),
        }

    def flags(q):
        return full[q["qid"]]["flags"]

    first = [q for q in x2 if q["qid"] in review_ids]
    p1 = [q for q in x1 if not q["material"]]
    p2 = [q for q in x2 if not full[q["qid"]]["material"]]
    sound = [q for q in x2 if not full[q["qid"]]["defect"]]
    out = {
        "comparable_defects": paired(
            (counts([q for q in x1 if q["material"]]), counts(x1)),
            (counts([q for q in x2 if full[q["qid"]]["material"]]), counts(x2)),
            w,
        ),
        "comparable_unflagged_gold": paired(eval_vec(p1), eval_vec(p2), w),
        "v1_without_abf": group(p1),
        "v2_without_abf": group(p2),
        "v2_without_x": group([q for q in x2 if "x" not in flags(q)]),
        "v2_sound": group(sound),
        "v2_flagged": group([q for q in x2 if full[q["qid"]]["defect"]]),
        "v2_clean": group([q for q in x2 if flags(q) == "-"]),
        "v2_sound_in_fixed_three": group([q for q in sound if q["complete"]]),
        "v2_origins": {},
    }
    for label, rows in (("random_30", first), ("all", x2)):
        rr = [full[q["qid"]] for q in rows]
        assert len(rr) > 0
        out["v2_origins"][label] = {
            "counts": dict(Counter(r["count"] for r in rr)),
            "mean_facts": float(np.mean([r["count"] for r in rr])),
            "no_abf_with_xn": sum(r["defect"] and not r["material"] for r in rr),
            "over_four": sum(r["count"] > 4 for r in rr),
            "x_or_q": sum(bool(set(r["flags"]) & set("xq")) for r in rr),
            "x_or_q_floor": sum(q["floor"] for q in rows if set(flags(q)) & set("xq")),
            "strong_on_flags": results([q for q in rows if full[q["qid"]]["defect"]]),
        }
    return out


def discard_scenario(profiles, items, reviews):
    """Expense sensitivity if all flagged items are discarded, without repair or new options.

    The first-three evaluation cohort stays unchanged. This only projects production capacity.
    The same costs are incurred for every attempt. Keep draws with no viable starts.
    """
    from xbench_l.v2.project import TARGETS, quantiles_with_infinity

    names = [r["env"] for r in profiles]
    w = draws(names)
    by_env = Counter(r["env"] for r in items if not reviews[r["qid"]]["defect"])
    assert all(q["first"] for q in items)
    stats = {}
    for f in ("SE", "DC"):
        ii = [i for i, e in enumerate(names) if e[3:5] == f]
        entries = [profiles[i] for i in ii]
        stats[f] = {}
        for k in ("eligible", "build", "usd"):
            vals = [
                int(by_env[r["env"]] >= 3) if k == "eligible" else r[k] for r in entries
            ]
            stats[f][k] = np.r_[
                np.mean(vals), np.einsum("ij,j->i", w[:, ii], vals) / len(ii)
            ]
    targets = []
    for target in TARGETS:
        hosts = -(-target // 6)
        row = {"retained": hosts * 6, "starts": {}}
        totals = {k: np.zeros(len(w) + 1) for k in ("build", "usd")}
        for fam, grp in stats.items():
            p = grp["eligible"]
            needed = np.ceil(
                np.divide(hosts, p, out=np.full_like(p, np.inf), where=p > 0)
            )
            row["starts"][fam] = int(needed[0]) if np.isfinite(needed[0]) else None
            for k in totals:
                totals[k] += needed * grp[k]
        for k, arr in totals.items():
            row[k] = {
                "point": float(arr[0]) if np.isfinite(arr[0]) else None,
                **quantiles_with_infinity(arr[1:]),
            }
        targets.append(row)
    return targets


def context(x1, x2, reviews, v1_features, answers, replies, token_count):
    """Compare scope with the earlier development diagnostic and check delivery details."""
    assert all(row["material"] == v1_features[row["qid"]]["material"] for row in x1)
    old = [v1_features[row["qid"]] for row in x1]

    def count_yield(qs):
        pairs = {(r["env"], tuple(r["pair"])) for r in qs}
        distinct = Counter(env for env, _ in pairs)
        return {
            "pairs": len(pairs),
            "qualified": sum(v >= 3 for v in distinct.values()),
            "results": results(qs),
        }

    def warn(r):
        return set(reviews[r["qid"]]["flags"])

    fit = [q for q in x1 if q["prompt"] <= 3328]
    out = {
        "old_flags": dict(Counter(c for r in old for c in r["flags"] if c != "-")),
        "v1_original_screen": count_yield(
            [
                r
                for r in fit
                if not r["material"] and r["n_core"] <= 4 and r["n_facts"] <= 6
            ]
        ),
        "v1_short_keys": count_yield([r for r in fit if r["n_facts"] <= 4]),
        "v2_no_cue": count_yield([r for r in x2 if not warn(r) & set("xq")]),
        "v2_sound_no_cue": count_yield([r for r in x2 if not warn(r) & set("abfnxq")]),
        "lengths": {},
    }
    for mode in ("gold", "sonnet", "floor"):
        cohort = [a for a in answers if a["mode"] == mode]
        lengths = [
            a["completion_tokens"] if mode != "sonnet" else token_count(a["answer"])
            for a in cohort
        ]
        out["lengths"][mode] = {
            "n": len(lengths),
            "median": float(np.median(lengths)),
            "max": max(lengths),
            "finishes": dict(Counter(a["finish"] for a in cohort)),
        }
        if mode == "sonnet":
            out["lengths"][mode]["turns"] = dict(
                Counter(replies[a["call"]]["turns"] for a in cohort)
            )
    return out
