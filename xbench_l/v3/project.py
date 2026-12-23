"""Variable 1–3 planning. Include all starts, including zeros, and reapply quotas in each draw."""

import math

import numpy as np

from xbench_l.v3.sample import FAMILIES
from xbench_l.v3.statistics import DRAWS, group_names, interval


def point(x):
    return float(x) if np.isfinite(x) else "infinite"


def summary(x):
    return {
        "point": point(x[0]),
        "cluster95": interval(x[1:]),
        "infinite_draws": int(np.isinf(x[1:]).sum()),
    }


def ratio(costs, units):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(units > 0, costs / units, np.inf)


def draw_family(profiles, names, w):
    """Use attempted environments as the denominator, before certification and the cap."""
    draws = np.vstack(
        [np.ones(len(names), dtype=int), np.column_stack([w[e] for e in names])]
    )

    def field(name):
        return np.array([profiles[k][name] for k in names])

    relations = field("noncollection_pass")
    collections = field("collection_pass")
    first = draws @ np.minimum(relations, 3)
    available = draws @ np.minimum(collections, np.maximum(3 - relations, 0))
    retained = first + np.minimum(3 * first // 2, available)
    counts = draws @ relations
    certified = counts + np.minimum(3 * counts // 2, draws @ collections)
    assert (
        retained[0] == field("retained").sum()
        and certified[0] == field("certified").sum()
    )
    return {
        "starts": draws.sum(axis=1),
        "retained": retained,
        "relations_after_start_cap": first,
        "available_collections": available,
        "certified": certified,
        "raw": draws @ (relations + collections),
        "represented": draws @ (field("retained") > 0),
        "calls": draws @ field("build_calls"),
        "usd": draws @ field("build_usd"),
    }


def summarize_yield(groups, route):
    panels = {}
    for name in (*FAMILIES, "all"):
        if name == "all":
            group = {k: sum(x[k] for x in groups.values()) for k in groups["SE"]}
            group["calls"] += route["calls"]
            group["usd"] += route["usd"]
        else:
            group = groups[name]
        report = {k: point(group[k][0]) for k in ("starts", "calls", "usd")}
        for denominator in ("raw", "certified", "retained"):
            n = group[denominator]
            report[denominator] = {
                "count": int(n[0]),
                "per_start": summary(n / group["starts"]),
                "calls_per_question": summary(ratio(group["calls"], n)),
                "usd_per_question": summary(ratio(group["usd"], n)),
            }
        report["represented"] = int(group["represented"][0])
        panels[name] = report
    return panels


def pooled_yield(x, starts):
    """Scale the two counts separately and apply the family quota once at target scale."""
    relations = (starts * x["relations_after_start_cap"]) // x["starts"]
    collections = (starts * x["available_collections"]) // x["starts"]
    return relations + np.minimum(3 * relations // 2, collections)


def pooled_starts(x, target):
    """Fewest starts for the requested number with the family quota rounded only once."""
    if not target:
        return np.zeros_like(x["starts"], dtype=float)
    left = np.zeros_like(x["starts"])
    right = target * x["starts"]
    possible = x["relations_after_start_cap"] > 0
    while np.any(right - left > 1):
        mid = (left + right) // 2
        meets = pooled_yield(x, mid) >= target
        left = np.where(meets, left, mid)
        right = np.where(meets, mid, right)
    assert np.all(pooled_yield(x, right)[possible] >= target)
    assert np.all(pooled_yield(x, right - 1) < target)
    return np.where(possible, right, np.inf)


def cost(groups, route, quota, capacities, *, pooled=False):
    calls = np.full(DRAWS + 1, float(route["calls"]))
    usd = np.full(DRAWS + 1, float(route["usd"]))
    starts = {}
    for f, x in groups.items():
        if pooled:
            starts[f] = pooled_starts(x, quota[f])
        elif quota[f]:
            starts[f] = np.ceil(ratio(quota[f] * x["starts"], x["retained"]))
        else:
            starts[f] = np.zeros(DRAWS + 1)
        calls += starts[f] * (x["calls"] / x["starts"])
        usd += starts[f] * (x["usd"] / x["starts"])
    fits = {}
    for name, cap in capacities.items():
        ok = (starts["SE"] <= cap["SE"]) & (starts["DC"] <= cap["DC"])
        fits[name] = {
            "fits_point": bool(ok[0]),
            "fraction_of_draws_fitting": float(ok[1:].mean()),
        }
    return {
        "quota": quota,
        "starts": {k: summary(v) for k, v in starts.items()},
        "calls": summary(np.ceil(calls)),
        "usd": summary(usd),
        "fits": fits,
    }


def validation_cost(q, phases, n, batches):
    judges = math.ceil(4 * q / 8) + 2 * math.ceil(q / 8)
    result = {
        "local_attempts_before_retries": 4 * q,
        "controls_before_retries": 2 * q,
        "grading_batches_before_retries": judges,
    }
    if n:
        for key in ("charged", "reported_usd"):
            rate = (phases["sonnet"][key] + phases["opus_floor"][key]) / n
            est = rate * q + phases["blind"][key] * judges / batches
            result[key] = math.ceil(est) if key == "charged" else est
    return result


def forecasts(profiles, weights, inventory, route, phases, n, batches):
    groups = {
        f: draw_family(profiles, group_names(profiles, f), weights) for f in FAMILIES
    }
    se = inventory["SE"]["targets"]
    dc = inventory["DC"]
    capacities = {
        "leaf": {"SE": se["100000"]["starts"], "DC": dc["leaf"]["starts"]},
        "residual": {"SE": se["100000"]["starts"], "DC": dc["residual"]["starts"]},
        "target105": {"SE": se["105000"]["starts"], "DC": dc["leaf"]["target105"]},
        "half_forum_conversion": {
            "SE": se["100000"]["starts"],
            "DC": dc["leaf"]["conversion50"],
        },
    }
    supply = {}
    for name, cap in capacities.items():
        available = {
            f: np.floor(x["retained"] * cap[f] / x["starts"]) for f, x in groups.items()
        }
        total = available["SE"] + available["DC"]
        balanced = 2 * np.minimum(available["SE"], available["DC"])
        pooled = {f: pooled_yield(x, cap[f]) for f, x in groups.items()}
        supply[name] = {
            "starts": cap,
            "by_family": {f: summary(v) for f, v in available.items()},
            "unrestricted": summary(total),
            "equal_questions": summary(balanced),
            "three_to_one": summary(
                4 * np.minimum(available["SE"] // 3, available["DC"])
            ),
            "pooled_quota": {
                "by_family": {f: summary(v) for f, v in pooled.items()},
                "unrestricted": summary(pooled["SE"] + pooled["DC"]),
            },
        }
    result = {}
    for q in (1000, 1100, 1200):
        panels = {}
        # Shares of retained questions. Balanced, SE-heavy and an allocation using
        # equal fractions of the two remaining source pools at estimated yield.
        for name in ("equal", "three_to_one", "leaf_mix", "residual_mix"):
            if name in ("equal", "three_to_one"):
                target = q // 2 if name == "equal" else q * 3 // 4
            else:
                s = supply[name.removesuffix("_mix")]
                total = s["unrestricted"]["point"]
                if not total:
                    continue
                target = round(q * s["by_family"]["SE"]["point"] / total)
            panels[name] = cost(
                groups, route, {"SE": target, "DC": q - target}, capacities
            )
        result[str(q)] = {
            "construction": panels,
            "pooled_quota": {
                k: cost(groups, route, p["quota"], capacities, pooled=True)
                for k, p in panels.items()
            },
            "optional_validation": validation_cost(q, phases, n, batches),
        }
    return {
        "yields": summarize_yield(groups, route),
        "supply": supply,
        "targets": result,
        "one_time_route_check": route,
        "bootstrap_draws": DRAWS,
    }
