"""Sizing scenarios for all-pair builds under the three-distinct-pair host rule."""

import math
from collections import Counter

import numpy as np

from xbench_l.v2.stats import BOOT, FAMILIES, B, draws, summary

# Planning supply in WS_DEV_BUILD, not newly accessed material.
SUPPLY = {"SE": 442, "DC": 137}
BROAD_DC = 248
TARGETS = (1000, 1100, 1200)


def quantiles_with_infinity(x):
    # Keep zero-success samples as unbounded starts. Use nearest order statistics.
    q = np.quantile(x, [0.025, 0.975], method="nearest")
    return {
        "ci": [float(z) if np.isfinite(z) else None for z in q],
        "unbounded": int((~np.isfinite(x)).sum()),
    }


def forecast(profiles, quotas):
    """Conditional projection of integer seed totals, resampling intact qualifying hosts.

    First resample the small pilot panel by family. Then use that empirical distribution
    to draw the requested number of new hosts. Neither wave models topic drift or a new judge.
    """
    rng = np.random.default_rng(BOOT + 100 + sum(quotas.values()))
    totals = np.zeros(B, dtype=int)
    central = np.zeros(B)
    point = 0
    den = 9 * sum(quotas.values())
    for fam in FAMILIES:
        good = [
            r["panels"]["complete"]["gold"]
            for r in profiles
            if r["eligible"] and r["env"][3:5] == fam
        ]
        m = len(good)
        if not m:
            return {"n": den, "point": None}
        n = quotas[fam]
        point += n * sum(good) / m
        w = rng.multinomial(m, np.full(m, 1 / m), size=B)
        a = rng.multinomial(n, w / m)
        central += np.dot(w, good) * n / m
        totals += np.dot(a, good)
    return {
        "n": den,
        "point": point / den,
        "cluster": summary(central / den),
        "scenario": summary(totals / den),
        "below_80_share": float(np.mean(totals * 5 < 4 * den)),
        "seeds_to_threshold": math.ceil(4 * den / 5),
    }


def scenarios(envs, overview, phases):
    weights = draws(envs)
    measured = overview["all"]["by_version"]["v2"]
    profiles = measured["profiles"]
    assert list(envs) == [r["env"] for r in profiles]
    eligible = Counter(r["env"][3:5] for r in profiles if r["eligible"])
    family = {}
    for fam in FAMILIES:
        ii = [i for i, n in enumerate(envs) if n[3:5] == fam]
        w = weights[:, ii]
        group = [profiles[i] for i in ii]
        family[fam] = {}
        for field in ("eligible", "build", "usd"):
            values = [x[field] for x in group]
            family[fam][field] = (
                sum(values) / len(values),
                np.einsum("ij,j->i", w, values) / len(values),
            )
    p = {fam: family[fam]["eligible"][0] for fam in FAMILIES}
    inventory = {}
    for frame, size in (("annual", SUPPLY["DC"]), ("broader", BROAD_DC)):
        cap = {"SE": p["SE"] * SUPPLY["SE"], "DC": p["DC"] * size}
        inventory[frame] = {
            "starts": {"SE": SUPPLY["SE"], "DC": size},
            "qualified": cap,
            "combined_questions": sum(cap.values()) * 3,
            "balanced_questions": min(cap.values()) * 6,
        }
    data = []
    for target in TARGETS:
        per_family = math.ceil(target / 6)
        for label, quota in (
            ("balanced", {"SE": per_family, "DC": per_family}),
            (
                "three_to_one",
                {"SE": 3 * math.ceil(target / 12), "DC": math.ceil(target / 12)},
            ),
        ):
            total = sum(quota.values()) * 3
            sims = {name: np.zeros(B) for name in ("starts", "build", "usd")}
            observed = {name: 0.0 for name in sims}
            starts = {}
            for fam in FAMILIES:
                f = family[fam]
                prob, ps = f["eligible"]
                n = quota[fam]
                sim = np.ceil(np.divide(n, ps, out=np.full(B, np.inf), where=ps > 0))
                point = math.ceil(n / prob) if prob else math.inf
                starts[fam] = {
                    "mean_plan": int(point) if prob else None,
                    **quantiles_with_infinity(sim),
                }
                observed["starts"] += point
                sims["starts"] += sim
                for kind in ("build", "usd"):
                    mean, draw = f[kind]
                    observed[kind] += point * mean
                    sims[kind] += sim * draw
            cost = {
                k: {
                    "point": v if np.isfinite(v) else None,
                    **quantiles_with_infinity(sims[k]),
                }
                for k, v in observed.items()
            }
            test_batches = math.ceil(4 * total / 8)  # 9B forced guess + 3 gold probes
            same_batches = test_batches + math.ceil(total / 8)
            # Optional validation beyond construction. Estimate transport overhead at observed rates.
            blind = phases["blind"]
            control = phases["sonnet"]
            all_n = measured["panels"]["all"]["n"]
            actual_batches = math.ceil(4 * all_n / 8) + math.ceil(all_n / 8)
            extra = {}
            for name in ("charged", "cost_usd"):
                b = blind[name] / actual_batches if actual_batches else 0
                c = control[name] / all_n if all_n else 0
                extra[name] = {
                    "qwen_only": test_batches * b,
                    "replicate_pilot": same_batches * b + total * c,
                }
            data.append(
                {
                    "target": target,
                    "design": label,
                    "retained": total,
                    "qualified_needed": quota,
                    "by_family": starts,
                    "cost": cost,
                    "extra_validation": extra,
                    "forecast": forecast(profiles, quota),
                    "local_requests": total * 4,
                }
            )
    return {
        "targets": data,
        "inventory": inventory,
        "rates": p,
        "observed_eligible": dict(eligible),
    }


def throughput(calls, replies):
    """Elapsed service window and concurrency for model workflow estimates."""
    from datetime import datetime

    out = {}
    for name, phases in (
        ("extract", {"extract"}),
        ("write", {"write"}),
        ("validate", {"sonnet", "blind"}),
        (
            "certify",
            {c["phase"] for c in calls.values()}
            - {"extract", "write", "sonnet", "blind"},
        ),
    ):
        keys = [k for k, c in calls.items() if c["phase"] in phases]
        if not keys:
            continue
        start = min(datetime.fromisoformat(calls[k]["time"]) for k in keys)
        end = max(datetime.fromisoformat(replies[k]["time"]) for k in keys)
        elapsed = (end - start).total_seconds()
        out[name] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "seconds": elapsed,
            "active_mean": sum(replies[k]["seconds"] for k in keys) / elapsed,
        }
    return out
