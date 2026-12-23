"""Dev-only yield and score sensitivities. No verdict enters the membership rules."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, comb

from xbench_l.diagnosis.common import DEV, OUT, keyed, rows, save
from xbench_l.diagnosis.features import plans
from xbench_l.diagnosis.stats import accuracy_interval, boot, interval, rate, tally


@dataclass(frozen=True)
class Input:
    qid: str
    env: str
    plan: int
    option: int
    n_core: int
    n_facts: int
    fits: bool
    flags: str

    @property
    def clear(self):
        return not (set(self.flags) & set("abf"))

    def bounded(self, core=4, total=6):
        return self.n_core <= core and self.n_facts <= total


# Analogs for directing new writing on fresh data. Dev annotations and costs only.
RULES = {
    "original": lambda x: True,
    "fits": lambda x: x.fits,
    "no_a": lambda x: "a" not in x.flags,
    "clear": lambda x: x.clear,
    "clear_fit": lambda x: x.clear and x.fits,
    "bounded": lambda x: x.bounded(),
    "bounded_fit": lambda x: x.bounded() and x.fits,
    "main": lambda x: x.fits and x.clear and x.bounded(),
    "loose": lambda x: x.fits and x.clear and x.bounded(5, 8),
    "strict": lambda x: x.fits and x.clear and x.bounded(3, 5),
    "unflagged": lambda x: x.flags == "-",
    "unflagged_fit_bounded": lambda x: x.flags == "-" and x.fits and x.bounded(),
    "main_no_fragile_or_giveaway": lambda x: (
        x.fits and x.clear and x.bounded() and not set(x.flags) & set("uq")
    ),
    # Post hoc translation of the proposed two-to-four-field instructions
    # to the existing annotations. Scores always use the original keys.
    "two_to_four": lambda x: x.fits and x.clear and x.bounded() and x.n_core >= 2,
    "two_to_four_no_giveaway": lambda x: (
        x.fits and x.clear and x.bounded() and x.n_core >= 2 and "q" not in x.flags
    ),
    "two_to_four_robust": lambda x: (
        x.fits
        and x.clear
        and x.bounded()
        and x.n_core >= 2
        and set(x.flags).isdisjoint("uq")
    ),
    "two_to_four_no_total_cap": lambda x: (
        x.fits and x.clear and 2 <= x.n_core <= 4 and set(x.flags).isdisjoint("uq")
    ),
}


def allocate():
    """Recompute first eligible question per pair, then first three pairs per host."""
    proposals = plans()
    inputs = defaultdict(list)
    for r in rows(OUT / "dev_features.jsonl"):
        x = Input(**{k: r[k] for k in Input.__annotations__})
        inputs[x.env].append(x)
    hosts = keyed(OUT / "dev_hosts.jsonl", "env")
    assert len(hosts) == 60 and inputs.keys() <= hosts.keys()
    result = []
    for h in sorted(hosts):
        options = sorted(inputs[h], key=lambda x: (x.plan, x.option))
        available = {j for env, j in proposals if env == h}
        assert len(available) in (6, 10)
        for name, qualifies in RULES.items():
            eligible = [x for x in options if qualifies(x)]
            pairs = {}
            for x in eligible:
                assert x.plan in available
                pairs.setdefault(x.plan, x.qid)
            primary = list(pairs.values())[:3]
            result.append(
                {
                    "rule": name,
                    "env": h,
                    "family": hosts[h]["family"],
                    "plans": len(available),
                    "successful": len(pairs),
                    "eligible": [x.qid for x in eligible],
                    "primary": primary,
                    "selected": primary if len(primary) == 3 else [],
                }
            )
    q = keyed(DEV / "questions.jsonl")
    assert {k for h in result if h["rule"] == "original" for k in h["primary"]} == {
        k for k, v in q.items() if not v["extra"]
    }
    save("allocations.jsonl", result, jsonl=True)
    return result


def reconstruct(entry, by_id, scope):
    selected = [by_id[k] for h in entry for k in h[scope]]
    if not selected:
        return {"n": 0}
    info = rate(selected)
    info.update(
        ci=accuracy_interval(selected),
        rejected=tally(c for r in selected for c in r["code"][:3]),
        by_kind=dict(Counter(r["kind"] for r in selected)),
        qualified_gap=max(0, ceil(0.8 * info["total"]) - info["qwen"]),
    )
    return info


def repair_probability(n_ok, opportunities, p):
    """Expected number of qualifying hosts for a hypothesized pair conversion."""
    if n_ok >= 3:
        return 1.0
    return sum(
        comb(opportunities, i) * p**i * (1 - p) ** (opportunities - i)
        for i in range(3 - n_ok, opportunities + 1)
    )


def scenarios(dev):
    # Determine all memberships before accessing outcomes for descriptive estimates.
    allocations = allocate()
    by_id = {r["qid"]: r for r in dev}
    output = {}
    for name in RULES:
        output[name] = {}
        for family in ("all", "SE", "DC"):
            sub = [
                x
                for x in allocations
                if x["rule"] == name and family in ("all", x["family"])
            ]
            starts = len(sub)
            qualified = [int(bool(h["selected"])) for h in sub]
            n = sum(qualified)
            res = {
                "starts": starts,
                "pairs": sum(h["successful"] for h in sub),
                "hosts": n,
                "host_ci": interval(boot(qualified, [1] * starts)),
                "plans": sum(h["plans"] for h in sub),
                "histogram": dict(
                    sorted(Counter(h["successful"] for h in sub).items())
                ),
            }
            for scope in ("eligible", "primary", "selected"):
                res[scope] = reconstruct(sub, by_id, scope)
            if family != "all":
                res["starts_for_balanced_targets"] = {
                    str(target): ceil(ceil(target / 6) * starts / n) if n else None
                    for target in (450, 1000, 1600)
                }
            output[name][family] = res
    assert output["original"]["all"]["hosts"] == 37
    assert output["original"]["all"]["primary"]["qwen"] == 288
    assert output["original"]["all"]["eligible"]["qwen"] == 457
    assert output["clear"]["all"]["eligible"]["n"] == 161
    base = {x["env"]: x["successful"] for x in allocations if x["rule"] == "original"}
    recovery = {}
    for family in ("SE", "DC"):
        main = [x for x in allocations if x["rule"] == "main" and x["family"] == family]
        recovery[family] = {
            scope: {
                str(p): sum(
                    repair_probability(
                        x["successful"],
                        (base[x["env"]] if scope == "original_pairs" else x["plans"])
                        - x["successful"],
                        p,
                    )
                    for x in main
                )
                for p in (0, 0.1, 0.2, 0.25, 0.5, 0.75, 1)
            }
            for scope in ("original_pairs", "all_pairs")
        }
    supply = json.loads((DEV / "supply.json").read_text())
    frames = {
        "se": supply["SE"]["after"]["packed"],
        "dc_annual": supply["DC"]["annual"]["year_left"]["1"]["joint"],
        "dc_direct": supply["DC"]["residual"]["direct_left"]["1"]["joint"],
        "dc_weighted": supply["DC"]["site_weighted"]["direct_left"]["joint"],
    }
    save(
        "yield.json",
        {"frozen_replay": output, "repair_scenarios": recovery, "frames": frames},
    )
    return output, recovery


def recovery_arithmetic(dev):
    """No selections, just sensitivity to converting certain classes of misses to passes."""
    all_rows = rate(dev)
    total, passed = all_rows["total"], all_rows["qwen"]
    needed = ceil(0.8 * total) - passed
    n = Counter(c for r in dev for c in r["code"][:3] if c != "-")
    assert sum(n.values()) == total - passed
    optimistic = {}
    for subset in ("abf", "abfc", "abfce"):
        delta = sum(n[c] for c in subset)
        optimistic[subset] = {
            "extra": delta,
            "score": (passed + delta) / total,
            "short": needed - delta,
        }
    grid = []
    for repair in (0, 0.5, 0.75, 1):
        for lost in (0, 0.02):
            for reader in (0, 0.1, 0.2, 0.25, 0.3, 0.4):
                fixed = repair * sum(n[c] for c in "abf") + reader * sum(
                    n[c] for c in "de"
                )
                grid.append(
                    {
                        "item": repair,
                        "reader": reader,
                        "pass_loss": lost,
                        "expected": (passed * (1 - lost) + fixed) / total,
                    }
                )
    return {
        "total": total,
        "baseline": passed,
        "needed": needed,
        "optimistic": optimistic,
        "scenarios": grid,
    }
