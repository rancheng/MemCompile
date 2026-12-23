"""Stratification, overlap and uncertainty checks for the two dev cohorts."""

from collections import Counter, defaultdict

from xbench_l.diagnosis.common import OUT, rows
from xbench_l.diagnosis.stats import (
    SEED,
    accuracy_interval,
    distribution,
    draws,
    group,
    interval,
    rate,
    tally,
)


def standardize(dev, old):
    """Apply common empirical weights without fitting a predictive model."""

    def key(r):
        return (
            r["kind"],
            r["n_core"] <= 4 and r["n_facts"] <= 6,
            "two" if r["n_support"] == 2 else "3-4" if r["n_support"] <= 4 else "5+",
            r["prompt"] <= 1000,
        )

    def cells(items, size):
        d = defaultdict(list)
        for x in items:
            d[key(x)[:size]].append(x)
        return d

    result = {}
    for size, name in enumerate(("kind", "+load", "+support", "+prompt"), 1):
        d, o = cells(dev, size), cells(old, size)
        common = sorted(d.keys() & o.keys())
        data = [{"cell": list(c), "old": rate(o[c]), "dev": rate(d[c])} for c in common]
        res = {
            "cells": data,
            "n_common": len(common),
            "n_old": sum(len(o[c]) for c in common),
            "n_dev": sum(len(d[c]) for c in common),
        }
        for target in ("old", "dev", "min"):
            weights = [
                min(r["old"]["n"], r["dev"]["n"]) if target == "min" else r[target]["n"]
                for r in data
            ]
            res[target] = {
                era: sum(
                    w * r[era]["pooled"] for w, r in zip(weights, data, strict=True)
                )
                / sum(weights)
                for era in ("old", "dev")
            }
        result[name] = res
    return result


def subsets(items):
    def summarize(v):
        return dict(
            **rate(v),
            cases=tally(c for r in v for c in r["code"][:3]),
            majority_errors=tally(r["majority"] for r in v),
            flags={c: sum(c in r["flags"] for r in v) for c in "abfmuq-"},
            material=sum(r["material"] for r in v),
        )

    d = {}
    for k in (
        "family",
        "site",
        "kind",
        "passes",
        "material",
        "shared_speaker",
        "named_speaker",
        "notation",
        "masked",
        "body_alias",
        "fits",
        "same_order",
        "different_first_doc",
        "n_core",
        "n_facts",
        "n_support",
        "n_posts",
        "roots",
        "extra",
    ):
        d[k] = {str(label): summarize(g) for label, g in group(items, k).items()}
    d["warnings"] = {
        f: summarize([r for r in items if f in r["flags"]]) for f in "abfmuq-"
    }
    tests = {
        "core_2_or_less": lambda r: r["n_core"] <= 2,
        "core_3_4": lambda r: 3 <= r["n_core"] <= 4,
        "core_5_plus": lambda r: r["n_core"] >= 5,
        "full_4_or_less": lambda r: r["n_facts"] <= 4,
        "full_5_6": lambda r: 5 <= r["n_facts"] <= 6,
        "full_7_plus": lambda r: r["n_facts"] >= 7,
        "compact": lambda r: r["n_core"] <= 4 and r["n_facts"] <= 6,
        "support_2": lambda r: r["n_support"] == 2,
        "support_3_4": lambda r: 3 <= r["n_support"] <= 4,
        "support_5_plus": lambda r: r["n_support"] >= 5,
        "old_prompt_range": lambda r: r["prompt"] <= 1557,
        "prompt_1k": lambda r: r["prompt"] <= 1000,
        "all_bodies_old_length": lambda r: all(
            180 <= n <= 1400 for n in r["body_chars"]
        ),
        "short_present": lambda r: min(r["body_chars"]) < 180,
        "long_present": lambda r: max(r["body_chars"]) > 1400,
        "parent_present": lambda r: r["parent_visible"] > 0,
        "root_present": lambda r: r["roots"] > 0,
    }
    if items[0]["era"] == "dev":
        tests.update(
            {
                "single_turn": lambda r: r["cli_turns"] == 1,
                "visible_under_768": lambda r: r["visible"] <= 768,
                "budget_sensitivity": lambda r: (
                    r["cli_turns"] == 1 and r["visible"] <= 768 and r["fits"]
                ),
            }
        )
    for name, test in tests.items():
        d[name] = {
            str(value): summarize(v)
            for value in (True, False)
            if (v := [r for r in items if test(r) == value])
        }
    return d


def confidence(dev, old):
    historical = draws(old, seed=SEED + 1)
    current = draws(dev)
    se = draws([r for r in dev if r["family"] == "SE"], seed=SEED + 2)
    dc = draws([r for r in dev if r["family"] == "DC"], seed=SEED + 3)
    ci = {
        "old_minus_dev": interval(historical["pooled"] - current["pooled"]),
        "dev_minus_old_d": interval(current["d"] - historical["d"]),
        "dev_minus_old_de": interval(current["de"] - historical["de"]),
        "se_minus_dc": interval(se["pooled"] - dc["pooled"]),
        "dev": {k: interval(v) for k, v in current.items()},
        "old": {k: interval(v) for k, v in historical.items()},
        "SE": {k: interval(v) for k, v in se.items()},
        "DC": {k: interval(v) for k, v in dc.items()},
        "dev_by_site": {k: interval(v) for k, v in draws(dev, cluster="site").items()},
    }
    for name, sample in (("dev", dev), ("old", old)):
        ci[f"{name}_clear"] = accuracy_interval(
            [r for r in sample if not r["material"]]
        )
    return ci


def subtypes(dev):
    labels = {}
    cases = {r["review_index"]: r for r in rows(OUT / "dev_cases.jsonl")}
    for line in (OUT / "d_subtypes.tsv").read_text().splitlines():
        index, tag, _ = line.split(maxsplit=2)
        item = cases[int(index)]
        assert item["majority"] == "d" and item["qid"] not in labels
        labels[item["qid"]] = tag
    assert labels.keys() == {r["qid"] for r in dev if r["majority"] == "d"}
    result = {}
    for tag in sorted(set(labels.values())):
        matched = [r for r in dev if labels.get(r["qid"]) == tag]
        result[tag] = dict(
            **rate(matched),
            qids=[r["qid"] for r in matched],
            diff_first=sum(r["different_first_doc"] for r in matched),
            material=sum(r["material"] for r in matched),
            families=dict(Counter(r["family"] for r in matched)),
            kinds=dict(Counter(r["kind"] for r in matched)),
        )
    return result


def compare(dev, old, hosts, docs):
    assert max(r["prompt"] for r in old) == 1557
    shared = {r["site"] for r in dev} & {r["site"] for r in old}
    out = {
        "standardized": standardize(dev, old),
        "ci": confidence(dev, old),
        "shared_sites": sorted(shared),
        "d_subtypes": subtypes(dev),
    }
    for era, sample in (("dev", dev), ("old", old)):
        hs = [h for h in hosts if h["era"] == era]
        ds = [d for d in docs if d["era"] == era]
        col = {"all": distribution(sample, ds, hs)}
        for f, items in group(sample, "family").items():
            col[f] = distribution(
                items,
                [d for d in ds if d["family"] == f],
                [h for h in hs if h["family"] == f],
            )
        out[era] = {
            "profiles": col,
            "subsets": subsets(sample),
            "clear_by_family": {
                f: rate([r for r in items if not r["material"]])
                for f, items in group(sample, "family").items()
            },
            "shared": rate([r for r in sample if r["site"] in shared]),
            "seed_totals": [sum(r["grades"][i] for r in sample) for i in range(3)],
        }
    return out
