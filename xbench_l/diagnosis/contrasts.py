"""Unadjusted development contrasts with paired environment resampling."""

import numpy as np

from xbench_l.diagnosis.common import OUT, rows
from xbench_l.diagnosis.sheets import summarize
from xbench_l.diagnosis.stats import DRAWS, SEED, group, interval


def contrast(items, left, right, value):
    """Question-weighted difference and equal-weight within mixed environment difference.

    Can compare overlapping sets. All draws use the same host weights on both sides.
    """
    by = list(group(items, "env").values())
    matrix = []
    for sample in by:
        row = []
        for pick in (left, right):
            vals = [value(r) for r in sample if pick(r)]
            row.extend([sum(vals), len(vals)])
        matrix.append(row)
    ns = len(by)
    x = np.asarray(matrix, dtype=float)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(ns, np.ones(ns) / ns, DRAWS)

    def report(z):
        a, b, c, d = z.sum(axis=0)
        a0, b0, c0, d0 = (w @ z).T
        ok = (b0 * d0) > 0
        delta = a0[ok] / b0[ok] - c0[ok] / d0[ok]
        return {
            "left": a / b,
            "right": c / d,
            "difference": a / b - c / d,
            "ci": interval(delta),
            "draws": int(ok.sum()),
        }

    keep = (x[:, 1] * x[:, 3]) > 0
    result = {
        "n_left": int(x[:, 1].sum()),
        "n_right": int(x[:, 3].sum()),
        "pooled": report(x),
        "mixed_envs": int(keep.sum()),
    }
    if keep.any():
        z = np.zeros_like(x)
        z[keep, :2] = x[keep, :2] / x[keep, 1:2]
        z[keep, 2:] = x[keep, 2:] / x[keep, 3:]
        result["within_mixed_env"] = report(z)
    return result


def contrasts(dev, old, subtypes):
    def pooled(r):
        return r["passes"] / 3

    def incidence(r):
        return r["code"][:3].count("d") / 3

    def comparisons(sample, pred):
        return {
            key: contrast(sample, pred, lambda r: not pred(r), f)
            for key, f in [
                ("pooled", pooled),
                ("d_rate", incidence),
                ("e_rate", lambda r: r["code"][:3].count("e") / 3),
            ]
        }

    report = {}
    for name, sample in (("dev", dev), ("old", old)):
        report[name] = {
            "first_proposal_differs_from_corpus": comparisons(
                sample, lambda r: r["different_first_doc"]
            ),
            "proposal_list_differs_from_corpus": comparisons(
                sample, lambda r: not r["same_order"]
            ),
            "first_proposal_follows_pair": sum(r["first_matches_pair"] for r in sample),
            "first_shown_follows_pair": sum(
                r["shown_first_matches_pair"] for r in sample
            ),
            "material": comparisons(sample, lambda r: r["material"]),
            "notation": comparisons(sample, lambda r: r["notation"]),
            "n_core_at_least_5": comparisons(sample, lambda r: r["n_core"] >= 5),
            "n_support_at_least_5": comparisons(sample, lambda r: r["n_support"] >= 5),
        }
    report["dev"]["first_proposal_differs_from_corpus"]["cross_miss"] = contrast(
        dev,
        lambda r: r["different_first_doc"],
        lambda r: not r["different_first_doc"],
        lambda r: r["qid"] in subtypes["cross"]["qids"],
    )
    report["dev"]["shown_reverses_pair"] = comparisons(
        dev, lambda r: not r["shown_first_matches_pair"]
    )
    report["dev"]["first_shown_by_pair_cross"] = contrast(
        dev,
        lambda r: not r["shown_first_matches_pair"],
        lambda r: r["shown_first_matches_pair"],
        lambda r: r["qid"] in subtypes["cross"]["qids"],
    )
    report["main_minus_original"] = {}
    for scope in ("eligible", "selected"):
        ids = {
            tag: {
                k
                for h in rows(OUT / "allocations.jsonl")
                if h["rule"] == tag
                for k in h[scope]
            }
            for tag in ("main", "original")
        }
        report["main_minus_original"][scope] = contrast(
            dev,
            lambda r, allowed=ids["main"]: r["qid"] in allowed,
            lambda r, allowed=ids["original"]: r["qid"] in allowed,
            pooled,
        )
    report["agreement_sensitivity"] = {}
    for key, pred in (
        ("majority", lambda r: True),
        ("sonnet_pass", lambda r: r["sonnet"]),
        ("clear", lambda r: not r["material"]),
        ("clear_strong_pass", lambda r: r["sonnet"] and not r["material"]),
        ("no_flags_strong_pass", lambda r: r["sonnet"] and r["flags"] == "-"),
    ):
        cohort = [r for r in dev if r["majority"] and pred(r)]
        both = [
            r["qid"]
            for r in cohort
            if r["majority"] in "de" and summarize(r["precode"])["majority"] in "de"
        ]
        report["agreement_sensitivity"][key] = {
            "n": len(cohort),
            "both_de": len(both),
            "ids": both,
        }
    return report
