"""Descriptive rates and whole-environment uncertainty for the locked v3 cohorts."""

import math
from collections import Counter, defaultdict

import numpy as np

from xbench_l.diagnosis.common import SEEDS
from xbench_l.v2.common import KINDS, count
from xbench_l.v3.common import BOOT_SEED
from xbench_l.v3.sample import FAMILIES, family

DRAWS = 20_000
CONDITIONS = (
    "floor",
    "opus_floor",
    "gold",
    "sonnet",
    *("gold_" + str(k) for k in SEEDS),
)


def describe(x):
    a = list(x)
    if not a:
        return {"n": 0}
    low, p10, p50, p90, high = np.quantile(a, [0, 0.1, 0.5, 0.9, 1])
    return {
        "n": len(a),
        "mean": float(np.mean(a)),
        "min": float(low),
        "p10": float(p10),
        "median": float(p50),
        "p90": float(p90),
        "max": float(high),
    }


def interval(a):
    x = np.asarray(a)
    x = x[~np.isnan(x)]
    if not len(x):
        return [None, None]
    if not np.isfinite(x).all():
        v = np.quantile(x, [0.025, 0.975], method="inverted_cdf")
        return [float(t) if np.isfinite(t) else "infinite" for t in v]
    return np.quantile(x, [0.025, 0.975]).tolist()


def wilson(x, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    den = 1 + z**2 / n
    center = (x / n + z**2 / (2 * n)) / den
    spread = z * math.sqrt((x / n) * (1 - x / n) / n + z**2 / (4 * n**2)) / den
    return [max(0, center - spread), min(1, center + spread)]


def weights(envs):
    """One count per whole start, carrying all seeds. Stratify by source family."""
    rng = np.random.default_rng(BOOT_SEED)
    weights = {}
    for f in FAMILIES:
        names = sorted(k for k in envs if family(k) == f)
        w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS)
        weights.update(zip(names, w.T, strict=True))
    return weights


def group_names(envs, group):
    return [k for k in sorted(envs) if group == "all" or family(k) == group]


def grades_by_question(scores):
    grades = defaultdict(dict)
    for s in scores:
        g = grades[s["qid"]]
        if s["mode"] == "gold":
            g["gold_" + str(s["seed"])] = s["grade"]
        else:
            g[s["mode"]] = s["grade"]
    for g in grades.values():
        g["gold"] = sum(g["gold_" + str(seed)] for seed in SEEDS)
        assert g.keys() == set(CONDITIONS)
    return grades


def panel(qs, grades, names, w):
    data = [q for q in qs if q["conv"] in names]
    ns = Counter(q["conv"] for q in data)
    draws = np.column_stack([w[k] for k in names])
    totals = np.array([ns[k] for k in names])
    sample = draws @ totals
    result = {}
    for mode in CONDITIONS:
        by_env = Counter()
        for q in data:
            by_env[q["conv"]] += grades[q["qid"]][mode]
        seed_count = 3 if mode == "gold" else 1
        n, hits = len(data) * seed_count, by_env.total()
        boot = draws @ np.array([by_env[k] for k in names])
        with np.errstate(divide="ignore", invalid="ignore"):
            est = boot / (sample * seed_count)
        result[mode] = {
            "hits": hits,
            "trials": n,
            "rate": hits / n if n else None,
            "cluster95": interval(est),
            "empty_draws": int((sample == 0).sum()),
        }
        if mode in ("floor", "opus_floor", "sonnet"):
            result[mode]["wilson95"] = wilson(hits, n)
    return {
        "questions": len(data),
        "represented": len(ns),
        "kinds": {k: sum(q["kind"] == k for q in data) for k in KINDS},
        "both_floors_correct": sum(
            grades[q["qid"]]["floor"] * grades[q["qid"]]["opus_floor"] for q in data
        ),
        "sonnet_recovers_9b_majority_miss": sum(
            grades[q["qid"]]["sonnet"] and grades[q["qid"]]["gold"] <= 1 for q in data
        ),
        "gold_passes_per_question": {
            str(i): sum(grades[q["qid"]]["gold"] == i for q in data) for i in range(4)
        },
        "accuracy": result,
    }


def site_sensitivity(starts):
    """Delete one represented site at a time. Never reselect items or filter starts by grade."""
    sites = {r["site"] for r in starts if r["retained"]}
    out = {}
    for mode in ("gold", "floor", "opus_floor", "sonnet"):
        rates = []
        for site in sorted(sites):
            keep = [r for r in starts if r["site"] != site]
            n = sum(r["retained"] for r in keep) * (3 if mode == "gold" else 1)
            if n:
                rates.append(sum(r[mode + "_hits"] for r in keep) / n)
        out[mode] = [min(rates), max(rates)] if rates else [None, None]
    return {"represented_sites": len(sites), "ranges": out}


def lengths(envs, qs, answers):
    ids = {q["qid"] for q in qs}
    ans = [a for a in answers if a["qid"] in ids]
    evidence = []
    for q in qs:
        ts = envs[q["conv"]].turns
        evidence.append(count("\n".join(f"[{i}] {ts[i]}" for i in q["support_turns"])))
    return {
        "question": describe(count(q["question"]) for q in qs),
        "reference": describe(count(q["answer"]) for q in qs),
        "gold_evidence": describe(evidence),
        "gold_input": describe(q["prompt_tokens"] for q in qs),
        "facts": describe(len(q["required"]) for q in qs),
        "fact_counts": dict(Counter(str(len(q["required"])) for q in qs)),
        "support_turns": describe(len(q["support_turns"]) for q in qs),
        "output": {
            mode: {
                "prompt": describe(
                    a["prompt_tokens"] for a in ans if a["mode"] == mode
                ),
                "visible_qwen": describe(
                    count(a["answer"]) for a in ans if a["mode"] == mode
                ),
                "reported": describe(
                    a["completion_tokens"]
                    for a in ans
                    if a["mode"] == mode and a.get("completion_tokens") is not None
                ),
                "finish": dict(Counter(a["finish"] for a in ans if a["mode"] == mode)),
            }
            for mode in ("floor", "opus_floor", "gold", "sonnet")
        },
    }


def decision(result, nreview):
    out = {}
    for k in ("floor", "opus_floor", "gold"):
        r = result["accuracy"][k]
        x, n = r["hits"], r["trials"]
        ok = (5 * x >= 4 * n) if k == "gold" else (20 * x <= n)
        out[k] = {
            "status": ("PASS" if ok else "FAIL") if n else "NOT MEASURED",
            "hits": x,
            "trials": n,
            "threshold": 0.8 if k == "gold" else 0.05,
            "required_integer_bound": (4 * n + 4) // 5 if k == "gold" else n // 20,
        }
    out["independent_review"] = {
        "status": "PENDING" if nreview == 40 else "INSUFFICIENT SAMPLE",
        "questions": nreview,
        "threshold": 0.10,
        "maximum_defects_in_40": 4,
    }
    out["overall"] = (
        "FAIL"
        if any(out[k]["status"] == "FAIL" for k in ("floor", "opus_floor", "gold"))
        else out["independent_review"]["status"]
    )
    return out
