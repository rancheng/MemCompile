"""Descriptive summaries and exploratory environment-cluster uncertainty."""

from collections import Counter, defaultdict

import numpy as np

DRAWS = 10_000
SEED = 20261215
CODES = "abcdefg"
KINDS = ["collection", "carry_over", "divergence"]


def group(items, field):
    by = defaultdict(list)
    for r in items:
        by[r[field]].append(r)
    return dict(sorted(by.items()))


def strata(items):
    yield "all", items
    for fam, sample in group(items, "family").items():
        yield fam, sample
        for k, subset in group(sample, "kind").items():
            yield f"{fam}.{k}", subset
    yield from group(items, "kind").items()


def describe(xs):
    vals = list(xs)
    return dict(
        n=len(vals),
        total=int(sum(vals)),
        mean=float(np.mean(vals)),
        **dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.quantile(vals, [0, 0.1, 0.5, 0.9, 1]).tolist(),
            )
        ),
    )


def tally(labels, names=CODES):
    counts = Counter(c for c in labels if c and c != "-")
    assert counts.keys() <= set(names)
    return {"n": sum(counts.values()), **{c: counts[c] for c in names}}


def rate(items):
    n = len(items)
    assert n
    q = sum(r["passes"] for r in items)
    m = sum(r["passes"] >= 2 for r in items)
    a = {
        "n": n,
        "envs": len({x["env"] for x in items}),
        "sites": len({x["site"] for x in items}),
        "qwen": q,
        "total": 3 * n,
        "pooled": q / (3 * n),
        "majority": m,
        "majority_rate": m / n,
    }
    if items[0]["era"] == "dev":
        s = sum(r["sonnet"] for r in items)
        both = sum(r["sonnet"] and r["passes"] >= 2 for r in items)
        a.update(
            sonnet=s,
            strong_rate=s / n,
            both=both,
            only_9b=m - both,
            only_sonnet=s - both,
            neither=n - m - s + both,
        )
    return a


def boot(values, denom, seed=SEED):
    """Draw whole clusters. Input is numerator(s) and denominator per cluster."""
    rng = np.random.default_rng(seed)
    size = len(denom)
    assert size == len(values)
    weights = rng.multinomial(size, np.ones(size) / size, DRAWS)
    denominator = weights @ np.asarray(denom)
    numerator = weights @ np.asarray(values)
    ok = denominator > 0
    totals = denominator[ok].reshape((-1,) + (1,) * (numerator.ndim - 1))
    return numerator[ok] / totals


def interval(xs):
    return np.quantile(xs, [0.025, 0.975]).tolist()


def draws(items, cluster="env", seed=SEED):
    """Use one set of resamples across estimands for paired contrasts."""
    measures = {
        "pooled": lambda r: r["passes"] / 3,
        "majority": lambda r: int(r["passes"] >= 2),
        "d": lambda r: r["code"][:3].count("d") / 3,
        "de": lambda r: sum(c in "de" for c in r["code"][:3]) / 3,
        "material": lambda r: int(r["material"]),
    }
    if items[0]["era"] == "dev":
        measures["strong"] = lambda r: r["sonnet"]
    groups = list(group(items, cluster).values())
    values = [[sum(f(r) for r in g) for f in measures.values()] for g in groups]
    result = dict(
        zip(measures, boot(values, list(map(len, groups)), seed).T, strict=True)
    )
    if "strong" in result:
        for k in ("majority", "pooled"):
            result[f"strong_minus_{k}"] = result["strong"] - result[k]
    return result


def accuracy_interval(items):
    by = list(group(items, "env").values())
    samples = boot([sum(r["passes"] for r in g) for g in by], [3 * len(g) for g in by])
    return interval(samples)


def distribution(items, docs, hosts):
    used = [d for d in docs if d["uses"]]
    supported = [n for r in items for n in r["body_chars"]]
    return dict(
        **rate(items),
        n_host_total=len(hosts),
        n_docs=len(docs),
        n_used_docs=len(used),
        n_units_in_envs=sum(h["units"] for h in hosts),
        n_units_used_docs=sum(d["units"] for d in used),
        unique_supports=len({s for r in items for s in r["ids"]}),
        kinds=tally((r["kind"] for r in items), KINDS),
        n_flags={f: sum(f in r["flags"] for r in items) for f in "abfmuq-"},
        n_material=sum(r["material"] for r in items),
        counts={
            k: sum(bool(r[k]) for r in items)
            for k in (
                "named_speaker",
                "shared_speaker",
                "roots",
                "nested",
                "parent_visible",
                "notation",
                "masked",
                "body_alias",
                "same_order",
                "different_first_doc",
                "fits",
            )
        },
        questions={
            k: describe(r[k] for r in items)
            for k in (
                "n_support",
                "n_posts",
                "n_core",
                "n_facts",
                "speakers",
                "replies",
                "nested",
                "parent_visible",
                "roots",
                "question_tokens",
                "reference_tokens",
                "reference_words",
                "prompt",
            )
        },
        docs={
            k: describe(d[k] for d in used)
            for k in (
                "units",
                "posts",
                "speakers",
                "root",
                "replies",
                "nested",
                "retained_parents",
            )
        },
        body_chars=describe(supported),
        n_short=sum(n < 180 for n in supported),
        n_long=sum(n > 1400 for n in supported),
        n_packet_short=sum(min(r["body_chars"]) < 180 for r in items),
        n_packet_long=sum(max(r["body_chars"]) > 1400 for r in items),
        turn_chars=describe(n for r in items for n in r["turn_chars"]),
        qwen_output=describe(n for r in items for n in r["output"]),
        sonnet_output=describe(r["visible"] for r in items)
        if items[0]["era"] == "dev"
        else None,
        histograms={
            k: dict(sorted(Counter(r[k] for r in items).items()))
            for k in ("n_support", "n_posts", "n_core", "n_facts", "passes", "roots")
        },
    )
