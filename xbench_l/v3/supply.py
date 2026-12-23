"""Historical capacity proxies only. Never collect, identify, export or allocate fresh test sources."""

import argparse
import heapq
import math
from collections import Counter, defaultdict

import numpy as np

from xbench_l.diagnosis.common import rows
from xbench_l.v2.common import read
from xbench_l.v3.common import record
from xbench_l.v3.sample import DEV, sha

PRIVATE = DEV / "private"
MINIMUM = 100_000
TARGETS = (100_000, 105_000)
DRAW_SEED = 20261221
DRAWS = 10_000


def tag_bins(sizes):
    packs = count = mass = 0
    for size in sizes:
        count += 1
        mass += size
        if mass >= MINIMUM and count >= 6:
            packs += 1
            count = mass = 0
    return packs


def pack_site(groups, target=MINIMUM):
    """One anonymous size per thread. Reserve disjoint five-core groups within tags.

    Start with the joint site ceiling. Put longest remaining whole threads into
    the shortest bin. Decrement the number of bins until every bin reaches target.
    Never emit an index, title, tag assignment, source ID or selected group.
    """
    masses = {}
    candidates = []
    for j, sizes in enumerate(groups):
        keys = []
        for i, n in enumerate(sizes):
            assert 500 <= n <= 22000
            masses[j, i] = n
            if 1050 <= n <= 6800:
                keys.append((j, i))
        for off in range(0, len(keys) - 4, 5):
            candidates.append(keys[off : off + 5])
    candidates.sort(key=lambda g: abs(sum(masses[k] for k in g) - 15000))
    ceiling = min(len(masses) // 6, len(candidates), sum(masses.values()) // target)
    seq = sorted(masses, key=lambda k: -masses[k])
    for n in range(ceiling, -1, -1):
        used = {k for group in candidates[:n] for k in group}
        assert len(used) == 5 * n
        core = [sum(masses[k] for k in g) for g in candidates[:n]]
        heap = [(v, i) for i, v in enumerate(core)]
        heapq.heapify(heap)
        other = 0
        for k in seq:
            if not heap or heap[0][0] >= target:
                break
            if k in used:
                continue
            v, j = heap[0]
            other += int(k[0] != candidates[j][0][0])
            heapq.heapreplace(heap, (v + masses[k], j))
            used.add(k)
        if n and heap[0][0] < target:
            continue
        assert all(target <= v <= 150000 for v, _ in heap)
        used_tokens = sum(masses[k] for k in used)
        assert len(used) >= 6 * n and used_tokens == sum(v for v, _ in heap)
        return {
            "ceiling": ceiling,
            "starts": n,
            "cores": 5 * n,
            "fillers": len(used) - 5 * n,
            "cross_tag_fillers": other,
            "core_tokens": sum(core),
            "packed_tokens": used_tokens,
            "unspent_tokens": sum(masses.values()) - used_tokens,
        }
    raise AssertionError("zero bins must be feasible")


def stack_exchange():
    before = read(DEV / "supply.json")["SE"]
    old = {(r["site"], r["tag"]): r for r in rows(DEV / "tags.jsonl")}
    sites = []
    for fp in sorted(PRIVATE.glob("*.se")):
        obj = read(fp)
        site = obj["site"] + ".stackexchange.com"
        residual = []
        exposed = 0
        for tag, ns in obj["sizes"].items():
            n = len(obj["candidates"].get(tag, []))
            exposed += n
            group = ns[n:]
            check = old.pop((site, tag))
            assert n == check["projected"]
            assert len(group) == check["after"]["threads"]
            assert sum(group) == check["after"]["tokens"]
            assert tag_bins(group) == check["after"]["packed"]
            residual.append(group)
        sites.append(
            {
                "family": "SE",
                "site": site,
                "excluded_projections": exposed,
                "threads": sum(map(len, residual)),
                "tokens": sum(map(sum, residual)),
                "old_starts": sum(map(tag_bins, residual)),
                "targets": {str(k): pack_site(residual, k) for k in TARGETS},
            }
        )
    assert not old and len(sites) == before["sites"]
    totals = {
        k: sum(r[k] for r in sites)
        for k in ("excluded_projections", "threads", "tokens", "old_starts")
    }
    assert totals["excluded_projections"] == before["projected"]
    assert totals["old_starts"] == before["after"]["packed"]
    assert [totals[k] for k in ("threads", "tokens")] == [
        before["after"][k] for k in ("threads", "tokens")
    ]
    totals["sites"] = len(sites)
    totals["targets"] = {
        str(t): {
            k: sum(s["targets"][str(t)][k] for s in sites)
            for k in sites[0]["targets"][str(t)]
        }
        for t in TARGETS
    }
    return totals, sites


def forum_counts():
    """Match the v1 screened size series, including zeros for rejected development fetches."""
    sizes = defaultdict(list)
    for p in sorted(PRIVATE.glob("*.dc")):
        site = p.name.rsplit(".", 2)[0]
        sizes[site].extend(x["proxy"] or 0 for x in read(p)["rows"].values())
    sites = sorted(rows(DEV / "forum_capacity.jsonl"), key=lambda r: r["site"])
    cats = list(rows(DEV / "categories.jsonl"))
    parents = {(r["site"], str(r["parent"])) for r in cats}
    for s in sites:
        h = s["site"]
        ns = sizes[h]
        assert (len(ns), sum(n > 0 for n in ns), sum(ns)) == (
            s["fetched"],
            s["threads"],
            s["tokens"],
        )
        assert s["pooled_conversion"] == (not ns)
        cs = [r for r in cats if r["site"] == h and r["year"] is not None]
        for r in cs:
            assert r["year_left"] == max(0, r["year"] - r["listed"])
            assert r["direct_left"] == max(0, r["direct"] - r["listed"])
        bins = {
            "leaf": [r["year_left"] for r in cs if (h, r["category"]) not in parents],
            "residual": [r["direct_left"] for r in cs],
        }
        assert [sum(v) for v in bins.values()] == [
            s[k]["topics"] for k in ("year_left", "direct_left")
        ]
        s["bins"] = {
            k: np.asarray([v for v in values if v > 0], dtype=int)
            for k, values in bins.items()
        }
    return sites, sizes


def dc_capacity(bins, screened, tokens, scale=1, target=MINIMUM, core_screened=None):
    """Keep cores category-specific, pool fillers at site level, spend total mass once."""
    n = int(bins.sum())
    core_rate = screened if core_screened is None else core_screened
    core5 = int(np.floor(bins * (core_rate * scale / 5)).sum())
    thread_cap = math.floor(n * scale * screened / 6)
    token_cap = math.floor(n * scale * tokens / target)
    old = int(np.floor(bins * min(screened / 6, tokens / target) * scale).sum())
    return {
        "topics": n,
        "category_core5": core5,
        "thread_cap": thread_cap,
        "token_cap": token_cap,
        "old_starts": old,
        "starts": min(core5, thread_cap, token_cap),
    }


def rates(series, freq):
    return (
        freq * np.mean(series > 0),
        freq * series.mean(),
        freq * np.mean((series >= 1050) & (series <= 6800)),
    )


def resample(series, rng):
    # Nonparametric bootstrap of fetches within forum. Pooled fallback shared across sites.
    bins = np.array(
        [series > 0, series, (series >= 1050) & (series <= 6800)], dtype=float
    )
    n = len(series)
    out = np.empty((3, DRAWS))
    for j in range(0, DRAWS, 250):
        index = rng.integers(n, size=(min(250, DRAWS - j), n))
        out[:, j : j + index.shape[0]] = bins[:, index].mean(axis=2)
    return out


def forum():
    sites, sizes = forum_counts()
    rng = np.random.default_rng(DRAW_SEED)
    pool = np.array([v for s in sites for v in sizes[s["site"]]])
    pooled_draws = resample(pool, rng)
    pooled_freq = sum(s["qualified"] for s in sites) / sum(s["sample"] for s in sites)
    totals = {"leaf": Counter(), "residual": Counter()}
    draws = {name: np.zeros(DRAWS, dtype=int) for name in totals}
    result = []
    for s in sites:
        h = s["site"]
        freq = s["qualified"] / s["sample"]
        series = np.array(sizes[h]) if sizes[h] else pool
        screened, tokens, core = rates(series, freq)
        boot = resample(series, rng) if sizes[h] else pooled_draws
        qual = rng.binomial(s["sample"], freq, size=DRAWS) / s["sample"]
        counts, mass, _ = boot * qual
        row = {
            "family": "DC",
            "site": h,
            "pooled_fetch_rates": not sizes[h],
            "screened_per_topic": float(screened),
            "tokens_per_topic": float(tokens),
        }
        for name, bins in s["bins"].items():
            base = dc_capacity(bins, screened, tokens)
            label = "year_left" if name == "leaf" else "direct_left"
            assert base["old_starts"] == s[label]["joint"]
            assert base["category_core5"] == s[label]["core5"]
            scenarios = {
                **base,
                "target105": dc_capacity(bins, screened, tokens, target=105000)[
                    "starts"
                ],
                "core_preferred": dc_capacity(
                    bins, screened, tokens, core_screened=core
                )["starts"],
                "pooled": dc_capacity(bins, *rates(pool, pooled_freq)[:2])["starts"],
                "conversion75": dc_capacity(bins, screened, tokens, scale=0.75)[
                    "starts"
                ],
                "conversion50": dc_capacity(bins, screened, tokens, scale=0.50)[
                    "starts"
                ],
                "conversion25": dc_capacity(bins, screened, tokens, scale=0.25)[
                    "starts"
                ],
            }
            row[name] = scenarios
            totals[name].update(scenarios)
            cores = np.floor(np.outer(counts / 5, bins)).sum(axis=1)
            units = np.floor(bins.sum() * np.minimum(counts / 6, mass / MINIMUM))
            draws[name] += np.minimum(cores, units).astype(int)
        result.append(row)
    summary = {
        k: {
            **v,
            "rate_bootstrap95": np.quantile(draws[k], [0.025, 0.975]).tolist(),
            "top_site_starts": max(r[k]["starts"] for r in result),
        }
        for k, v in totals.items()
    }
    summary.update(
        sites=len(result),
        pooled_fallbacks=sum(r["pooled_fetch_rates"] for r in result),
        bootstrap_draws=DRAWS,
        seed=DRAW_SEED,
        listed=sum(s["listed"] for s in sites),
    )
    return summary, result


def supply(save=True):
    files = [
        DEV / f
        for f in (
            "tags.jsonl",
            "categories.jsonl",
            "forum_capacity.jsonl",
            "supply.json",
        )
    ]
    files += sorted(PRIVATE.glob("*.se")) + sorted(PRIVATE.glob("*.dc"))
    se, tags = stack_exchange()
    dc, forums = forum()
    inventory = {
        "development_only": True,
        "SE": se,
        "DC": dc,
        "input_sha256": {str(p): sha(p) for p in files},
    }
    if save:
        record("supply.json", inventory)
        record("supply_by_site.jsonl", tags + forums, lines=True)
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", action="store_true")
    inv = supply(not p.parse_args().preview)
    print("SE", inv["SE"])
    print("DC", inv["DC"])
