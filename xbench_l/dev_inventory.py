"""Count disjoint tag/category capacity. Never export an unreserved source candidate."""

import math
import re
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from xbench_l.dev_common import deny, key, lines
from xbench_l.dev_dc import eligible
from xbench_l.dev_prepare import BATCH, FORUMS, PILOT_GROUPS
from xbench_l.dev_sources import LIC, D, P, read, write
from xbench_l.prepare import save


def capacity(ns):
    n = len(ns)
    # Proxy packed in date order, including 5 cores per full bin. No thread reuse.
    bins = cnt = mass = 0
    for v in ns:
        mass += v
        cnt += 1
        if cnt >= 6 and mass >= 100000:
            bins += 1
            cnt = mass = 0
    return dict(
        threads=n,
        cores4=n // 4,
        cores5=n // 5,
        tokens=sum(ns),
        filler85=sum(ns) // 85000,
        ceiling=min(n // 6, sum(ns) // 100000),
        packed=bins,
    )


def listings(h, cat):
    # Include supplementary category pages, partial attempts and deduplicated recent listings.
    ts = cat["listings"].copy()
    suggested = {}
    for p in sorted((P / h).glob("*")):
        if p.suffix == ".part":
            continue
        try:
            data = read(p)
        except ValueError:
            continue
        for t in data.get("topic_list", {}).get("topics", []):
            if t.get("category_id"):
                ts.setdefault(str(t["id"]), t)
        for name in ("related_topics", "suggested_topics", "similar_topics"):
            for t in data.get(name) or []:
                suggested[str(t["id"])] = str(t.get("category_id"))
    return ts, suggested


def inventory():
    blocked, _ = deny()
    for site, _, _, ids in PILOT_GROUPS:
        blocked.update(f"https://{FORUMS[site][0]}/t/{i}" for i in ids)
    previous = blocked.copy()
    reserved = Counter()
    for f in BATCH.glob("*/corpus.jsonl"):
        for r in lines(f):
            for d in r["meta"]["docs"]:
                reserved[d["host"], str(d.get("category", d["topic"]))] += 1
                blocked.add(key(d["url"]))
    se = []
    raw = Counter()
    for f in sorted(P.glob("*.se")):
        obj = read(f)
        raw.update(obj["rejected"])
        site = obj["site"] + ".stackexchange.com"
        for tag, ns in obj["sizes"].items():
            exposed = obj["candidates"].get(tag, [])
            blocked.update(t["url"] for t in exposed)
            used = reserved[site, tag]
            assert used <= len(exposed)
            se.append(
                dict(
                    site=site,
                    tag=tag,
                    dates=obj["dates"],
                    dev=used,
                    projected=len(exposed),
                    before=capacity(ns),
                    after=capacity(ns[len(exposed) :]),
                )
            )
    save(D / "tags.jsonl", se)
    # All prior cached topic/listing IDs, including all attempted/discarded DC rows, are excluded.
    extra = defaultdict(set)
    for r in lines(D / "http.jsonl"):
        u = urlsplit(r["url"])
        m = re.match(r"/t/(\d+)", u.path)
        if u.hostname in LIC and m:
            extra[u.hostname].add(m[1])
    dc = []
    for h in LIC:
        path = P / (h + ".catalog")
        if not path.exists():
            continue
        cat = read(path)
        ts, suggested = listings(h, cat)
        survey = P / (h + ".survey")
        obj = read(survey) if survey.exists() else {}
        sample = obj.get("sample", {})
        known = {k: str(t["category_id"]) for k, t in ts.items()}
        known.update({k: str(t["category_id"]) for k, t in sample.items()})
        only_suggested = Counter(v for k, v in suggested.items() if k not in known)
        known = suggested | known
        exposed = Counter(known.values())
        for i in set(known) | extra[h]:
            blocked.add(f"https://{h}/t/{i}")
        top = Counter(str(t["category_id"]) for t in ts.values() if eligible(t))
        prev = Counter(
            known.get(u.split("/")[-1])
            for u in previous
            if u.startswith(f"https://{h}/t/")
        )
        # Unmatched older URLs aren't credited to the recent frame.
        for k, c in cat["categories"].items():
            f = P / f"{h}.{k}.dc"
            rows = read(f)["rows"].values() if f.exists() else []
            ns = [t["proxy"] for t in rows if t["proxy"]]
            yr = obj.get("categories", {}).get(k, {}).get("topics_year")
            sampled = [t for t in sample.values() if str(t["category_id"]) == k]
            dc.append(
                dict(
                    site=h,
                    category=k,
                    name=c["name"],
                    parent=c["parent_category_id"],
                    topics=c["topic_count"],
                    posts=c["post_count"],
                    year=yr,
                    listed=exposed[k],
                    only_suggested=only_suggested[k],
                    year_left=max(0, yr - exposed[k]) if yr is not None else None,
                    gross_left=max(0, c["topic_count"] - exposed[k]),
                    top_eligible=top[k],
                    seen_before=prev[k],
                    sample=len(sampled),
                    qualified=sum(map(eligible, sampled)),
                    fetched=len(rows),
                    rejected=dict(Counter(t["reason"] for t in rows if t["reason"])),
                    dev=reserved[h, k],
                    **capacity(ns),
                )
            )
    # Residual parent volume if yearly counts already include children.
    children = Counter()
    for r in dc:
        children[r["site"], str(r["parent"])] += r["year"] or 0
    for r in dc:
        r["direct"] = max(0, (r["year"] or 0) - children[r["site"], r["category"]])
        r["direct_left"] = max(0, r["direct"] - r["listed"])
    save(D / "categories.jsonl", dc)
    save(
        P / "never_test.jsonl",
        [dict(url=k, split="development_or_previous") for k in sorted(blocked)],
    )
    result = {"SE": {}, "DC": {}}
    for label in ("before", "after"):
        result["SE"][label] = dict(sum((Counter(r[label]) for r in se), Counter()))
    result["SE"].update(
        sites=len({r["site"] for r in se}),
        groups=len(se),
        raw_rejections=raw,
        raw=sum(raw.values()) + result["SE"]["before"]["threads"],
        projected=sum(t["projected"] for t in se),
    )
    # Model screened tokens per topic using recent ordinary listings and measured dev conversion.
    # Use only leaves with observed annual counts for the one-year sensitivity.
    parents = {(r["site"], str(r["parent"])) for r in dc}
    leaf = [
        r
        for r in dc
        if (r["site"], r["category"]) not in parents and r["year"] is not None
    ]
    agg = Counter()
    for r in dc:
        agg.update({k: v for k, v in r.items() if type(v) == int and k != "parent"})
    result["DC"] = dict(sites=len({r["site"] for r in dc}), groups=len(dc), **agg)
    # Use each forum's recent activity and actual screened mass. Five forums
    # contribute metadata only, so pool the second stage for those.
    by_site = defaultdict(Counter)
    for r in dc:
        by_site[r["site"]].update(
            {
                k: r[k]
                for k in (
                    "sample",
                    "qualified",
                    "fetched",
                    "threads",
                    "tokens",
                    "dev",
                    "listed",
                )
            }
        )
    breakdown = []
    for h, s in sorted(by_site.items()):
        first = s if s["sample"] else agg
        second = s if s["fetched"] else agg
        coef = first["qualified"] / first["sample"] / second["fetched"]
        mass = coef * second["tokens"]
        count = coef * second["threads"]
        row = dict(site=h, license=LIC[h], **s, pooled_conversion=not s["fetched"])
        for field, group in (
            ("year", leaf),
            ("year_left", leaf),
            ("direct", dc),
            ("direct_left", dc),
        ):
            sizes = [
                r[field] for r in group if r["site"] == h and r["year"] is not None
            ]
            row[field] = dict(
                topics=sum(sizes),
                **{
                    k: sum(math.floor(v * factor) for v in sizes)
                    for k, factor in (
                        ("core5", count / 5),
                        ("filler85", mass / 85000),
                        ("joint", min(count / 6, mass / 100000)),
                    )
                },
            )
        breakdown.append(row)
    save(D / "forum_capacity.jsonl", breakdown)
    result["DC"]["site_weighted"] = {
        field: dict(sum((Counter(r[field]) for r in breakdown), Counter()))
        for field in ("year", "year_left", "direct", "direct_left")
    }
    for name, pool, fields in [
        ("annual", leaf, ("year", "year_left")),
        (
            "residual",
            [r for r in dc if r["year"] is not None],
            ("direct", "direct_left"),
        ),
        ("annual_all", [r for r in dc if r["year"] is not None], ("year", "year_left")),
        ("stock", dc, ("topics", "gross_left")),
    ]:
        scenarios = {}
        for field in fields:
            counts = [r[field] for r in pool]
            stats = dict(
                topics=sum(counts),
                core4=sum(n // 4 for n in counts),
                core5=sum(n // 5 for n in counts),
                joint_max=sum(n // 6 for n in counts),
            )
            if agg["sample"] and agg["fetched"]:
                rate = agg["qualified"] / agg["sample"]
                conversion = agg["threads"] / agg["fetched"]
                mass = agg["tokens"] / agg["fetched"]
                for scale in (1, 0.5, 0.25):
                    stats[str(scale)] = {
                        label: sum(math.floor(n * scale * rate * coef) for n in counts)
                        for label, coef in [
                            ("core5", conversion / 5),
                            ("filler85", mass / 85000),
                            ("joint", min(conversion / 6, mass / 100000)),
                        ]
                    }
            scenarios[field] = stats
        result["DC"][name] = dict(categories=len(pool), **scenarios)
    assert all(r["dev"] <= r["threads"] for r in dc)
    assert sum(reserved.values()) == sum(r["dev"] for r in dc + se)
    result["DC"]["survey_sites"] = len(list(P.glob("*.survey")))
    write(D / "supply.json", result)
    return result


if __name__ == "__main__":
    print(inventory())
