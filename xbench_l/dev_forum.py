"""Aggregate category inventory and bounded recent topic samples, WS-L 4.2."""

import concurrent.futures as cf
import hashlib
import sys

from xbench_l.dev_sources import LIC, P, get, iso, read, safe, write


def forum(h, endpoint):
    assert h in LIC and (P / (h + ".tos")).exists()
    cache = P / h
    cache.mkdir(exist_ok=True)
    f = get(h, endpoint, cache / hashlib.sha256(endpoint.encode()).hexdigest())
    return read(f), iso(f.stat().st_mtime)


def catalog(h):
    if not (P / (h + ".tos")).exists():
        return
    site, stamp = forum(h, "/site.json")
    cats = {
        c["id"]: {
            k: c.get(k)
            for k in (
                "id",
                "name",
                "slug",
                "topic_count",
                "post_count",
                "parent_category_id",
                "topics_year",
                "topics_month",
                "topics_week",
            )
        }
        for c in site["categories"]
        if not c.get("read_restricted")
    }
    obj = dict(site=h, date=stamp, categories=cats, listings={}, pages={})
    path = P / (h + ".catalog")
    write(path, obj)
    for period, limit in (("quarterly", 8), ("yearly", 6)):
        for i in range(limit):
            endpoint = "/top.json?period=" + period + ("&page=" + str(i) if i else "")
            data, _ = forum(h, endpoint)
            page = data["topic_list"]
            known = set(obj["listings"])
            for t in page["topics"]:
                obj["listings"][t["id"]] = {
                    k: t.get(k)
                    for k in (
                        "id",
                        "category_id",
                        "title",
                        "posts_count",
                        "created_at",
                        "visible",
                        "pinned",
                        "tags",
                        "archetype",
                    )
                }
            obj["pages"][period] = i + 1
            write(path, obj)
            if not page.get("more_topics_url") or not set(obj["listings"]) - known:
                break


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda h: safe(catalog, h), sys.argv[1:] or LIC))
