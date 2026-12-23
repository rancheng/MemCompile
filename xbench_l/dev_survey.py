"""Discourse supply sampling. Metadata only, all listed IDs added to development exclusions."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from xbench_l import prepare
from xbench_l.dev_dc import fetch
from xbench_l.dev_sources import LIC, P, safe, write


def survey(h):
    if h in (
        "users.rust-lang.org",
        "forum.level1techs.com",
        "community.brave.app",
        "talk.macpowerusers.com",
    ):
        for name in ("dc5", "dc6"):
            pid = P.parent / (name + ".pid")
            while pid.exists() and Path("/proc", pid.read_text().strip()).exists():
                time.sleep(5)
        time.sleep(3)
    if not (P / (h + ".catalog")).exists():
        return
    site = h.replace(".", "")
    info, _ = fetch(site, "/categories.json?include_subcategories=true")
    cats = {}

    def add(c):
        cats[c["id"]] = {
            k: c.get(k) for k in ("topics_month", "topics_year", "topics_all_time")
        }
        for sub in c.get("subcategory_list") or []:
            add(sub)

    for c in info["category_list"]["categories"]:
        add(c)
    result = dict(site=h, categories=cats, sample={})
    out = P / (h + ".survey")
    write(out, result)
    for page in range(1, 6):
        obj, _ = fetch(
            site, "/latest.json?order=created&ascending=false&page=" + str(page)
        )
        ts = obj["topic_list"]
        for t in ts["topics"]:
            if not t["pinned"] and t["visible"] and t["archetype"] == "regular":
                result["sample"][t["id"]] = {
                    k: t.get(k)
                    for k in (
                        "category_id",
                        "posts_count",
                        "created_at",
                        "id",
                        "visible",
                        "pinned",
                        "archetype",
                    )
                }
        write(out, result)
        if not ts.get("more_topics_url"):
            break


if __name__ == "__main__":
    prepare.FORUMS.update({h.replace(".", ""): (h, lic) for h, lic in LIC.items()})
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda h: safe(survey, h), sys.argv[1:] or LIC))
