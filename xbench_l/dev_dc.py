"""Fetch only development threads. Reuse pilot pagination and projection."""

import concurrent.futures as cf
import sys
import time
from urllib.parse import quote

import requests

from xbench_l import prepare, topics
from xbench_l.dev_common import assess, deny, key
from xbench_l.dev_forum import forum
from xbench_l.dev_sources import LIC, P, log, read, safe, write

# Category order is fixed before reading posts. Stop at up to four viable bins per host.
GROUPS = {
    "discuss.python.org": [6, 7, 23, 32],
    "discourse.nixos.org": [9, 14, 8],
    "users.rust-lang.org": [5, 1, 8],
    "discourse.julialang.org": [6, 60],
    "forum.openwrt.org": [6, 8, 11, 13],
    "discuss.pixls.us": [19, 7],
    "discuss.linuxcontainers.org": [19, 21],
    "talk.macpowerusers.com": [7, 5, 19],
    "discourse.mcneel.com": [147, 2, 1],
    "community.home-assistant.io": [11, 47, 64],
    "forum.level1techs.com": [27, 155, 78],
    "forums.swift.org": [5, 21],
    "community.brave.app": [75, 76],
    "discourse.mc-stan.org": [9],
    "discourse.gohugo.io": [34],
    "internals.rust-lang.org": [21, 13],
    "forum.rclone.org": [6],
    "discourse.gnome.org": [7, 6],
    "discourse.threejs.org": [6],
    "discourse.pi-hole.net": [11],
    "forum.ansible.com": [6, 7],
    "discourse.openrobotics.org": [10, 8],
}


def eligible(t):
    return (
        t["created_at"] >= "2026-06"
        and 5 <= t["posts_count"] <= 80
        and t["visible"]
        and not t["pinned"]
        and t["archetype"] == "regular"
    )


def fetch(site, endpoint):
    host = prepare.FORUMS[site][0]
    for i in range(4):
        try:
            data, stamp = forum(host, endpoint)
            for post in data.get("post_stream", {}).get("posts", []):
                post.setdefault("name", None)
            return data, stamp
        except requests.RequestException as e:
            if (
                e.response is not None and e.response.status_code not in (502, 503, 504)
            ) or i == 3:
                raise
            log("errors", job="retry", source=host, error=repr(e))
            time.sleep(8 * 2**i)


def collect(h):
    site = h.replace(".", "")
    obj = read(P / (h + ".catalog"))
    blocked, hashes = deny()
    made = 0
    for cat in GROUPS[h]:
        if made >= 4:
            return
        meta = obj["categories"][str(cat)]
        candidates = [
            t
            for t in obj["listings"].values()
            if t["category_id"] == cat
            and eligible(t)
            and key(f"https://{h}/t/{t['id']}") not in blocked
        ]
        if len(candidates) < 10:
            continue
        path = P / f"{h}.{cat}.dc"
        result = (
            read(path)
            if path.exists()
            else dict(host=h, category=cat, name=meta["name"], rows={})
        )
        rows = result["rows"]
        size = sum(t["proxy"] for t in rows.values())

        def ordered():
            yield from sorted(candidates, key=lambda t: t["created_at"], reverse=True)
            if meta["topic_count"] < 100 or size >= 100000:
                return
            for period in ("quarterly", "yearly", "latest"):
                for page in range(12 if period == "latest" else 5):
                    url = f"/c/{quote(meta['slug'])}/{cat}/l/top.json?period={period}&page={page}"
                    if period == "latest":
                        url = f"/c/{quote(meta['slug'])}/{cat}/l/latest.json?order=created&ascending=false&page={page}"
                    try:
                        listing, _ = fetch(site, url)
                    except requests.HTTPError as e:
                        if e.response.status_code == 404:
                            return
                        raise
                    topics = listing["topic_list"]
                    for t in sorted(
                        topics["topics"], key=lambda t: t["created_at"], reverse=True
                    ):
                        if (
                            eligible(t)
                            and t["category_id"] == cat
                            and key(f"https://{h}/t/{t['id']}") not in blocked
                        ):
                            yield t
                    if not topics.get("more_topics_url"):
                        break

        for item in ordered():
            if size >= 113000:
                break
            i = item["id"]
            if (
                str(i) in rows
                and rows[str(i)]["reason"] != "schema or category KeyError"
            ):
                continue
            try:
                t = prepare.discourse(site, cat, meta["name"], i)
                why, n = assess(t, blocked, hashes)
                if t["posts"] and (t["posts"][0]["id"] != 1 or t["posts"][0]["parent"]):
                    why, n = "missing root", 0
            except (AssertionError, KeyError, TypeError) as e:
                why, n = "schema or category " + type(e).__name__, 0
            except requests.HTTPError as e:
                if e.response.status_code not in (404, 410):
                    raise
                why, n = "removed", 0
            rows[str(i)] = dict(proxy=n, reason=why, thread=t if not why else None)
            size += n
            write(path, result)
        print(h, cat, len(rows), size, flush=True)
        made += size >= 100000


if __name__ == "__main__":
    topics.forum = fetch
    prepare.FORUMS.update({h.replace(".", ""): (h, lic) for h, lic in LIC.items()})
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda h: safe(collect, h), sys.argv[1:] or GROUPS))
