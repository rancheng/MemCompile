"""Inventory April 2024 publisher files without retaining other profiles."""

import hashlib
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import libarchive

from xbench_l.dev_common import assess, deny
from xbench_l.dev_sources import SITES, P, log, read, write
from xbench_l.extract import rows


def project(site, path, stamp):
    host = site + ".stackexchange.com"
    questions, names = {}, {}
    replies, comments = defaultdict(list), defaultdict(list)
    with libarchive.file_reader(str(path)) as ar:
        for f in ar:
            if f.pathname == "Users.xml":
                for u in rows(f):
                    names[u["Id"]] = u["DisplayName"]
            elif f.pathname == "Comments.xml":
                for c in rows(f):
                    if c["CreationDate"] >= "2023-01":
                        comments[c["PostId"]].append(c)
            elif f.pathname == "Posts.xml":
                for p in rows(f):
                    if p["CreationDate"] < "2023-01":
                        continue
                    if (
                        p["PostTypeId"] == "1"
                        and not p.get("ClosedDate")
                        and int(p.get("AnswerCount", 0))
                    ):
                        questions[p["Id"]] = p
                    if p["PostTypeId"] == "2":
                        replies[p["ParentId"]].append(p)
    assert questions and names
    for q in sorted(questions.values(), key=lambda q: q["CreationDate"], reverse=True):
        items = []
        for p in [q] + replies[q["Id"]]:
            for c in [p] + comments[p["Id"]]:
                comm = "Text" in c
                uid = c.get("UserId" if comm else "OwnerUserId")
                name = names.get(
                    uid, c.get("UserDisplayName", c.get("OwnerDisplayName"))
                )
                route = "posts/comments/" if comm else "questions/" if c is q else "a/"
                items.append(
                    dict(
                        id=("c" if comm else "") + c["Id"],
                        parent=c.get("PostId", c.get("ParentId")),
                        user_id=uid,
                        display=name,
                        handle=name,
                        date=c["CreationDate"] + "Z",
                        body=c["Text" if comm else "Body"],
                        plain=comm,
                        license=c.get("ContentLicense"),
                        url=f"https://{host}/{route}" + c["Id"],
                    )
                )
        yield dict(
            host=host,
            source="Stack Exchange Network",
            doc_id=site + "-" + q["Id"],
            title=q["Title"],
            url=items[0]["url"],
            created=items[0]["date"],
            retrieved=stamp,
            license=q.get("ContentLicense"),
            tags=q["Tags"].strip("|").split("|"),
            posts=sorted(items, key=lambda p: p["date"]),
            complete=len(replies[q["Id"]]) == int(q["AnswerCount"]),
        )


def inventory(site):
    out = P / (site + ".se")
    if out.exists():
        return
    info = read(P / (site + ".verified"))
    path = P / info["item"]["name"]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha1").hexdigest() == info["item"]["sha1"]
    blocked, hashes = deny()
    pool, lost, freq = [], Counter(), Counter()
    dates = []
    for t in project(site, path, info["retrieved"]):
        dates.append(t["created"][:10])
        reason, size = assess(t, blocked, hashes)
        if reason:
            lost[reason] += 1
            continue
        t["proxy"] = size
        freq.update(t["tags"])
        pool.append(t)
    groups = defaultdict(list)
    for t in pool:
        tag = max(t["tags"], key=freq.get)
        t["topic"] = tag
        groups[tag].append(t)
    # Avoid cross-tag double counting. Keep only sizes outside the bounded dev projections.
    sizes = {k: [t["proxy"] for t in ts] for k, ts in groups.items()}
    chosen = {}
    for tag in sorted(groups, key=lambda k: -sum(sizes[k])):
        if site not in SITES or sum(sizes[tag]) < 100000 or len(chosen) >= 2:
            break
        n = 0
        chosen[tag] = []
        for t in groups[tag]:
            chosen[tag].append(t)
            n += t["proxy"]
            if n >= 135000:
                break
    write(
        out,
        dict(
            site=site,
            raw=len(dates),
            dates=[min(dates), max(dates)],
            rejected=lost,
            freq=freq,
            sizes=sizes,
            candidates=chosen,
        ),
    )
    print(
        site,
        len(dates),
        len(pool),
        sum(sum(v) // 100000 for v in sizes.values()),
        list(chosen),
        flush=True,
    )
    path.unlink()  # verified bulk cache only


def job(site):
    try:
        inventory(site)
    except Exception:
        traceback.print_exc()
        log("errors", job="inventory", source=site, error=traceback.format_exc())


if __name__ == "__main__":
    todo = list(sys.argv[1:] or SITES)
    with ProcessPoolExecutor(2) as pool:
        for _ in range(480):
            for site in todo[:]:
                if (P / (site + ".verified")).exists():
                    pool.submit(job, site)
                    todo.remove(site)
            if not todo:
                break
            time.sleep(5)
