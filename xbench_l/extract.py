"""Project only recent questions, their answers/comments and public display names."""

from collections import Counter
from xml.etree.ElementTree import XMLPullParser

import libarchive

from xbench_l.fetch import SITES, P, append, dump, iso

TAGS = dict(
    chess="opening",
    langdev="type-systems",
    astronomy="black-hole",
    proofassistants="lean4",
    boardgames="magic-the-gathering",
    emacs="org-mode",
)


def rows(file):
    parser = XMLPullParser()
    for chunk in file.get_blocks(262144):
        parser.feed(chunk)
        for _, el in parser.read_events():
            if el.tag == "row":
                yield el.attrib
            el.clear()


def extract(site):
    path = dump(site)
    questions, replies, comments, names = {}, {}, {}, {}
    with libarchive.file_reader(str(path)) as ar:
        for f in ar:
            if f.pathname == "Posts.xml":
                for p in rows(f):
                    if p["CreationDate"] < "2023-01" or p["PostTypeId"] not in ("1", "2"):
                        continue
                    if p["PostTypeId"] == "1":
                        if p.get("ClosedDate") or int(p.get("AnswerCount", 0)) < 1:
                            continue
                        questions[p["Id"]] = p
                    else:
                        replies.setdefault(p["ParentId"], []).append(p)
            if f.pathname == "Comments.xml":
                for c in rows(f):
                    if c["CreationDate"] >= "2023-01":
                        comments.setdefault(c["PostId"], []).append(c)
            if f.pathname == "Users.xml":
                for u in rows(f):
                    names[u["Id"]] = u["DisplayName"]
    counts = Counter(t for q in questions.values() for t in q["Tags"].strip("|").split("|"))
    pool = [q for q in questions.values() if "|" + TAGS[site] + "|" in q["Tags"]]
    print(site, len(questions), counts.most_common(12), len(pool), flush=True)
    out = P / (site + ".jsonl")
    if out.exists():
        return
    host = site + ".stackexchange.com"
    for q in sorted(pool, key=lambda x: (int(x["Score"]), x["CreationDate"]), reverse=True)[:12]:
        items = []
        for p in [q] + replies.get(q["Id"], []):
            for c in [p] + comments.get(p["Id"], []):
                comm = "Text" in c
                uid = c.get("UserId" if comm else "OwnerUserId")
                author = names.get(uid, c.get("UserDisplayName", c.get("OwnerDisplayName")))
                items.append(
                    dict(
                        id=("c" if comm else "") + c["Id"],
                        parent=c.get("PostId", c.get("ParentId")),
                        user_id=uid,
                        display=author,
                        handle=author,
                        date=c["CreationDate"] + "Z",
                        body=c.get("Text") if comm else c["Body"],
                        plain=comm,
                        license=c.get("ContentLicense"),
                        url=f"https://{host}/"
                        + (
                            f"posts/comments/{c['Id']}"
                            if comm
                            else ("questions/" if c is q else "a/") + c["Id"]
                        ),
                    )
                )
        append(
            out,
            dict(
                host=host,
                source="Stack Exchange Network",
                doc_id=site + "-" + q["Id"],
                title=q["Title"],
                url=items[0]["url"],
                created=items[0]["date"],
                retrieved=iso(path.stat().st_mtime),
                license=q.get("ContentLicense"),
                topic=TAGS[site],
                posts=sorted(items, key=lambda x: x["date"]),
                complete=len(replies.get(q["Id"], [])) == int(q["AnswerCount"]),
            ),
        )
    if pool:
        print(site, "license", Counter(p["license"] for p in items), flush=True)


if __name__ == "__main__":
    for s in SITES:
        extract(s)
