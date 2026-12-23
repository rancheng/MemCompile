"""Aggregate-only prefilter counts for the selected tags/categories, without gating new threads."""

import hashlib
import json

import libarchive

from xbench_l.extract import TAGS, rows
from xbench_l.fetch import SITES, D, P
from xbench_l.topics import GROUPS


def inventory():
    result = {}
    files = json.loads((P / "official.json").read_text())["files"]
    for s in SITES:
        a = P / (s + ".stackexchange.com.7z")
        sha = hashlib.sha1(a.read_bytes()).hexdigest()
        assert any(f["name"] == a.name and f["sha1"] == sha for f in files)
        n, tag, long = 0, 0, 0
        with libarchive.file_reader(str(a)) as ar:
            for f in ar:
                if f.pathname != "Posts.xml":
                    continue
                for q in rows(f):
                    if (
                        q["PostTypeId"] != "1"
                        or q.get("ClosedDate")
                        or q["CreationDate"] < "2023-01"
                        or int(q.get("AnswerCount", 0)) < 1
                    ):
                        continue
                    n += 1
                    if TAGS[s] in q["Tags"].strip("|").split("|"):
                        tag += 1
                        long += int(q["AnswerCount"]) + int(q["CommentCount"]) >= 4
                break
        result[s] = dict(
            answered_open=n,
            tagged=tag,
            root_plus_four=long,
            sha1=sha,
            size=a.stat().st_size,
            tag=TAGS[s],
        )
    for s, c, theme, ids in GROUPS:
        top = json.loads((P / (s + "_top.json?period=quarterly")).read_text())["topic_list"]["topics"]
        recent = [
            t
            for t in top
            if t["category_id"] == c and t["created_at"] >= "2026-06-01" and t["posts_count"] >= 5
        ]
        assert set(ids[:7]) <= {t["id"] for t in recent}
        result[s + str(c)] = dict(listed=len(top), category_recent_ge5=len(recent), theme=theme)
    (D / "supply.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    inventory()
