import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup
from tokenizers import Tokenizer

from xbench_l.fetch import CC, FORUMS, SITES, D, P
from xbench_l.topics import GROUPS, topic

TOKENIZER = Path.home() / "models/Qwen3.5-9B/tokenizer.json"
assert (
    hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
    == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
)
tok = Tokenizer.from_file(str(TOKENIZER))


def cost(u):
    return len(tok.encode(f"[{u['turn_id']}] {u['text']}\n", add_special_tokens=False).ids)


def save(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def discourse(site, cat, theme, num):
    host, lic = FORUMS[site]
    t, ps, stamp = topic(site, num)
    url = f"https://{host}/t/{num}"
    assert t["id"] == num and t["category_id"] == cat
    items = []
    for p in sorted(ps, key=lambda p: p["post_number"]):
        if p["post_type"] != 1 or p["deleted_at"] or p["hidden"]:
            continue
        k = p["post_number"]
        items.append(
            dict(
                id=k,
                parent=p["reply_to_post_number"] or (1 if k > 1 else None),
                user_id=p["user_id"],
                handle=p["username"],
                display=p["name"] or p["username"],
                date=p["created_at"],
                body=p["cooked"],
                plain=False,
                license=lic,
                url=url + "/" + str(k),
            )
        )
    return dict(
        host=host,
        source="Discourse",
        doc_id=f"{site}-{num}",
        title=t["title"],
        url=url,
        created=t["created_at"],
        retrieved=stamp,
        license=lic,
        category=cat,
        topic=theme,
        posts=items,
        complete=sorted(p["id"] for p in ps) == sorted(t["post_stream"]["stream"]),
    )


def content(p):
    if p["plain"]:
        return p["body"]
    soup = BeautifulSoup(p["body"], "html.parser")
    for b in soup.select("aside,blockquote,script,style,.lightbox-wrapper,iframe"):
        b.decompose()
    for b in soup.select("br,p,div,li,pre"):
        b.insert_before("\n")
    return soup.get_text().strip()


def reason(t):
    posts = t["posts"]
    if not t["complete"]:
        return "incomplete"
    if len(posts) < 5:
        return "short"
    if any(not p["user_id"] or not p["display"] for p in posts):
        return "missing attribution"
    if len({p["user_id"] for p in posts}) < 2:
        return "monologue"
    seen = set()
    for p in posts:
        if p["parent"] and p["parent"] not in seen:
            return "missing parent"
        seen.add(p["id"])
        if p["date"] < ("2026-06-01" if "category" in t else "2023-01-01"):
            return "date"
        if (p["license"] or (CC if p["plain"] else None)) != t["license"] or (
            "category" not in t and t["license"] != CC
        ):
            return "license"
        if re.search(r"all rights reserved|do not (?:use|license|train)|not licensed", p["body"], re.I):
            return "rights review"
    return None


def render(env, selected):
    authors, names = {}, defaultdict(set)
    for t in selected:
        for p in t["posts"]:
            uid = str(p["user_id"])
            alias = authors.setdefault(uid, f"User{len(authors) + 1:03d}")
            for name in (p["handle"], p["display"]):
                names[name.casefold()].add(alias)
                names[name.replace(" ", "").casefold()].add(alias)
    rx = re.compile(
        r"(?<![\w])@?(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")(?!\w)",
        re.I,
    )

    def clean(s):
        s = re.sub(r"https?://[^\s<>]+|[\w.+-]+@[\w.-]+\.\w+", "[link]", s)
        s = rx.sub(
            lambda m: (
                next(iter(names[m[1].casefold()]))
                if len(names[m[1].casefold()]) == 1
                else "[participant]"
            ),
            s,
        )
        s = re.sub(r"(?<!\w)@[\w.-]+", "[mention]", s)
        return re.sub(r"\n\s*\n+", "\n", s.strip())

    units, docs = [], []
    for t in selected:
        title = clean(t["title"])
        ids = {p["id"]: f"t{i}" for i, p in enumerate(t["posts"], 1)}
        for i, p in enumerate(t["posts"]):
            alias = authors[str(p["user_id"])]
            parent = " -> " + ids[p["parent"]] if p["parent"] else ""
            tid = ids[p["id"]]
            text = clean(content(p)) or "[non-text or quote removed]"
            if i == 0:
                text = title + "\n" + text
            units.append(
                dict(
                    turn_id=t["doc_id"] + ":" + tid,
                    speaker=alias,
                    text=f"[{tid}{parent}] {alias}: {text}",
                )
            )
        docs.append(
            dict(
                {k: v for k, v in t.items() if k not in ("posts", "complete", "title")},
                title=title,
                published=t["created"][:10],
                n_turns=len(ids),
                n_speakers=len({p["user_id"] for p in t["posts"]}),
                changes="HTML, embedded media, quotes and links removed or replaced, pseudonyms and reply markers added",
            )
        )
    return dict(
        env_id=env, corpus=units, meta=dict(split="development", docs=docs, tokens=sum(map(cost, units)))
    ), authors


def build():
    groups = [
        ("SE" + str(i), list(map(json.loads, open(P / (site + ".jsonl")))))
        for i, site in enumerate(SITES, 1)
    ]
    for i, (s, c, theme, ids) in enumerate(GROUPS, 1):
        groups.append(("DC" + str(i), [discourse(s, c, theme, n) for n in ids[:7]]))
    corpus, inventory, mapping = [], [], []
    for env, threads in groups:
        selected = [t for t in threads if not reason(t)][:6]
        print(env, len(selected), [(t["doc_id"], reason(t)) for t in threads if reason(t)])
        if len(selected) != 6:
            raise ValueError("need more candidates")
        row, authors = render(env, selected)
        assert row["meta"]["tokens"] <= 100000
        corpus.append(row)
        for t in threads:
            used = t in selected
            inventory.append(
                dict(
                    env=env,
                    selected=used,
                    rejection=reason(t),
                    n_posts=len(t["posts"]),
                    **{k: v for k, v in t.items() if k not in ("posts", "title")},
                )
            )
            mapping.append(
                dict(
                    env=env,
                    doc_id=t["doc_id"],
                    title=t["title"],
                    posts=[
                        dict(
                            {k: v for k, v in p.items() if k not in ("body", "plain", "license")},
                            license=p["license"] or CC,
                            alias=authors[str(p["user_id"])] if used else None,
                            turn_id=t["doc_id"] + ":t" + str(i) if used else None,
                        )
                        for i, p in enumerate(t["posts"], 1)
                    ],
                )
            )
    save(D / "corpus.jsonl", corpus)
    save(D / "inventory.jsonl", inventory)
    save(P / "DO_NOT_RELEASE_authors.jsonl", mapping)
    ids = [r["env_id"] for r in corpus]
    (D / "envs.json").write_text(json.dumps(ids))
    (D / "split.json").write_text(json.dumps(dict(test_convs=ids)))  # v3 CLI key for all pairs only


if __name__ == "__main__":
    assert not (D / "calls.jsonl").exists()
    build()
