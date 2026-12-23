"""Mechanical step of Track B: entities shared by two core threads. No model, no outcomes."""

import re
from collections import Counter, defaultdict
from itertools import combinations

from xbench_l.v4.common import body_of

TERM = re.compile(
    r"`[^`\n]{2,40}`"  # code-formatted
    r"|\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+"  # CamelCase
    r"|[A-Z]{2,}[a-z0-9]*[\w.-]*"  # ACRONYM, ACRO-123
    r"|[A-Za-z]+[0-9]+[A-Za-z0-9-]*"  # model numbers
    r"|[A-Z][a-z]{2,}(?:[ -][A-Z][A-Za-z0-9]+){0,2})\b"  # Capitalised (multi-word) names
)
# Small stoplist: discourse words and forum boilerplate that survive the capitalisation rule.
STOPLIST = frozenset(
    """the and but for not you your yes now also one two what when where why how who this that these
    those there here then than they them with from have has had will would could should can may might
    just some any all more most very well still even much many such only really maybe thanks thank
    please sorry hello edit update note imo imho btw afaik fwiw iirc tldr tl;dr op ps faq yeah nope ok
    okay however although though because since while after before during again first second third
    last next new old good bad great nice sure right wrong true false none null todo fix bug issue
    question answer problem solution example version step steps monday tuesday wednesday thursday
    friday saturday sunday january february march april june july august september october november
    december today tomorrow yesterday mr mrs dr it its is are was were be been am do does did if or so
    as at by in of on to up we he she me my our us an no i a id ids usb pdf pc tv it's i'm url http
    https www com org net etc eg ie vs via per re fyi lol omg wtf hi hey see let get got use used
    """.split()
)


def terms_of(text):
    body = body_of(text)
    found = set()
    for m in TERM.finditer(body):
        t = m.group(0).strip("`").strip()
        if re.fullmatch(r"User\d{3}", t) or t.casefold() in STOPLIST or len(t) < 3:
            continue
        if re.fullmatch(r"[A-Z][a-z]+", t):  # single capitalised word: skip sentence starts
            pre = body[: m.start()].rstrip()
            if not pre or pre[-1] in '.!?:\n)"*-':
                continue
        if all(w.casefold() in STOPLIST for w in re.split(r"[ -]", t)):
            continue
        found.add(t)
    return found


def shared(e, max_df_share=0.12):
    """Per unordered pair of core threads: shared speakers and shared rare terms, with turn IDs."""
    posts = defaultdict(lambda: defaultdict(list))  # doc -> speaker -> turn ids
    mentions = defaultdict(lambda: defaultdict(list))  # doc -> term -> turn ids
    df = Counter()
    for d, units in e.by.items():
        seen = set()
        for u in units:
            posts[d][u["speaker"]].append(u["turn_id"])
            for t in terms_of(u["text"]):
                mentions[d][t].append(u["turn_id"])
                seen.add(t)
        df.update(seen)
    limit = max(3, max_df_share * len(e.by))
    result = {}
    for a, b in combinations(sorted(e.cores), 2):
        speakers = sorted(set(posts[a]) & set(posts[b]))
        terms = sorted(
            (t for t in set(mentions[a]) & set(mentions[b]) if df[t] <= limit),
            key=lambda t: (df[t], -len(t), t),
        )
        if not speakers and not terms:
            continue
        result[a, b] = {
            "speakers": [
                {"entity": s, "type": "speaker", a: posts[a][s], b: posts[b][s]}
                for s in speakers
            ],
            "terms": [
                {
                    "entity": t,
                    "type": "term",
                    "threads_in_environment": df[t],
                    a: mentions[a][t],
                    b: mentions[b][t],
                }
                for t in terms
            ],
        }
    return result


def ranked_pairs(e, top):
    """Deterministic priority: pairs with both kinds first, then by number of shared entities."""
    table = shared(e)

    def score(item):
        (a, b), v = item
        return (-(2 * min(len(v["speakers"]), 4) + min(len(v["terms"]), 6)), a, b)

    return sorted(table.items(), key=score)[:top]
