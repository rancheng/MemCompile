"""Post hoc check of topic order using literal case cues in the question.

The term concordance is for annotation only. It never inspects candidates,
determines correctness or changes membership in any screen.
"""

import argparse
import random
import re

from xbench_l.diagnosis.common import DEV, OUT, keyed, save
from xbench_l.diagnosis.contrasts import contrast
from xbench_l.diagnosis.features import HEADER
from xbench_l.diagnosis.historical import legacy_inputs
from xbench_l.diagnosis.stats import group, rate

WORD = re.compile(r"\w+")


def split(s):
    return [m.group().casefold() for m in WORD.finditer(s)]


def available():
    archived, old_envs = legacy_inputs()
    qs = archived | keyed(DEV / "questions.jsonl")
    data = old_envs | keyed(DEV / "corpus.jsonl", "env_id")
    rng = random.Random(20261217)
    order = sorted(qs)
    rng.shuffle(order)
    assert len(order) == 324
    keep = {t for q in qs.values() for t in q["support_turns"]}
    text = {
        (h, t["turn_id"]): HEADER.sub("", t["text"])
        for h, e in data.items()
        for t in e["corpus"]
        if t["turn_id"] in keep
    }
    for i, k in enumerate(order, 1):
        q = qs[k]
        ids = sorted(q["docs"])
        rng.shuffle(ids)
        turns = {
            d: " ".join(
                text[q["conv"], t]
                for t in sorted(q["support_turns"])
                if t.startswith(d + ":")
            )
            for d in ids
        }
        tokens = [set(split(v)) for v in turns.values()]
        words = split(q["question"])
        by_position = {}
        for j, w in enumerate(words, 1):
            if (w in tokens[0]) != (w in tokens[1]):
                by_position[j] = ids[int(w in tokens[1])]
        yield {
            "sheet": i,
            "qid": k,
            "question": q["question"],
            "words": words,
            "docs": ids,
            "sides": by_position,
            "turns": turns,
            "possible": len(set(by_position.values())) == 2,
            "proposed_first": q["support_turns"][0].split(":")[0],
        }


def inspect(r):
    if not r["possible"]:
        print(r["sheet"], ".")
        return
    print(r["sheet"], r["question"])
    for label, d in zip("LR", r["docs"], strict=True):
        print(
            label,
            " ".join(
                f"{j}={r['words'][j - 1]}" for j, s in r["sides"].items() if s == d
            ),
        )


def record(r, label):
    if label in ("-", "."):
        assert r["possible"] == (label == "-"), r["sheet"]
        return []
    result = [int(w) for w in label.split(",")]
    assert len(result) == 2 and result[0] < result[1], (r["sheet"], label)
    assert {r["sides"][j] for j in result} == set(r["docs"]), (r["sheet"], label)
    return result


def context(r, label):
    choices = record(r, label)
    if not choices:
        return
    print(r["sheet"], label)
    for j in choices:
        d = r["sides"][j]
        term = r["words"][j - 1]
        t = r["turns"][d]
        matches = [m for m in WORD.finditer(t) if m.group().casefold() == term]
        assert matches
        print(
            term,
            " • ".join(
                t[max(0, m.start() - 45) : m.end() + 55].replace("\n", " ")
                for m in matches[:2]
            ),
        )


def labels():
    parts = []
    for line in (OUT / "anchors.tsv").read_text().splitlines():
        n, z = line.split()
        assert int(n) == len(parts) + 1
        parts.append(z)
    return parts


def build():
    data = []
    features = keyed(OUT / "dev_features.jsonl") | keyed(OUT / "old_features.jsonl")
    for r, choice in zip(available(), labels(), strict=True):
        pos = record(r, choice)
        k = r["qid"]
        s = features[k]
        actual = s["ids"][0].split(":")[0]
        topic = r["sides"][pos[0]] if pos else None
        data.append(
            {
                "sheet": r["sheet"],
                "qid": k,
                "era": s["era"],
                "family": s["family"],
                "two_sided_words": r["possible"],
                "positions": pos,
                "topic": topic,
                "aligned": topic == actual if topic else None,
                "proposal_aligned": topic == r["proposed_first"] if topic else None,
            }
        )
    assert len(data) == len(features) == 324
    save("anchors.jsonl", data, jsonl=True)
    return {r["qid"]: r for r in data}


def analyze(dev, old, subtypes):
    data = build()
    results = {}
    cross = set(subtypes["cross"]["qids"])

    def one_group(rs):
        selected = [s for s in rs if s["positions"]]
        other = [s for s in rs if not s["positions"]]
        result = {
            "n": len(rs),
            "both_terms": sum(s["two_sided_words"] for s in rs),
            "explicit": len(selected),
            "proposal_aligned": sum(s["proposal_aligned"] for s in selected),
            "shown_aligned": sum(s["aligned"] for s in selected),
            "explicit_scores": rate(selected),
        }
        for tag, flag in (("aligned", True), ("opposite", False), ("not_coded", None)):
            ss = [s for s in rs if s["aligned"] is flag]
            if ss:
                result[tag] = rate(ss) | {
                    "mixed": sum(s["qid"] in cross for s in ss)
                    if ss[0]["era"] == "dev"
                    else None,
                }
        if rs[0]["era"] == "dev" and 0 < result["shown_aligned"] < len(selected):
            result["opposite_minus_aligned"] = {
                name: contrast(
                    selected, lambda s: not s["aligned"], lambda s: s["aligned"], fn
                )
                for name, fn in (
                    ("pooled", lambda s: s["passes"] / 3),
                    ("strong", lambda s: s["sonnet"]),
                    ("mixed", lambda s: int(s["qid"] in cross)),
                )
            }
            result["explicit_minus_other"] = contrast(
                rs,
                lambda s: bool(s["positions"]),
                lambda s: not s["positions"],
                lambda s: s["passes"] / 3,
            )
            # Additional descriptive split after seeing coverage. In this complement
            # proposal order is just a proxy, not necessarily question topic order.
            result["other_by_proposal_order"] = {
                str(diff): rate(sub) | {"mixed": sum(r["qid"] in cross for r in sub)}
                for diff, sub in group(other, "different_first_doc").items()
            }
            result["other_proposal_order_difference"] = contrast(
                other,
                lambda s: s["different_first_doc"],
                lambda s: not s["different_first_doc"],
                lambda s: s["passes"] / 3,
            )
        return result

    for era, rs in (("old", old), ("dev", dev)):
        joined = [r | data[r["qid"]] for r in rs]
        results[era] = {
            n: one_group(g)
            for n, g in {"all": joined, **group(joined, "family")}.items()
        }
    save("anchors.json", results)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("sheet", "verify", "analyze"))
    ap.add_argument("start", type=int, nargs="?", default=1)
    ap.add_argument("end", type=int, nargs="?", default=324)
    ap.add_argument("--only", type=int, nargs="+")
    args = ap.parse_args()
    if args.mode == "analyze":
        from xbench_l.diagnosis.compare import subtypes
        from xbench_l.diagnosis.records import cached

        dev, old = cached("dev"), cached("old")
        result = analyze(dev, old, subtypes(dev))
        for name, info in result.items():
            print(name, info["all"])
        return
    choices = labels() if args.mode == "verify" else None
    for r in available():
        idx = r["sheet"]
        show = idx in args.only if args.only else args.start <= idx <= args.end
        if show:
            if choices is None:
                inspect(r)
            else:
                context(r, choices[idx - 1])


if __name__ == "__main__":
    main()
