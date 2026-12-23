"""Attribute binary rejections, keeping the direct and preliminary readings separate."""

from collections import Counter

from xbench_l.diagnosis.common import OUT, keyed, save
from xbench_l.diagnosis.sheets import summarize
from xbench_l.diagnosis.stats import CODES, rate, strata, tally


def summary(items):
    stats = {}
    for k, group in strata(items):
        a = stats[k] = rate(group)
        a["by_answer"] = tally(c for r in group for c in r["code"][:3])
        a["by_majority"] = tally(r["majority"] for r in group)
        assert a["by_answer"]["n"] == a["total"] - a["qwen"]
        assert a["by_majority"]["n"] == a["n"] - a["majority"]
        if group[0]["era"] == "dev":
            a["by_sonnet"] = tally(r["strong"] for r in group)
            a["by_union"] = tally(r["union"] for r in group)
            assert a["by_sonnet"]["n"] == a["n"] - a["sonnet"]
            assert a["by_union"]["n"] == a["n"] - a["both"]
    return stats


def agreement(pairs, alphabet=CODES):
    a, b = zip(*pairs, strict=True)
    n = len(a)
    table = Counter(pairs)
    left, right = Counter(a), Counter(b)
    assert left.keys() | right.keys() <= set(alphabet)
    agree = sum(table[c, c] for c in alphabet)
    chance = sum(left[c] * right[c] for c in alphabet) / (n * n)
    return {
        "n": n,
        "agree": agree,
        "fraction": agree / n,
        "kappa": (agree / n - chance) / (1 - chance),
        "preliminary": tally(a, alphabet),
        "direct": tally(b, alphabet),
        "rows_pre_cols_direct": {
            x: {y: table[x, y] for y in alphabet} for x in alphabet
        },
    }


def comparison(items):
    direct = [r for r in items if "precode" in r]
    pairs = {}
    for label in ("majority", "strong", "union", "any_9b"):
        pairs[label] = [
            (summarize(r["precode"])[label], r[label]) for r in direct if r[label]
        ]
    for tag, indices in (("seed", range(3)), ("all", range(4))):
        pairs[tag] = [
            (r["precode"][i], r["code"][i])
            for r in direct
            for i in indices
            if r["code"][i] != "-"
        ]
    results = {}
    for k, values in pairs.items():
        results[k] = agreement(values)
        roles = {c: "reader" if c in "de" else "other" for c in CODES}
        results[k]["de_vs_rest"] = agreement(
            [(roles[x], roles[y]) for x, y in values], ("reader", "other")
        )
    conflicts = []
    notes = keyed(OUT / "reviews.jsonl")
    auto = keyed(OUT / "prelabels.jsonl")
    for r in direct:
        if r["precode"] != r["code"]:
            k = r["qid"]
            conflicts.append(
                {
                    "qid": k,
                    "review": notes[k]["review_index"],
                    "direct": r["code"],
                    "direct_note": notes[k]["reason"],
                    "preliminary": r["precode"],
                    "preliminary_note": auto[k]["note"],
                }
            )
    save(
        "disagreements.jsonl", sorted(conflicts, key=lambda s: s["review"]), jsonl=True
    )
    assert results["union"]["n"] == 69 and results["all"]["n"] == 209
    return results


def sensitivities(dev, old):
    def reverse(r):
        return summarize(r["code"][:3][::-1] + r["code"][3])["majority"]

    def failures(rows, reader, code):
        return sum(c in code for r in rows for c in r[reader][:3])

    def burden(rows):
        return {
            "n": len(rows),
            "total": len(rows) * 3,
            "qwen": sum(r["passes"] for r in rows),
            "d": failures(rows, "code", "d"),
            "de": failures(rows, "code", "de"),
            "any_material": sum(r["material"] for r in rows),
        }

    differential = {}
    for subset in ["d", "e", "de", "abf", "c", *"abfg"]:
        old_rate = failures(old, "code", subset) / (3 * len(old))
        dev_rate = failures(dev, "code", subset) / (3 * len(dev))
        pre_rate = sum(c in subset for r in dev for c in r.get("precode", "")[:3]) / (
            3 * len(dev)
        )
        differential[subset] = {
            "old": old_rate,
            "dev": dev_rate,
            "gap": dev_rate - old_rate,
            "dev_pre": pre_rate,
            "vs_old_direct": pre_rate - old_rate,
        }
    voted = [r for r in dev if r["majority"]]
    counts = Counter((r["majority"], r["strong"]) for r in voted if r["strong"])
    sets = {
        "both_miss": [r for r in voted if r["strong"]],
        "majority_miss_sonnet_pass": [r for r in voted if r["sonnet"]],
        "sonnet_pass": [r for r in dev if r["sonnet"]],
        "sonnet_fail": [r for r in dev if not r["sonnet"]],
        "clear_sonnet_pass": [r for r in dev if r["sonnet"] and not r["material"]],
        "clear_d": [r for r in dev if r["majority"] == "d" and not r["material"]],
        "unflagged": [r for r in dev if r["flags"] == "-"],
        "clear": [r for r in dev if not r["material"]],
        "concern": [r for r in dev if r["material"]],
        "no_abfu": [r for r in dev if not r["material"] and "u" not in r["flags"]],
        "old_clear": [r for r in old if not r["material"]],
    }
    return {
        "gap": differential,
        "voted_reverse_tie": tally(reverse(r) for r in voted),
        "ties": [r["qid"] for r in voted if r["tie"]],
        "union_sonnet_priority": tally(r["strong"] or r["majority"] for r in dev),
        "both_miss_pairs": {a + b: n for (a, b), n in sorted(counts.items())},
        "slices": {
            k: {
                **burden(v),
                "by_majority": tally(r["majority"] for r in v),
                "by_seed": tally(c for r in v for c in r["code"][:3]),
            }
            for k, v in sets.items()
        },
        "concordant_d": sum(
            r["majority"] == "d" and summarize(r["precode"])["majority"] == "d"
            for r in voted
        ),
        "concordant_d_no_concern": sum(
            r["majority"] == "d"
            and not r["material"]
            and summarize(r["precode"])["majority"] == "d"
            for r in voted
        ),
    }
