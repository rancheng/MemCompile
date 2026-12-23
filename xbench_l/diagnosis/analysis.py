"""Offline end-to-end reproduction. This entry point never executes model calls."""

from collections import Counter
from math import ceil

from xbench_l.diagnosis import anchors, causes, control, preclassify, records, tables
from xbench_l.diagnosis.common import DEV, OUT, keyed, rows, save
from xbench_l.diagnosis.compare import compare
from xbench_l.diagnosis.contrasts import contrasts
from xbench_l.diagnosis.examples import examples
from xbench_l.diagnosis.repair import augment
from xbench_l.diagnosis.rescreen import analyze as rescreen
from xbench_l.diagnosis.scenarios import recovery_arithmetic, scenarios
from xbench_l.diagnosis.sheets import summarize
from xbench_l.diagnosis.stats import DRAWS, SEED


def export_index(dev):
    """Flat private question crosswalk including every verdict, reason and overlap."""
    audit = keyed(OUT / "dev_cases.jsonl")
    cols = [
        "qid",
        "family",
        "env",
        "kind",
        "extra",
        "n_support",
        "prompt",
        "n_core",
        "n_facts",
        "packet_index",
        "flags",
        "seed101",
        "seed202",
        "seed303",
        "sonnet",
        "passes",
        "review_index",
        "majority",
        "strong",
        "union",
        "code",
        "precode",
        "reason",
        "evidence_note",
    ]
    data = ["\t".join(cols)]
    for r in sorted(dev, key=lambda x: x["qid"]):
        rec = r | audit.get(r["qid"], {})
        rec.update(zip(["seed101", "seed202", "seed303"], r["grades"], strict=True))
        values = [str(rec[k]) if rec.get(k) is not None else "" for k in cols]
        assert not any("\n" in s or "\t" in s for s in values)
        data.append("\t".join(values))
    assert len(data) == 218
    (OUT / "dev_index.tsv").write_text("\n".join(data) + "\n")


def checks(dev, old, rates, recovery, costs):
    qs = keyed(DEV / "questions.jsonl")
    flags = keyed(OUT / "dev_features.jsonl")
    rep = keyed(OUT / "repair.jsonl")
    assert qs.keys() == flags.keys() == rep.keys() == {r["qid"] for r in dev}
    assert all(
        r["messages_sha256"] == rep[r["qid"]]["versions"]["original"]["messages_sha256"]
        for r in dev
    )
    assert sum(bool(r["majority"]) for r in dev) == 66
    assert sum(bool(r["strong"]) for r in dev) == 15
    assert sum(bool(r["union"]) for r in dev) == 69
    assert Counter((r["passes"] >= 2, r["sonnet"]) for r in dev) == {
        (True, 1): 148,
        (True, 0): 3,
        (False, 1): 54,
        (False, 0): 12,
    }
    assert sum(c != "-" for r in old for c in r["code"]) == 49
    assert recovery["needed"] == 64
    assert costs["all"]["original"]["fits"] == 207
    results = {}
    for name, comparison in (("eligible", "all items"), ("selected", "complete hosts")):
        a = rates["original"]["all"][name]
        b = rates["main"]["all"][name]
        need = ceil(0.8 * a["total"]) - b["qwen"]
        denom = a["total"] - b["total"]
        results[comparison] = {
            "keep_q": b["n"],
            "keep_correct": b["qwen"],
            "new_required": need,
            "new_total": denom,
            "new_target": need / denom,
        }
    return results


def duplicate_counts(era):
    pairs = list(rows(OUT / f"{era}_duplicates.jsonl"))
    return {
        "pairs": len(pairs),
        "q": len({r["qid"] for r in pairs}),
        "inconsistent": [r for r in pairs if not r["same"]],
    }


def analyze():
    built = records.build()
    dev, old = built["dev"], built["old"]
    comparison = compare(dev, old, built["hosts"], built["docs"])
    save("comparison.json", comparison)
    anchors.analyze(dev, old, comparison["d_subtypes"])
    current, former = causes.summary(dev), causes.summary(old)
    preliminary = []
    for r in dev:
        code = r.get("precode", "----")
        preliminary.append(r | {"code": code} | summarize(code))
    save(
        "causes.json",
        {
            "dev": current,
            "old": former,
            "preliminary": causes.summary(preliminary),
            "agreement": causes.comparison(dev),
            "sensitivity": causes.sensitivities(dev, old),
        },
    )
    export_index(dev)
    estimates, _ = scenarios(dev)
    rescreen()
    recovery = recovery_arithmetic(dev)
    costs = augment()
    illustrations = examples()
    recovery["replacement_target"] = checks(dev, old, estimates, recovery, costs)
    save("recovery.json", recovery)
    save("contrasts.json", contrasts(dev, old, comparison["d_subtypes"]))
    save(
        "summary.json",
        {
            "bootstrap": {"seed": SEED, "draws": DRAWS, "unit": "environment"},
            "dev": current["all"],
            "old": former["all"],
            "identical": {k: duplicate_counts(k) for k in ("dev", "old")},
            "examples": len(illustrations),
            "usage": built["usage"],
        },
    )
    rendered = tables.build(current, former, comparison, estimates)
    save("tables.json", rendered)
    records.checksums()
    print(rendered["cross"])
    print("All direct readings reconciled. Wrote summaries to", OUT)


def main():
    records.checksums()
    # Empty argument lists force replay, regardless of command-line arguments.
    control.main([])
    preclassify.main([])
    analyze()


if __name__ == "__main__":
    main()
