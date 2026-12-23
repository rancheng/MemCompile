"""Rebuild the numerical tables used in the workstream note."""

from xbench_l.diagnosis.stats import CODES, KINDS

LABELS = (
    "Incomplete support or missing link",
    "Faulty or over-specific key",
    "Likely strictness over a detail",
    "Reasoning, extraction or combination",
    "Omitted members of a requested set",
    "Ambiguous question",
    "Format, length or truncation",
)
RULES = {
    "original": "As built",
    "fits": "Fits input",
    "no_a": "No **a** flag alone",
    "clear": "No **a/b/f** flag",
    "clear_fit": "No **a/b/f** and fits",
    "bounded_fit": "4 core / 6 total and fits",
    "main": "No **a/b/f**, fits, 4 / 6",
    "loose": "Same, 5 / 8",
    "strict": "Same, 3 / 5",
}


def table(headings, entries):
    def fmt(row):
        assert len(row) == len(headings)
        return "| " + " | ".join(str(x) for x in row) + " |"

    return "\n".join([fmt(headings), fmt(["---"] * len(headings)), *map(fmt, entries)])


def fraction(a, b):
    return f"{a}/{b} ({a / b:.1%})"


def cross(dev):
    return table(
        [
            "Source",
            "Q",
            "9B pooled",
            "9B majority",
            "Sonnet",
            "Both pass",
            "Only 9B passes",
            "Only Sonnet passes",
            "Both miss",
        ],
        (
            (
                name,
                d["n"],
                fraction(d["qwen"], d["total"]),
                fraction(d["majority"], d["n"]),
                fraction(d["sonnet"], d["n"]),
                d["both"],
                d["only_9b"],
                d["only_sonnet"],
                d["neither"],
            )
            for name in ("SE", "DC", "all")
            for d in [dev[name]]
        ),
    )


def causes(dev, old):
    def row(c, label):
        counts = [
            dev["all"][f"by_{k}"][c] for k in ("majority", "sonnet", "union", "answer")
        ]
        old_count = old["all"]["by_answer"][c]
        diff = counts[-1] / dev["all"]["total"] - old_count / old["all"]["total"]
        return (label, *counts, old_count, f"{diff * 100:+.2f}")

    return table(
        [
            "Assigned cause",
            "9B majority",
            "Sonnet",
            "Union",
            "9B dev seeds",
            "9B old seeds",
            "Change in miss rate (pp)",
        ],
        [row(c, f"**{c}** {name}") for c, name in zip(CODES, LABELS, strict=True)]
        + [row("n", "**Total**")],
    )


def breakdown(dev):
    def field(d, key):
        counts = [d[f"by_{k}"][key] for k in ("majority", "sonnet", "union")]
        return "/".join(map(str, counts)) if sum(counts) else "–"

    subgroups = [f"{f}.{k}" for f in ("SE", "DC") for k in KINDS]
    return table(
        ["Source and kind", "Q", "Misses", *CODES],
        (
            (
                k.replace(".", " · ").replace("_", " "),
                dev[k]["n"],
                field(dev[k], "n"),
                *(field(dev[k], c) for c in CODES),
            )
            for k in [*subgroups, "SE", "DC", *KINDS, "all"]
        ),
    )


def historical(comp):
    def row(label, record):
        q, docs = record["questions"], record["docs"]
        return (
            label,
            record["n"],
            fraction(record["qwen"], record["total"]),
            "/".join(str(record["kinds"][k]) for k in KINDS),
            *(
                f"{q[k]['mean']:.2f} / {q[k]['median']:g}"
                for k in ("n_support", "n_core", "n_facts")
            ),
            f"{q['prompt']['median']:g} / {q['prompt']['p90']:.0f}",
            f"{docs['posts']['median']:g} / {docs['speakers']['median']:g}",
        )

    return table(
        [
            "Set",
            "Q",
            "9B pooled",
            "Kinds",
            "Listed turns",
            "Core facts",
            "All facts",
            "Input p50 / p90",
            "Posts / authors",
        ],
        [
            row(f"{era} {f}", comp[era]["profiles"][f])
            for era, names in (
                ("old", ("HN", "DC", "all")),
                ("dev", ("SE", "DC", "all")),
            )
            for f in names
        ],
    )


def projections(yield_stats):
    def score(s):
        return fraction(s["qwen"], s["total"])

    return table(
        [
            "Screen",
            "Q",
            "Pairs",
            "Hosts SE + DC",
            "All eligible",
            "First three, complete hosts",
        ],
        (
            (
                label,
                g["eligible"]["n"],
                g["pairs"],
                f"{y['SE']['hosts']} + {y['DC']['hosts']} = {g['hosts']}",
                score(g["eligible"]),
                score(g["selected"]),
            )
            for key, label in RULES.items()
            for y in [yield_stats[key]]
            for g in [y["all"]]
        ),
    )


def build(dev, old, comparison, yields):
    return {
        "cross": cross(dev),
        "causes": causes(dev, old),
        "breakdown": breakdown(dev),
        "historical": historical(comparison),
        "projections": projections(yields),
    }
