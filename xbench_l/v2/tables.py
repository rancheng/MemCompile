"""Render numerical report rows from the audited estimates, without editing the narrative."""

from xbench_l.v2.common import OUT, read


def num(x, scale=1, prec=1):
    return "—" if x is None else f"{scale * x:,.{prec}f}".replace("-", "−")


def interval(point, ci, scale=1, prec=1):
    return f"{num(point, scale, prec)} [{num(ci[0], scale, prec)}, {num(ci[1], scale, prec)}]"


def estimate(stat, scale=1, prec=1):
    return interval(stat["point"], stat["ci"], scale, prec)


def share(stat):
    return f"{stat['x']}/{stat['n']} · " + interval(stat["rate"], stat["wilson"], 100)


def rate(x, n):
    return f"{x}/{n} · {num(x / n, 100)}%" if n else "—"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def body():
    d = read(OUT / "estimates.json")
    v = d["all"]
    tables = {}
    c = v["contrasts"]
    metrics = []
    for name, stat, scale, p in [
        ("Certified questions per start", c["yield"], 1, 2),
        ("Distinct pairs per start", c["pairs"], 1, 2),
        ("Starts reaching ≥3 pairs (%)", c["qualified"], 100, 1),
        ("Build calls per certification", c["build_per_question"], 1, 1),
        ("Build calls per distinct pair", c["build_per_distinct"], 1, 1),
        ("Unusable independence screens (%)", c["unusable"], 100, 1),
        ("9B no context (%)", c["all"]["floor"], 100, 1),
        ("9B gold, pooled (%)", c["all"]["gold"], 100, 1),
        ("Sonnet gold (%)", c["all"]["sonnet"], 100, 1),
    ]:
        metrics.append(
            row(name, *(estimate(stat[k], scale, p) for k in ("v1", "v2", "delta")))
        )
    tables["contrasts"] = metrics
    family = []
    for fam in ("SE", "DC", "all"):
        group = d[fam]
        for j, ver in enumerate(("v1", "v2")):
            batch = group["by_version"][ver]
            p = batch["panels"]["all"]
            family.append(
                row(
                    fam,
                    ver,
                    p["n"],
                    batch["panels"]["first"]["n"],
                    estimate(group["contrasts"]["yield"][ver], 1, 2),
                    share(group["qualified"][j]),
                    rate(p["gold"], p["observations"]),
                    rate(p["floor"], p["n"]),
                    rate(p["sonnet"], p["n"]),
                )
            )
    tables["family"] = family
    cohorts = []
    for key, label in (
        ("all", "All certified"),
        ("first", "One per successful pair"),
        ("common_pair", "One per pair successful in both"),
        ("complete", "First three on qualifying starts"),
        ("complete_both", "First three on starts qualifying in both"),
    ):
        panels = [v["by_version"][ver]["panels"][key] for ver in ("v1", "v2")]
        cohorts.append(
            row(
                label,
                *(rate(p["gold"], p["observations"]) for p in panels),
                estimate(c[key]["gold"]["delta"], 100),
            )
        )
    tables["cohorts"] = cohorts
    kinds = []
    for k, label in (
        ("collection", "Collection"),
        ("carry_over", "Carry-over"),
        ("divergence", "Divergence"),
    ):
        cells = []
        for ver in ("v1", "v2"):
            batch = v["by_version"][ver]
            p = batch["by_kind"][k]
            cells.extend(
                (
                    rate(p["n"], batch["panels"]["all"]["n"]),
                    rate(p["gold"], p["observations"]),
                    rate(p["sonnet"], p["n"]),
                )
            )
        kinds.append(row(label, *cells))
    tables["kinds"] = kinds
    detail = []
    for a, b in zip(
        *(v["by_version"][ver]["profiles"] for ver in ("v1", "v2")), strict=True
    ):
        assert a["env"] == b["env"]
        x, y = a["panels"]["all"], b["panels"]["all"]
        detail.append(
            row(
                a["env"],
                x["n"],
                a["panels"]["first"]["n"],
                y["n"],
                b["build"],
                f"{x['gold']}/{x['observations']}",
                f"{y['gold']}/{y['observations']}" if y["n"] else "—",
            )
        )
    tables["detail"] = sorted(detail)
    costs = []
    for t in read(OUT / "projections.json")["targets"]:
        starts = t["by_family"]
        quotas = t["qualified_needed"]
        costs.append(
            row(
                "1∶1" if t["design"] == "balanced" else "3∶1",
                f"{t['retained']:,}",
                f"{quotas['SE']} + {quotas['DC']}",
                f"{starts['SE']['mean_plan']} + {starts['DC']['mean_plan']}",
                estimate(t["cost"]["build"], 1, 0).replace(", —]", ", ∞]"),
                estimate(t["cost"]["usd"], 1, 0).replace(", —]", ", ∞]"),
                num(t["forecast"]["point"], 100) + "%",
            )
        )
    tables["costs"] = costs
    return tables


if __name__ == "__main__":
    for section, lines in body().items():
        print(section, *lines, sep="\n")
