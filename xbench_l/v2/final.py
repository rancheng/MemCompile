"""Finish the direct review, export compact tables and checksum private artifacts."""

import csv
import io
from collections import Counter
from pathlib import Path

from xbench_l.diagnosis.common import keyed
from xbench_l.v2.common import CODE, DEV, OUT, count, read, record, sha
from xbench_l.v2.review import error_lock
from xbench_l.v2.review_stats import context, diagnostic, discard_scenario
from xbench_l.v2.stats import fraction, results

REPORT = Path("experiments/ram_vnext/g20261214/WS_RECIPE_V2_PILOT.md")


def assessment(review, items):
    report = {}
    for fam in ("SE", "DC", "all"):
        group = [
            r for k, r in review.items() if fam == "all" or items[k]["env"][3:5] == fam
        ]
        entries = [items[r["qid"]] for r in group]
        sound = [items[r["qid"]] for r in group if not r["defect"]]
        grouped = Counter()
        for r in group:
            if sum(r["grades"][:3]) < 2:
                codes = [c for c in r["codes"][:3] if c != "-"]
                grouped[Counter(codes).most_common(1)[0][0]] += 1
        report[fam] = {
            "n": len(group),
            "results": results(entries),
            "sound": results(sound),
            "material": fraction(sum(r["material"] for r in group), len(group)),
            "defect": fraction(sum(r["defect"] for r in group), len(group)),
            "flags": dict(Counter(c for r in group for c in r["flags"] if c != "-")),
            "fact_disagreement": sum(
                items[r["qid"]]["n_core"] != r["count"] for r in group
            ),
            "causes": {
                label: dict(
                    Counter(c for r in group for c in r["codes"][sl] if c != "-")
                )
                for label, sl in (("9b", slice(3)), ("sonnet", slice(3, 4)))
            },
            "majority_miss": dict(grouped),
        }
    return report


def inspection():
    review = error_lock()
    items = keyed(OUT / "matched_v2.jsonl")
    assert len(review) == min(len(items), 30)
    report = assessment(review, items)
    record("review_summary.json", report)
    if (OUT / "remainder_packets.lock.json").exists():
        extra = error_lock(True)
        full = {**review, **extra}
        assert len(full) == len(review) + len(extra) and full.keys() == items.keys()
        record("all_review_summary.json", assessment(full, items))
        profiles = read(OUT / "estimates.json")["all"]["by_version"]["v2"]["profiles"]
        names = [r["env"] for r in profiles]
        x1 = list(keyed(OUT / "matched_v1.jsonl").values())
        quality = diagnostic(names, x1, list(items.values()), full, review)
        quality["discard_scenario"] = discard_scenario(
            profiles, list(items.values()), full
        )
        record("quality.json", quality)
        record(
            "context.json",
            context(
                x1,
                list(items.values()),
                full,
                keyed(DEV / "diagnosis/dev_features.jsonl"),
                list(keyed(OUT / "answers.jsonl", "key").values()),
                keyed(OUT / "responses.jsonl", "id"),
                count,
            ),
        )
        boundaries = [
            read(OUT / n)["time"]
            for n in ("review_packets.lock.json", "remainder_packets.lock.json")
        ]
        assert min(boundaries) >= read(OUT / "membership.json")["time"]
        assert max(boundaries) < read(OUT / "evaluation_pins.json")["time"]
    return report


def export():
    stats = read(OUT / "estimates.json")["all"]["by_version"]
    rows = []
    for version in ("v1", "v2"):
        for r in stats[version]["profiles"]:
            panel = r["panels"]["all"]
            rows.append(
                {
                    "version": version,
                    "env": r["env"],
                    "certified": panel["n"],
                    "distinct": r["panels"]["first"]["n"],
                    "eligible": r["eligible"],
                    "build_charges": r["build"],
                    "cli_usd": round(r["usd"], 6),
                    "independence": r["screen"],
                    "unusable": r["unusable"],
                    "floor_correct": panel["floor"],
                    "sonnet_correct": panel["sonnet"],
                    "correct_101": panel["seed_correct"][0],
                    "correct_202": panel["seed_correct"][1],
                    "correct_303": panel["seed_correct"][2],
                    "pooled_correct": panel["gold"],
                    "pooled_n": panel["observations"],
                    "three_correct": r["panels"]["complete"]["gold"],
                    "three_n": r["panels"]["complete"]["observations"],
                }
            )
    f = io.StringIO()
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r["env"], r["version"])))
    path = OUT / "environments.tsv"
    if path.exists():
        assert path.read_text() == f.getvalue()
    else:
        path.write_text(f.getvalue())


def manifest():
    paths = [
        p for p in CODE.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".sh")
    ]
    paths.extend(
        p
        for p in OUT.rglob("*")
        if p.is_file() and p.suffix in (".tsv", ".json", ".jsonl", ".gz", ".md")
    )
    paths.extend([REPORT, CODE.parent / "RUNBOOK.md"])
    assert not list(OUT.rglob("*.part"))
    data = "".join(f"{sha(p)}  {p}\n" for p in sorted(paths))
    target = OUT / "manifest.sha256"
    if target.exists():
        assert data == target.read_text(), "Finalized artifacts changed"
    else:
        with target.open("x") as f:
            f.write(data)
    print("Verified v2 final manifest", len(paths), "files", sha(target))


if __name__ == "__main__":
    inspection()
    export()
    manifest()
