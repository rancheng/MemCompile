"""Offline statistics for the recipe v4 pilot. Reads saved files only; no model call."""

import json
import random
import statistics
from collections import Counter, defaultdict

from xbench_l.diagnosis.common import rows
from xbench_l.v4.common import (
    BOOT_SEED,
    CALLS,
    DEV,
    OUT,
    REPLIES,
    REVIEW_SEED,
    boot_ratio,
    charge as paid,
    family,
    read,
    save,
    wilson,
)

B_STAGES = ("G0", "G1", "G2", "G3", "G4", "G5")
M_STAGES = (
    "extraction", "writer", "X0", "X1", "support", "stem", "guess_opus", "guess_haiku",
    "X2 single", "X2 joint", "X4", "X5", "independence",
)


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{pct(k, n)} [{100 * lo:.1f}, {100 * hi:.1f}]"


def mean_ci(counts, draws=10000):
    """Mean per environment, percentile bootstrap over environments."""
    rng = random.Random(BOOT_SEED)
    n = len(counts)
    vals = sorted(sum(counts[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return sum(counts) / n, vals[int(0.025 * draws)], vals[int(0.975 * draws)]


def ledger():
    replies = {r["id"]: r for r in rows(REPLIES)}
    groups = Counter()
    phases = defaultdict(Counter)
    failed = Counter()
    invocations = [0]
    for c in rows(CALLS):
        r = replies.get(c["id"], {})
        charge = paid(replies.get(c["id"]))
        invocations[0] += 1
        job, phase = c["job"], c["phase"]
        if phase in ("sonnet", "opus_floor", "blind"):
            g = "evaluation"
        elif job.startswith("v4b-"):
            sunk = job.endswith("/gen") or "-r4" in job
            g = "B smoke, superseded" if sunk else "B build"
        elif job.startswith("v4m-"):
            g = "M fresh build"
        else:
            g = "M checks on v2 items"
        groups[g] += charge
        phases[g][phase] += charge
        if r.get("error") or not r.get("model") or r.get("turns", 1) != 1:
            failed[g] += 1
    return {
        "charged": sum(groups.values()),
        "invocations": invocations[0],
        "groups": dict(groups),
        "phases": {g: dict(p) for g, p in phases.items()},
        "unusable_invocations": dict(failed),
        "cost_usd": round(sum(r.get("cost_usd") or 0 for r in replies.values()), 2),
    }


def track_b(book):
    cand = list(rows(OUT / "B/candidates.jsonl"))
    status = read(OUT / "B/status.json")
    envs = status["environments_done"]
    qs = [r for r in cand if "question" in r]
    reasons = Counter(r.get("rejected", "certified") for r in qs)
    schema = [r for r in cand if "question" not in r and r.get("rejected", "").startswith("G0")]
    funnel = []
    alive = len(qs) + len(schema)
    funnel.append(("Candidates proposed by the generator", alive))
    for s in B_STAGES:
        lost = sum(v for k, v in reasons.items() if k.startswith(s)) + (len(schema) if s == "G0" else 0)
        alive -= lost
        funnel.append((s, alive, lost))
    degraded = sum(v for k, v in reasons.items() if k.startswith("DEGRADED"))
    cert = [r for r in qs if "rejected" not in r]
    assert alive - degraded == len(cert)
    per_env = Counter(r["conv"] for r in cert)
    counts = {fam: [per_env[e] for e in envs if family(e) == fam] for fam in ("SE", "DC")}
    allc = [per_env[e] for e in envs]
    build_calls = book["groups"].get("B build", 0)
    ana = [r["analysis_only"] for r in cert]
    ranks = [a["bm25_rank_b_turn"] for a in ana]
    return {
        "environments": len(envs),
        "incomplete": status["environments_incomplete"],
        "generator_calls": book["phases"].get("B build", {}).get("b_gen", 0),
        "pairs_sent": len({r["qid"] if "question" not in r and "-r" in r["qid"][-4:] else r["qid"].rsplit("-", 1)[0] for r in cand}),
        "pairs_without_candidate": sum(1 for r in cand if r.get("none")),
        "funnel": funnel,
        "degraded": degraded,
        "reasons": dict(reasons.most_common()),
        "certified": len(cert),
        "per_env": dict(per_env),
        "yield": {"all": mean_ci(allc), **{f: mean_ci(c) for f, c in counts.items() if c}},
        "envs_with_1": sum(c >= 1 for c in allc),
        "envs_with_3": sum(c >= 3 for c in allc),
        "entity_types": dict(Counter(r["entity_type"] for r in cert)),
        "candidate_entity_types": dict(Counter(r.get("entity_type", "?") for r in qs)),
        "build_calls": build_calls,
        "calls_per_certified": build_calls / len(cert) if cert else None,
        "analysis_only": {
            "median_overlap": statistics.median(a["question_b_turn_overlap"] for a in ana) if ana else None,
            "b_turn_bm25_top20": sum(1 for r in ranks if r and r <= 20),
            "b_turn_bm25_top12": sum(1 for r in ranks if r and r <= 12),
            "b_turn_bm25_top1": sum(1 for r in ranks if r == 1),
            "a_turn_bm25_top20": sum(1 for a in ana if a["bm25_rank_a_turn"] and a["bm25_rank_a_turn"] <= 20),
            "median_b_rank": statistics.median(r or 10**6 for r in ranks) if ranks else None,
            "n": len(ana),
        },
    }


def track_m(book):
    ex = list(rows(OUT / "M/existing.jsonl"))
    stem = [r for r in ex if r["new_checks"].get("stem", {}).get("leaked")]
    guess = [r for r in ex if r["new_checks"].get("guess_haiku", {}).get("pass")]
    kept = [r for r in ex if "rejected" not in r]
    per_env = Counter(r["conv"] for r in kept)
    v2_envs = sorted(read(DEV / "v2/sample.json")["pairs"])
    out = {
        "existing": {
            "checked": len(ex),
            "stem_leak": len(stem),
            "haiku_guess": len(guess),
            "both": len({r["qid"] for r in stem} & {r["qid"] for r in guess}),
            "degraded": sum(r.get("rejected", "").startswith("DEGRADED") for r in ex),
            "kept": len(kept),
            "yield": mean_ci([per_env[e] for e in v2_envs]),
            "envs_with_3": sum(per_env[e] >= 3 for e in v2_envs),
            "leaked_fact_counts": dict(Counter(len(r["new_checks"]["stem"]["leaked"]) for r in stem)),
            "calls": book["groups"].get("M checks on v2 items", 0),
        }
    }
    pairs = list(rows(OUT / "M/fresh_pairs.jsonl"))
    status = read(OUT / "M/fresh_status.json")
    envs = status["environments_done"]
    options = [o for p in pairs for o in p["options"]]
    considered = [o for o in options if "skipped" not in o]
    reasons = Counter(o.get("rejected", "certified") for o in considered)
    funnel = [("Fact tables considered", len(considered))]
    alive = len(considered)
    for s in M_STAGES:
        lost = sum(v for k, v in reasons.items() if k.startswith(s))
        alive -= lost
        funnel.append((s, alive, lost))
    cert = [o for o in considered if "rejected" not in o]
    per_env = Counter(o["conv"] for o in cert)
    calls = book["groups"].get("M fresh build", 0)
    out["fresh"] = {
        "environments": len(envs),
        "incomplete": status["environments_incomplete"],
        "pairs": len(pairs),
        "tables": len(options),
        "skipped_second_options": len(options) - len(considered),
        "funnel": funnel,
        "degraded": sum(v for k, v in reasons.items() if k.startswith("DEGRADED")),
        "reasons": dict(reasons.most_common()),
        "certified": len(cert),
        "per_env": dict(per_env),
        "yield": mean_ci([per_env[e] for e in envs]) if envs else None,
        "envs_with_3": sum(per_env[e] >= 3 for e in envs),
        "build_calls": calls,
        "calls_per_certified": calls / len(cert) if cert else None,
        "kinds": dict(Counter(o["kind"] for o in cert)),
    }
    return out


def validation():
    if not (OUT / "eval/scores.jsonl").exists():
        return None
    scores = list(rows(OUT / "eval/scores.jsonl"))
    members = read(OUT / "membership.json")["ids"]
    origin = {}
    for f, tag in (("M/existing_questions.jsonl", "M from v2"), ("M/fresh_questions.jsonl", "M fresh"), ("B/questions.jsonl", "B")):
        for q in rows(OUT / f):
            origin[q["qid"]] = (tag, q["conv"])
    groups = {"M (all)": set(members["M"]), "B": set(members["B"])}
    for tag in ("M from v2", "M fresh"):
        groups[tag] = {k for k, v in origin.items() if v[0] == tag}
    result = {}
    for name, ids in groups.items():
        sub = [s for s in scores if s["qid"] in ids]
        row = {"n": len(ids)}
        for mode in ("floor", "opus_floor", "gold", "sonnet", "bm25"):
            part = [s for s in sub if s["mode"] == mode]
            if not part:
                continue
            k, n = sum(s["grade"] for s in part), len(part)
            by_env = defaultdict(lambda: [0, 0])
            for s in part:
                by_env[origin[s["qid"]][1]][0] += s["grade"]
                by_env[origin[s["qid"]][1]][1] += 1
            lo, hi = boot_ratio([tuple(v) for v in by_env.values()])
            row[mode] = {"k": k, "n": n, "wilson": wilson(k, n), "cluster": (lo, hi)}
        gold = defaultdict(list)
        for s in sub:
            if s["mode"] == "gold":
                gold[s["qid"]].append(s["grade"])
        row["gold_pattern"] = dict(Counter(sum(v) for v in gold.values()))
        result[name] = row
    bm = {s["qid"]: s for s in scores if s["mode"] == "bm25"}
    g101 = {s["qid"]: s["grade"] for s in scores if s["key"].endswith("_gold_101")}
    if bm:
        n = len(bm)
        shown = [q for q, s in bm.items() if s["b_shown"]]
        result["bridge_diagnostic"] = {
            "n": n,
            "bm25_correct": sum(s["grade"] for s in bm.values()),
            "gold_seed101_correct": sum(g101[q] for q in bm),
            "b_in_top12": sum(s["b_in_top12"] for s in bm.values()),
            "b_in_top20": sum(s["b_in_top20"] for s in bm.values()),
            "a_in_top12": sum(s["a_in_top12"] for s in bm.values()),
            "both_in_top12": sum(s["a_in_top12"] and s["b_in_top12"] for s in bm.values()),
            "b_shown": len(shown),
            "truncated_prompts": sum(s["shown"] < 12 for s in bm.values()),
            "correct_when_b_shown": [sum(bm[q]["grade"] for q in shown), len(shown)],
            "correct_when_b_absent": [sum(s["grade"] for q, s in bm.items() if not s["b_shown"]), n - len(shown)],
            "correct_when_both_shown": [sum(s["grade"] for s in bm.values() if s["a_shown"] and s["b_shown"]), sum(1 for s in bm.values() if s["a_shown"] and s["b_shown"])],
            "correct_b_shown_a_absent": [sum(s["grade"] for s in bm.values() if not s["a_shown"] and s["b_shown"]), sum(1 for s in bm.values() if not s["a_shown"] and s["b_shown"])],
            "bm25_vs_gold": dict(Counter(f"gold{g101[q]}_bm25{bm[q]['grade']}" for q in bm)),
        }
    return result


def examples():
    out = {}
    for track, files in (("M", ("M/existing_questions.jsonl", "M/fresh_questions.jsonl")), ("B", ("B/questions.jsonl",))):
        qs = {q["qid"]: q for f in files if (OUT / f).exists() for q in rows(OUT / f)}
        ids = random.Random(REVIEW_SEED + 1).sample(sorted(qs), min(6, len(qs)))
        out[track] = [
            {
                "qid": i,
                "question": qs[i]["question"],
                "reference": qs[i]["answer"],
                "facts": [
                    {k: f[k] for k in ("role", "id", "claim", "description") if k in f}
                    for f in qs[i]["required"]
                ],
                "entity": qs[i].get("entity"),
            }
            for i in ids
        ]
    return out


def projection(b, m):
    out = {}
    for name, target, y, cpc in (
        ("M fresh recipe", 600, m["fresh"]["yield"], m["fresh"]["calls_per_certified"]),
        ("B", 400, b["yield"]["all"], b["calls_per_certified"]),
    ):
        if not y or not y[0] or not cpc:
            out[name] = None
            continue
        mean, lo, hi = y
        out[name] = {
            "target": target,
            "yield_per_env": y,
            "environments": target / mean,
            "environments_range": (target / hi if hi else None, target / lo if lo else None),
            "calls_per_certified": cpc,
            "calls": target * cpc,
        }
    return out


if __name__ == "__main__":
    book = ledger()
    b = track_b(book) if (OUT / "B/status.json").exists() else None
    m = track_m(book) if (OUT / "M/fresh_status.json").exists() else None
    result = {
        "ledger": book,
        "B": b,
        "M": m,
        "validation": validation(),
        "projection": projection(b, m) if b and m else None,
        "examples": examples(),
    }
    save("analysis.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=1, default=str)[:12000])
