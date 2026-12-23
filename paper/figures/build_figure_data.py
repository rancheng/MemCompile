#!/usr/bin/env python3
"""Rebuild every data file behind the paper's figures from the per-item exports in this repo.

    python paper/figures/build_figure_data.py

Inputs  (benchmarks/longmemeval_v2/per_item/):
    locked302_per_item.csv   one row per (reader, arm, question) on Locked-302
    dev120_per_item.csv      same for the development split (optional)
    archive_stats.json       archive measurements (posthoc/archive_stats.py)
    packet_recall.csv        answer-string recall of evidence packets (posthoc/packet_recall.py, optional)
Outputs (paper/figures/data/): pgfplots tables (*.dat), generated TikZ snippets (*.tex) and
    numbers.json, the scalars quoted in the text. Standard library only; deterministic (fixed seed).
"""
import csv, json, math, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "benchmarks" / "longmemeval_v2" / "per_item"
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
NUM = {}


def load(name):
    p = SRC / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def write(name, header, rows):
    with (OUT / name).open("w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(str(x) for x in r) + "\n")


rows = load("locked302_per_item.csv")
T = defaultdict(dict)                       # (reader, arm) -> qid -> row
for r in rows:
    for k in ("is_abstention", "correct", "pred_abstained", "verifier_fetch", "refusal_like"):
        r[k] = int(r[k])
    T[(r["reader"], r["arm"])][r["question_id"]] = r
Q4, FR = "qwen3-4b", "gpt-6.2-sol"
DET = lambda r: not r["is_abstention"]
ALL = lambda r: True


def acc(tab, flt=ALL):
    xs = [r for r in tab.values() if flt(r)]
    return sum(r["correct"] for r in xs), len(xs)


def paired(a, b, flt=ALL, n_boot=10000, seed=7):
    ids = [q for q in a if q in b and flt(a[q])]
    d = [a[q]["correct"] - b[q]["correct"] for q in ids]
    bb, cc = sum(x == 1 for x in d), sum(x == -1 for x in d)
    rng = random.Random(seed); n = len(d); boots = []
    for _ in range(n_boot):
        boots.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    return dict(n=n, b=bb, c=cc, delta=100 * sum(d) / n, lo=100 * boots[int(0.025 * n_boot)],
                hi=100 * boots[int(0.975 * n_boot) - 1], p=mcnemar(bb, cc))


# ---------------------------------------------------------------- archive anatomy / growth
S = json.loads((SRC / "archive_stats.json").read_text())
xs = [x for x, _ in S["enterprise"]["cdf"]]
write("statelen.dat", ["chars", "ent", "web"],
      [(x, round(100 * dict(map(tuple, S["enterprise"]["cdf"]))[x], 2), round(100 * dict(map(tuple, S["web"]["cdf"]))[x], 2)) for x in xs])
for dom in ("enterprise", "web"):
    o = S[dom]
    write(f"growth_{dom}.dat", ["traj", "rawMB", "cand", "exactln", "exact", "bigram"],
          [(g[0], round(g[1] / 1e6, 2), g[2], g[3], g[4], g[5]) for g in o["growth"]])
    NUM[f"archive_{dom}"] = {
        "states": o["n_states"], "raw_MB": round(o["raw_chars"] / 1e6, 2), "median_chars": o["len_q"]["50"],
        "p90_chars": o["len_q"]["90"], "max_chars": o["len_q"]["100"], "pct_states_over_6k": round(100 * o["frac_gt6000"], 1),
        "pct_chars_past_6k": round(100 * o["frac_chars_past6000"], 1),
        "raw_lines": o["raw_lines"], "kept_lines": o["kept_lines"], "pct_lines_kept": round(100 * o["kept_lines"] / o["raw_lines"], 1),
        "denoised_MB": round(o["den_chars"] / 1e6, 2), "pct_chars_after_denoise": round(100 * o["den_chars"] / o["raw_chars"], 1),
        "windows": o["cand"], "after_exact_with_line_numbers": o["emit_exact_with_lineno"], "after_exact_normalised": o["emit_exact"],
        "after_bigram_gate": o["emit_bigram"], "unit_kinds": o["unit_kinds"], "unit_chars_by_kind": o["unit_chars_by_kind"],
        "unit_text_MB": round(sum(o["unit_chars_by_kind"].values()) / 1e6, 2),
        "unique_lines": o["uniq_lines"], "unique_lines_covered": o["uniq_lines_cov"],
        "line_coverage_pct": round(100 * o["uniq_lines_cov"] / o["uniq_lines"], 3),
        "line_occurrence_coverage_pct": round(100 * o["occ_cov"] / o["occ"], 3),
        "unique_bigrams": o["uniq_bg"], "unique_bigrams_covered": o["uniq_bg_cov"],
        "bigram_coverage_pct": round(100 * o["uniq_bg_cov"] / o["uniq_bg"], 3),
        "ui_units_hitting_2200_cap": o["ui_text_capped_2200"], "lines_over_200_chars": o["lines_over_200"],
        "routes": o["n_routes"], "gold_strings": o["gold_vis_summary"],
    }
g = [S[d]["gold_vis_summary"] for d in ("enterprise", "web")]
NUM["gold_visibility_all"] = {k: sum(x[k] for x in g) for k in g[0]}

# ---------------------------------------------------------------- main table numbers
ARMS4 = ["raw_agent_v3_ctrl", "v2_prose_recursive", "hybrid_rerank_raw", "hybrid_rerank_cot",
         "v6_atomic_1call", "v6_full_1call", "v6_full_verify"]
NAME = {"raw_agent_v3_ctrl": "Raw agent", "v2_prose_recursive": "Prose memory", "hybrid_rerank_raw": "RAG",
        "hybrid_rerank_cot": "RAG+CoT", "v6_atomic_1call": "MemCompile-A", "v6_full_1call": "MemCompile",
        "v6_full_verify": "MemCompile+V"}
summary = {}
for arm in ARMS4:
    t = T[(Q4, arm)]; xs_ = list(t.values())
    d, nd = acc(t, DET); a, na = acc(t); ab, nab = acc(t, lambda r: r["is_abstention"])
    mean = lambda f: sum(f(r) for r in xs_) / len(xs_)
    summary[arm] = dict(det=d, det_n=nd, all=a, all_n=na, abs=ab, abs_n=nab,
                        det_ci=[round(100 * x, 1) for x in wilson(d, nd)], all_ci=[round(100 * x, 1) for x in wilson(a, na)],
                        ptok=round(mean(lambda r: float(r["prompt_tokens"]))), ctok=round(mean(lambda r: float(r["completion_tokens"]))),
                        calls=round(mean(lambda r: float(r["n_calls"])), 2), wall=round(mean(lambda r: float(r["wall_s"])), 1),
                        llm_wall=round(mean(lambda r: float(r["llm_wall_s"])), 1))
NUM["qwen_locked"] = summary
write("pareto.dat", ["arm", "ptok", "det", "all"],
      [(a, summary[a]["ptok"], round(100 * summary[a]["det"] / 210, 1), round(100 * summary[a]["all"] / 302, 1)) for a in ARMS4])
write("latency.dat", ["arm", "retr", "llm"],
      [(a, round(summary[a]["wall"] - summary[a]["llm_wall"], 1), summary[a]["llm_wall"]) for a in ARMS4])

# ---------------------------------------------------------------- forest plot (paired differences)
forest = []
comps = [("v6_full_1call", b) for b in ("hybrid_rerank_cot", "hybrid_rerank_raw", "v2_prose_recursive", "raw_agent_v3_ctrl")]
comps += [("v6_atomic_1call", "hybrid_rerank_cot"), ("v6_full_1call", "v6_atomic_1call"), ("v6_full_verify", "v6_full_1call")]
NUM["paired"] = {}
for i, (a, b) in enumerate(comps):
    for ep, flt in (("det", DET), ("all", ALL)):
        s = paired(T[(Q4, a)], T[(Q4, b)], flt)
        NUM["paired"][f"{a}__vs__{b}__{ep}"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}
        forest.append((i, ep, round(s["delta"], 2), round(s["lo"], 2), round(s["hi"], 2), s["b"], s["c"], f"{s['p']:.2g}"))
write("forest_det.dat", ["row", "delta", "lo", "hi"], [(f[0], f[2], f[3], f[4]) for f in forest if f[1] == "det"])
write("forest_all.dat", ["row", "delta", "lo", "hi"], [(f[0], f[2], f[3], f[4]) for f in forest if f[1] == "all"])
for dom in ("web", "enterprise"):
    for a in ("v6_atomic_1call", "v6_full_1call", "v6_full_verify"):
        for b in ("hybrid_rerank_cot", "hybrid_rerank_raw"):
            for ep, flt in (("det", lambda r, d=dom: r["domain"] == d and not r["is_abstention"]), ("all", lambda r, d=dom: r["domain"] == d)):
                s = paired(T[(Q4, a)], T[(Q4, b)], flt, n_boot=2000)
                NUM["paired"][f"{dom}:{a}__vs__{b}__{ep}"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}

# ---------------------------------------------------------------- per-type heat map
TYPES = [("static-environment", "Static"), ("dynamic-environment", "Dynamic"), ("procedure", "Procedure"),
         ("static-environment-abs", "Static"), ("dynamic-environment-abs", "Dynamic"), ("procedure-abs", "Procedure")]
types_present = sorted({r["question_type"] for r in rows})
NUM["question_types"] = types_present
heat = {}
for arm in ARMS4:
    for qt in types_present:
        k, n = acc(T[(Q4, arm)], lambda r, qt=qt: r["question_type"] == qt)
        heat[(arm, qt)] = (k, n)
NUM["per_type"] = {f"{a}|{qt}": list(v) for (a, qt), v in heat.items()}
order_types = [t for t in ["static-environment", "dynamic-environment", "procedure"] if t in types_present]
order_types += [t + "-abs" for t in list(order_types) if t + "-abs" in types_present]
with (OUT / "heat.tex").open("w") as f:
    for i, arm in enumerate(ARMS4):
        for j, qt in enumerate(order_types):
            k, n = heat[(arm, qt)]
            f.write(f"\\heatcell{{{j}}}{{{i}}}{{{100 * k / n:.0f}}}\n")
    f.write("% types: " + ", ".join(f"{qt} (n={heat[(ARMS4[0], qt)][1]})" for qt in order_types) + "\n")

# ---------------------------------------------------------------- error anatomy
err = []
for arm in ARMS4:
    t = T[(Q4, arm)]
    det = [r for r in t.values() if DET(r)]; ab = [r for r in t.values() if r["is_abstention"]]
    c = sum(r["correct"] for r in det); fa = sum((not r["correct"]) and r["pred_abstained"] for r in det)
    ac = sum(r["correct"] for r in ab); ans = sum((not r["correct"]) and not r["pred_abstained"] for r in ab)
    err.append((arm, c, len(det) - c - fa, fa, ac, ans, len(ab) - ac - ans))
write("errors.dat", ["arm", "det_ok", "det_wrong", "det_false_abstain", "abs_ok", "abs_answered", "abs_other"], err)
NUM["errors"] = {e[0]: dict(zip(["det_ok", "det_wrong", "det_false_abstain", "abs_ok", "abs_answered", "abs_other"], e[1:])) for e in err}

# ---------------------------------------------------------------- strict re-grading sensitivity (answerable items)
# The benchmark's phrase matcher accepts an answer that contains the gold phrase, including a refusal
# that happens to mention it. Strict = such refusal-like answers on answerable items count as wrong.
def strict(tab):
    return {q: dict(r, correct=int(r["correct"] and not r["refusal_like"])) for q, r in tab.items()}
NUM["strict_det"] = {}
for arm in ARMS4:
    t = T[(Q4, arm)]
    NUM["strict_det"][arm] = dict(official=acc(t, DET)[0], strict=acc(strict(t), DET)[0], n=210)
for a, b in (("v6_full_1call", "hybrid_rerank_cot"), ("v6_atomic_1call", "hybrid_rerank_cot"), ("v6_full_verify", "hybrid_rerank_cot"),
             ("v6_full_1call", "hybrid_rerank_raw"), ("v6_full_1call", "raw_agent_v3_ctrl")):
    s_ = paired(strict(T[(Q4, a)]), strict(T[(Q4, b)]), DET)
    NUM["paired"][f"strict:{a}__vs__{b}__det"] = {k: (round(x, 6) if isinstance(x, float) else x) for k, x in s_.items()}
for arm in FARMS if False else []:
    pass

# ---------------------------------------------------------------- overlap across arms
det_ids = [q for q, r in T[(Q4, "v6_full_1call")].items() if DET(r)]
base, ours = ARMS4[:4], ARMS4[4:]
anyb = {q for q in det_ids if any(T[(Q4, a)][q]["correct"] for a in base)}
anyo = {q for q in det_ids if any(T[(Q4, a)][q]["correct"] for a in ours)}
NUM["overlap_det"] = dict(n=len(det_ids), any_baseline=len(anyb), any_memcompile=len(anyo), both=len(anyb & anyo),
                          only_baseline=len(anyb - anyo), only_memcompile=len(anyo - anyb), none=len(det_ids) - len(anyb | anyo))

# ---------------------------------------------------------------- 4B verify step, item flows
v, o = T[(Q4, "v6_full_verify")], T[(Q4, "v6_full_1call")]
flows = defaultdict(int)
for q in o:
    flows[("fetch" if v[q]["verifier_fetch"] else "reorder", "abs" if o[q]["is_abstention"] else "det", o[q]["correct"], v[q]["correct"])] += 1
NUM["verify_flows_4b"] = {"|".join(map(str, k)): n for k, n in sorted(flows.items())}
NUM["verify_fetch_rate"] = sum(r["verifier_fetch"] for r in v.values()) / len(v)

# ---------------------------------------------------------------- frontier arms
FARMS = ["no_retrieval", "bm25_raw", "hybrid_rerank_raw", "dense_ircot_raw", "ram_flat_consolidated", "raw_agent_no_memory",
         "ram_one_pass_no_verifier", "ram_recursive_no_verifier", "ram_one_pass", "ram_recursive_full", "v6_atomic_1call", "v6_full_1call"]
NUM["frontier_locked"] = {}
for arm in FARMS:
    t = T.get((FR, arm), {})
    if not t:
        continue
    d, nd = acc(t, DET); a, na = acc(t); ab, nab = acc(t, lambda r: r["is_abstention"])
    NUM["frontier_locked"][arm] = dict(det=d, det_n=nd, all=a, all_n=na, abs=ab, abs_n=nab,
        all_ci=[round(100 * x, 1) for x in wilson(a, na)], det_ci=[round(100 * x, 1) for x in wilson(d, nd)],
        packet_chars=round(sum(float(r["packet_chars"] or 0) for r in t.values()) / len(t)),
        wall=round(sum(float(r["wall_s"]) for r in t.values()) / len(t), 1),
        by_domain={dom: list(acc(t, lambda r, dom=dom: r["domain"] == dom)) for dom in ("enterprise", "web")})
for a in ("v6_atomic_1call", "v6_full_1call"):
    if (FR, a) in T and len(T[(FR, a)]) == 302:
        for b in ("hybrid_rerank_raw", "raw_agent_no_memory", "ram_flat_consolidated", "dense_ircot_raw"):
            for ep, flt in (("det", DET), ("all", ALL)):
                s = paired(T[(FR, a)], T[(FR, b)], flt)
                NUM["paired"][f"frontier:{a}__vs__{b}__{ep}"] = {k: (round(x, 6) if isinstance(x, float) else x) for k, x in s.items()}
        # same compiled packet, two readers
        both = [(T[(FR, a)][q]["correct"], T[(Q4, a)][q]["correct"]) for q in T[(FR, a)] if not T[(FR, a)][q]["is_abstention"]]
        NUM[f"same_packet_two_readers_det:{a}"] = dict(n=len(both), both=sum(x and y for x, y in both), frontier_only=sum(x and not y for x, y in both),
                                                 small_only=sum(y and not x for x, y in both), neither=sum(not x and not y for x, y in both))
s = paired(T[(FR, "ram_recursive_full")], T[(FR, "ram_recursive_no_verifier")])
NUM["paired"]["frontier:verifier_on__vs__off__all"] = {k: (round(x, 6) if isinstance(x, float) else x) for k, x in s.items()}

# ---------------------------------------------------------------- store ablation ladder (post hoc, DET only)
abl = {}
for arm in ("abl_naive_fulldepth", "abl_denoise_exact", "abl_ui_bigram"):
    t = T.get((Q4, arm), {})
    if t:
        k, n = acc(t, DET)
        abl[arm] = dict(det=k, n=n, ci=[round(100 * x, 1) for x in wilson(k, n)],
                        ptok=round(sum(float(r["prompt_tokens"]) for r in t.values()) / len(t)),
                        by_domain={dom: list(acc(t, lambda r, dom=dom: r["domain"] == dom)) for dom in ("enterprise", "web")})
        if n == 210:
            for b in ("hybrid_rerank_cot", "v6_atomic_1call"):
                s = paired(t, T[(Q4, b)], DET)
                NUM["paired"][f"{arm}__vs__{b}__det"] = {k2: (round(x, 6) if isinstance(x, float) else x) for k2, x in s.items()}
NUM["ablation"] = abl

# ---------------------------------------------------------------- packet answer-string recall
pr = load("packet_recall.csv")
if pr:
    fun = {}
    for arm in sorted({r["arm"] for r in pr}):
        xs_ = [r for r in pr if r["arm"] == arm and r["reader"] == Q4]
        inp = [r for r in xs_ if int(r["in_packet"])]
        out_ = [r for r in xs_ if not int(r["in_packet"])]
        fun[arm] = dict(n=len(xs_), in_packet=len(inp), correct_given_in=sum(int(r["correct"]) for r in inp),
                        correct_given_out=sum(int(r["correct"]) for r in out_), packet_chars=round(sum(float(r["packet_chars"]) for r in xs_) / max(1, len(xs_))))
    NUM["packet_recall"] = fun

# ladder file: prefix RAG -> full-depth windows -> +denoise -> +gate -> +other unit kinds -> +model pass
ladder = [("hybrid_rerank_cot", T[(Q4, "hybrid_rerank_cot")]), ("abl_naive_fulldepth", T.get((Q4, "abl_naive_fulldepth"), {})),
          ("abl_denoise_exact", T.get((Q4, "abl_denoise_exact"), {})), ("abl_ui_bigram", T.get((Q4, "abl_ui_bigram"), {})),
          ("v6_atomic_1call", T[(Q4, "v6_atomic_1call")]), ("v6_full_1call", T[(Q4, "v6_full_1call")])]
lrows = []
for i, (arm, t) in enumerate(ladder):
    k, n = acc(t, DET) if t else (0, 0)
    if n == 210:
        lo, hi = wilson(k, n)
        lrows.append((i, arm, round(100 * k / n, 1), round(100 * lo, 1), round(100 * hi, 1)))
write("ablation.dat", ["row", "arm", "acc", "lo", "hi"], lrows)
if pr:
    frows = []
    for i, arm in enumerate(["hybrid_rerank_cot", "abl_naive_fulldepth", "abl_denoise_exact", "abl_ui_bigram", "v6_atomic_1call"]):
        f = NUM["packet_recall"].get(arm)
        if f and f["n"]:
            n = f["n"]
            frows.append((i, arm, n, round(100 * f["correct_given_in"] / n, 1), round(100 * (f["in_packet"] - f["correct_given_in"]) / n, 1),
                          round(100 * f["correct_given_out"] / n, 1), round(100 * (n - f["in_packet"] - f["correct_given_out"]) / n, 1)))
    write("funnel.dat", ["row", "arm", "n", "in_ok", "in_wrong", "out_ok", "out_wrong"], frows)

(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, sort_keys=True))
print("wrote", OUT, "| keys:", ", ".join(sorted(NUM)))
