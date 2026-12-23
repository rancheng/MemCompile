#!/usr/bin/env python3
"""Summarise official-harness runs: overall, published categories, judge-free subset, held-out subset.

usage: analyze_official.py RUNS_DIR SPLITS_DIR label [label ...]   (expects RUNS_DIR/<label>_{enterprise,web}/per_question.jsonl)
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

CAT = {"static": ("static-environment", "static-environment-abs"), "dynamic": ("dynamic-environment", "dynamic-environment-abs"),
       "workflow": ("procedure", "procedure-abs"), "gotchas": ("errors-gotchas",)}


def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cell(rows):
    k = sum(1 for r in rows if r["score_bool"] and not r["is_unknown"]); n = len(rows); lo, hi = wilson(k, n)
    return {"k": k, "n": n, "acc": k / n if n else None, "lo": lo, "hi": hi,
            "unknown": sum(1 for r in rows if r["is_unknown"])}


def main():
    runs, splits = Path(sys.argv[1]), Path(sys.argv[2]); out = {}
    locked = set(json.loads((splits / "enterprise_locked.json").read_text())) | set(json.loads((splits / "web_locked.json").read_text()))
    for label in sys.argv[3:]:
        rows = []
        for dom in ("enterprise", "web"):
            for line in (runs / f"{label}_{dom}" / "per_question.jsonl").open(encoding="utf-8"):
                r = json.loads(line); r["domain"] = dom; rows.append(r)
        s = {"overall": cell(rows)}
        for c, types in CAT.items():
            s[c] = cell([r for r in rows if r["question_type"] in types])
        s["judge_free"] = cell([r for r in rows if not r["is_abstention_problem"] and r["question_type"] != "errors-gotchas"])
        s["abstention"] = cell([r for r in rows if r["is_abstention_problem"]])
        s["enterprise"] = cell([r for r in rows if r["domain"] == "enterprise"]); s["web"] = cell([r for r in rows if r["domain"] == "web"])
        lk = [r for r in rows if r["question_id"] in locked]
        s["locked302"] = cell(lk)
        s["locked302_judge_free"] = cell([r for r in lk if not r["is_abstention_problem"]])
        s["text422"] = cell([r for r in rows if r["question_type"] != "errors-gotchas"])
        s["ctx_tokens_mean"] = sum(r.get("memory_context_token_count") or 0 for r in rows) / len(rows)
        s["completion_tokens_mean"] = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in rows) / len(rows)
        s["per_item"] = {r["question_id"]: int(bool(r["score_bool"] and not r["is_unknown"])) for r in rows}
        out[label] = s
        o = s["overall"]
        print(f"{label:28s} overall {o['k']}/{o['n']} = {o['acc']:.3f} [{o['lo']:.3f},{o['hi']:.3f}]  " +
              "  ".join(f"{c} {s[c]['acc']:.3f}" for c in CAT) + f"  judge-free {s['judge_free']['k']}/{s['judge_free']['n']}"
              f"  locked {s['locked302']['k']}/{s['locked302']['n']}  unk {o['unknown']}  ctx {s['ctx_tokens_mean']:.0f}")
    (runs / "official_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
