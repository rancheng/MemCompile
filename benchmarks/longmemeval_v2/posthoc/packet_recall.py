"""Answer-string recall of evidence packets (post hoc, no model calls).

    python packet_recall.py --research-root /path/to/research_repo

Reads the packets saved by run_v6_posthoc.py (modes `packets` and `qa`) and, for every answerable
held-out item whose gold answer is a set of literal phrases, tests whether every phrase occurs in the
packet after lower-casing and removing hyphens and punctuation. Joins correctness from the frozen
scored files (or from the post hoc ablation runs) and writes ../per_item/packet_recall.csv.
Presence of the answer string is a proxy for presence of the evidence: it can be satisfied by an
unrelated occurrence of a common phrase, and it cannot be computed for multiple-choice items.
"""
import argparse, csv, glob, json, os, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--research-root", required=True)
R = Path(ap.parse_args().research_root) / "outputs"
nz = lambda x: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", x.casefold().replace("-", " ").replace("_", " ").replace("\\n", " "))).strip()

frozen = {}
for pat in ("ram_vnext_v6/*/*_locked__*__Qwen__Qwen3-4B-Instruct-2507.locked_v6.scored.jsonl",
            "ram_vnext_v5/*/*_locked__*__Qwen__Qwen3-4B-Instruct-2507.locked_v51.scored.jsonl"):
    for p in glob.glob(str(R / pat)):
        arm = os.path.basename(p).split("__")[1]
        for line in open(p):
            r = json.loads(line); frozen[(arm, r["question_id"])] = r

rows = []
for p in sorted([p for d in ("web", "enterprise") for p in glob.glob(str(R / f"ram_vnext_v6_posthoc/{d}/*_locked__*.locked_posthoc.*.jsonl"))]):
    arm = os.path.basename(p).split("__")[1]
    seen = {}
    for line in open(p):
        r = json.loads(line); seen[r["question_id"]] = r
    for qid, r in seen.items():
        if r["is_abstention"] or not r["eval_function"].startswith("norm_phrase_set_match"):
            continue
        phrases = [nz(x) for x in re.split(r"[,;]", r["gold_answer"]) if nz(x)]
        if not phrases:
            continue
        text = nz(r["packet"])
        fz = frozen.get((arm, qid))
        correct = r["correct"] if "correct" in r else (fz["correct"] if fz else None)
        if correct is None:
            continue
        rows.append(dict(reader="qwen3-4b", arm=arm, domain=r["domain"], question_id=qid, question_type=r["question_type"],
                         n_phrases=len(phrases), in_packet=int(all(x in text for x in phrases)), correct=int(correct),
                         packet_chars=r["packet_chars"],
                         frozen_packet_chars=(fz or {}).get("final_packet_char_count", ""),
                         length_matches_frozen=("" if not fz else int(int(fz.get("final_packet_char_count", -1)) == len(json.dumps(json.loads(r["packet"]), ensure_ascii=False))))))
out = Path(__file__).resolve().parent.parent / "per_item" / "packet_recall.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import defaultdict
agg = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
for r in rows:
    a = agg[r["arm"]]; a[0] += 1; a[1] += r["in_packet"]; a[2] += r["correct"] * r["in_packet"]; a[3] += r["correct"] * (1 - r["in_packet"])
    if r["length_matches_frozen"] != "": a[4] += 1; a[5] += r["length_matches_frozen"]
for k, a in sorted(agg.items()):
    print(f"{k:22s} n={a[0]} in_packet={a[1]} correct|in={a[2]} correct|out={a[3]} packet_length_matches_frozen={a[5]}/{a[4]}")
print("wrote", out)
