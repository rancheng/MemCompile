"""Export one row per (arm, question) from the research repo's scored JSONL files.

    python export_per_item.py --research-root /path/to/research_repo

Writes ../per_item/locked302_per_item.csv. Only identifiers, labels, correctness and cost fields are
exported; question text, gold answers and model outputs are not. The CSV is the single input of
paper/figures/build_figure_data.py, so every data figure in the paper can be rebuilt from this repo.
"""
import argparse, csv, glob, json, os, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--research-root", required=True)
R = Path(ap.parse_args().research_root) / "outputs"
SOURCES = [  # (reader, glob, tag)
    ("qwen3-4b", "ram_vnext_v6/{d}/{d}_locked__*__Qwen__Qwen3-4B-Instruct-2507.locked_v6.scored.jsonl", "frozen"),
    ("qwen3-4b", "ram_vnext_v5/{d}/{d}_locked__*__Qwen__Qwen3-4B-Instruct-2507.locked_v51.scored.jsonl", "frozen"),
    ("gpt-6.2-sol", "ram_vnext_v2/{d}/{d}_locked__*__gpt-6.2-sol.v21*.scored.jsonl", "frozen"),
    ("gpt-6.2-sol", "ram_vnext_v6_frontier/{d}/{d}_locked__*__gpt-6.2-sol.locked_v6.scored.jsonl", "posthoc"),
    ("qwen3-4b", "ram_vnext_v6_posthoc/{d}/{d}_locked__abl_*.locked_posthoc.qa.jsonl", "posthoc"),
]
REFUSAL = re.compile(r"\b(no evidence|there is no|there are no|not found|cannot be determined|does not|do not|unknown)\b", re.I)


def refusal_like(r):
    """An answer that reads as a refusal or a denial (used only for the strict re-grading sensitivity check)."""
    m = re.search(r"\\boxed\{(.*)\}", r.get("answer", ""), re.S)
    text = (m.group(1) if m else r.get("answer", "")).strip()
    return int(bool(r.get("pred_abstained")) or bool(REFUSAL.search(text)))


rows = {}
for reader, pat, tag in SOURCES:
    for d in ("enterprise", "web"):
        for p in sorted(glob.glob(str(R / pat.format(d=d)))):
            arm = os.path.basename(p).split("__")[1]
            for line in open(p):
                r = json.loads(line)
                led = r.get("online_ledger") or {}
                rows[(reader, arm, r["question_id"])] = dict(
                    reader=reader, arm=arm, status=tag, domain=r["domain"], question_id=r["question_id"],
                    question_type=r["question_type"], is_abstention=int(r["is_abstention"]),
                    eval_name=r.get("eval_name", ""), correct=int(r["correct"]),
                    pred_abstained=int(bool(r.get("pred_abstained", False))),
                    n_calls=led.get("n_calls", ""), prompt_tokens=led.get("prompt_tokens", ""),
                    cached_tokens=led.get("cached_tokens", ""), completion_tokens=led.get("completion_tokens", ""),
                    llm_wall_s=round(float(led.get("wall_s", 0.0)), 2), wall_s=round(float(r.get("online_wall_s", 0.0)), 2),
                    refusal_like=refusal_like(r), packet_chars=r.get("final_packet_char_count", ""), verifier_fetch=int(bool(r.get("verifier_triggered", False))))
out = Path(__file__).resolve().parent.parent / "per_item" / "locked302_per_item.csv"
rows = [rows[k] for k in sorted(rows)]
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
for k, v in sorted(Counter((r["reader"], r["arm"], r["status"]) for r in rows).items()): print(k, v)
print("wrote", out, len(rows))
