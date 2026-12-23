"""A dev-only yield ceiling for fixing incomplete independence-check output."""

import argparse
import random
from collections import Counter

from xbench_l.diagnosis.common import DEV, OUT, encode, keyed, rows, save, sha
from xbench_l.diagnosis.features import INPUT_LIMIT, plans, prompt_length
from xbench_l.diagnosis.repair import messages
from xbench_l.diagnosis.scenarios import RULES, Input, repair_probability
from xbench_l.diagnosis.sheets import fact_records, packet_records


def pool():
    rejected = [
        x
        for x in rows(DEV / "rejects.jsonl")
        if x["rejected"] == "independence UNUSABLE"
    ]
    questions = {x["qid"]: x for x in rejected}
    assert len(questions) == len(rejected) == 109
    assert not questions.keys() & keyed(DEV / "questions.jsonl").keys()
    order = sorted(questions)
    random.Random(20261216).shuffle(order)
    return {k: questions[k] for k in order}


def additions(qs):
    f = fact_records(list(qs), "rescreen_facts.tsv")
    assert f.keys() == qs.keys()
    texts = {
        e["env_id"]: {t["turn_id"]: t["text"] for t in e["corpus"]}
        for e in rows(DEV / "corpus.jsonl")
    }
    ledger = plans()
    data, shown = {}, {}
    for k, q in qs.items():
        env, ids = q["conv"], set(q["support_turns"])
        plan, option = map(int, k.rsplit("-p", 1)[1].split("-"))
        assert ledger[(env, plan)]["pair"] == q["pair"]
        assert ids <= texts[env].keys() and len(ids) == len(q["support_turns"])
        assert {i.split(":")[0] for i in ids} == set(q["docs"]) == set(q["pair"])
        assert q["certification"]["x5"]["verdict"] == "OK"
        msg = messages(q["question"], texts[env], ids)
        size = prompt_length(msg)
        given = Input(
            k,
            env,
            plan,
            option,
            f[k]["n_core"],
            f[k]["n_facts"],
            size <= INPUT_LIMIT,
            "-",
        )
        data[k] = {
            **f[k],
            "env": env,
            "family": env[3:5],
            "kind": q["kind"],
            "prompt": size,
            "plan": plan,
            "option": option,
            "fits": given.fits,
            "bounded": given.bounded(),
            "status": q["rejected"],
            "message_sha256": sha(encode(msg)),
        }
        if RULES["bounded_fit"](given):
            shown[k] = msg[1]["content"]
    return data, shown


def analyze():
    data, shown = additions(pool())
    labels = packet_records(list(shown), "rescreen_packets.tsv")
    for k, r in data.items():
        if k in labels:
            r.update(labels[k])
        r["possible"] = bool(k in labels and not r["material"])
    save("rescreen.jsonl", data.values(), jsonl=True)
    main = [h for h in rows(OUT / "allocations.jsonl") if h["rule"] == "main"]
    hosts = []
    for h in main:
        env = h["env"]
        already = {int(k.rsplit("-p", 1)[1].split("-")[0]) for k in h["eligible"]}
        assert len(already) == h["successful"]
        more = [r for r in data.values() if r["env"] == env]
        extra = sorted({r["plan"] for r in more if r["possible"]} - already)
        ceiling = sorted({r["plan"] for r in more if r["fits"]} - already)
        assert set(extra) <= set(ceiling)
        hosts.append(
            {
                "env": env,
                "family": h["family"],
                "baseline": len(already),
                "extra": extra,
                "length_only": ceiling,
            }
        )
    out = {}
    for family in ("all", "SE", "DC"):
        rows_fit = [r for r in data.values() if family in ("all", r["family"])]
        sub = [h for h in hosts if family in ("all", h["family"])]
        out[family] = {
            "n": len(rows_fit),
            "fit": sum(r["fits"] for r in rows_fit),
            "reviewed": sum(r["qid"] in shown for r in rows_fit),
            "possible": sum(r["possible"] for r in rows_fit),
            "warnings": dict(Counter(r.get("flags", "not_reviewed") for r in rows_fit)),
            "starts": len(sub),
            "baseline_pairs": sum(h["baseline"] for h in sub),
            "length_only_extra_pairs": sum(len(h["length_only"]) for h in sub),
            "length_only_max_hosts": sum(
                h["baseline"] + len(h["length_only"]) >= 3 for h in sub
            ),
            "extra_pairs": sum(len(h["extra"]) for h in sub),
            "expected_hosts": {
                str(p): sum(
                    repair_probability(h["baseline"], len(h["extra"]), p) for h in sub
                )
                for p in (0, 0.25, 0.5, 0.75, 1)
            },
        }
    assert out["all"]["starts"] == 60 and out["all"]["baseline_pairs"] == 95
    save("rescreen.json", {"sensitivity": out, "hosts": hosts})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["facts", "packets", "analyze"])
    ap.add_argument("start", type=int, nargs="?", default=1)
    ap.add_argument("end", type=int, nargs="?", default=4)
    args = ap.parse_args()
    if args.mode == "analyze":
        print(analyze())
        return
    qs = pool()
    if args.mode == "facts":
        for i, q in enumerate(qs.values(), 1):
            if args.start <= i <= args.end:
                print(i, q["question"], "\nR", q["answer"])
    else:
        _, shown = additions(qs)
        print("In scope", len(shown))
        for i, (k, m) in enumerate(shown.items(), 1):
            if args.start <= i <= args.end:
                print(
                    "\n",
                    i,
                    m.removesuffix("\n\nAnswer concisely:"),
                    "\nR",
                    qs[k]["answer"],
                )


if __name__ == "__main__":
    main()
