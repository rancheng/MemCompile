"""Track M (multi-evidence): recipe v2 plus a stem-leak check and a two-model guess screen.

`existing` applies the two new checks to the 55 certified v2 questions (their Opus 5 forced guess
already failed as v2 gate X3, so only the Haiku 5.5 guess is new). `fresh` rebuilds from scratch on
ten development environments outside the v2 pilot, using the v2 prompts and parsers unchanged and
the v2 gates in a cheaper order. Development only; no reader outcome is consulted.
"""

import argparse
import random
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from scripts.build_cross_thread_bench import AUDIT, x0_dup
from xbench_l.diagnosis.common import rows
from xbench_l.v2 import extract as x2
from xbench_l.v2 import questions as w2
from xbench_l.v2 import verify as v2
from xbench_l.v2.outside import outside
from xbench_l.v4.common import (
    DEV,
    M_SEED,
    ORACLE,
    WRITER,
    Book,
    Halt,
    Malformed,
    by_phase,
    encode,
    environments,
    family,
    free_gb,
    native,
    read,
    save,
)
from xbench_l.v4.gates import guess_screen, probe, stem_leak

N_FRESH = 5  # per source family


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def fresh_sample():
    used = set(read(DEV / "v2/sample.json")["pairs"])
    ids = [e for e in read(DEV / "split.json")["development"] if e not in used]
    rng = random.Random(M_SEED)
    draw = []
    for fam in ("SE", "DC"):
        pool = sorted(e for e in ids if family(e) == fam)
        assert len(pool) == 20
        draw += rng.sample(pool, N_FRESH)
    return sorted(draw)


# ------------------------------------------------------------ existing 55


def existing(book, workers):
    qs = list(rows(DEV / "v2/questions.jsonl"))
    assert len(qs) == 55

    def one(q):
        row = {"qid": q["qid"], "conv": q["conv"], "new_checks": {}}
        try:
            leak = stem_leak(q, [f["claim"] for f in q["required"]], book)
            row["new_checks"]["stem"] = leak
            # Run both new checks on every item so each loss can be reported on its own.
            cert = {}
            guessed = guess_screen(q, book, cert, skip_first=True)
            row["new_checks"].update(cert)
            if leak["leaked"]:
                row["rejected"] = "stem leak"
            elif guessed:
                row["rejected"] = guessed
        except Malformed as ex:
            row["rejected"] = "DEGRADED " + str(ex).split(" ")[0].rsplit("/", 1)[-1]
        except Halt as ex:
            print("HALT", q["qid"], ex, flush=True)
            return None
        return row

    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(one, qs))
    done = [r for r in result if r is not None]
    save("M/existing.jsonl", done, lines=True)
    keep = {r["qid"] for r in done if "rejected" not in r}
    save(
        "M/existing_questions.jsonl",
        [{**q, "track": "M", "origin": "v2"} for q in qs if q["qid"] in keep],
        lines=True,
    )
    print("Existing v2:", len(done), "checked,", len(keep), "kept;", book.spent, "charged")
    return len(done) == len(qs)


# ------------------------------------------------------------------ fresh


def certify(e, q, book, cert):
    r = book.ask(
        q["qid"] + "/verify", "verify",
        native(ORACLE, 5200, "high", v2.verification_input(q, e.turns)),
        partial(v2.parse_check, q), n=q["prompt_tokens"],
    )
    cert["verify"] = {"call": r["call"], "failures": r["value"]["failures"], "note": r["value"]["note"]}
    if r["value"]["failures"]:
        return "support " + r["value"]["failures"][0].split("@")[0]
    leak = stem_leak(q, [f["claim"] for f in q["required"]], book)
    cert["stem"] = leak
    if leak["leaked"]:
        return "stem leak"
    guessed = guess_screen(q, book, cert)
    if guessed:
        return guessed
    pair = q["pair"]
    for k, d in enumerate(pair):
        cert[f"x2_single_{k}"] = probe(q, book, f"x2_single_{k}", e.show(d) + "\n\n", e.costs[d])
        if cert[f"x2_single_{k}"]["pass"]:
            return "X2 single"
    together = e.full(pair) + "\n\n"
    cert["x2_joint"] = probe(
        q, book, "x2_joint", together, e.weight(pair), cap=4000, effort="high"
    )
    if not cert["x2_joint"]["pass"]:
        return "X2 joint"
    text = together + f"QUESTION: {q['question']}\nGOLD: {q['answer']}\n\n\n" + AUDIT
    r = book.ask(
        q["qid"] + "/x4", "x4", native(ORACLE, 3000, "high", text),
        partial(v2.verdict, ("OK", "INCOMPLETE", "WRONG", "AMBIGUOUS", "SINGLE_THREAD")),
        n=e.weight(pair),
    )
    cert["x4"] = {"call": r["call"], **r["value"]}
    if r["value"]["verdict"] != "OK":
        return "X4 " + r["value"]["verdict"]
    inner = {}
    reason = outside(e, q, book, inner)
    cert["x5"] = (inner.get("x5") or {}).get("value")
    if "independence" in inner:
        cert["independence"] = {
            "verdict": inner["independence"]["verdict"],
            "calls": [a["call"] for a in inner["independence"]["attempts"]],
            "threads": len(inner["independence"]["checks"]),
        }
    return reason


def one_environment(e, book):
    out, admitted = [], []
    for idx, pair in e.pairs:
        code = f"v4m-{e.env}-p{idx}"
        costs = {u["turn_id"]: x2.len_tokens(u) for d in pair for u in e.by[d]}
        text = (
            e.full(pair) + "\n\nApproximate full-turn token costs:\n" + str(costs)
            + "\n\n" + x2.EXTRACT
        )
        result = {"conv": e.env, "pair": pair, "code": code, "options": [], "accepted": None}
        out.append(result)
        try:
            call = book.ask(
                code + "/extract", "extract", native(WRITER, 16000, "high", text),
                x2.parse, n=e.weight(pair), formats=3,
            )
        except Malformed:
            result["failed"] = "extract unusable"
            continue
        extracted = {"sets": [x2.resolve(e, pair, s) for s in call["value"]]}
        result["n_sets"] = len(extracted["sets"])
        data = w2.write_input(e, extracted)
        written = {}
        if data:
            body, n = data
            body["max_tokens"] = 12000
            try:
                written = book.ask(code + "/write", "write", body, w2.parse, n=n, formats=3)["value"]
            except Malformed:
                result["failed"] = "writer unusable"
        for k, group in enumerate(extracted["sets"], 1):
            qid = f"{code}-{k}"
            if "invalid" in group:
                row = {"rejected": "extraction " + group["invalid"]}
            elif k not in written:
                row = {"rejected": "writer declined"}
            else:
                row = w2.assemble(e, group, written[k], pair, qid)
            row = {"qid": qid, "conv": e.env, **row}
            if result["accepted"] is not None:
                row = {"qid": qid, "conv": e.env, "skipped": "earlier option certified"}
            elif "rejected" not in row:
                prior = [(q["qid"], set(q["support_turns"])) for q in admitted]
                if x0_dup(row["support_turns"], prior) or any(
                    norm(q["question"]) == norm(row["question"]) for q in admitted
                ):
                    row["rejected"] = "X0 duplicate"
                else:
                    cert = {}
                    row["certification"] = cert
                    try:
                        reason = certify(e, row, book, cert)
                    except Malformed as ex:
                        reason = "DEGRADED " + str(ex).split(" ")[0].rsplit("/", 1)[-1]
                    if reason:
                        row["rejected"] = reason
                    else:
                        admitted.append(row)
                        result["accepted"] = qid
            result["options"].append(row)
    print("Env", e.env, "pairs", len(out), "certified", len(admitted), flush=True)
    return out


def fresh(book, workers):
    ids = fresh_sample()
    envs = environments(only=set(ids))
    save("M/fresh_sample.json", {"seed": M_SEED, "environments": ids, "split": "development"})

    def safe(e):
        try:
            return one_environment(e, book)
        except Halt as ex:
            print("HALT", e.env, ex, flush=True)
            return None

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(safe, envs.values()))
    done = {k: r for k, r in zip(envs, results) if r is not None}
    pairs = [p for rs in done.values() for p in rs]
    save("M/fresh_pairs.jsonl", pairs, lines=True)
    qs = [
        {**{k: v for k, v in o.items() if k != "certification"}, "track": "M", "origin": "v4"}
        for p in pairs
        for o in p["options"]
        if p["accepted"] == o["qid"]
    ]
    save("M/fresh_questions.jsonl", qs, lines=True)
    save(
        "M/fresh_status.json",
        {
            "environments_done": sorted(done),
            "environments_incomplete": sorted(set(envs) - set(done)),
            "pairs": len(pairs),
            "certified": len(qs),
            "calls_by_phase": dict(by_phase(book)),
            "charged_total": book.spent,
        },
    )
    print("Fresh M:", len(done), "of", len(envs), "environments;", len(qs), "certified;", book.spent, "charged")
    return len(done) == len(envs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("existing", "fresh"))
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    print("free GB", round(free_gb(), 1), flush=True)
    book = Book(args.execute, args.limit or 10**9)
    ok = (existing if args.action == "existing" else fresh)(book, args.workers)
    raise SystemExit(0 if ok else 1)
