"""Offline inspection views and parsers for the three stages of direct review."""

import argparse
import random
import re
from collections import Counter

from xbench_l.diagnosis.common import DEV, HN, OUT, dev_data, keyed, save


def shuffled_ids():
    ids = sorted(keyed(DEV / "questions.jsonl").keys() | keyed(HN).keys())
    assert len(ids) == 324
    random.Random(20261215).shuffle(ids)
    return ids


def annotations(name, ids):
    path = OUT / name
    if path.exists():
        for i, line in enumerate(path.read_text().splitlines(), 1):
            index, record = line.split(maxsplit=1)
            assert int(index) == i, (i, line)
            yield ids[i - 1], record.strip()


def facts(final=False):
    ids = shuffled_ids()
    result = fact_records(ids, "facts.tsv")
    if final:
        assert list(result) == ids
        save("facts.jsonl", result.values(), jsonl=True)
    return result


def fact_records(ids, name):
    result = {}
    for i, (k, entry) in enumerate(annotations(name, ids), 1):
        required, _, extra = entry.partition("//")
        assert "//" not in extra
        core = [f.strip() for f in required.split("|")]
        details = [f.strip() for f in extra.split("|")] if extra else []
        assert len(core) >= 1 and all(core + details)
        result[k] = {
            "qid": k,
            "sheet": i,
            "core": core,
            "detail": details,
            "n_core": len(core),
            "n_facts": len(core) + len(details),
        }
    return result


def dev_ids():
    keys = keyed(DEV / "questions.jsonl")
    return [k for k in shuffled_ids() if k in keys]


def old_ids():
    keys = keyed(HN)
    return [k for k in shuffled_ids() if k in keys]


def packets(old=False, complete=True):
    ids = old_ids() if old else dev_ids()
    source = "legacy_packets.tsv" if old else "packets.tsv"
    return packet_records(ids, source, complete)


def packet_records(ids, source, complete=True):
    records = {}
    for i, (k, entry) in enumerate(annotations(source, ids), 1):
        flags, note = entry.split(maxsplit=1)
        assert flags == "-" or set(flags) <= set("abfmuq")
        records[k] = {
            "qid": k,
            "packet_index": i,
            "flags": flags,
            "evidence_note": note,
            "material": bool(set("abf") & set(flags)),
        }
    if complete:
        assert list(records) == ids
    return records


def rejection_ids(answers, strong):
    ids = [
        k
        for k in dev_ids()
        if not strong[k]["grade"] or not all(x["grade"] for x in answers[k])
    ]
    assert len(ids) == 88
    return ids


def summarize(code):
    failed = [v for v in code[:3] if v != "-"]
    primary = Counter(failed).most_common(1)[0][0] if failed else None
    majority = primary if len(failed) >= 2 else None
    other = None if code[3] == "-" else code[3]
    return {
        "majority": majority,
        "strong": other,
        "union": majority or other,
        "any_9b": primary,
        "tie": len(failed) > 1 and len(failed) == len(set(failed)),
    }


def reviews(answers, strong, final=False):
    ids = rejection_ids(answers, strong)
    result = {}
    for i, (k, entry) in enumerate(annotations("review.tsv", ids), 1):
        code, note = entry.split(maxsplit=1)
        pat = "".join("-" if a["grade"] else "[a-g]" for a in [*answers[k], strong[k]])
        assert re.fullmatch(pat, code), (i, k, pat, code)
        result[k] = dict(
            qid=k, review_index=i, code=code, reason=note, **summarize(code)
        )
    if final:
        assert list(result) == ids
        assert sum(bool(x["union"]) for x in result.values()) == 69
        save("reviews.jsonl", result.values(), jsonl=True)
    return result


def old_rejection_ids(answers):
    return [k for k in old_ids() if not all(x["grade"] for x in answers[k])]


def legacy_reviews(answers, final=False):
    """Additional historical baseline for attributing the gap, after the packet screen."""
    ids = old_rejection_ids(answers)
    result = {}
    for i, (k, entry) in enumerate(annotations("legacy_review.tsv", ids), 1):
        code, note = entry.split(maxsplit=1)
        pat = "".join("-" if a["grade"] else "[a-g]" for a in answers[k])
        assert re.fullmatch(pat, code), (i, k, pat, code)
        result[k] = dict(
            qid=k, review_index=i, code=code, reason=note, **summarize(code + "-")
        )
    if final:
        assert list(result) == ids and len(ids) == 21
        assert sum(bool(x["majority"]) for x in result.values()) == 16
        save("legacy_reviews.jsonl", result.values(), jsonl=True)
    return result


def prompt_sheet(mode, start, end, single=None):
    if mode == "facts":
        qs = keyed(DEV / "questions.jsonl") | keyed(HN)
        ids = shuffled_ids()
    elif mode in ("legacy", "oldcases"):
        from xbench_l.diagnosis.historical import (
            legacy_answers,
            legacy_inputs,
            legacy_messages,
        )

        qs, envs = legacy_inputs()
        messages = legacy_messages(qs, envs)
        ids = old_ids()
        if mode == "oldcases":
            answers = legacy_answers(qs, messages)
            ids = old_rejection_ids(answers)
            screened = packets(old=True)
    else:
        qs, messages, answers = dev_data(audit=False)
        ids = dev_ids()
        if mode == "cases":
            strong = keyed(OUT / "strong_grades.jsonl")
            ids = rejection_ids(answers, strong)
            screened = packets()
    for i, k in enumerate(ids, 1):
        if (single and k != single) or (not single and not start <= i <= end):
            continue
        q = qs[k]
        print(f"\n{i}", "" if mode == "facts" else f"{k} {q['kind']}", q["question"])
        print("R", q["answer"])
        if mode != "facts":
            print(
                messages[k][1]["content"]
                .split("\n\nVerified Evidence:\n", 1)[1]
                .rsplit("\n\nAnswer concisely:", 1)[0]
            )
        if mode in ("cases", "oldcases"):
            p = screened[k]
            print("Packet note", p["packet_index"], p["flags"], p["evidence_note"])
            for a in answers[k]:
                print(f"{a['seed']} ({a['grade']})", a["text"])
            if mode == "cases":
                print(f"Strong ({strong[k]['grade']})", strong[k]["answer"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode", choices=["facts", "evidence", "legacy", "cases", "oldcases", "progress"]
    )
    ap.add_argument("start", type=int, nargs="?", default=1)
    ap.add_argument("end", type=int, nargs="?", default=4)
    ap.add_argument("--qid")
    args = ap.parse_args()
    if args.mode == "progress":
        _, _, aa = dev_data(audit=False)
        direct = reviews(aa, keyed(OUT / "strong_grades.jsonl"))
        print(
            "Coded",
            len(facts()),
            "of 324 references and",
            len(direct),
            "of 88 rejection sets",
        )
    else:
        prompt_sheet(args.mode, args.start, args.end, args.qid)
