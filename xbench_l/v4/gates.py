"""Gates shared by both tracks: forced guesses, source probes, stem leak, outside independence."""

from functools import partial

from ram.judge_pass import JUDGE_TASK
from scripts.build_cross_thread_bench import ASK, ASK_BLIND, final_answer
from xbench_l.v2.outside import independent
from xbench_l.v4.common import OPUS, ORACLE, SECOND, encode, native, parse_obj

STEM = """You are checking a benchmark question for STEM LEAK. Below are a QUESTION and the numbered
REQUIRED FACTS that a correct answer must supply. You see no source material and need none.
For each required fact decide whether the question text itself already states or entails it: that is,
whether a person who reads only the question (no sources, no outside knowledge) could write that answer
clause, or the specific value, name, number, reason or outcome the clause contributes, because the
question's wording gives it away. Naming the case, speaker or topic that a fact is ABOUT is not a
leak. Giving the requested content itself, a paraphrase of it, or wording from which it follows is a
leak. Judge each fact separately. Use true when in doubt.
Return only JSON, one row per fact in order:
{"facts":[{"number":1,"leaked":false},{"number":2,"leaked":true}],"note":"brief reason"}"""


def verdict(allowed, raw):
    obj = parse_obj(raw)
    v = obj["verdict"].upper()
    if v not in allowed:
        raise ValueError("unknown verdict")
    return v


def answer_text(blind, raw):
    text = raw.strip() if blind else final_answer(raw)
    if not text.strip():
        raise ValueError("empty answer")
    return text


def probe(q, book, label, material="", n=0, *, model=ORACLE, cap=2000, effort="low"):
    """One independent answer, then an individual blind binary grade by the judge model.

    Same prompts as the v2 X2/X3 probes: the answerer never grades itself.
    """
    blind = not material
    body = native(
        model,
        cap,
        effort,
        material + "QUESTION: " + q["question"] + "\n\n\n" + (ASK_BLIND if blind else ASK),
    )
    job = q["qid"] + "/" + label
    pred = book.ask(job, label, body, partial(answer_text, blind), n=n)
    text = (
        f"QUESTION: {q['question']}\nGOLD: {q['answer']}\nPREDICTION: {pred['value']}\n\n\n"
        + JUDGE_TASK
    )
    grade = book.ask(
        job + "/judge",
        "gate_judge",
        native(OPUS, 2000, "low", text),
        partial(verdict, ("YES", "NO")),
    )
    return {
        "answer": pred["value"],
        "calls": [pred["call"], grade["call"]],
        "pass": grade["value"] == "YES",
    }


def guess_screen(q, book, cert, *, skip_first=False):
    """Reject when a forced source-free answer from Opus 5 OR Haiku 5.5 is graded correct."""
    for label, model in (("guess_opus", ORACLE), ("guess_haiku", SECOND)):
        if skip_first and model == ORACLE:
            continue
        cert[label] = probe(q, book, label, model=model)
        if cert[label]["pass"]:
            return label
    return None


def parse_stem(k, raw):
    o = parse_obj(raw)
    facts = o["facts"]
    assert len(facts) == k
    for i, f in enumerate(facts, 1):
        assert f["number"] == i and type(f["leaked"]) is bool
    return {"leaked": [f["number"] for f in facts if f["leaked"]], "note": o.get("note", "")}


def stem_leak(q, claims, book):
    facts = [{"number": i, "fact": c} for i, c in enumerate(claims, 1)]
    text = (
        STEM
        + "\n\nQUESTION: "
        + q["question"]
        + "\n\nREQUIRED FACTS\n"
        + encode(facts)
    )
    r = book.ask(
        q["qid"] + "/stem",
        "stem",
        native(ORACLE, 10000, "high", text),
        partial(parse_stem, len(claims)),
    )
    return {"call": r["call"], **r["value"]}


def outside_independence(e, q, book):
    """v2 structured screen: every filler and every other core thread, each judged in isolation."""
    docs = [d for d in e.by if d not in q["pair"]]
    return independent(e, q, book, docs)
