"""Offline comparison to the archived v2.1 ExactOracle. No new reader calls."""

import json
from collections import Counter
from pathlib import Path

from memos_infinite.eval_instrument import (
    compute_instrument_id,
    make_judge_cache_key,
    verified,
)
from xbench_l.diagnosis.common import (
    CONTRACT,
    HN,
    HN_DIR,
    INST,
    OPUS,
    SEEDS,
    SYSTEM,
    keyed,
    rows,
)


def legacy_inputs():
    ds = CONTRACT["dataset"]
    assert Path(ds["path"]) == HN
    qs = keyed(verified(HN, ds["sha256"]))
    hosts = {q["conv"] for q in qs.values()}
    corpus = CONTRACT["corpus"]
    source = verified(Path(corpus["path"]), corpus["sha256"])
    envs = {e["env_id"]: e for e in rows(source) if e["env_id"] in hosts}
    assert len(qs) == ds["n"] == 107 and len(envs) == ds["environments"] == 19
    assert (
        len({i for q in qs.values() for i in q["support_turns"]})
        == ds["unique_support_turns"]
    )
    return qs, envs


def legacy_messages(qs, envs):
    ts = {k: {t["turn_id"]: t["text"] for t in e["corpus"]} for k, e in envs.items()}
    messages = {}
    for k, q in qs.items():
        # Unlike the new build, ExactOracle used the proposer list order.
        ids = q["support_turns"]
        assert len(ids) == len(set(ids)) and {i.split(":")[0] for i in ids} == set(
            q["docs"]
        )
        evidence = "\n".join(f"[{i}] {ts[q['conv']][i]}" for i in ids)
        prompt = f"Question: {q['question']}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
        messages[k] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
    return messages


def legacy_answers(qs, messages):
    audit = json.loads((INST / "results/stage2_audit.json").read_text())
    instrument = compute_instrument_id(CONTRACT)
    assert instrument == audit["instrument"]

    def records(name, field="qid"):
        path = HN_DIR / name
        return keyed(verified(path, audit["inputs"][str(path)]), field)

    judge = records("opus.jsonl", "key")
    result = {k: [] for k in qs}
    arm = "V2_ExactOracle_768"
    rubric_hash = CONTRACT["judge"]["rubric_sha256"]
    for seed in SEEDS:
        data = records(f"{arm}_{seed}.jsonl")
        assert data.keys() == qs.keys()
        for k, r in data.items():
            q = qs[k]
            assert (r["instrument_id"], r["arm"], r["seed"]) == (instrument, arm, seed)
            assert (r["question"], r["gold"], r["env"]) == (
                q["question"],
                q["answer"],
                q["conv"],
            )
            assert (r["temperature"], r["top_p"]) == (0.1, 0.95)
            assert r["turn_ids"] == q["support_turns"] and r["all_gold_turns_verbatim"]
            (call,) = r["calls"]
            assert call["messages"] == messages[k] and call["max_tokens"] == 768
            assert (
                call["prediction"] == r["pred"]
                and call["finish_reason"] == r["finish_reason"]
            )
            assert call["prompt_tokens"] == r["prompt_tokens"]
            assert call["completion_tokens"] == r["completion_tokens"]
            key = make_judge_cache_key(
                OPUS, rubric_hash, r["question"], r["gold"], r["pred"]
            )
            row = judge[key]
            assert row["judge_id"] == OPUS and row["rubric_hash"] == rubric_hash
            assert row["finish_reason"] == "stop" and row["verdict"] == r[
                "verdict"
            ] in (0, 1)
            result[k].append(
                {
                    "seed": seed,
                    "text": r["pred"],
                    "grade": r["verdict"],
                    "finish": r["finish_reason"],
                    "prompt_tokens": r["prompt_tokens"],
                    "output_tokens": r["completion_tokens"],
                    "judge_cache_key": key,
                }
            )
    assert sum(a["grade"] for aa in result.values() for a in aa) == 272
    return result


if __name__ == "__main__":
    qs, envs = legacy_inputs()
    ans = legacy_answers(qs, legacy_messages(qs, envs))
    print(
        len(qs),
        "old questions,",
        len(envs),
        "hosts,",
        Counter((a["grade"], a["finish"]) for v in ans.values() for a in v),
    )
