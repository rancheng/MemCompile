"""Offline preflight of the new call audit against the 321 known physical A2 records."""
import json
from pathlib import Path
import sys

from baseline import HISTORICAL, PINS, stage, verify_instrument
from development import checked, fixtures, inputs
from verify_panel import check_calls, specs


def replay(root):
    verify_instrument()
    qs, corpus = inputs(root)
    expected = {q["qid"]: q for q in fixtures()["questions"]}
    path = HISTORICAL + "/A2_OneShot/calls.jsonl"
    raw = list(map(json.loads, checked(root / path, PINS["inputs"][path]).splitlines()))
    calls, records = [], {}
    for r in raw:
        q = expected[r["qid"]]
        request = dict(model=r["raw"]["model"], messages=r["messages"], **r["options"])
        request["chat_template_kwargs"] = {"enable_thinking": request.pop("enable_thinking")}
        response = r["raw"]
        usage = {key: response["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        calls.append(dict(qid=q["qid"], env=q["env"], snapshot=len(corpus[q["env"]]["corpus"]),
                          seed=r["seed"], config="replay", chosen=q["chosen"], packet=q["packet"],
                          ranked=q["order"], rendered_hash=q["rendered_hash"], request=request,
                          raw=response, usage=usage, peak_reserved=q["prompt_tokens"]+768,
                          peak_actual=usage["total_tokens"], finish=response["choices"][0]["finish_reason"]))
        records[q["qid"]] = dict(qid=q["qid"], chosen=q["chosen"], packet=q["packet_hash"],
                                  rendered=q["rendered_hash"], prompt=q["prompt_tokens"])
    meta = dict(config="replay", manifest={}, seeds=list(stage.SEEDS),
                reader=stage.s.INST.contract["reader"]["base_url"])
    sweep = dict(meta=meta, envs=[dict(warm=list(records.values()))])
    jobs = check_calls(dict(meta=meta, calls=calls), qs, corpus, sweep)
    assert sum(len(j) for j in jobs) == len({k for j in jobs for k, _ in j}) == 321
    assert len(specs(jobs)) == 42
    print("A2 preflight: 321 checked requests, 41 blind batches plus ping rendered offline")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    replay(Path(sys.argv[1]))
