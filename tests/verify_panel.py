"""Blind v2.1 judging and offline accounting for the one authorized development panel."""
import argparse
from collections import Counter
import fcntl
import json
import lzma
from pathlib import Path
import random
from statistics import mean, stdev
import time
from types import SimpleNamespace

from scripts.stage2_common import pack_turns_v2_1
from baseline import audit, recorded, stage, verify_instrument
from curve import GRID, digest, load, report, stats
from development import inputs, turns

LIMIT = 45


def read_panel(folder):
    if folder.is_file():
        return json.loads(lzma.decompress(folder.read_bytes()))
    return dict(meta=json.loads((folder / "meta.json").read_bytes()),
                calls=[json.loads(p.read_bytes()) for p in sorted((folder / "calls").glob("*.json"))],
                attempts=[json.loads(p.read_bytes()) for p in sorted((folder / "judge").glob("*.json"))])


def check_calls(panel, qs, corpus, curve):
    meta = panel["meta"]
    assert meta["config"] == curve["meta"]["config"] and meta["manifest"] == curve["meta"]["manifest"]
    assert meta["reader"] == stage.s.INST.contract["reader"]["base_url"]
    assert meta["seeds"] == list(stage.SEEDS)
    saved = {r["qid"]: r for env in curve["envs"] for r in env["warm"]}
    calls = {(c["qid"], c["seed"]): c for c in panel["calls"]}
    assert len(calls) == len(panel["calls"]) == 321
    assert len({c["raw"]["id"] for c in calls.values()}) == 321
    histories = {e: {t["id"]: SimpleNamespace(thread=t["thread"], offset=i, body=t["text"])
                     for i, t in enumerate(turns(c))} for e, c in corpus.items()}
    tasks, packets = [], {}
    frame = stage.frame()
    assert frame.counter.backend == "hf_tokenizers"
    for q in qs:
        i, e = q["qid"], q["conv"]
        turns_by_id = histories[e]
        for z in stage.SEEDS:
            r = calls[i, z]
            assert r["config"] == meta["config"] and r["env"] == e
            assert r["snapshot"] == len(turns_by_id)
            assert len(r["ranked"]) == len(set(r["ranked"])) <= 160
            if i not in packets:
                packets[i] = pack_turns_v2_1(q["question"], turns_by_id, r["ranked"])
            assert r["ranked"] == calls[i, stage.SEEDS[0]]["ranked"]
            packed = packets[i]
            assert packed["chosen"] == r["chosen"] == saved[i]["chosen"]
            assert packed["packet"] == r["packet"] and digest(r["packet"]) == saved[i]["packet"]
            rendered = frame.chat.render(messages=packed["messages"], add_generation_prompt=True,
                                         enable_thinking=False)
            assert digest(rendered) == r["rendered_hash"] == saved[i]["rendered"]
            assert r["request"] == dict(model="Qwen/Qwen3.5-9B", messages=packed["messages"],
                                        seed=z, temperature=.1, top_p=.95, max_tokens=768,
                                        chat_template_kwargs=dict(enable_thinking=False))
            raw = r["raw"]
            assert raw["id"] and raw["model"] == r["request"]["model"]
            choice, = raw["choices"]
            assert choice["finish_reason"] == r["finish"] in ("stop", "length")
            assert choice["message"]["role"] == "assistant" and choice["message"]["content"].strip()
            usage = r["usage"]
            assert all(type(v) is int and v == raw["usage"][k] for k, v in usage.items())
            n, m = usage["prompt_tokens"], usage["completion_tokens"]
            assert n == saved[i]["prompt"] == packed["prompt_tokens"] <= 3328
            assert 0 < m <= 768 and n + m == usage["total_tokens"] == r["peak_actual"]
            assert n + 768 == r["peak_reserved"] <= 4096
            item = stage.c.item(q, {"prediction": choice["message"]["content"]})
            tasks.append(((i, z), item))
    # Exactly the original ordering for a single arm. Preserve identical predictions.
    random.Random(stage.JUDGE["shuffle_seed"]).shuffle(tasks)
    jobs = [tasks[i:i+8] for i in range(0, len(tasks), 8)]
    assert len(jobs) == 41 and len(jobs[-1]) == 1
    return jobs


def specs(jobs):
    return [stage.blind([stage.PING]), *(stage.blind([item for _, item in batch]) for batch in jobs)]


def accepted(spec, attempts):
    values = None
    for index, row in enumerate(attempts, 1):
        assert values is None and row["attempt"] == index
        assert all(row[key] == value for key, value in spec.items())
        values = stage.parse(row.get("raw"), len(spec["keys"]))
    return values


def dispatch(folder, jobs):
    """At most 45 physical requests, including ping and all retries, across resumes."""
    verify_instrument()
    all_specs = specs(jobs)
    assert len(all_specs) == 42
    path = folder / "judge"
    path.mkdir(exist_ok=True)
    client = stage.c.OpenAICompatProvider(stage.JUDGE["base_url"], stage.JUDGE["model"],
                                         timeout=600, max_retries=1)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = [json.loads(p.read_bytes()) for p in sorted(path.glob("*.json"))]
        assert all(0 <= r["job"] < len(all_specs) for r in history)
        for j, spec in enumerate(all_specs):
            attempts = [r for r in history if r["job"] == j]
            values = accepted(spec, attempts)
            while values is None:
                if len(history) + len(all_specs) - j > LIMIT:
                    raise RuntimeError("Cannot complete this panel within the 45-attempt budget")
                if attempts:
                    time.sleep(2 ** (len(attempts)-1))
                row = dict(**spec, job=j, attempt=len(attempts)+1, started=time.time())
                file = path / f"{len(history):03}.json"
                # Reserve before sending, even if the process is interrupted.
                with file.open("x") as stream:
                    json.dump(row, stream, ensure_ascii=False, allow_nan=False)
                try:
                    raw = client.chat(spec["messages"], temperature=0, max_tokens=128).raw
                    error = None
                except Exception as exc:
                    raw, error = None, repr(exc)
                row.update(raw=raw, error=error, logged=time.time())
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                tmp.replace(file)
                history.append(row)
                attempts.append(row)
                values = accepted(spec, attempts)
                print("Judge", j, "/41", "attempts", len(history),
                      "valid" if values is not None else "rejected", flush=True)
                if error is not None:
                    # Keep a gateway outage from consuming all remaining retries.
                    # Resume against this same journal once the transport recovers.
                    raise RuntimeError(f"Judge transport failed at job {j}, see {file}")
            if j == 0:
                assert values == [1]


def verdicts(jobs, history):
    assert 42 <= len(history) <= LIMIT
    assert [r["job"] for r in history] == sorted(r["job"] for r in history)
    assert set(r["job"] for r in history) == set(range(42))
    grades = {}
    for j, spec in enumerate(specs(jobs)):
        values = accepted(spec, [r for r in history if r["job"] == j])
        assert values is not None
        if j == 0:
            assert values == [1]
        else:
            for (key, _), value in zip(jobs[j-1], values, strict=True):
                assert key not in grades
                grades[key] = value
    assert len(grades) == 321
    return grades


def compare(qs, scores, base, n):
    assert scores.keys() == base.keys() and len(scores) == 321 and sum(base.values()) == 196
    groups = {}
    for name, values in (("memcompile", scores), ("recorded", base)):
        groups[name] = [dict(env=q["conv"], qid=q["qid"], seed=z, correct=values[q["qid"], z])
                        for q in qs for z in stage.SEEDS]
    draws, counts = audit.bootstrap(groups)
    bounds = audit.interval(draws["memcompile"] - draws["recorded"], counts)
    delta = 100 * (sum(scores.values()) - sum(base.values())) / len(scores)
    drop = delta < -2 and bounds["lb95_pp"] < -5
    pos = GRID.index(n)
    default = GRID[pos+1] if drop and pos+1 < len(GRID) else n
    by_seed = [sum(v for (_, z), v in scores.items() if z == seed) for seed in stage.SEEDS]
    return dict(tested=n, default=default, loss_trigger=drop, delta_pp=delta, **bounds,
                correct=sum(scores.values()), recorded=sum(base.values()), by_seed=by_seed,
                sd_pp=100 * stdev(by_seed)/107, accuracy_pct=100*mean(scores.values()),
                gained=sum(scores[k] > v for k, v in base.items()), lost=sum(scores[k] < v for k, v in base.items()))


def timing(calls):
    return dict(context_s=stats([r["context_s"] for r in calls]), ask_s=stats([r["ask_s"] for r in calls]),
                pair_s=stats([r["context_s"] + r["ask_s"] for r in calls]))


def main(root, folder, sweep, archive, execute):
    qs, corpus = inputs(root)
    base = recorded(root, qs)
    selected = report(root, sweep, devices=["cuda"])["cuda"]["chosen"]
    data = json.loads(lzma.decompress(sweep.read_bytes())) if sweep.is_file() else sweep
    panel = read_panel(folder)
    jobs = check_calls(panel, qs, corpus, load(data, "cuda", selected))
    print("Verified 321 public requests and 196/321 recorded A2", flush=True)
    if execute:
        assert folder.is_dir()
        dispatch(folder, jobs)
        after = read_panel(folder)
        assert after["calls"] == panel["calls"] and after["meta"] == panel["meta"]
        panel = after
    scores = verdicts(jobs, panel["attempts"])
    summary = compare(qs, scores, base, selected)
    calls = panel["calls"]
    unique = [r for r in calls if r["seed"] == stage.SEEDS[0]]
    matched = [r for r in calls if r["env"] == "CONVX066"]
    assert len(unique) == 107 and len(matched) == 12
    summary.update(total=sum(r["peak_actual"] for r in calls), finishes=Counter(r["finish"] for r in calls),
                   attempts=len(panel["attempts"]), config=panel["meta"]["config"])
    summary.update({k: stats([r[k] for r in calls]) for k in ("peak_actual", "peak_reserved")})
    summary.update({k: sum(r["usage"][k] for r in calls) for k in ("prompt_tokens", "completion_tokens")})
    summary.update(rss_kib=max(r["rss_kib"] for r in calls), **timing(calls), CONVX066=timing(matched),
                   candidates=sum(len(r["ranked"]) for r in unique),
                   reranked=sum(len(r["ranked"][:selected]) for r in unique),
                   admitted=sum(len(r["chosen"]) for r in unique),
                   backfilled=sum(len(set(r["chosen"]) - set(r["ranked"][:selected])) for r in unique))
    if archive:
        encoded = json.dumps(panel, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        archive.write_bytes(lzma.compress(encoded.encode()))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--execute", action="store_true", help="send the authorized blind batches to Opus")
    main(**vars(parser.parse_args()))
