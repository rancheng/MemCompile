"""Run with the detached Stage 2 tree on PYTHONPATH, never from the wheel."""
import json
import lzma
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import run_stage2_test as run
from scripts.audit_stage2_test import account
from scripts.run_stage2_test import OUT, SEEDS, frame, prior, read, s

DEST = Path(__file__).resolve().parents[1] / "tests/fixtures"
COMPLETE = "64e3616527b569f44679bb3bf3cdd09400c4a570da4aa2731b74611c15eedc17"


def digest(text):
    return sha256(text.encode()).hexdigest()


def retrieve(q, turns, pool, scores):
    assert scores["search_hash"] == s.digest(pool)
    search = pool["search"]
    with prior.indexes(q["conv"]) as pair:
        engine = prior.TurnViews(*pair)
        views = engine.views(q["question"])
        vectors = np.array(pool["vectors"], dtype="<f4")
        assert vectors.shape == (len(views), 1024) and np.isfinite(vectors).all()
        assert engine.retrieve(views, vectors) == search
    order = run.qdiv.build(turns, search, scores["scores"]).original
    windows = {}
    maxima = []
    for name, stream in zip(("raw", "context"), scores["streams"][:2], strict=True):
        sizes = scores["scores"][name + "_windows"]
        assert sizes.keys() == set(order)
        cursor, best = 0, {}
        for tid in sorted(order):
            end = cursor + sizes[tid]
            assert cursor < end <= len(stream)
            assert all(0 <= value <= 1 for value in stream[cursor:end])
            best[tid] = max(stream[cursor:end])
            cursor = end
        assert cursor == len(stream) and best == scores["scores"][name]
        windows[name] = dict(counts=sizes, stream=stream)
        maxima.append(best)
    fused = scores["scores"]["fused"]
    for tid in order:
        low, high = sorted(m[tid] for m in maxima)
        assert fused[tid] == .75 * high + .25 * low
    return dict(search=search, vectors_f32le_hex=vectors.tobytes().hex(),
                search_hash=s.digest(search), windows=windows, windows_hash=s.digest(windows),
                fused=fused, order=order, order_hash=s.digest(order))


def replay(q, turns, order, calls, predictions, seen):
    # Store the seed-invariant packet once, after checking all three dispatches.
    charges = []
    shared = None
    for seed in SEEDS:
        recorded = calls.pop((q["qid"], seed, 0))

        def dispatch(messages, options):
            assert messages == recorded["messages"] and options == recorded["options"]
            raw = recorded["raw"]
            assert raw["id"] not in seen
            seen.add(raw["id"])
            return raw

        row = run.policy.one_shot(q["question"], turns, order, run.Ledger(4096, seed, dispatch))
        pred = predictions.pop((q["qid"], seed))
        assert pred["arm"] == "A2_OneShot" and pred["env"] == q["conv"]
        assert all(pred[k] == v for k, v in run.compact(row).items())
        checked = account(q, turns, dict(row, arm=pred["arm"], delivery=None, exposure=None), None)
        call, = row["calls"]
        rendered = frame().chat.render(messages=call["messages"], add_generation_prompt=True,
                                       enable_thinking=False)
        data = dict(chosen=row["chosen"], packet=row["packet"], packet_hash=digest(row["packet"]),
                    messages_hash=s.digest(call["messages"]), rendered_hash=digest(rendered),
                    prompt_tokens=call["prompt_tokens"])
        assert shared is None or shared == data
        shared = data
        charges.append(dict(options=call["options"], id=call["raw"]["id"],
                            request_hash=s.digest([call["messages"], call["options"]]),
                            finish_reason=call["finish_reason"], reserved=checked["reserved"],
                            completion_tokens=call["completion_tokens"], total_tokens=checked["total"]))
    return dict(**shared, calls=charges, charges_hash=s.digest(charges))


def main():
    if not __debug__:
        raise RuntimeError("Replay requires assertions")
    pins = run.lock()
    assert pins == read(OUT / "d1.json") and prior.git("rev-parse", "HEAD") == pins["d1"]
    assert s.sha(OUT / "complete.json") == COMPLETE
    files = run.artifacts()
    assert files == read(OUT / "complete.json")
    qs, corpus = prior.inputs()
    pools, matrices = prior.records("search"), prior.records("scores")
    arm = OUT / "A2_OneShot"
    calls = run.records(arm / "calls.jsonl", ("qid", "seed", "step"))
    preds = run.records(arm / "predictions.jsonl", ("qid", "seed"))
    rows, sources, seen = [], {}, set()
    for q in qs:
        i, env = q["qid"], q["conv"]
        turns = corpus[env]
        front = retrieve(q, turns, pools.pop((i,)), matrices.pop((i,)))
        result = replay(q, turns, front["order"], calls, preds, seen)
        rows.append(dict(qid=i, env=env, **front, **result))
        for tid in front["order"]:
            t = turns[tid]
            sources.setdefault(env, {})[tid] = dict(thread=t.thread, offset=t.offset,
                                                   parent=t.parent, body=t.body)
    assert not (pools or matrices or calls or preds)
    assert len(rows) == 107 and len(seen) == 321 and len(sources) == 19
    data = dict(system=frame().system, template=frame().template, sources=sources, questions=rows)
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    payload = lzma.compress(encoded)
    manifest = dict(format=1, d1=pins["d1"], instrument=pins["instrument"], complete=COMPLETE,
                    inputs={k: v for k, v in (pins["inputs"] | files).items()
                            if "stage1_v1_1/" in k or "A2_OneShot/" in k or k.endswith("/d1.json")},
                    sha256=sha256(payload).hexdigest(), json_sha256=sha256(encoded).hexdigest(),
                    edges_sha256=s.sha(DEST / "edges.json"))
    (DEST / "a2.json.xz").write_bytes(payload)
    (DEST / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(f"Replayed {len(rows)} searches and {len(seen)} calls, {len(payload)} bytes")


if __name__ == "__main__":
    main()
