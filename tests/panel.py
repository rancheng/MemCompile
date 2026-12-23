"""Generate 107 x 3 old-development responses through the installed public default."""
import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter, time
from urllib.request import urlopen

from memcompile import HTTPReader, Memory
from development import inputs, turns

READER = "http://127.0.0.1:8023/v1"
SEEDS = (101, 202, 303)


def save(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def reader_model(models):
    # vLLM generates new permission IDs and timestamps on each GET.
    model, = (r for r in models["data"] if r["id"] == "Qwen/Qwen3.5-9B")
    return {k: model[k] for k in ("id", "root", "max_model_len")}


def generate(m, q, seed, expected):
    query = q["question"]
    started = perf_counter()
    ctx = m.context(query, 3328)
    ready = perf_counter()
    assert ctx.config_hash == m.config_hash == expected
    result = m.ask(query, seed=seed)
    ended = perf_counter()
    assert result.context == ctx and result.config_hash == expected
    assert result.peak_actual == result.total_tokens <= result.peak_reserved <= 4096
    assert result.peak_reserved == ctx.input_tokens + 768
    usage, = result.usage
    assert usage.prompt_tokens == ctx.input_tokens
    assert result.trace.seed == seed and result.trace.budget_tokens == 4096
    assert result.trace.request.messages == ctx.messages
    raw = json.loads(result.trace.raw_json)
    assert result.text == raw["choices"][0]["message"]["content"]
    return dict(qid=q["qid"], env=q["conv"], seed=seed, config=result.config_hash,
                chosen=ctx.ids, ranked=result.trace.ranked, packet=ctx.text, snapshot=ctx.snapshot,
                rendered_hash=sha256(ctx.rendered.encode()).hexdigest(),
                request=result.trace.request.payload(), raw=raw, usage=asdict(usage),
                peak_reserved=result.peak_reserved, peak_actual=result.peak_actual,
                finish=result.finish_reason, context_s=ready-started, ask_s=ended-ready,
                rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, logged=time())


def panel(root, folder, expected, wheel):
    assert version("memcompile") == "0.2.0.dev0"
    questions, corpus = inputs(root)
    with urlopen(READER + "/models", timeout=20) as response:
        models = json.load(response)
    assert reader_model(models)["max_model_len"] >= 4096
    from zipfile import ZipFile
    import memcompile

    with ZipFile(wheel) as archive:
        for entry in archive.namelist():
            if entry.startswith("memcompile/"):
                path = Path(memcompile.__file__).parent / entry.split("/", 1)[1]
                assert path.read_bytes() == archive.read(entry)
    meta = dict(config=expected, wheel=sha256(wheel.read_bytes()).hexdigest(),
                reader=READER, models=models, seeds=list(SEEDS))
    calls = folder / "calls"
    calls.mkdir(exist_ok=True)
    meta_path = folder / "meta.json"
    sessions = folder / "stores"
    sessions.mkdir(exist_ok=True)
    done = 0
    for env in sorted(corpus):
        path = sessions / (env + ".sqlite")
        with Memory(path, reader=HTTPReader(READER)) as m:
            assert m.config_hash == expected and m.profile == "local-a2"
            meta.update(manifest=json.loads(m.manifest))
            if meta_path.exists():
                previous = json.loads(meta_path.read_bytes())
                assert reader_model(models) == reader_model(previous["models"])
                assert meta == dict(previous, models=models)
            else:
                assert not list(calls.glob("*.json"))
                save(meta_path, meta)
            for t in turns(corpus[env]):
                m.add(**t)
            for q in questions:
                if q["conv"] != env:
                    continue
                for seed in SEEDS:
                    filename = calls / f"{q['qid']}-{seed}.json"
                    if not filename.exists():
                        save(filename, generate(m, q, seed, expected))
                    saved = json.loads(filename.read_bytes())
                    assert (saved["config"], saved["qid"], saved["seed"]) == (expected, q["qid"], seed)
                    done += 1
                    print(done, "/321", env, q["qid"], seed, saved["finish"], saved["peak_actual"], flush=True)
    assert done == len(list(calls.glob("*.json"))) == 321


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("expected", help="chosen sweep config hash")
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    with (args.folder / ".reader.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panel(**vars(args))
