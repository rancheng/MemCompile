"""Fresh N curve. Run CPU all first to supply indexes beyond CONVX066.

Only document indexes can be shared. No saved query, rank, gold or packet
enters inference. Use --complete-cold to collect more independent builds.
"""
import argparse
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import platform
from resource import getrusage, RUSAGE_SELF
from shutil import copyfile
from time import perf_counter, time

import memcompile
from memcompile import HTTPReader, Memory
from curve import GRID
from development import inputs, turns

READER = "http://127.0.0.1:8023/v1"


def label(n):
    return "all" if n is None else str(n)


def package_hashes():
    return {f.name: sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path(memcompile.__file__).parent.iterdir()) if f.is_file()}


def digest(text):
    return sha256(text.encode()).hexdigest()


def hardware(device):
    import torch
    return dict(python=platform.python_version(), torch=torch.__version__,
                processor=platform.processor(), affinity=sorted(os.sched_getaffinity(0)),
                threads=torch.get_num_threads(), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None)


def peak(device):
    values = dict(rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    if device == "cuda":
        import torch
        values.update(allocated=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.max_memory_reserved())
    return values


class Capture(logging.Handler):
    """Record actual model work outside the production path."""
    def __init__(self):
        super().__init__()
        self.clear()

    def clear(self):
        self.docs = 0
        self.views = 0
        self.phases = []

    def emit(self, rec):
        if rec.msg.startswith("Derived feature prefix"):
            limit, lengths = rec.args
            if limit == 256:
                self.views += len(lengths)
            elif limit == 384:
                self.docs += len(lengths)
        if rec.msg.startswith("build="):
            self.phases.append(rec.args)


def timed(m, q, phase, capture, count):
    capture.clear()
    started = perf_counter()
    ctx = m.context(q["question"], 3328)
    seconds = perf_counter() - started
    assert m.config_hash == ctx.config_hash and ctx.input_tokens <= 3328
    assert capture.docs == (count*2 if phase == "cold" else 0)
    assert 1 <= capture.views <= 4 and len(capture.phases) == 1
    build, search, rerank = capture.phases[0]
    return ctx, dict(qid=q["qid"], env=q["conv"], phase=phase, config=ctx.config_hash,
                     docs=capture.docs, views=capture.views, seconds=seconds,
                     build_s=build, search_s=search, rerank_s=rerank, completed=time(),
                     packet=digest(ctx.text), rendered=digest(ctx.rendered),
                     chosen=ctx.ids, prompt=ctx.input_tokens, **peak(m.device))


def record_profile(m, meta, meta_path):
    assert m.profile == "local-a2" and m.device == meta["device"]
    meta.update(config=m.config_hash, manifest=json.loads(m.manifest))
    if meta_path.exists():
        assert meta == json.loads(meta_path.read_bytes())
    else:
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def copy_index(folder, path, meta):
    src = folder / "cpu-all"
    baseline = json.loads((src / "meta.json").read_bytes())
    assert baseline["device"] == meta["device"] == "cpu" and baseline["n"] is None
    assert all(baseline[k] == meta[k] for k in ("package", "hardware"))
    assert all(baseline["manifest"][k] == meta["manifest"][k] for k in ("index_hash", "token_hash"))
    assert (src / path.with_suffix(".json").name).is_file()
    original = src / path.name
    checksum = sha256(original.read_bytes()).hexdigest()
    copyfile(original, path)
    assert sha256(path.read_bytes()).hexdigest() == checksum
    return checksum


def run(root, folder, device, top_n, complete_cold=()):
    from tokenizers import Tokenizer
    from memcompile.store import xdg

    dest = folder / (device + "-" + label(top_n))
    dest.mkdir(exist_ok=True, parents=True)
    questions, corpus = inputs(root)
    meta = dict(device=device, n=top_n, package=package_hashes(), hardware=hardware(device))
    meta_path = dest / "meta.json"
    capture = Capture()
    log = logging.getLogger("memcompile")
    log.setLevel(logging.INFO)
    log.addHandler(capture)
    tok = Tokenizer.from_file(str(xdg("CACHE", ".cache") / "local-v1/reader/tokenizer.json"))
    options = dict(reader=HTTPReader(READER), device=device, rerank_top_n=top_n)
    shortlist = device == "cpu" and top_n is not None
    if complete_cold:
        assert shortlist and set(complete_cold) <= corpus.keys()
    order = sorted(corpus, key=lambda e: (e != "CONVX066", len(corpus[e]["corpus"])))
    for env in complete_cold or order:
        history = list(turns(corpus[env]))
        qs = [q for q in questions if q["conv"] == env]
        count = len(history)
        path, result = dest / f"{env}.sqlite", dest / f"{env}.json"
        if result.exists():
            previous = json.loads(meta_path.read_bytes())
            assert all(previous[k] == v for k, v in meta.items())
            meta = previous
            info = json.loads(result.read_bytes())
            assert info["env"] == env
            if not complete_cold or info["cold"] is not None:
                continue
            assert sha256(path.read_bytes()).hexdigest() == info["source_sha256"]
            path = dest / "additional" / path.name
            path.parent.mkdir(exist_ok=True)
            info["cold_started"] = time()
        else:
            assert not complete_cold
            info = dict(env=env, turns=count, started=time(),
                        tokens=sum(len(tok.encode(t["text"], add_special_tokens=False).ids) for t in history))
        if path.exists():
            raise FileExistsError(f"Partial experiment requires archiving before restart: {path}")
        print(device, label(top_n), env, "starting", info["tokens"], "tokens", flush=True)
        first = None
        if shortlist and env != "CONVX066" and not complete_cold:
            # CONVX066 always starts the process with an independent cold build.
            info.update(cold=None, source_sha256=copy_index(folder, path, meta),
                        indexed_bytes=path.stat().st_size)
            print("reopen from closed cpu-all index", flush=True)
        else:
            started = perf_counter()
            with Memory(path, **options) as m:
                opened = perf_counter()
                record_profile(m, meta, meta_path)
                for turn in history:
                    m.add(**turn)
                ingested = perf_counter()
                info.update(open_s=opened-started, ingest_s=ingested-opened, unindexed_bytes=path.stat().st_size)
                first, cold = timed(m, qs[0], "cold", capture, count)
                info.update(cold=cold, indexed_bytes=path.stat().st_size)
                print("cold", round(cold["seconds"], 3), "build", round(cold["build_s"], 3), flush=True)
        before = sha256(path.read_bytes()).hexdigest()
        if complete_cold:
            info["cold_sha256"] = before
            saved = info["warm"][0]
            assert list(first.ids) == saved["chosen"]
            assert all(cold[k] == saved[k] for k in ("prompt", "qid", "packet", "rendered", "config"))
        else:
            started = perf_counter()
            with Memory(path, **options) as m:
                info.update(reopen_s=perf_counter()-started, warm=[])
                assert m.config_hash == meta["config"]
                for i, q in enumerate(qs):
                    ctx, warm = timed(m, q, "reopen" if not i else "warm", capture, count)
                    assert i or first is None or ctx == first
                    info["warm"].append(warm)
                    print(device, label(top_n), env, q["qid"], warm["phase"], round(warm["seconds"], 3), flush=True)
            assert before == sha256(path.read_bytes()).hexdigest()
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(result)
    assert len(list(dest.glob("CONV*.json"))) == 19
    print(device, label(top_n), "done", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("device", choices=("cuda", "cpu"))
    parser.add_argument("n", choices=list(map(label, GRID)))
    parser.add_argument("--complete-cold", nargs="+", default=(), metavar="ENV")
    args = parser.parse_args()
    run(args.root, args.folder, args.device, None if args.n == "all" else int(args.n), args.complete_cold)
