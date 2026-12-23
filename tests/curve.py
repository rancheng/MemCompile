"""Audit fresh public context records, apply the fixed proxy rule and optionally archive them."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median

from development import fixtures, inputs, turns

GRID = (16, 32, 48, 64, 96, None)
DEVICES = ("cuda", "cpu")
MATCHED = {"CONV073", "CONVX066", "CONVX054", "CONVX060", "CONVX040", "CONVX042", "CONVX032", "CONVX026"}


def matched(env):
    return 80000 <= env["tokens"] <= 120000


def name(device, n):
    return f"{device}-{'all' if n is None else n}"


def digest(text):
    return sha256(text.encode()).hexdigest()


def load(data, device, n):
    if isinstance(data, dict):
        return data[name(device, n)]
    folder = data / name(device, n)
    meta = json.loads((folder / "meta.json").read_bytes())
    return dict(meta=meta, envs=[json.loads(f.read_bytes()) for f in sorted(folder.glob("CONV*.json"))])


def stats(values):
    assert all(isfinite(x) and x >= 0 for x in values)
    return dict(n=len(values), median=median(values), mean=mean(values),
                p95=sorted(values)[ceil(.95*len(values))-1], maximum=max(values))


def delivery(qs, corpus, rows, reference):
    assert len(rows) == len(qs) == len(reference) == 107
    assert {q["qid"] for q in qs} == {r["qid"] for r in rows} == set(reference)
    records = {r["qid"]: r for r in rows}
    by_env = {e: {t["id"]: (i, t) for i, t in enumerate(turns(history))} for e, history in corpus.items()}
    hits = complete = both = exact = total = 0
    jaccard = []
    for q in qs:
        row, old = records[q["qid"]], reference[q["qid"]]
        assert row["env"] == old["env"] == q["conv"] and old["search"]["queries"][0] == q["question"]
        lookup = by_env[row["env"]]
        ids = row["chosen"]
        assert ids and ids == sorted(set(ids), key=lambda i: (lookup[i][1]["thread"], lookup[i][0]))
        packet = "\n".join(f"[{i}] {lookup[i][1]['text']}" for i in ids)
        assert digest(packet) == row["packet"] and 0 < row["prompt"] <= 3328
        gold, got = set(q["support_turns"]), set(ids)
        delivered = gold & got
        assert len(set(q["docs"])) == 2 and {lookup[i][1]["thread"] for i in gold} == set(q["docs"])
        total += len(gold)
        hits += len(delivered)
        complete += gold <= got
        both += {lookup[i][1]["thread"] for i in delivered} == set(q["docs"])
        same = packet == old["packet"]
        assert same == (ids == old["chosen"]) == (row["rendered"] == old["rendered_hash"])
        exact += same
        past = set(old["chosen"])
        jaccard.append(len(got & past) / len(got | past))
    assert total == 406
    return dict(hits=hits, recall=100*hits/total, complete=complete, both=both, exact=exact,
                jaccard=mean(jaccard))


def audit(run, device, n, qs, corpus, reference):
    meta = run["meta"]
    assert meta["n"] == n and meta["device"] == device
    manifest = meta["manifest"]
    assert digest(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":"))) == meta["config"]
    assert manifest["device"] == device and manifest["dtype"] == dict(cpu="float32", cuda="bfloat16")[device]
    assert manifest["reranker"]["top_n"] == n and manifest["max_query_views"] == 4
    assert manifest["reader"] == "supplied:openai-chat-completions-v1"
    envs = run["envs"]
    assert len(envs) == 19 and {e["env"] for e in envs} == set(corpus)
    assert {e["env"] for e in envs if matched(e)} == MATCHED
    cold, indexed, builds = [], [], []
    for e in envs:
        c, w = e["cold"], e["warm"]
        assert e["turns"] == len(corpus[e["env"]]["corpus"]) and w[0]["phase"] == "reopen"
        assert [r["qid"] for r in w] == [q["qid"] for q in qs if q["conv"] == e["env"]]
        if "source_sha256" in e:
            assert device == "cpu" and n is not None and e["env"] != "CONVX066"
            assert len(bytes.fromhex(e["source_sha256"])) == 32
            if c is not None:
                assert e["cold_started"] >= w[-1]["completed"]
                assert len(bytes.fromhex(e["cold_sha256"])) == 32
        if c is None:
            assert "source_sha256" in e and not any(k in e for k in ("ingest_s", "open_s", "unindexed_bytes"))
        else:
            assert c["docs"] == 2*e["turns"] and c["phase"] == "cold"
            assert all(c[k] == w[0][k] for k in ("packet", "rendered", "chosen", "prompt", "qid"))
            cold.append(c)
            builds.append(e)
        for r in (w if c is None else [c, *w]):
            assert r["config"] == meta["config"] and r["env"] == e["env"]
            assert r["views"] == min(4, len(reference[r["qid"]]["search"]["queries"]))
            assert 0 < r["seconds"] and 0 < r["rss_kib"]
            assert all(isfinite(r[k]) and r[k] >= 0 for k in ("build_s", "search_s", "rerank_s"))
            assert r["build_s"] + r["search_s"] + r["rerank_s"] <= r["seconds"]
            if device == "cuda":
                assert 0 < r["allocated"] <= r["reserved"]
            else:
                assert "allocated" not in r and "reserved" not in r
        assert all(r["docs"] == 0 for r in w) and all(r["phase"] == "warm" for r in w[1:])
        indexed.extend(w)
    assert Counter(r["phase"] for r in indexed) == dict(reopen=19, warm=88)
    summary = delivery(qs, corpus, indexed, reference)
    summary.update(query_views=sum(r["views"] for r in indexed), document_views=sum(r["docs"] for r in cold))
    phases = dict(cold=cold, matched_cold=[e["cold"] for e in builds if matched(e)], indexed=indexed,
                  **{p: [r for r in indexed if r["phase"] == p] for p in ("reopen", "warm")})
    summary.update(copied=sum("source_sha256" in e for e in envs),
                   supplemental=sum("cold_sha256" in e for e in envs),
                   without_cold=[e["env"] for e in envs if e["cold"] is None],
                   distinct_stores=[e["env"] for e in envs if "cold_sha256" in e
                                    and e["cold_sha256"] != e["source_sha256"]])
    summary.update({key: stats([r["seconds"] for r in values]) for key, values in phases.items()})
    summary.update({k: stats([e[k] for e in builds]) for k in ("open_s", "ingest_s")})
    summary.update({k: stats([e[k] for e in envs]) for k in ("reopen_s", "indexed_bytes")})
    summary.update({k: max(r.get(k, 0) for r in cold+indexed) for k in ("rss_kib", "allocated", "reserved")})
    phase_keys = ("build_s", "search_s", "rerank_s", "seconds")
    summary.update({k: sum(r[k] for r in cold+indexed) for k in phase_keys})
    summary["indexed_totals"] = {k: sum(r[k] for r in indexed) for k in phase_keys}
    example, = (e for e in builds if e["env"] == "CONVX066")
    assert example["tokens"] == 103508 and example["turns"] == 923
    summary.update(ingest_total_s=sum(e["ingest_s"] for e in builds),
                   CONVX066=dict(open_s=example["open_s"], ingest_s=example["ingest_s"],
                                 build_s=example["cold"]["build_s"], cold_s=example["cold"]["seconds"],
                                 reopened_s=example["warm"][0]["seconds"],
                                 warm_s=stats([r["seconds"] for r in example["warm"][1:]])))
    return dict(n=n, device=device, config=meta["config"], **summary)


def choose(rows):
    assert tuple(r["n"] for r in rows) == GRID
    full = rows[-1]
    return next(r for r in rows if r["complete"] >= full["complete"] - 1
                and 100 * abs(r["hits"] - full["hits"]) <= 406)


def cross_device(saved, n):
    def packets(device):
        return {r["qid"]: r for env in saved[name(device, n)]["envs"] for r in env["warm"]}

    cuda, cpu = packets("cuda"), packets("cpu")
    assert cuda.keys() == cpu.keys()
    exact = 0
    for qid, a in cuda.items():
        b = cpu[qid]
        same = a["chosen"] == b["chosen"]
        assert same == (a["packet"] == b["packet"]) == (a["rendered"] == b["rendered"])
        assert not same or a["prompt"] == b["prompt"]
        exact += same
    return dict(n=n, exact=exact, questions=len(cuda))


def report(root, data, devices=DEVICES, archive=None):
    qs, corpus = inputs(root)
    reference = {q["qid"]: q for q in fixtures()["questions"]}
    old = [dict(qid=q["qid"], env=q["env"], chosen=q["chosen"], packet=q["packet_hash"],
                rendered=q["rendered_hash"], prompt=q["prompt_tokens"]) for q in reference.values()]
    result = dict(recorded=delivery(qs, corpus, old, reference))
    if data.is_file():
        data = json.loads(lzma.decompress(data.read_bytes()))
    saved, package = {}, None
    indexes, tokens = set(), set()
    for device in devices:
        rows, hashes = [], set()
        records = data
        if not isinstance(data, dict) and (data / f"{device}.json.xz").is_file():
            records = json.loads(lzma.decompress((data / f"{device}.json.xz").read_bytes()))
        for n in GRID:
            run = saved[name(device, n)] = load(records, device, n)
            if package is None:
                package = run["meta"]["package"]
            assert package == run["meta"]["package"]
            hashes.add(run["meta"]["manifest"]["index_hash"])
            tokens.add(run["meta"]["manifest"]["token_hash"])
            rows.append(audit(run, device, n, qs, corpus, reference))
        assert len(hashes) == 1
        indexes.update(hashes)
        result[device] = dict(rows=rows, chosen=choose(rows)["n"])
    assert len(indexes) == len(devices) and len(tokens) == 1
    assert len({r["meta"]["config"] for r in saved.values()}) == len(saved)
    if set(devices) == set(DEVICES):
        result["cross_device"] = [cross_device(saved, n) for n in GRID]
    common = set(MATCHED)
    for run in saved.values():
        common.difference_update(e["env"] for e in run["envs"] if e["cold"] is None)
    result["common_cold_envs"] = sorted(common)
    for device in devices:
        for row in result[device]["rows"]:
            envs = saved[name(device, row["n"])]["envs"]
            row["common_cold"] = stats([e["cold"]["seconds"] for e in envs if e["env"] in common])
    if archive:
        encoded = json.dumps(saved, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        archive.write_bytes(lzma.compress(encoded.encode()))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--devices", nargs="+", choices=DEVICES, default=DEVICES)
    parser.add_argument("--archive", type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2, allow_nan=False))
