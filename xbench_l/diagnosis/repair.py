"""Offline cost of restoring context. No candidate, verdict or model in these calculations."""

from xbench_l.diagnosis.common import DEV, OUT, SYSTEM, encode, keyed, rows, save, sha
from xbench_l.diagnosis.features import INPUT_LIMIT, prompt_length, turn_record
from xbench_l.diagnosis.stats import describe, group


def lookup(features):
    """Specific missing sources traced by hand after the initial packet and error reviews."""
    by_index = {r["packet_index"]: r for r in features}
    found = {}
    for line in (OUT / "repair_map.tsv").read_text().splitlines():
        index, status, hints, note = line.split("\t")
        r = by_index[int(index)]
        k = r["qid"]
        assert "a" in r["flags"] and k not in found
        ids = set(r["ids"])
        docs = {s.split(":")[0] for s in ids}
        targets = []
        assert status in ("absent", "reframe", "trace") and (status == "absent") == (
            hints == "-"
        )
        for hint in hints.split(",") if hints != "-" else ():
            suffix, local = hint.split(":")
            (doc,) = (s for s in docs if s.endswith("-" + suffix))
            turn_id = doc + ":" + local
            assert turn_id not in ids and turn_id not in targets
            targets.append(turn_id)
        found[k] = {"status": status, "target": targets, "note": note}
    assert found.keys() == {r["qid"] for r in features if "a" in r["flags"]}
    return found


def messages(q, texts, ids):
    evidence = "\n".join(f"[{t}] {v}" for t, v in texts.items() if t in ids)
    content = f"Question: {q}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def augment():
    qs = keyed(DEV / "questions.jsonl")
    features = list(rows(OUT / "dev_features.jsonl"))
    named = lookup(features)
    groups = group(features, "env")
    records = []
    for e in rows(DEV / "corpus.jsonl"):
        host = e["env_id"]
        if host not in groups:
            continue
        used = {s.split(":")[0] for r in groups[host] for s in r["ids"]}
        ts = [t for t in e["corpus"] if t["turn_id"].split(":")[0] in used]
        texts = {t["turn_id"]: t["text"] for t in ts}
        parents = {t["turn_id"]: turn_record(t, False)["parent"] for t in ts}
        for r in groups[host]:
            k = r["qid"]
            ids = set(r["ids"])
            details = named.get(k, {})
            tags = set(details.get("target", []))
            root_ids = {d + ":t1" for d in qs[k]["docs"]}
            direct = {parents[i] for i in ids if parents[i]}
            closure = set(ids)
            current = direct - closure
            while current:
                closure.update(current)
                current = {parents[i] for i in current if parents[i]} - closure
            assert root_ids <= closure
            variants = {}
            for key, extra in (
                ("original", set()),
                ("roots", root_ids),
                ("direct", direct),
                ("ancestors", closure),
                ("targeted", tags),
            ):
                full = ids | extra
                assert full <= texts.keys()
                msg = messages(qs[k]["question"], texts, full)
                size = prompt_length(msg)
                variants[key] = {
                    "add": [i for i in texts if i in extra - ids],
                    "covers_all": tags <= full if tags else None,
                    "prompt": size,
                    "fits": size <= INPUT_LIMIT,
                    "messages_sha256": sha(encode(msg)),
                }
            assert variants["original"]["prompt"] == r["prompt"]
            records.append(
                {
                    "qid": k,
                    "family": r["family"],
                    "env": host,
                    "packet_index": r["packet_index"],
                    "flags": r["flags"],
                    "trace": details or None,
                    "versions": variants,
                }
            )
    assert len(records) == len(qs)
    save("repair.jsonl", sorted(records, key=lambda x: x["packet_index"]), jsonl=True)

    def compare(sample):
        results = {}
        for key in records[0]["versions"]:
            vs = [item["versions"][key] for item in sample]
            have = [v for v in vs if v["covers_all"] is not None]
            covered = [v for v in have if v["covers_all"]]
            trace = [
                v
                for v, s in zip(vs, sample, strict=True)
                if (s["trace"] or {}).get("status") == "trace"
            ]
            results[key] = {
                "n": len(vs),
                "fits": sum(v["fits"] for v in vs),
                "targetable": len(have),
                "include_targets": len(covered),
                "include_fit": sum(v["fits"] for v in covered),
                "trace_only": len(trace),
                "trace_only_fit": sum(v["fits"] and v["covers_all"] for v in trace),
                "extra_turns": describe(len(v["add"]) for v in vs),
                "prompt": describe(v["prompt"] for v in vs),
            }
        return results

    result = {
        "all": compare(records),
        "a": compare([r for r in records if r["trace"]]),
        "trace": compare(
            [r for r in records if (r["trace"] or {}).get("status") == "trace"]
        ),
    }
    for name, sub in group(records, "family").items():
        result[name] = compare(sub)
    save("repair.json", result)
    return result


if __name__ == "__main__":
    for key, v in augment()["all"].items():
        print(key, v["fits"], "fit,", v["include_fit"], "include gap targets and fit")
