"""Portable checks on the frozen expectations, independent of model libraries."""
import hashlib
import json
import lzma
import unittest
from pathlib import Path

ROOT = Path(__file__).parent / "fixtures"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def order(fused, votes):
    def key(i):
        return -(fused[i] ** .5 + .12 * votes[0][i] + .08 * max(v[i] for v in votes)), i
    return sorted(fused, key=key)


def reconcile(prompt_tokens, completion_tokens, total_tokens):
    if not (0 < prompt_tokens <= 3328 and 0 < completion_tokens <= 768
            and total_tokens == prompt_tokens + completion_tokens):
        raise ValueError("inconsistent usage")


class Replay(unittest.TestCase):
    def test_integrity(self):
        manifest = json.loads((ROOT / "manifest.json").read_bytes())
        self.assertEqual(sha((ROOT / "edges.json").read_bytes()), manifest["edges_sha256"])
        archive_path = ROOT / "a2.json.xz"
        if not archive_path.exists():
            self.skipTest("Private development fixture a2.json.xz is excluded from public redistribution")
        archive = archive_path.read_bytes()
        self.assertEqual(sha(archive), manifest["sha256"])
        raw = lzma.decompress(archive)
        self.assertEqual(sha(raw), manifest["json_sha256"])
        data = json.loads(raw)
        questions = data["questions"]
        self.assertEqual(len(data["sources"]), 19)
        self.assertEqual(len(questions), 107)
        self.assertEqual(len({q["qid"] for q in questions}), 107)
        ids, total = set(), 0
        for q in questions:
            search, windows = q["search"], q["windows"]
            self.assertEqual(digest(search), q["search_hash"])
            self.assertEqual(len(bytes.fromhex(q["vectors_f32le_hex"])), 4096 * len(search["queries"]))
            self.assertEqual(digest(windows), q["windows_hash"])
            maxima = {i: [] for i in search["candidates"]}
            for channel in ("raw", "context"):
                scores, cursor = windows[channel], 0
                for i in sorted(maxima):
                    end = cursor + scores["counts"][i]
                    maxima[i].append(max(scores["stream"][cursor:end]))
                    cursor = end
                self.assertEqual(cursor, len(scores["stream"]))
            fused = {i: .75 * max(pair) + .25 * min(pair) for i, pair in maxima.items()}
            self.assertEqual(fused, q["fused"])
            self.assertEqual(order(fused, search["votes"]), q["order"])
            self.assertEqual(digest(q["order"]), q["order_hash"])
            turns = data["sources"][q["env"]]
            chosen = q["chosen"]
            self.assertTrue(set(chosen) <= fused.keys() <= turns.keys())
            self.assertEqual(chosen, sorted(set(chosen), key=lambda i: (
                turns[i]["thread"], turns[i]["offset"], i)))
            packet = "\n".join(f"[{i}] {turns[i]['body']}" for i in chosen)
            self.assertEqual(packet, q["packet"])
            self.assertEqual(sha(packet.encode()), q["packet_hash"])
            user = data["template"].format(question=search["queries"][0], packet=packet)
            messages = [dict(role="system", content=data["system"]), dict(role="user", content=user)]
            self.assertEqual(digest(messages), q["messages_hash"])
            self.assertEqual(digest(q["calls"]), q["charges_hash"])
            for seed, call in zip((101, 202, 303), q["calls"], strict=True):
                opts = dict(seed=seed, max_tokens=768, top_p=.95, temperature=.1, enable_thinking=False)
                self.assertEqual(opts, call["options"])
                self.assertEqual(digest([messages, opts]), call["request_hash"])
                self.assertEqual(q["prompt_tokens"] + 768, call["reserved"])
                reconcile(q["prompt_tokens"], call["completion_tokens"], call["total_tokens"])
                ids.add(call["id"])
                total += call["total_tokens"]
        self.assertEqual(len(ids), 321)
        self.assertEqual(total, 1121975)

    def test_edges(self):
        edges = json.loads((ROOT / "edges.json").read_bytes())
        tie = edges["tie"]
        self.assertEqual(order(tie["fused"], tie["votes"]), tie["order"])
        with self.assertRaises(ValueError):
            reconcile(**edges["corrupt_usage"])
