"""Read the fixed development inputs without importing the v1 runners (side effects)."""

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from xbench_l.diagnosis.common import (
    CONTRACT,
    OPUS,
    SEEDS,
    STRONG,
    SYSTEM,
    encode,
    rows,
)
from xbench_l.v2.sample import DEV, OUT, locked, sha

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
os.umask(0o077)
CODE = Path("xbench_l/v2")
WRITER = "claude-sonnet-5"
ORACLE = "claude-opus-5"
READER = CONTRACT["reader"]["model"]
assert len({ORACLE, WRITER, STRONG, OPUS, READER}) == 5
TOKENIZER = Path.home() / "models/Qwen3.5-9B/tokenizer.json"
TEMPLATE = TOKENIZER.with_name("chat_template.jinja")
assert (
    sha(TOKENIZER) == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
)
assert sha(TEMPLATE) == CONTRACT["reader"]["chat_template_sha256"]
assert (
    sha(DEV / "corpus.jsonl")
    == "b256a3cc910e5f8cc93d6676509e6f82d0f221bfb41787246cca0919ef955f8e"
)
TOK = Tokenizer.from_file(str(TOKENIZER))
CHAT = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
    TEMPLATE.read_text()
)
FLOOR = "Give your single best complete answer to the question. You have no source material. Do not decline."
URL = CONTRACT["reader"]["base_url"] + "/chat/completions"
assert URL == "http://127.0.0.1:8023/v1/chat/completions"
KINDS = ("carry_over", "collection", "divergence")
SAMPLE_HASH = "3b1dd99e11ce9ffc4023a5f85490ad541fd8a8ca992bd92dcb968ed0713ed55b"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def record(name, obj, *, lines=False, immutable=True):
    """Atomic checkpoint. Refuse to change a previously locked result."""
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(encode(r) + "\n" for r in obj) if lines else encode(obj) + "\n"
    if path.exists():
        if path.read_text() == data:
            return
        if immutable:
            raise ValueError(f"Changed checkpoint {path}")
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append(path, obj):
    with path.open("a") as f:
        f.write(encode(dict(time=now(), **obj)) + "\n")
        f.flush()
        os.fsync(f.fileno())


def parse_obj(raw):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate JSON key")
        return dict(pairs)

    text = raw.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    obj = json.loads(m[1] if m else text, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise TypeError("expected object")
    return obj


def count(s):
    return len(TOK.encode(s, add_special_tokens=False).ids)


def request(question, turns, mode="gold", seed=101):
    """Same messages, order, framing, generation prompt and budget as dev_validate.request."""
    assert mode in ("floor", "gold") and seed in SEEDS
    floor = mode == "floor"
    if floor:
        messages = [{"role": "user", "content": FLOOR + "\n\n" + question["question"]}]
    else:
        ids = set(question["support_turns"])
        assert ids <= turns.keys() and len(ids) == len(question["support_turns"])
        assert len({i.split(":")[0] for i in ids}) == 2
        evidence = "\n".join(f"[{i}] {t}" for i, t in turns.items() if i in ids)
        prompt = f"Question: {question['question']}\n\nVerified Evidence:\n{evidence}\n\nAnswer concisely:"
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
    n = count(
        CHAT.render(
            messages=messages, add_generation_prompt=True, enable_thinking=False
        )
    )
    body = {
        "model": READER,
        "temperature": 0 if floor else 0.1,
        "top_p": 1 if floor else 0.95,
        "seed": seed,
        "max_tokens": 768,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    }
    return body, n


@dataclass
class Environment:
    env: str
    site: str
    cores: list
    pairs: list
    by: dict
    turns: dict
    costs: dict

    def show(self, doc):
        return "\n\n".join(
            f"[{u['turn_id']}] ({u['speaker']}) {u['text']}" for u in self.by[doc]
        )

    def full(self, docs):
        return "\n\n".join(f"===== THREAD {d} =====\n{self.show(d)}" for d in docs)

    def weight(self, docs):
        return sum(self.costs[d] for d in docs)


def environments():
    assert sha(OUT / "sample.json") == SAMPLE_HASH
    selected = locked()
    plans = defaultdict(list)
    for fp in sorted((DEV / "private/batches").glob("*/plan.json")):
        plan = read(fp)
        assert plan["split"] == "development" and plan["seed"] == 20260920
        # Historical plan uses 'test' to enumerate pairs in these dev-only batches.
        for idx, item in enumerate(plan["test"]):
            if item["conv"] in selected:
                plans[item["conv"]].append((idx, item["pair"]))
    cores = read(DEV / "cores.json")
    result = {}
    for r in rows(DEV / "corpus.jsonl"):
        env = r["env_id"]
        if env not in selected:
            continue
        assert r["meta"]["split"] == "development"
        assert sorted(pair for _, pair in plans[env]) == selected[env]
        us = r["corpus"]
        by = defaultdict(list)
        for u in us:
            by[u["turn_id"].split(":")[0]].append(u)
        turns = {u["turn_id"]: u["text"] for u in us}
        assert len(turns) == len(us) and set(cores[env]) < by.keys()
        costs = {
            d: sum(count(f"[{u['turn_id']}] {u['text']}\n") for u in units)
            for d, units in by.items()
        }
        assert sum(costs.values()) == r["meta"]["tokens"]
        result[env] = Environment(
            env,
            r["meta"]["docs"][0]["host"],
            cores[env],
            plans[env],
            dict(by),
            turns,
            costs,
        )
    assert (
        result.keys() == selected.keys()
        and sum(len(e.pairs) for e in result.values()) == 180
    )
    return {k: result[k] for k in selected}


def jobs(envs):
    return [
        (e, idx, pair)
        for i in range(10)
        for e in envs.values()
        for idx, pair in e.pairs[i : i + 1]
    ]


def key(e, idx):
    return f"{e.env}-p{idx}"


def pin(name, files, execute):
    target = OUT / (name + "_pins.json")
    hashes = {str(p): sha(p) for p in files}
    if not target.exists():
        if not execute:
            raise RuntimeError(f"Missing {target}")
        record(target.name, {"time": now(), "hashes": hashes})
    previous = read(target)["hashes"]
    if hashes != previous:
        raise ValueError(
            [
                k
                for k in hashes.keys() | previous.keys()
                if hashes.get(k) != previous.get(k)
            ]
        )
