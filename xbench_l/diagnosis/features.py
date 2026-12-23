"""Build outcome-free features from exact packets, annotations and corpus metadata."""

import json
import re
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from memos_infinite.eval_instrument import verified
from xbench_l.diagnosis.common import CONTRACT, DEV, keyed, rows, save, sha
from xbench_l.diagnosis.sheets import facts, packets

HEADER = re.compile(r"^\[t(\d+)(?: root| -> t(\d+))?\] ")
# A reproducible notation proxy. No use in selection or scoring.
SYMBOL = re.compile(r"[{}=\\]|\w_\w")
LINK = re.compile(r"https?://\S+|\[(?:link|mention|participant)\]", re.IGNORECASE)
INPUT_LIMIT = CONTRACT["decoding"]["max_input_tokens"]
assert INPUT_LIMIT == 3328


@cache
def tokenizer():
    pack = CONTRACT["packer"]
    path = verified(Path(pack["tokenizer"]), pack["tokenizer_sha256"])
    return Tokenizer.from_file(str(path))


@cache
def template():
    path = Path(CONTRACT["packer"]["tokenizer"]).with_name("chat_template.jinja")
    verified(path, CONTRACT["reader"]["chat_template_sha256"])
    return ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(path.read_text())


def tokens(s):
    return len(tokenizer().encode(s, add_special_tokens=False).ids)


def prompt_length(messages):
    return tokens(
        template().render(
            messages=messages, add_generation_prompt=True, enable_thinking=False
        )
    )


def source(e, old):
    docs = e["meta"]["docs"]
    (src,) = {d["source"] for d in docs}
    if old:
        if src == "hackernews":
            return "HN", src
        assert src.startswith("discourse:")
        return "DC", src.split(":")[1]
    (site,) = {d["host"] for d in docs}
    return {"Stack Exchange Network": "SE", "Discourse": "DC"}[src], site


def turn_record(t, old):
    match = HEADER.match(t["text"])
    post, parent = match.groups()
    doc_id, local = t["turn_id"].split(":")
    head = t["speaker"] + ": "
    body = t["text"][match.end() :]
    assert body.startswith(head) and local.split(".")[0] == "t" + post
    body = body[len(head) :]
    root_index = 0 if old else 1
    assert (int(post) == root_index) == (parent is None)
    return {
        "id": t["turn_id"],
        "doc": doc_id,
        "post": f"{doc_id}:t{post}",
        "parent": f"{doc_id}:t{parent}" if parent else None,
        "nested": parent is not None and int(parent) != root_index,
        "speaker": t["speaker"],
        "chars": len(t["text"]),
        "body_chars": len(body),
        "notation": bool(SYMBOL.search(LINK.sub("", body))),
        "masked": "[mention]" in body or "[participant]" in body,
        "mentioned": bool(re.search(r"\bUser[0-9]{3,}\b", body)) if not old else None,
    }


def document_record(doc, ts, group, uses):
    """Posts count retained base IDs. Replies count posts, not old chunks."""
    posts = {t["post"]: t for t in ts}
    assert len(ts) == doc["n_turns"]
    speakers = {t["speaker"] for t in ts}
    replies = [t for t in posts.values() if t["parent"]]
    roots = len(posts) - len(replies)
    assert roots in (0, 1)
    return dict(
        **group,
        doc=doc["doc_id"],
        uses=uses,
        units=len(ts),
        posts=len(posts),
        speakers=len(speakers),
        root=roots,
        replies=len(replies),
        nested=sum(t["nested"] for t in replies),
        retained_parents=sum(t["parent"] in posts for t in replies),
    )


def support_features(q, by_id, old):
    """Compute both support-list and corpus order. Verify message construction separately."""
    proposal = q["support_turns"]
    supports = set(proposal)
    corpus = [i for i in by_id if i in supports]
    assert len(proposal) == len(supports) == len(corpus)
    ts = [by_id[k] for k in (proposal if old else corpus)]
    posts = {t["post"]: t for t in ts}
    replies = [t for t in posts.values() if t["parent"]]
    authors = {d: {t["speaker"] for t in ts if t["doc"] == d} for d in q["docs"]}
    left, right = authors.values()
    assert left and right
    named = [
        s
        for s in left | right
        if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", q["question"])
    ]
    first_diff = proposal[0].split(":")[0] != corpus[0].split(":")[0]
    return {
        "ids": [t["id"] for t in ts],
        "n_support": len(ts),
        "n_posts": len(posts),
        "speakers": len(left | right),
        "shared_speaker": bool(left & right),
        "named_speaker": bool(named),
        "roots": len(posts) - len(replies),
        "replies": len(replies),
        "nested": sum(t["nested"] for t in replies),
        "parent_visible": sum(t["parent"] in posts for t in replies),
        "turn_chars": [t["chars"] for t in ts],
        "body_chars": [t["body_chars"] for t in ts],
        "notation": any(t["notation"] for t in ts),
        "masked": any(t["masked"] for t in ts),
        "body_alias": None if old else any(t["mentioned"] for t in ts),
        "same_order": proposal == corpus,
        "different_first_doc": first_diff,
        "first_matches_pair": proposal[0].split(":")[0] == q["pair"][0],
        "shown_first_matches_pair": ts[0]["doc"] == q["pair"][0],
    }


def plans():
    ledger = {}
    cores = json.loads((DEV / "cores.json").read_text())
    for p in rows(DEV / "pairs.jsonl"):
        k = (p["conv"], p["plan_index"])
        assert k not in ledger
        ledger[k] = p
    assert len(ledger) == 560
    for h, doc_ids in cores.items():
        assert {
            tuple(p["pair"]) for (host, _), p in ledger.items() if host == h
        } == set(combinations(sorted(doc_ids), 2))
    return ledger


def check_certification(q, checked):
    assert {k: checked[k] for k in q} == q
    c = checked["certification"]
    assert (c["gen_model"], c["gate_model"]) == ("claude-sonnet-5", "claude-opus-5")
    ev = c["evidence"]
    assert ev["x2all"]["verdict"] is True and ev["x3"]["verdict"] is False
    assert {x["thread"] for x in ev["x2"] if x["verdict"] is False} == set(q["docs"])
    assert c["audit"]["verdict"] == c["x5"]["verdict"] == "OK"


def extract(qs, envs, messages, old):
    """Derive and save features without using any model's dev answers or grades."""
    era = "old" if old else "dev"
    screen = packets(old)
    counts = facts()
    checked = qs if old else keyed(DEV / "bench.jsonl")
    ledger = {} if old else plans()
    uses = Counter(doc for q in qs.values() for doc in q["docs"])
    assert qs.keys() == screen.keys() == checked.keys() == messages.keys()
    hosts, documents, items = [], [], []
    grouped = defaultdict(list)
    for k, q in qs.items():
        grouped[q["conv"]].append(k)
    for host, e in envs.items():
        family, site = source(e, old)
        group = {"era": era, "family": family, "env": host, "site": site}
        by_id = {t["turn_id"]: turn_record(t, old) for t in e["corpus"]}
        by_doc = defaultdict(list)
        for t in by_id.values():
            by_doc[t["doc"]].append(t)
        docs = e["meta"]["docs"]
        assert by_doc.keys() == {d["doc_id"] for d in docs}
        if not old:
            assert list(by_doc) == sorted(by_doc, key=lambda d: sha(host + "|" + d))
        hosts.append(
            dict(
                **group,
                units=len(by_id),
                n_questions=len(grouped[host]),
                docs=len(docs),
                used_docs=sum(uses[d] > 0 for d in by_doc),
            )
        )
        for doc in docs:
            d = doc["doc_id"]
            documents.append(document_record(doc, by_doc[d], group, uses[d]))
        for k in grouped[host]:
            q = qs[k]
            check_certification(q, checked[k])
            pair_id, within_pair = map(int, k.rsplit("-p", 1)[1].split("-"))
            if not old:
                assert ledger[(host, pair_id)]["pair"] == q["pair"]
            n = prompt_length(messages[k])
            r = dict(
                **group,
                **screen[k],
                kind=q["kind"],
                plan=pair_id,
                option=within_pair,
                extra=q.get("extra"),
                n_core=counts[k]["n_core"],
                n_facts=counts[k]["n_facts"],
                question_tokens=tokens(q["question"]),
                reference_tokens=tokens(q["answer"]),
                reference_words=len(q["answer"].split()),
                prompt=n,
                fits=n <= INPUT_LIMIT,
                **support_features(q, by_id, old),
            )
            items.append(r)
    assert len(items) == len(qs) and set(uses) <= {d["doc"] for d in documents}
    assert sum(d["uses"] for d in documents) == 2 * len(qs)
    save(f"{era}_features.jsonl", items, jsonl=True)
    save(f"{era}_hosts.jsonl", hosts, jsonl=True)
    save(f"{era}_documents.jsonl", documents, jsonl=True)
    return items, hosts, documents
