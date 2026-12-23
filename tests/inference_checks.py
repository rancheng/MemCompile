"""Verify cached Qwen inputs, causal prefix reuse and the tied projection on synthetic text."""
import argparse

import torch

from memcompile.models import Ranker, format_pair, load, query_cache, validate
from memcompile.store import xdg


def check(device):
    root = xdg("CACHE", ".cache") / "local-v1"
    validate(root)
    path = root / "reranker"
    net = load(path, device, "float32" if device == "cpu" else "bfloat16")
    ranker = Ranker(path, net)
    q = "Which city did Project Linden move to?  北京\n"
    qids = ranker.tokens(format_pair(q, "")[:-1])
    pre = ranker.prefix + qids
    docs = ["Project Linden moved to Bergen.", "Only Rome is mentioned.", "🏔" * 18,
            " ", "東京\r\n", "\u0301é e\u0301", "Linden is a tree.", "New York " * 30,
            "[Root: X] [Turn] Project Linden moved to Bergen.", " <|im_start|>", "9:00pm?"]
    ids = []
    for text in docs:
        tokens, offsets = ranker.document(text, True)
        assert qids + tokens == ranker.tokens(format_pair(q, text))
        assert ranker.windows(len(qids), text, "", tokens, offsets) == [tokens]
        ids.append(tokens)
    with torch.inference_mode():
        cache = query_cache(net, pre)
        assert cache.get_seq_length() == len(pre)
        samples = ranker.score(qids, ids)
        assert ranker.score(qids, ids) == samples
        reference, deltas = [], []
        for doc in ids:
            tail = doc + ranker.suffix
            uncached = net(torch.tensor([pre + tail]), use_cache=False).last_hidden_state
            cached = net(torch.tensor([tail]), use_cache=True, past_key_values=cache).last_hidden_state
            assert cache.get_seq_length() == len(pre)
            a, b = uncached[0, -1], cached[0, -1]
            deltas.append(float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0)))
            # Compute all output logits independently from the tied input table.
            logits = torch.nn.functional.linear(a.cpu().float(), net.vocab.weight.float())
            reference.append(float(logits[ranker.labels].softmax(-1)[1]))
        error = max(abs(a-b) for a, b in zip(samples, reference, strict=True))
        print(device, "min cosine", min(deltas), "max P(yes) difference", error)
        assert min(deltas) > (.99999 if device == "cpu" else .98)
        assert error < (.0001 if device == "cpu" else .15)
    # A causal suffix must be evaluated against this question only.
    other = ranker.score(ranker.tokens(format_pair("What kind of tree?", "")[:-1]), ids)
    assert samples != other


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    check(**vars(parser.parse_args()))
