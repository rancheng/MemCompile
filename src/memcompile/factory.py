import json
from hashlib import sha256
from importlib.resources import files
from types import MappingProxyType

DEFAULTS = MappingProxyType(json.loads(files(__package__).joinpath("factory.json").read_bytes()))


DECODING = MappingProxyType(dict(temperature=.1, top_p=.95, enable_thinking=False))
MAX_VIEWS = 4
TOP_N = 96


def resolve(fts: bool) -> tuple[str, str]:
    backend = "fts5-bm25" if fts else "distinct-term-overlap"
    config = dict(DEFAULTS, backend=backend)
    if not fts:
        config["index"] = None
    return canonical(config)


def canonical(config):
    manifest = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False)
    return manifest, sha256(manifest.encode()).hexdigest()


def index_spec(device, dtype):
    from .models import ASSETS, BATCH
    from .store import LEXICAL_HASH

    return dict(embedding=ASSETS["embedding"], device=device, dtype=dtype, batch=BATCH,
                lexical=LEXICAL_HASH, storage="sqlite float16-le",
                encoding="v1 plain thread+id, context root/parent/turn, doc384 left pad, length sort, last L2")


def token_hash():
    from .models import ASSETS

    return canonical(["v1 leading space, raw offsets, line+LF", DEFAULTS["line"],
                      *(ASSETS[k]["sha256"]["tokenizer.json"] for k in ("reranker", "reader"))])[1]


def local(reader, device, dtype, top_n):
    from .models import ASSETS, QUERY, INSTRUCTION, SUFFIX, BATCH
    from .framing import USER, PROMPT, Framing

    config = dict(DEFAULTS, profile="local-a2", backend="transformers", models=ASSETS,
                  device=device, dtype=dtype, batch=BATCH, storage="sqlite float16-le",
                  index_hash=canonical(index_spec(device, dtype))[1], token_hash=token_hash(),
                  query=QUERY, views=["plain thread + id", "root/parent/turn"], max_query_views=MAX_VIEWS,
                  features="v1 left pad, prefix doc384 query256, stable length sort, last L2",
                  search="stable dot + porter BM25 first 64 terms, depth 300, RRF40 1.8/1 top100",
                  expansion="v1 clauses4 quotes2 rare6 literals, leaders3 seeds16, "
                            "first80 parent children4 +/-2 shared2 backfill160",
                  fusion="20/(19+rank), original x2 + mean others + max, votes=score/2",
                  reranker=dict(top_n=top_n, tail="fused desc then id, backfill",
                                instruction=INSTRUCTION, suffix=SUFFIX, labels=[2152, 9693],
                                window=512, overlap=64, batching="joint length desc right pad",
                                pooling="max per view", shared_prefix="query KV, immutable",
                                logits="tied binary projection", lookup="host"),
                  ordering="sqrt(.75 high + .25 low) + .12 direct + .08 best vote desc then id",
                  prefilter=8, user=USER, system_sha256=PROMPT, renderer="generation prompt",
                  counter=Framing.counter, reader=reader, retries=0, **DECODING)
    return canonical(config)
