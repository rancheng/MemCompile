# A2 one-shot development replay

Offline test data only. Keep outside the wheel and any production, tuning or
Stage D input path. The source was the former XBench v3 TEST, now development.
No answers, judgments, mixed pools or gold annotations are needed here.

Run `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src python /path/to/pkg/tools/export_a2.py`
from a clean detached 73c5f024 tree with read-only historical data, indexes,
Stage 0, Stage 1 and Stage 2 outputs at their original relative paths and the
pinned tokenizer and chat template. Use the historical environment in STATUS.
The exporter checks the lock, complete manifest and source digests, searches
from recorded vectors on both indexes, windows, fusion and the full queue.
Only captured physical responses can satisfy the one-shot ledger. Every
packet, request, response ID and charge must agree before any export.

Decode `a2.json.xz` with `json.loads(lzma.decompress(...))`. SHA-256 covers
raw bytes for files and UTF-8 strings. Object digests use sorted compact
UTF-8 JSON with literal Unicode and finite numbers. The manifest covers both
compressed and decoded bytes. Each question has one search (first query is
the question), row-major 1024-wide little-endian float32 vectors in hex,
window counts and streams in sorted candidate ID order, full A2 order,
literal packet, canonical messages hash, rendered chat hash (generation
prefix on, thinking off), prompt count and three physical calls. The request
digest covers [messages, options]. Prompt and packet fields are shared only
after verifying equality across all three seeds. Source bodies and ordering
metadata are deduplicated by environment and turn ID over the candidate union.
For fresh search, use the original complete corpus and indexes.
