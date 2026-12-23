"""Feed frozen rankings and physical responses into the installed one-shot path."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from tokenizers import Tokenizer

from development import checked, fixtures, FIX
from memcompile import Memory
from memcompile.store import xdg
from test_replay import digest


class Recorded:
    identity = "test-only-recorded"

    def __init__(self, root):
        key = "outputs/xbench_v2_1/stage2_formal/A2_OneShot/calls.jsonl"
        expected = json.loads((FIX / "manifest.json").read_bytes())["inputs"][key]
        rows = list(map(json.loads, checked(root / key, expected).splitlines()))
        self.calls = {(r["qid"], r["seed"]): r for r in rows}
        assert len(rows) == len(self.calls) == 321

    def complete(self, request):
        row = self.calls.pop((self.qid, request.seed))
        options = asdict(request)
        assert options.pop("model") == row["raw"]["model"]
        assert list(options.pop("messages")) == row["messages"]
        assert options == row["options"]
        assert digest([row["messages"], options]) == self.call["request_hash"]
        assert row["raw"]["id"] == self.call["id"]
        return row["raw"]


def main(root):
    reader = Recorded(root)
    fixture = fixtures()
    tok = Tokenizer.from_file(str(xdg("CACHE", ".cache") / "local-v1/reader/tokenizer.json"))

    def count(s):
        return len(tok.encode(s, add_special_tokens=False).ids)

    total = peak = false_rejects = 0
    with patch("memcompile.models.retrieval", return_value=object()), Memory(
            ":memory:", reader=reader) as m:
        assert m.profile == "local-a2"
        db = m._store.db
        db.execute("PRAGMA query_only=ON")
        writes = db.total_changes
        for q in fixture["questions"]:
            reader.qid = q["qid"]
            sources = fixture["sources"][q["env"]]
            rows = [dict(sources[i], id=i, body=sources[i]["body"].encode()) for i in q["order"]]
            query = q["search"]["queries"][0]
            with patch.object(m, "_search", return_value=(1, rows)):
                context = m.context(query, 3328)
                assert list(context.ids) == q["chosen"] and context.text == q["packet"]
                assert digest([asdict(v) for v in context.messages]) == q["messages_hash"]
                assert sha256(context.rendered.encode()).hexdigest() == q["rendered_hash"]
                assert count(context.rendered) == context.input_tokens == q["prompt_tokens"]
                estimate = 12 + sum(8 + count(msg.content) for msg in context.messages)
                assert estimate - context.input_tokens == 11
                false_rejects += estimate > 3328
                for call in q["calls"]:
                    reader.call = call
                    result = m.ask(query, seed=call["options"]["seed"])
                    assert result.context == context
                    assert result.finish_reason == call["finish_reason"]
                    assert result.total_tokens == result.peak_actual == call["total_tokens"]
                    assert result.peak_reserved == call["reserved"]
                    assert result.usage[0].completion_tokens == call["completion_tokens"]
                    assert json.loads(result.trace.raw_json)["id"] == call["id"]
                    total += result.total_tokens
                    peak = max(peak, result.total_tokens)
        assert writes == db.total_changes
    assert not reader.calls and (false_rejects, total, peak) == (31, 1121975, 3834)
    print(f"107 packets, 321 requests exact, {false_rejects} false rejections avoided, "
          f"total {total}, peak {peak}, no writes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(Path(sys.argv[1]))
