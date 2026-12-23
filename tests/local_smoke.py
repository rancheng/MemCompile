"""One local read populates derived features. Reopen query-only and ask."""
from hashlib import sha256
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from memcompile import Memory, CapabilityError


def smoke(retrieval_only):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.sqlite"
        with Memory(path) as memory:
            assert memory.profile == "local-a2"
            assert memory.config_hash == sha256(memory.manifest.encode()).hexdigest()
            memory.add("Project Linden moved to Bergen.", id="a:t0", thread="a")
            q = "Which city did Project Linden move to? Give one word."
            ctx = memory.context(q, 3328)
            assert ctx.ids == ("a:t0",)
            print(ctx.profile, ctx.config_hash, ctx.ids, ctx.input_tokens, flush=True)
        before = path.read_bytes()
        with Memory(path) as memory:
            memory._store.db.execute("PRAGMA query_only=ON")
            assert memory.context(q, 3328) == ctx
            try:
                result = memory.ask(q)
            except CapabilityError as e:
                if not retrieval_only or "Missing or unreadable asset" not in str(e):
                    raise
                print("Missing generation assets rejected")
            else:
                assert not retrieval_only and result.context == ctx
                assert result.text.strip() and result.peak_reserved <= 4096
                print(result.text, result.finish_reason, result.usage)
        assert path.read_bytes() == before
        print("Unchanged SQLite bytes after indexed reopen")


if __name__ == "__main__":
    smoke("--retrieval-only" in sys.argv)
