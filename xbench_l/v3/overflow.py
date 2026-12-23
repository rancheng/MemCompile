"""Single-turn overflow recovery for repeatedly undeliverable extraction jobs only.

Keep original generation, prompts and admissions pinned. Revalidate and count every
earlier failure on replay. Never reissue or change a delivered extraction or grade.
"""

from xbench_l.diagnosis.common import encode
from xbench_l.v2.common import WRITER, digest, read
from xbench_l.v3 import build
from xbench_l.v3.common import environments, pin, record
from xbench_l.v3.ledger import CALLS, REPLIES, Ledger, cli_request, validate
from xbench_l.v3.sample import CODE, OUT

PRIOR = 12
CAP = 30000


class ExtractionLedger(Ledger):
    def ask(self, job, phase, body, parser=str, *, n=0, formats=2):
        if phase == "extract":
            with self.mutex:
                previous = self.by_job[job].copy()
            if eligible(self, previous, body, n):
                assert job.endswith("/extract") and job.count("/") == 1
                new = {**body, "max_tokens": CAP}
                record(
                    "overflow/" + job.split("/")[0] + ".json",
                    {
                        "job": job,
                        "unusable_ids": previous,
                        "original": digest(encode(cli_request(body))),
                        "extended": digest(encode(cli_request(new))),
                        "old_cap": body["max_tokens"],
                        "new_cap": CAP,
                    },
                )
                with self.mutex:
                    self.used.update(previous)
                job += "/extended"
                body = new
        return super().ask(job, phase, body, parser, n=n, formats=formats)


def eligible(book, ids, body, n):
    if len(ids) < PRIOR:
        return False
    assert body["model"] == WRITER and body["max_tokens"] == 9000
    h = digest(encode(cli_request(body)))
    n_continuations = 0
    for attempt, num in enumerate(ids, 1):
        c, r = book.calls[num], book.replies[num]
        assert c["sha256"] == h and c["attempt"] == attempt
        assert (
            c["model"] == WRITER
            and c["phase"] == "extract"
            and c["expected_input"] == n
        )
        issue = validate(r, "extract", n)
        if not issue:
            return False
        assert issue != "tools" and r.get("model") in (WRITER, None, "")
        if issue == "stop or turns" and (r.get("turns") or 0) > 1:
            n_continuations += 1
    return n_continuations >= 2


def pins(execute):
    build.pins(execute)
    before = OUT / "before_overflow.json"
    snapshot = read(before)
    for path in (CALLS, REPLIES):
        meta = snapshot[path.name]
        with path.open("rb") as stream:
            raw = stream.read(meta["bytes"]).decode()
            assert digest(raw) == meta["sha256"]
            assert raw.count("\n") == snapshot["attempts"]
    files = [CODE / f for f in ("overflow.py", "backfill.py", "continue.sh")]
    pin("transport", files + [before, OUT / "build_pins.json"], execute)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    args = p.parse_args()
    book = ExtractionLedger(args.execute)
    pins(args.execute)
    build.build(book, environments(), args.workers)
