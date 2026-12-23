"""A persistent wrong-model route is an incomplete gate. Never inspect its answers."""

import argparse

from xbench_l.diagnosis.common import encode
from xbench_l.v2.common import digest, read
from xbench_l.v2.ledger import Malformed
from xbench_l.v3 import build, overflow
from xbench_l.v3.common import environments, pin, record
from xbench_l.v3.ledger import (
    CALLS,
    REPLIES,
    cli_request,
    expected_model,
    validate,
)
from xbench_l.v3.sample import CODE, OUT


def undeliverable(book, job, phase, body, n):
    """Require at least three mixed-model deliveries and no usable result after six tries."""
    if phase not in (
        "verify",
        "x4",
        "x3",
        "x3_second",
        "gate_judge",
        "x5",
        "independence",
    ) and not phase.startswith("x2_"):
        return None
    with book.mutex:
        ids = book.by_job.get(job, []).copy()
    if len(ids) < 6:
        return None
    h = digest(encode(cli_request(body)))
    target = expected_model(phase)
    fallback = []
    for attempt, num in enumerate(ids, 1):
        c, r = book.calls[num], book.replies[num]
        assert (
            c["sha256"],
            c["attempt"],
            c["phase"],
            c["expected_input"],
            c["model"],
        ) == (h, attempt, phase, n, target)
        issue = validate(r, phase, n)
        if not issue:
            return None
        assert not any(((r.get("usage") or {}).get("server_tool_use") or {}).values())
        reported = r.get("model") or ""
        assert not reported or target in reported.split(",")
        if reported and reported != target:
            assert issue == "model or transport"
            fallback.append(num)
    if len(fallback) < 3:
        return None
    return {"job": job, "attempts": ids, "mixed_models": fallback, "request": h}


class GateLedger(overflow.ExtractionLedger):
    def ask(self, job, phase, body, parser=str, *, n=0, formats=2):
        blocked = undeliverable(self, job, phase, body, n)
        if blocked:
            record("fallback/" + digest(job) + ".json", blocked)
            with self.mutex:
                self.used.update(blocked["attempts"])
            # build.certify fails closed. No fallback text goes to a judge.
            raise Malformed(job + " undeliverable on the requested model")
        return super().ask(job, phase, body, parser, n=n, formats=formats)


def pins(execute):
    overflow.pins(execute)
    before = OUT / "before_fallback.json"
    snapshot = read(before)
    for path in (CALLS, REPLIES):
        meta = snapshot[path.name]
        with path.open("rb") as stream:
            raw = stream.read(meta["bytes"]).decode()
        assert digest(raw) == meta["sha256"]
        assert raw.count("\n") == snapshot["attempts"]
    pin(
        "gate_transport",
        [CODE / "gate_transport.py", before, OUT / "transport_pins.json"],
        execute,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=5)
    args = p.parse_args()
    book = GateLedger(args.execute)
    pins(args.execute)
    build.build(book, environments(), args.workers)
