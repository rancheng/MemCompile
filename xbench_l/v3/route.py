"""No source material. Exercise the additional guess model once through the logged CLI."""

import argparse

from xbench_l.diagnosis.common import native
from xbench_l.v3.common import SECOND, record
from xbench_l.v3.ledger import Ledger


def route(book):
    result = book.ask(
        "route/" + SECOND,
        "route_" + SECOND,
        native(SECOND, 2000, "low", "Reply with just READY."),
    )
    assert book.replies[result["call"]]["model"] == SECOND
    record("route.json", {"model": SECOND, "call": result["call"]})
    print("Checked", SECOND, "call", result["call"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    route(Ledger(p.parse_args().execute))
