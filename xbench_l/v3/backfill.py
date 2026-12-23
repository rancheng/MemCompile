"""Resume outstanding extraction alongside question-independent core topic descriptions.

No alternative model, settings or prompts. The normal pipeline replays the same jobs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from xbench_l.v2.common import key
from xbench_l.v3 import build, extract
from xbench_l.v3.common import environments, jobs
from xbench_l.v3.ledger import Ledger
from xbench_l.v3.sample import OUT


def backfill(execute):
    assert not (OUT / "membership.json").exists()
    book = Ledger(execute)
    build.pins(execute)
    envs = environments()
    pending = [
        j
        for j in jobs(envs)
        if not (OUT / "extracted" / (key(j[0], j[1]) + ".json")).exists()
    ]
    sources = [(e, d) for e in envs.values() for d in e.cores]
    with ThreadPoolExecutor(8) as pool:
        work = [pool.submit(extract.one, j, book) for j in pending]
        topics = list(pool.map(lambda j: extract.topic(j, book), sources))
        print("Core topics ready", len(topics))
        for result in work:
            result.result()
        print("Outstanding extractions complete", len(work))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    backfill(p.parse_args().execute)
