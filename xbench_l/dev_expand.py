"""Inventory-only archives. Keep aggregate counts and sizes, no candidate projections."""

import time
from concurrent.futures import ProcessPoolExecutor

from xbench_l.dev_se import job
from xbench_l.dev_sources import EXTRA_SITES, P, dump, safe

if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for attempt in range(3):
            for site in EXTRA_SITES:
                if (P / (site + ".verified")).exists():
                    if attempt == 0 and not (P / (site + ".se")).exists():
                        pool.submit(job, site)
                    continue
                safe(dump, site)
                if (P / (site + ".verified")).exists():
                    pool.submit(job, site)
            if all((P / (site + ".verified")).exists() for site in EXTRA_SITES):
                break
            time.sleep(40)
