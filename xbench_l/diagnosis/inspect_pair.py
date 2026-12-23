"""Read a selected pair outside the reader packet for a support-gap check."""

import argparse
import re

from xbench_l.diagnosis.common import DEV, keyed
from xbench_l.diagnosis.sheets import dev_ids, old_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "queries", nargs="+", help="Evidence sheet number or qid, then / and a regex"
    )
    ap.add_argument("--all", action="store_true", help="Include the actual supports")
    ap.add_argument("--legacy", action="store_true", help="Look up a historical packet")
    ap.add_argument("--width", type=int, default=320, help="0 for complete turns")
    args = ap.parse_args()
    if args.legacy:
        from xbench_l.diagnosis.historical import legacy_inputs

        qs, envs = legacy_inputs()
        ids = old_ids()
    else:
        qs = keyed(DEV / "questions.jsonl")
        ids = dev_ids()
        envs = keyed(DEV / "corpus.jsonl", "env_id")
    for query in args.queries:
        name, _, pattern = query.partition("/")
        k = name if name in qs else ids[int(name) - 1]
        q = qs[k]
        print(name, k)
        for u in envs[q["conv"]]["corpus"]:
            t = u["turn_id"]
            if t.split(":")[0] not in q["docs"] or (
                not args.all and t in q["support_turns"]
            ):
                continue
            match = re.search(pattern, u["text"], re.IGNORECASE)
            if not match:
                continue
            s = u["text"]
            if args.width:
                i = max(0, match.start() - args.width // 3)
                s = ("..." if i else "") + s[i : i + args.width]
            print("*" if t in q["support_turns"] else " ", t, u["speaker"], s)


if __name__ == "__main__":
    main()
