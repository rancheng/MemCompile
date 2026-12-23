"""Sequential external ledger for the complete, resumable dev build."""

import sys

from xbench_l import dev_calls as paid
from xbench_l.dev_prepare import BATCH
from xbench_l.dev_sources import write
from xbench_l.dev_validate import certify, validate


def main():
    _handle = paid.start()
    for name in sys.argv[1:]:
        base = BATCH / name
        if (base / "done.json").exists():
            continue
        assert (base / "plan.json").exists()
        if name == "SE01" and not (base / "probe.json").exists():
            validate(base, certify(base), partial=True)
            write(base / "probe.json", {"split": "development"})
        paid.build(base)
        validate(base, certify(base))
        print("finished", name, "charges", paid.spent, flush=True)


if __name__ == "__main__":
    main()
