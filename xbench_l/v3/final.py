"""Offline finalization with a reproducible local SHA-256 manifest. Never promotes data."""

import os
from pathlib import Path

from xbench_l.v2.common import read
from xbench_l.v3.analysis import analysis
from xbench_l.v3.audit import audit
from xbench_l.v3.common import environments
from xbench_l.v3.sample import CODE, OUT, sha
from xbench_l.v3.supply import supply

REPORT = Path("experiments/ram_vnext/g20261214/WS_RECIPE_V3_DEV.md")
MANIFEST = OUT / "manifest.sha256"


def files():
    yield REPORT
    yield from (
        p for p in CODE.rglob("*") if p.is_file() and p.suffix in {".py", ".sh", ".md"}
    )
    for path in OUT.rglob("*"):
        if not path.is_file() or path == MANIFEST or "offline_checks" in path.parts:
            continue
        if any(p.startswith("offline-") for p in path.parts):
            continue
        if path.suffix in {".log", ".pid", ".lock"}:
            continue
        assert not path.is_symlink() and path.suffix not in {".part", ".tmp"}
        assert path.stat().st_mode & 0o077 == 0, path
        yield path


def finish():
    assert (
        REPORT.exists()
        and (OUT / "done.json").exists()
        and not (OUT / "PAUSE").exists()
    )
    audit(preflight=True)
    full = audit()
    supply()
    measures = analysis(environments())
    n = full["retained"]
    assert n == measures["panels"]["all"]["primary"]["questions"]
    assert full["review"] == min(40, n)
    assert full["membership_sha256"] == read(OUT / "done.json")["membership"]
    paths = sorted(files())
    data = "".join(f"{sha(p)}  {p}\n" for p in paths)
    if MANIFEST.exists():
        assert data == MANIFEST.read_text(), "Existing manifest differs"
    else:
        temp = MANIFEST.with_suffix(".part")
        with temp.open("x") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(MANIFEST)
    print("Verified development manifest", len(paths), "files", sha(MANIFEST))


if __name__ == "__main__":
    finish()
