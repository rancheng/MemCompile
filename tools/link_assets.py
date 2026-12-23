"""Provision only pinned files from existing local snapshots. Never download."""
import argparse
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from memcompile.models import ASSETS, validate, verify
from memcompile.store import xdg


def provision(embedding, reranker, reader, generation=False):
    dest = xdg("CACHE", ".cache") / "local-v1"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / dest.name
        for name, source in (("embedding", embedding), ("reranker", reranker), ("reader", reader)):
            target = root / name
            target.mkdir(parents=True)
            pins = ASSETS[name]["sha256"]
            if name == "reader" and generation:
                pins = pins | ASSETS[name]["generation"]
                verify(source, ASSETS[name]["generation"])
            for filename in pins:
                (target / filename).symlink_to((source / filename).absolute())
        marker = files("memcompile").joinpath("assets.json")
        (root / "manifest.json").write_bytes(marker.read_bytes())
        validate(root)
        root.rename(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("embedding", "reranker", "reader"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--generation", action="store_true", help="also link CPU reader weights")
    provision(**vars(parser.parse_args()))
