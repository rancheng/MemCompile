"""Research pilot only. No requests to Stack Exchange network sites."""

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from protego import Protego

os.umask(0o077)
D = Path("data/xbench_l_pilot")
P = D / "private"
P.mkdir(exist_ok=True, parents=True)
UA = "ResearchPilot/1.0"
CC = "CC BY-SA 4.0"
FORUMS = {
    "julia": ("discourse.julialang.org", CC),
    "gnome": ("discourse.gnome.org", CC),
    "rust": ("users.rust-lang.org", "MIT OR Apache-2.0"),
    "internals": ("internals.rust-lang.org", "MIT OR Apache-2.0"),
    "python": ("discuss.python.org", "CC BY-NC-SA 3.0"),
    "nix": ("discourse.nixos.org", "CC BY-NC-SA 3.0"),
}
SITES = ["chess", "langdev", "astronomy", "proofassistants", "boardgames", "emacs"]
last, rules = {}, {}


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def append(path, obj):
    with path.open("a") as f:
        print(json.dumps(obj, ensure_ascii=False), file=f)


def get(url, file, robots=False):
    if file.exists():
        return
    for _ in range(5):
        host = urlsplit(url).hostname
        assert url.startswith("https://") and (
            host in [s[0] for s in FORUMS.values()]
            or host == "archive.org"
            or host.endswith(".archive.org")
        )
        if not robots:
            if host not in rules:
                path = D / (host + ".robots")
                get(f"https://{host}/robots.txt", path, True)
                rules[host] = Protego.parse(path.read_text())
            if not rules[host].can_fetch(url, UA):
                raise RuntimeError("robots disallow " + url)
        delay = (rules[host].crawl_delay(UA) if host in rules else None) or 0
        time.sleep(max(0, last.get(host, 0) + max(2, delay) - time.time()))
        t = time.time()
        r = requests.get(url, headers={"User-Agent": UA}, allow_redirects=False, timeout=120)
        last[host] = time.time()
        append(
            D / "http.jsonl",
            dict(
                url=url,
                status=r.status_code,
                start=iso(t),
                end=iso(last[host]),
                bytes=len(r.content),
                file=file.name,
                agent=UA,
            ),
        )
        if robots and r.status_code in (404, 410):
            file.write_text("# absent " + str(r.status_code))
            return
        if r.is_redirect:
            url = urljoin(url, r.headers["Location"])
            continue
        r.raise_for_status()  # includes 429, no retries
        assert r.status_code == 200
        file.write_bytes(r.content)
        return
    raise ValueError("redirect limit")


def dump(site):
    get("https://archive.org/metadata/stackexchange", P / "official.json")
    name = site + ".stackexchange.com.7z"
    meta = next(f for f in json.loads((P / "official.json").read_text())["files"] if f["name"] == name)
    path = P / name
    get("https://archive.org/download/stackexchange/" + name, path)
    if hashlib.sha1(path.read_bytes()).hexdigest() != meta["sha1"]:
        raise ValueError("dump digest mismatch")
    return path


def forum(site, endpoint):
    host, lic = FORUMS[site]
    base = "https://" + host
    tos = P / (host + ".tos")
    if not tos.exists():
        get(base + "/tos", tos)
        raise RuntimeError("review terms before proceeding")
    path = P / (site + endpoint.replace("/", "_"))
    if len(path.name) > 230:
        path = P / (site + hashlib.sha256(endpoint.encode()).hexdigest())
    get(base + endpoint, path)
    return json.loads(path.read_bytes()), iso(path.stat().st_mtime)


if __name__ == "__main__":
    if sys.argv[1] == "se":
        for site in SITES:
            print(dump(site), flush=True)
    else:
        for site in FORUMS:
            for endpoint in ["/categories.json", "/top.json?period=quarterly"]:
                d, _ = forum(site, endpoint)
                print(site, endpoint, list(d), flush=True)
