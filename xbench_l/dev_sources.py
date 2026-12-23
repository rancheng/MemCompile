"""Private dev cache. Each origin is serviced serially with robots checks."""

import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from protego import Protego

from xbench_l.fetch import CC, FORUMS, UA, iso

os.umask(0o077)
D = Path("data/xbench_l_dev")
P = D / "private"
P.mkdir(exist_ok=True, parents=True)
(D / ".gitignore").write_text("*\n")
PILOT = Path("data/xbench_l_pilot")
SITES = """langdev astronomy chess retrocomputing emacs space boardgames proofassistants
music bicycles cooking linguistics dsp cs photo quantumcomputing scicomp
electronics mathematica stats gardening english physics blender unix tex""".split()
EXTRA_SITES = "rpg puzzling scifi gaming ell japanese ai dba arduino apple devops salesforce".split()
LIC = {
    x: "CC BY-NC-SA 3.0"
    for x in """
discuss.python.org community.home-assistant.io discourse.nixos.org discuss.pixls.us
forum.openwrt.org forum.level1techs.com discourse.mcneel.com forum.kicad.info
talk.macpowerusers.com discourse.elm-lang.org discuss.linuxcontainers.org community.brave.app ethresear.ch
community.letsencrypt.org discourse.gohugo.io discourse.pi-hole.net discourse.openrobotics.org
discourse.threejs.org discourse.psychopy.org discourse.mc-stan.org forum.snapcraft.io
forum.rclone.org""".split()
}
LIC.update(FORUMS.values())
LIC.update(
    {
        "discuss.pixls.us": "CC BY-NC-SA 4.0",
        "forum.ansible.com": CC,
        "forums.swift.org": "Swift license",
    }
)
assert len(LIC) == 28
last, rules = {}, {}
mutex = threading.Lock()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def log(name, **kw):
    with mutex, (D / (name + ".jsonl")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(json.dumps(dict(time=iso(time.time()), **kw), ensure_ascii=False), file=f)


def read(path):
    return json.loads(path.read_bytes())


def get(host, endpoint, file, robots=False):
    if file.exists():
        return file
    url = "https://" + host + endpoint
    for _ in range(6):
        h = urlsplit(url).hostname
        if not url.startswith("https://") or not (
            h == host
            or (host == "archive.org" and h.endswith(".archive.org"))
            or (host == "community.home-assistant.io" and h == "www.home-assistant.io")
        ):
            raise ValueError("redirect " + url)
        if not robots:
            if h not in rules:
                f = get(h, "/robots.txt", P / (h + ".robots"), True)
                txt = f.read_text()
                if re.search(r"ai-(input|train)\s*=\s*no|<html", txt, re.I):
                    raise ValueError("robots review " + h)
                rules[h] = Protego.parse(txt)
            if not rules[h].can_fetch(url, UA):
                raise ValueError("robots disallow " + url)
        delay = (rules[h].crawl_delay(UA) if h in rules else None) or 0
        time.sleep(max(0, last.get(h, 0) + max(2, delay) - time.time()))
        start = time.time()
        tmp = file.with_suffix(file.suffix + ".part")
        try:
            with requests.get(
                url,
                headers={"User-Agent": UA},
                stream=True,
                timeout=120,
                allow_redirects=False,
            ) as r:
                log(
                    "http",
                    url=url,
                    status=r.status_code,
                    agent=UA,
                    file=file.name,
                    start=iso(start),
                    retry_after=r.headers.get("Retry-After"),
                )
                if robots and r.status_code in (404, 410):
                    file.write_text("# absent " + str(r.status_code))
                    return file
                if r.is_redirect:
                    url = urljoin(url, r.headers["Location"])
                    continue
                r.raise_for_status()
                if r.status_code != 200:
                    raise ValueError(r.status_code)
                with tmp.open("wb") as out:
                    for block in r.iter_content(262144):
                        out.write(block)
                tmp.replace(file)
                return file
        finally:
            last[h] = time.time()
    raise ValueError("redirect limit")


def dump(site):
    assert site in SITES + EXTRA_SITES
    name = site + ".stackexchange.com.7z"
    meta = read(PILOT / "private/official.json")
    item = next(x for x in meta["files"] if x["name"] == name)
    path = get("archive.org", "/download/stackexchange/" + name, P / name)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha1").hexdigest() != item["sha1"]:
            raise ValueError("dump digest mismatch")
    write(
        P / (site + ".verified"), dict(item=item, retrieved=iso(path.stat().st_mtime))
    )


def preflight(host):
    get(host, "/tos", P / (host + ".tos"))


def safe(fn, source):
    try:
        fn(source)
        print("done", source, flush=True)
    except Exception as e:
        log("errors", source=source, job=fn.__name__, error=repr(e))
        print("error", source, repr(e), flush=True)
        if (
            source in SITES
            and isinstance(e, requests.HTTPError)
            and e.response.status_code == 429
        ):
            raise


if __name__ == "__main__":
    if sys.argv[1] == "tos":
        with cf.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda h: safe(preflight, h), LIC))
    else:
        for site in sys.argv[2:] or SITES:
            if not (P / (site + ".verified")).exists():
                safe(dump, site)
