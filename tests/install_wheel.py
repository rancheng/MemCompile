"""python3 pkg/tests/install_wheel.py pkg/dist/*.whl"""
import hashlib
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

tests = Path(__file__).resolve().parent
wheel = Path(sys.argv[1]).resolve()
print(platform.platform(), "Python", platform.python_version(), "SQLite", sqlite3.sqlite_version)
print(wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest(), flush=True)
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    env = dict(PATH=os.defpath, HOME=tmp, PIP_CONFIG_FILE=os.devnull, CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1", PIP_NO_CACHE_DIR="1")
    python = home / "venv" / "bin" / "python"

    def run(*args):
        subprocess.run(args, cwd=home, env=env, check=True)

    run(sys.executable, "-m", "venv", "venv")
    (home / "quickstart.py").write_bytes((tests / "quickstart.py").read_bytes())
    start = time.monotonic()
    run(python, "-m", "pip", "install", "--no-index", "--no-cache-dir", wheel)
    run(python, "-I", "quickstart.py")
    elapsed = time.monotonic() - start
    print(f"install through quickstart: {elapsed:.3f} s", flush=True)
    if elapsed > 300:
        raise SystemExit("Bare quickstart exceeded 300 s")
    run(python, "-I", "-B", "-m", "unittest", "discover", "-s", tests)
