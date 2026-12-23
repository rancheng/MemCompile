"""OpenAI-compatible /v1/chat/completions shim that answers with `codex exec`.

Used only for the harness's LLM judge, because the official judge model (gpt-5.2) is not reachable
from our account. Every request and response is appended to a JSONL cache and replayed on repeat.
Run:  JUDGE_MODEL=gpt-6.2-sol JUDGE_EFFORT=medium uvicorn judge_shim:app --port 8031
"""
from __future__ import annotations

import hashlib, json, os, subprocess, tempfile, threading, time
from pathlib import Path

from fastapi import FastAPI, Request

MODEL = os.environ.get("JUDGE_MODEL", "gpt-6.2-sol")
EFFORT = os.environ.get("JUDGE_EFFORT", "medium")
CACHE = Path(os.environ.get("JUDGE_CACHE", "judge_cache.jsonl"))
app = FastAPI()
_lock = threading.Lock()
_cache: dict[str, str] = {}
if CACHE.exists():
    for line in CACHE.open(encoding="utf-8"):
        r = json.loads(line); _cache[r["key"]] = r["text"]


def _flatten(messages) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
        parts.append(f"[{m.get('role', 'user').upper()}]\n{c}")
    return "\n\n".join(parts)


def _codex(prompt: str) -> str:
    for attempt in range(4):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "answer.txt"
            args = ["codex", "exec", "-m", MODEL, "--ephemeral", "-s", "read-only", "--color", "never",
                    "--skip-git-repo-check", "-o", str(out), "-c", "model_reasoning_effort=" + json.dumps(EFFORT), "-"]
            proc = subprocess.run(args, input=prompt, cwd=d, text=True, capture_output=True, timeout=600, check=False)
            text = out.read_text(encoding="utf-8").strip() if out.exists() else ""
            if proc.returncode == 0 and text:
                return text
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("judge call failed four times")


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    prompt = _flatten(body["messages"])
    key = hashlib.sha256((MODEL + EFFORT + prompt).encode("utf-8")).hexdigest()
    with _lock:
        text = _cache.get(key)
    if text is None:
        import anyio
        text = await anyio.to_thread.run_sync(_codex, prompt)
        with _lock:
            _cache[key] = text
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": MODEL, "effort": EFFORT, "prompt": prompt, "text": text}, ensure_ascii=False) + "\n")
    return {"id": "shim", "object": "chat.completion", "created": int(time.time()), "model": MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
