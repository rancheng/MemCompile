"""Zero-dependency LLM client supporting OpenAI-compatible endpoints and native Anthropic Messages API."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol


class LLMError(RuntimeError):
    """Base error for LLM transport or decoding failures."""


class LLMAuthError(LLMError):
    """Authentication or missing API key error."""


class LLMRateLimitError(LLMError):
    """HTTP 429 rate-limit error."""


class LLMTimeoutError(LLMError):
    """Network timeout error."""


class LLMMalformedOutputError(LLMError):
    """Model returned non-JSON when structured JSON was required."""


@dataclass(frozen=True)
class LLMReply:
    text: str
    parsed: Optional[Dict[str, Any]]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0


class LLM(Protocol):
    """Minimal injectable LLM interface for MemCompile enrichment and reading."""

    def complete_json(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any] | str,
        *,
        max_tokens: int = 1400,
        temperature: float = 0.0,
    ) -> LLMReply:
        ...


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    lo = s.find("{")
    hi = s.rfind("}")
    if lo != -1 and hi > lo:
        try:
            obj = json.loads(s[lo : hi + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class OpenAICompatibleLLM:
    """Zero-dependency HTTP client for OpenAI, vLLM, Ollama, Together, OpenRouter, and Anthropic.

    Uses standard OpenAI Chat Completions for OpenAI-compatible providers and native
    Anthropic Messages API when `provider="anthropic"`.
    """

    def __init__(
        self,
        *,
        model: str,
        provider: str = "openai",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 90.0,
        max_retries: int = 2,
    ):
        self.model = model
        self.provider = provider.lower().strip()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        if self.provider == "anthropic":
            self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1").rstrip("/")
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        else:
            self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def _post(self, url: str, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")[:300]
            if e.code in (401, 403):
                raise LLMAuthError(f"HTTP {e.code} auth error: {detail}") from e
            if e.code == 429:
                raise LLMRateLimitError(f"HTTP 429 rate limit: {detail}") from e
            raise LLMError(f"HTTP {e.code}: {detail}") from e
        except TimeoutError as e:
            raise LLMTimeoutError(f"Request timed out after {self.timeout}s") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise LLMTimeoutError(f"Request timed out after {self.timeout}s") from e
            raise LLMError(f"Network error: {e.reason}") from e

    def complete_json(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any] | str,
        *,
        max_tokens: int = 1400,
        temperature: float = 0.0,
    ) -> LLMReply:
        user_str = (
            user_payload
            if isinstance(user_payload, str)
            else json.dumps(user_payload, ensure_ascii=False)
        )
        t0 = time.perf_counter()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.provider == "anthropic":
                    if not self.api_key:
                        raise LLMAuthError("ANTHROPIC_API_KEY is required for provider='anthropic'")
                    headers = {
                        "Content-Type": "application/json",
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    }
                    body = {
                        "model": self.model,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_str}],
                    }
                    data = self._post(f"{self.base_url}/messages", headers, body)
                    parts = [b.get("text", "") for b in (data.get("content") or []) if b.get("type") == "text"]
                    text = "\n".join(parts).strip()
                    usage = data.get("usage") or {}
                    ptok = int(usage.get("input_tokens", 0))
                    ctok = int(usage.get("output_tokens", 0))
                else:
                    headers = {"Content-Type": "application/json"}
                    if self.api_key:
                        headers["Authorization"] = f"Bearer {self.api_key}"
                    body = {
                        "model": self.model,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_str},
                        ],
                    }
                    data = self._post(f"{self.base_url}/chat/completions", headers, body)
                    choices = data.get("choices") or []
                    text = str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""
                    usage = data.get("usage") or {}
                    ptok = int(usage.get("prompt_tokens", 0))
                    ctok = int(usage.get("completion_tokens", 0))
                parsed = _extract_json_object(text)
                if parsed is None:
                    raise LLMMalformedOutputError(f"Expected JSON object, got: {text[:160]!r}")
                return LLMReply(
                    text=text,
                    parsed=parsed,
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    wall_s=time.perf_counter() - t0,
                )
            except (LLMRateLimitError, LLMTimeoutError, LLMMalformedOutputError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                raise
        assert last_err is not None
        raise last_err
