"""One-shot model boundary and transports."""
import http.client
import json
from urllib.parse import urlsplit
from uuid import uuid4

from .factory import DEFAULTS, DECODING
from .types import Answer, BudgetExceededError, CapabilityError, Request, Trace, Usage

MODEL = "Qwen/Qwen3.5-9B"


class HTTPReader:
    identity = "openai-chat-completions-v1"

    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 300):
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment):
            raise ValueError("Expected an HTTP(S) API base URL")
        self.url, self.key, self.timeout = url, api_key, timeout

    def complete(self, request: Request) -> dict:
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=self.timeout)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        try:
            body = json.dumps(request.payload(), allow_nan=False).encode()
            conn.request("POST", self.url.path.rstrip("/") + "/chat/completions", body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise CapabilityError(f"Reader returned HTTP {response.status}")
            return json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise CapabilityError("Reader request failed") from e
        finally:
            conn.close()


class CPUReader:
    identity = "transformers-cpu-bfloat16"

    def __init__(self, root, frame):
        self.path, self.frame, self.model = root / "reader", frame, None

    def complete(self, request: Request) -> dict:
        try:
            import torch
            from transformers import Qwen3_5ForConditionalGeneration
            from .models import ASSETS, verify

            if self.model is None:
                verify(self.path, ASSETS["reader"]["generation"])
                self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    self.path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
                ).to("cpu").eval()
            tok = self.frame.tok
            prompt = tok.encode(self.frame.render(request.messages), add_special_tokens=False).ids
            ids = torch.tensor([prompt], device="cpu")
            eos = tok.token_to_id("<|im_end|>")
            with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(request.seed)
                result = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=request.max_tokens,
                    eos_token_id=eos, pad_token_id=tok.token_to_id("<|endoftext|>"),
                    do_sample=True, temperature=request.temperature, top_p=request.top_p, top_k=0)
            output = result[0, len(prompt):].tolist()
            choice = dict(message=dict(role="assistant", content=tok.decode(output)),
                          finish_reason="stop" if output[-1] == eos else "length")
            usage = dict(prompt_tokens=len(prompt), completion_tokens=len(output),
                         total_tokens=len(prompt) + len(output))
            return dict(model=MODEL, id=uuid4().hex, choices=[choice], usage=usage)
        except CapabilityError:
            raise
        except Exception as e:
            raise CapabilityError("In-process CPU generation failed") from e


def dispatch(reader, frame, ctx, trace):
    request = Request(MODEL, ctx.messages, trace.seed, DEFAULTS["reserve"], **DECODING)
    rendered = frame.render(request.messages)
    n = frame.count(rendered)
    maximum = request.max_tokens
    if (type(trace.budget_tokens) is not int or type(trace.seed) is not int
            or rendered != ctx.rendered or ctx.counter != frame.counter or n != ctx.input_tokens
            or not 0 < n <= DEFAULTS["input"] or type(maximum) is not int
            or not 0 < maximum <= 768 or n + maximum > min(DEFAULTS["physical"], trace.budget_tokens)):
        raise BudgetExceededError("Invalid rendering or request exceeds reservation")
    raw = reader.complete(request)
    try:
        choice, = raw["choices"]
        reason = choice["finish_reason"]
        text = choice["message"]["content"]
        usage = raw["usage"]
        counts = tuple(usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        p, m, total = counts
        if (raw["model"] != MODEL or not isinstance(raw["id"], str) or not raw["id"].strip()
                or choice["message"].get("role") != "assistant"
                or reason not in ("stop", "length") or not isinstance(text, str) or not text.strip()
                or any(type(v) is not int for v in counts) or p != n or not 0 < m <= maximum
                or total != n + m or frame.count(text) > maximum):
            raise ValueError("Inconsistent completion or token accounting")
        record = json.dumps(raw, ensure_ascii=False, allow_nan=False)
    except (KeyError, ValueError, TypeError) as e:
        raise CapabilityError("Invalid reader response or usage") from e
    saved = Trace(trace.seed, trace.budget_tokens, trace.ranked, None, request, record)
    return Answer(text, ctx, reason, (Usage(*counts),), total, total, n + maximum, saved)
