from functools import lru_cache
from hashlib import sha256
from importlib.resources import files

from .factory import DEFAULTS
from .types import BudgetExceededError, CapabilityError, Context, Message

PROMPT = "99217d335176eac00ea85ebed4faa8ecd150819cde54d9109bee5f3624e345ae"
USER = "Question: {query}\n\nVerified Evidence:\n{packet}\n\nAnswer concisely:"


class Bare:
    counter = DEFAULTS["counter"]

    def messages(self, query, packet):
        return (Message("user", DEFAULTS["user"].format(query=query, packet=packet)),)

    def render(self, messages):
        return DEFAULTS["renderer"].format(content=messages[0].content)

    def count(self, text):
        return len(text.encode())


class Framing:
    counter = "qwen3.5-9b-v2.1"

    def __init__(self, path):
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            from tokenizers import Tokenizer

            system = files(__package__).joinpath("reader_prompt.txt").read_bytes()
            if sha256(system).hexdigest() != PROMPT:
                raise CapabilityError("Reader prompt digest mismatch")
            self.system = system.decode().rstrip()
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            self.chat = env.from_string((path / "chat_template.jinja").read_text())
            self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
            self.tok.no_truncation()
            self.tok.no_padding()
        except Exception as e:
            raise CapabilityError("Unable to load exact reader framing") from e

    def messages(self, query, packet):
        return Message("system", self.system), Message("user", USER.format(query=query, packet=packet))

    def render(self, messages):
        return self.chat.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=1)
def framing(path):
    return Framing(path)


def pack(frame, query, limit, search, profile, config_hash):
    def trial(turns):
        packet = "\n".join(t[3] for t in turns)
        messages = frame.messages(query, packet)
        rendered = frame.render(messages)
        return packet, messages, rendered, frame.count(rendered)

    if type(limit) is not int or limit <= 0:
        raise ValueError("Expected positive integer input allowance")
    if limit > DEFAULTS["input"]:
        raise BudgetExceededError("Input allowance exceeds the physical input limit")
    chosen, skipped = [], []
    current = trial(chosen)
    if current[-1] > limit:
        raise BudgetExceededError("Mandatory question and framing exceed input allowance")
    snapshot, rows = search(query)
    ranked = {}
    for t in rows:
        i = t["id"]
        if i in ranked:
            continue
        ranked[i] = t
        line = DEFAULTS["line"].format(id=i, body=t["body"].decode())
        cost = t["line_tokens"] if "line_tokens" in t.keys() else frame.count(line + "\n")
        if current[-1] + cost <= limit + 8:
            turns = sorted(chosen + [(t["thread"], t["offset"], i, line)])
            candidate = trial(turns)
            if candidate[-1] <= limit:
                current, chosen = candidate, turns
                continue
        skipped.append((i, "input_budget"))
    if ranked and not chosen:
        raise BudgetExceededError("No complete matching turn fits")
    packet, messages, rendered, size = current
    ctx = Context(packet, tuple(t[2] for t in chosen), tuple(t[1] for t in chosen),
                  tuple(t[0] for t in chosen), messages, rendered, size, frame.counter,
                  snapshot, profile, config_hash, tuple(skipped))
    return ctx, list(ranked.values())
