from dataclasses import dataclass
from typing import Protocol


class CapabilityError(NotImplementedError):
    """A requested capability is unavailable in this build."""


class BudgetExceededError(ValueError):
    """The request cannot fit without clipping."""


class IdempotencyConflictError(ValueError):
    """The ID or key already refers to a different turn."""


class Reader(Protocol):
    """Send this exact request once and return the provider JSON with terminal usage."""

    identity: str

    def complete(self, request: "Request") -> dict: ...


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Context:
    text: str
    ids: tuple[str, ...]
    offsets: tuple[int, ...]
    threads: tuple[str, ...]
    messages: tuple[Message, ...]
    rendered: str
    input_tokens: int
    counter: str
    snapshot: int
    profile: str
    config_hash: str
    skipped: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class Request:
    model: str
    messages: tuple[Message, ...]
    seed: int
    max_tokens: int
    temperature: float
    top_p: float
    enable_thinking: bool

    def payload(self) -> dict:
        return dict(model=self.model, messages=[dict(role=m.role, content=m.content) for m in self.messages],
                    seed=self.seed, max_tokens=self.max_tokens, temperature=self.temperature,
                    top_p=self.top_p, chat_template_kwargs=dict(enable_thinking=self.enable_thinking))


@dataclass(frozen=True)
class Trace:
    seed: int
    budget_tokens: int
    ranked: tuple[str, ...]
    source_id: str | None
    request: Request | None = None
    raw_json: str | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    context: Context
    finish_reason: str
    usage: tuple[Usage, ...]
    total_tokens: int
    peak_actual: int
    peak_reserved: int
    trace: Trace

    @property
    def profile(self) -> str:
        return self.context.profile

    @property
    def config_hash(self) -> str:
        return self.context.config_hash
