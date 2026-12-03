"""MemCompile: Lossless Write-Time Compilation & Prose-Isolated Verification for Agent Memory."""
from __future__ import annotations

from .adapters import Adapter, BrowserAXTreeAdapter, StructuredAdapter, TerminalLogAdapter, get_adapter
from .llm import (
    LLM,
    LLMAuthError,
    LLMError,
    LLMMalformedOutputError,
    LLMRateLimitError,
    LLMReply,
    LLMTimeoutError,
    OpenAICompatibleLLM,
)
from .models import (
    AgentEpisode,
    AgentStep,
    Answer,
    Channel,
    CoverageAudit,
    EvidencePacket,
    GrepMatch,
    GrepResult,
    MemoryUnit,
    Outcome,
    SearchHit,
    Witness,
)
from .reader import MemCompileReader
from .store import MemCompileStore, compile_lossless
from .tools import (
    MemCompileMCPServer,
    MemCompileToolkit,
    as_langchain_tools,
    dispatch_openai_tool_call,
    dispatch_openai_tool_calls,
    openai_tool_schemas,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Outcome",
    "Channel",
    "Witness",
    "AgentStep",
    "AgentEpisode",
    "MemoryUnit",
    "SearchHit",
    "GrepMatch",
    "GrepResult",
    "CoverageAudit",
    "EvidencePacket",
    "Answer",
    "Adapter",
    "StructuredAdapter",
    "BrowserAXTreeAdapter",
    "TerminalLogAdapter",
    "get_adapter",
    "LLM",
    "LLMError",
    "LLMAuthError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "LLMMalformedOutputError",
    "LLMReply",
    "OpenAICompatibleLLM",
    "MemCompileStore",
    "compile_lossless",
    "MemCompileReader",
    "MemCompileToolkit",
    "openai_tool_schemas",
    "dispatch_openai_tool_call",
    "dispatch_openai_tool_calls",
    "MemCompileMCPServer",
    "as_langchain_tools",
]
