"""Core immutable data models for MemCompile."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

Outcome = Literal["success", "failure", "unknown"]
Channel = Literal["observation", "schema", "change", "procedure"]


@dataclass(frozen=True)
class Witness:
    """Exact byte-range pointer back into the immutable archive."""

    episode_id: str
    step_id: str
    field_path: str = "observation"
    byte_start: int = 0
    byte_end: int = 0
    line_start: int = 0
    line_end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "field_path": self.field_path,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Witness":
        return cls(
            episode_id=str(d["episode_id"]),
            step_id=str(d["step_id"]),
            field_path=str(d.get("field_path", "observation")),
            byte_start=int(d.get("byte_start", 0)),
            byte_end=int(d.get("byte_end", 0)),
            line_start=int(d.get("line_start", 0)),
            line_end=int(d.get("line_end", 0)),
        )


@dataclass
class AgentStep:
    """One observation + subsequent action in an agent trajectory.

    `observation` and `action` accept plain text or arbitrary JSON-serializable values.
    `action` represents the action issued *after* observing `observation`.
    """

    step_id: str
    observation: Any
    action: Any = None
    thought: str = ""
    scope: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "observation": self.observation,
            "action": self.action,
            "thought": self.thought,
            "scope": self.scope,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentStep":
        return cls(
            step_id=str(d["step_id"]),
            observation=d.get("observation", ""),
            action=d.get("action"),
            thought=str(d.get("thought", "") or ""),
            scope=d.get("scope"),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass
class AgentEpisode:
    """Ordered sequence of agent steps belonging to one session or task execution."""

    episode_id: str
    steps: List[AgentStep]
    goal: str = ""
    outcome: Outcome = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "goal": self.goal,
            "outcome": self.outcome,
            "metadata": self.metadata,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentEpisode":
        outcome = str(d.get("outcome", "unknown"))
        if outcome not in ("success", "failure", "unknown"):
            outcome = "unknown"
        return cls(
            episode_id=str(d["episode_id"]),
            steps=[AgentStep.from_dict(s) for s in d.get("steps", [])],
            goal=str(d.get("goal", "") or ""),
            outcome=outcome,  # type: ignore[arg-type]
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ProjectedLine:
    """One projected line inside a deterministic stream with exact source byte offsets."""

    line_no: int
    text: str
    norm_key: str
    byte_start: int
    byte_end: int
    is_boundary: bool = False
    heading: str = ""


@dataclass(frozen=True)
class Stream:
    """Adapter projection of one field/view of a step."""

    scope: str
    stream_type: str
    field_path: str
    title: str
    lines: Tuple[ProjectedLine, ...]
    schema_facts: Dict[str, Any] = field(default_factory=dict)
    controls: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryUnit:
    """Immutable compiled memory unit persisted inside a MemCompileStore."""

    unit_id: str
    kind: str
    channel: Channel
    scope: str
    body: str
    witnesses: Tuple[Witness, ...] = ()
    derived_prefix: str = ""
    visits: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        if self.derived_prefix:
            return f"{self.derived_prefix}\n{self.body}"
        return self.body

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "kind": self.kind,
            "channel": self.channel,
            "scope": self.scope,
            "body": self.body,
            "derived_prefix": self.derived_prefix,
            "visits": self.visits,
            "witnesses": [w.to_dict() for w in self.witnesses],
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class SearchHit:
    """One retrieved memory unit with ranking score and channel attribution."""

    unit: MemoryUnit
    score: float
    channel: Channel
    rank: int


@dataclass(frozen=True)
class GrepMatch:
    """One literal match inside the immutable archive with exact byte witness."""

    witness: Witness
    scope: str
    outcome: str
    matched_text: str
    context: str


@dataclass(frozen=True)
class GrepResult:
    """Exact full-archive (or scope-filtered) substring scan result."""

    pattern: str
    status: Literal["FOUND", "ABSENT_IN_ENTIRE_ARCHIVE", "ABSENT_IN_SCOPE", "EMPTY"]
    searched_scope: Optional[str]
    total_matching_steps: int
    total_archive_steps: int
    matches: Tuple[GrepMatch, ...]


@dataclass(frozen=True)
class CoverageAudit:
    """Executable verification report for Theorem 1 (Bigram Completeness)."""

    passed: bool
    scopes_checked: int
    total_source_lines: int
    total_source_pairs: int
    missing_lines: int
    missing_pairs: int
    sample_missing: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "scopes_checked": self.scopes_checked,
            "total_source_lines": self.total_source_lines,
            "total_source_pairs": self.total_source_pairs,
            "missing_lines": self.missing_lines,
            "missing_pairs": self.missing_pairs,
            "sample_missing": list(self.sample_missing),
        }


@dataclass(frozen=True)
class EvidencePacket:
    """Budgeted, channel-stratified verbatim evidence packet ready for an LLM or tool caller."""

    question: str
    hits: Tuple[SearchHit, ...]
    greps: Tuple[GrepResult, ...] = ()
    between_spans: Tuple[Dict[str, Any], ...] = ()
    omitted_unit_ids: Tuple[str, ...] = ()
    char_count: int = 0
    is_procedural: bool = False

    def to_prompt_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "question": self.question,
            "verified_evidence_units": [
                {
                    "unit_id": h.unit.unit_id,
                    "channel": h.channel,
                    "kind": h.unit.kind,
                    "scope": h.unit.scope,
                    "witnesses": [w.to_dict() for w in h.unit.witnesses[:2]],
                    "derived_anchor": h.unit.derived_prefix or None,
                    "verbatim_evidence": h.unit.body,
                }
                for h in self.hits
            ],
        }
        if self.greps:
            payload["exact_archive_greps"] = [
                {
                    **({"pattern": g.pattern} if g.pattern else {}),
                    "status": g.status,
                    **({"searched_scope": g.searched_scope} if g.searched_scope else {}),
                    "total_matching_steps": g.total_matching_steps,
                    "total_archive_steps": g.total_archive_steps,
                    "matches": [
                        {
                            "witness": m.witness.to_dict(),
                            "scope": m.scope,
                            "outcome": m.outcome,
                            "context": m.context,
                        }
                        for m in g.matches
                    ],
                }
                for g in self.greps
            ]
        if self.between_spans:
            payload["between_spans"] = list(self.between_spans)
        if self.omitted_unit_ids:
            payload["omitted_by_budget"] = len(self.omitted_unit_ids)
        return payload


@dataclass(frozen=True)
class Answer:
    """Grounded reader output with citations, abstention flag, and usage metrics."""

    text: str
    reasoning: str
    abstained: bool
    citations: Tuple[Witness, ...]
    packet: EvidencePacket
    verifier_triggered: bool = False
    usage: Dict[str, Any] = field(default_factory=dict)
