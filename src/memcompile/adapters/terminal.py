"""Terminal, CI, and coding-agent adapter preserving exact indentation, case, blank lines, and +/- diffs."""
from __future__ import annotations

import re
from typing import Iterable, List

from ..models import AgentEpisode, AgentStep, ProjectedLine, Stream
from .base import flatten_fields, line_byte_spans

_BOUNDARY_RE = re.compile(
    r"^(?:={3,}|-{3,}|diff --git |@@ |FAILURES|ERRORS|FAILED |ERROR |Traceback |File \"|def |class )"
)


class TerminalLogAdapter:
    """Lossless adapter for SWE/CLI coding agents, pytest logs, git diffs, and shell transcripts.

    Unlike browser AXTree denoising, TerminalLogAdapter preserves exact leading indentation,
    case sensitivity, blank lines, and `+`/`-` unified diff prefixes in the normalized key so
    meaningful Python indentation or patch changes are NEVER collapsed.
    """

    name = "terminal"
    version = "1.0"

    def project(self, episode: AgentEpisode, step: AgentStep) -> Iterable[Stream]:
        scope = (step.scope or step.metadata.get("repo") or step.metadata.get("cwd") or "terminal").strip()
        fields = flatten_fields(step.observation, prefix="observation")
        streams: List[Stream] = []
        for fpath, text in fields:
            spans = line_byte_spans(text)
            lines: List[ProjectedLine] = []
            for lno, raw, b0, b1 in spans:
                # Preserve indentation, case, blank lines, and +/- diff markers verbatim!
                is_bnd = bool(_BOUNDARY_RE.match(raw.lstrip()))
                heading = raw.strip()[:80] if is_bnd else ""
                lines.append(
                    ProjectedLine(
                        line_no=lno,
                        text=raw,
                        norm_key=raw,
                        byte_start=b0,
                        byte_end=b1,
                        is_boundary=is_bnd,
                        heading=heading,
                    )
                )
            if lines:
                streams.append(
                    Stream(
                        scope=scope,
                        stream_type="terminal",
                        field_path=fpath,
                        title=str(step.metadata.get("command", fpath))[:90],
                        lines=tuple(lines),
                    )
                )
        return streams
