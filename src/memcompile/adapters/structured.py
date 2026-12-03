"""Domain-general structured JSON & plain-text adapter (default)."""
from __future__ import annotations

import re
from typing import Iterable, List

from ..models import AgentEpisode, AgentStep, ProjectedLine, Stream
from .base import flatten_fields, line_byte_spans


class StructuredAdapter:
    """Zero-assumption adapter for plain-text or nested JSON agent observations."""

    name = "structured"
    version = "1.0"

    def project(self, episode: AgentEpisode, step: AgentStep) -> Iterable[Stream]:
        scope = (step.scope or episode.metadata.get("scope") or "default").strip() or "default"
        fields = flatten_fields(step.observation, prefix="observation")
        streams: List[Stream] = []
        for fpath, text in fields:
            spans = line_byte_spans(text)
            lines: List[ProjectedLine] = []
            for lno, raw, b0, b1 in spans:
                stripped = raw.strip()
                if not stripped:
                    continue
                is_bnd = bool(re.match(r"^(?:#{1,6}\s+|===|---|\[[A-Z0-9 _-]+\])", stripped))
                norm = re.sub(r"\s+", " ", stripped).casefold()
                lines.append(
                    ProjectedLine(
                        line_no=lno,
                        text=raw,
                        norm_key=norm,
                        byte_start=b0,
                        byte_end=b1,
                        is_boundary=is_bnd,
                        heading=stripped[:80] if is_bnd else "",
                    )
                )
            if lines:
                streams.append(
                    Stream(
                        scope=scope,
                        stream_type="structured",
                        field_path=fpath,
                        title=str(step.metadata.get("title", fpath))[:90],
                        lines=tuple(lines),
                    )
                )
        return streams
