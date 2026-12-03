"""Browser accessibility-tree (AXTree) adapter with chrome denoising and schema/control extraction."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

from ..models import AgentEpisode, AgentStep, ProjectedLine, Stream
from .base import flatten_fields, line_byte_spans

_CHROME_ATTR_RE = re.compile(r"\s+(?:focused=false|clickable|hasPopup=false|visible)\b")
_EMPTY_WRAPPER_RE = re.compile(
    r"^(?:\[[\w-]+\]\s*)?(?:generic|none|LayoutTable\w*|LineBreak|InlineTextBox|presentation|group)"
    r"\s*(?:''|\"\")?(?:\s+(?:clickable|focused=\w+|visible|required=\w+|expanded=\w+|hasPopup=\w+|selected=\w+))*$",
    re.I,
)
_NODE_ID_RE = re.compile(r"\[[\w-]+\]\s*")
_BOUNDARY_ROLES = frozenset({
    "heading", "dialog", "tablist", "table", "grid", "form", "toolbar", "main", "tabpanel", "fieldset",
})
_CONTROL_ROLES = frozenset({
    "button", "menuitem", "link", "option", "checkbox", "radio", "textbox", "combobox", "tab", "dialog", "switch",
})
_FIELD_ROLES = frozenset({"textbox", "combobox", "checkbox", "radio", "spinbutton", "searchbox", "listbox", "switch"})


class BrowserAXTreeAdapter:
    """Projects browser/enterprise AXTree snapshots across ALL lines 1..N (zero 6k truncation!)."""

    name = "browser"
    version = "1.0"

    def __init__(self, *, skip_chrome: bool = True):
        self.skip_chrome = skip_chrome

    def project(self, episode: AgentEpisode, step: AgentStep) -> Iterable[Stream]:
        scope = (step.scope or step.metadata.get("route") or step.metadata.get("url") or "page").strip()
        fields = flatten_fields(step.observation, prefix="observation")
        out: List[Stream] = []
        for fpath, text in fields:
            spans = line_byte_spans(text)
            if not spans:
                continue
            raw_lines = [x[1] for x in spans]
            chrome_mask = [False] * len(raw_lines)
            if self.skip_chrome and len(raw_lines) > 60:
                i = 0
                while i < len(raw_lines):
                    stripped = raw_lines[i].lstrip(" \t")
                    body = _NODE_ID_RE.sub("", stripped, count=1)
                    if re.match(r"^(?:navigation|banner)\b", body, re.I):
                        depth = len(raw_lines[i][: len(raw_lines[i]) - len(stripped)].expandtabs(8))
                        j = i + 1
                        while j < len(raw_lines):
                            sj = raw_lines[j].lstrip(" \t")
                            if sj:
                                dj = len(raw_lines[j][: len(raw_lines[j]) - len(sj)].expandtabs(8))
                                if dj <= depth:
                                    break
                            j += 1
                        if 10 <= (j - i) <= int(0.65 * len(raw_lines)):
                            for k in range(i, j):
                                chrome_mask[k] = True
                        i = j
                    else:
                        i += 1

            first_ln = raw_lines[0] if raw_lines else ""
            m_rt = re.search(r"RootWebArea\s+['\"]([^'\"]+)['\"]", first_ln)
            root_title = m_rt.group(1)[:90] if m_rt else str(step.metadata.get("title", scope))[:90]

            proj: List[ProjectedLine] = []
            controls: List[str] = []
            tabs: List[str] = []
            columns: List[str] = []
            form_fields: List[Dict[str, Any]] = []
            prev_lbl = None

            for idx, (lno, raw, b0, b1) in enumerate(spans):
                if chrome_mask[idx]:
                    continue
                s = raw.strip()
                if not s or _EMPTY_WRAPPER_RE.match(s):
                    continue
                clean = _CHROME_ATTR_RE.sub("", raw).rstrip()
                lead = len(clean) - len(clean.lstrip(" \t"))
                indent = " " * min(6, lead // 2)
                body = _NODE_ID_RE.sub("", clean.lstrip(" \t"), count=1)
                m_st = re.match(r"^StaticText\s+['\"](.+?)['\"]\s*$", body)
                if m_st and prev_lbl and m_st.group(1) == prev_lbl:
                    continue
                m_lbl = re.search(r"['\"]([^'\"]+)['\"]", body)
                lbl = m_lbl.group(1) if m_lbl else ""
                prev_lbl = lbl or None
                role_m = re.match(r"^([A-Za-z][\w-]*)", body)
                role = role_m.group(1).casefold() if role_m else ""

                if role in _CONTROL_ROLES and lbl:
                    ctrl_s = f"{role} '{lbl}'"
                    if ctrl_s not in controls:
                        controls.append(ctrl_s)
                if role == "tab" and lbl and lbl not in tabs:
                    tabs.append(lbl)
                if role == "columnheader" and lbl and lbl not in columns:
                    columns.append(lbl)
                if role in _FIELD_ROLES and lbl:
                    flags = [
                        fl
                        for fl in ("required", "readonly", "disabled", "checked")
                        if re.search(rf"\b{fl}=true\b", body, re.I)
                    ]
                    form_fields.append({"role": role, "label": lbl, "flags": flags})

                norm_key = re.sub(r"\s+", " ", body).strip().casefold()
                disp = f"L{lno}: {indent}{body}"
                proj.append(
                    ProjectedLine(
                        line_no=lno,
                        text=disp,
                        norm_key=norm_key,
                        byte_start=b0,
                        byte_end=b1,
                        is_boundary=(role in _BOUNDARY_ROLES),
                        heading=disp[:80] if role == "heading" else "",
                    )
                )

            schema_facts: Dict[str, Any] = {}
            if tabs:
                schema_facts["tabs"] = tabs
            if columns:
                schema_facts["columns"] = columns
            if form_fields:
                schema_facts["form_fields"] = form_fields

            if proj:
                out.append(
                    Stream(
                        scope=scope,
                        stream_type="axtree",
                        field_path=fpath,
                        title=root_title,
                        lines=tuple(proj),
                        schema_facts=schema_facts,
                        controls=tuple(controls),
                    )
                )
        return out
