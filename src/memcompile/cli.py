"""Command-line interface for MemCompile."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .models import AgentEpisode
from .store import MemCompileStore, compile_lossless
from .tools.mcp import MemCompileMCPServer


def load_episodes(path: str | Path) -> List[AgentEpisode]:
    """Load AgentEpisode records from either a JSON file (list or dict) or JSONL file."""
    src = Path(path)
    raw = src.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if src.suffix.lower() == ".jsonl":
        return [AgentEpisode.from_dict(json.loads(line)) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if isinstance(data, list):
        return [AgentEpisode.from_dict(item) for item in data]
    if isinstance(data, dict) and "episodes" in data:
        return [AgentEpisode.from_dict(item) for item in data["episodes"]]
    if isinstance(data, dict):
        return [AgentEpisode.from_dict(data)]
    raise ValueError(f"Unsupported episode file structure in {src}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="memcompile", description="Lossless write-time compilation for agent memory.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("compile", help="Compile episodes JSON/JSONL into a SQLite MemCompileStore.")
    pc.add_argument("input", help="Path to episodes .json or .jsonl")
    pc.add_argument("-o", "--out", required=True, help="Output SQLite store path")
    pc.add_argument("--adapter", default="structured", choices=["structured", "browser", "terminal"])
    pc.add_argument("--window-lines", type=int, default=36)
    pc.add_argument("--overlap-lines", type=int, default=5)
    pc.add_argument("--max-unit-chars", type=int, default=2400)
    pc.add_argument("--extractive-playbooks", action="store_true", help="Also compile offline playbooks and SOPs")

    pa = sub.add_parser("audit", help="Independently verify Theorem 1 (0 missing lines, 0 missing pairs).")
    pa.add_argument("store", help="Path to SQLite store")

    ps = sub.add_parser("search", help="Run 4-channel stratified search on a MemCompileStore.")
    ps.add_argument("store", help="Path to SQLite store")
    ps.add_argument("query", help="Search query")
    ps.add_argument("-k", type=int, default=6)
    ps.add_argument("--scope", default=None)

    pg = sub.add_parser("grep", help="Run exact full-archive literal grep.")
    pg.add_argument("store", help="Path to SQLite store")
    pg.add_argument("literal", help="Literal substring")
    pg.add_argument("--scope", default=None)
    pg.add_argument("--case-sensitive", action="store_true")
    pg.add_argument("--limit", type=int, default=10)

    pm = sub.add_parser("serve-mcp", help="Expose a MemCompileStore as a JSON-RPC 2.0 MCP server on stdio.")
    pm.add_argument("store", help="Path to SQLite store")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compile":
        episodes = load_episodes(args.input)
        store = compile_lossless(
            episodes,
            adapter=args.adapter,
            path=args.out,
            window_lines=args.window_lines,
            overlap_lines=args.overlap_lines,
            max_unit_chars=args.max_unit_chars,
            extractive_playbooks=args.extractive_playbooks,
        )
        audit = store.audit_coverage()
        summary = {
            "store": str(args.out),
            "adapter": store.adapter_name,
            "episodes": len(store.episodes),
            "units": len(store.units),
            "stats": store.stats,
            "coverage_audit": audit.to_dict(),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if audit.passed else 2

    if args.command == "audit":
        store = MemCompileStore.open(args.store)
        audit = store.audit_coverage()
        print(json.dumps(audit.to_dict(), indent=2, ensure_ascii=False))
        return 0 if audit.passed else 2

    if args.command == "search":
        store = MemCompileStore.open(args.store)
        hits = store.search(args.query, k=args.k, scope=args.scope)
        out = [
            {
                "unit_id": h.unit.unit_id,
                "channel": h.channel,
                "kind": h.unit.kind,
                "scope": h.unit.scope,
                "score": round(h.score, 4),
                "body": h.unit.body,
                "witnesses": [w.to_dict() for w in h.unit.witnesses[:2]],
            }
            for h in hits
        ]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.command == "grep":
        store = MemCompileStore.open(args.store)
        res = store.grep_archive(args.literal, scope=args.scope, case_sensitive=args.case_sensitive, limit=args.limit)
        out = {
            "pattern": res.pattern,
            "status": res.status,
            "total_matching_steps": res.total_matching_steps,
            "total_archive_steps": res.total_archive_steps,
            "matches": [
                {
                    "witness": m.witness.to_dict(),
                    "scope": m.scope,
                    "outcome": m.outcome,
                    "matched_text": m.matched_text,
                    "context": m.context,
                }
                for m in res.matches
            ],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve-mcp":
        store = MemCompileStore.open(args.store)
        MemCompileMCPServer(store).serve_stdio()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
