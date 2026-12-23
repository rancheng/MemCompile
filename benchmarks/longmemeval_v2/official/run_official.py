#!/usr/bin/env python3
"""Run the official LongMemEval-V2 harness on a cached-context memory (or no_retrieval).

Mirrors evaluation/run_eval.py of the official repo (same reader sampling defaults) and adds only
the `cached_context` backend. Usage:
  LME_REPO=/path/to/LongMemEval-V2 python run_official.py --data-root ... --domain web \
      --label memcompile_full --cache packets/web__v6_full_1call.main.jsonl --output-dir runs/...
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

REPO = Path(os.environ["LME_REPO"]).resolve()
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.public_data import materialize_runtime_haystack, materialize_runtime_questions, write_json  # noqa: E402
import cached_context_memory  # noqa: E402,F401  (registers the backend)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--domain", choices=["web", "enterprise"], required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cache", nargs="*", default=None, help="context cache JSONL(s); omit for no_retrieval")
    ap.add_argument("--reader-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--reader-base-url", default="http://localhost:8023/v1")
    ap.add_argument("--max-completion-tokens", type=int, default=20000)
    ap.add_argument("--memory-context-max-tokens", type=int, default=200000)
    ap.add_argument("--reader-max-concurrent-requests", type=int, default=16)
    ap.add_argument("--evaluator-model", default="gpt-6.2-sol")
    ap.add_argument("--evaluator-base-url", default="http://localhost:8031/v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--question-ids-file", default=None, help="JSON list of question ids to run (subset)")
    args = ap.parse_args()
    data_root = Path(args.data_root).resolve(); out = Path(args.output_dir).resolve()
    rt = out / "runtime_inputs"; rt.mkdir(parents=True, exist_ok=True)
    qs = materialize_runtime_questions(data_root=data_root, domain=args.domain, question_ids=(__import__("json").load(open(args.question_ids_file)) if args.question_ids_file else None),
                                       limit=args.limit, output_path=rt / "questions.json")
    materialize_runtime_haystack(data_root=data_root, tier="small", selected_questions=qs, output_path=rt / "haystack.json")
    cfg = ({"memory_type": "cached_context", "memory_params": {"cache_paths": [str(Path(c).resolve()) for c in args.cache]}}
           if args.cache else {"memory_type": "no_retrieval", "memory_params": {}})
    write_json(rt / "memory_config.json", cfg)
    sys.argv = ["evaluation.harness", "--domain", args.domain, "--questions-path", str(rt / "questions.json"),
                "--haystack-path", str(rt / "haystack.json"), "--trajectories-path", str(data_root / "trajectories.jsonl"),
                "--memory-config-path", str(rt / "memory_config.json"), "--output-dir", str(out),
                "--model", args.reader_model, "--base-url", args.reader_base_url, "--api-key-env", "OPENAI_API_KEY",
                "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                "--max-completion-tokens", str(args.max_completion_tokens),
                "--memory-context-max-tokens", str(args.memory_context_max_tokens),
                "--reader-max-concurrent-requests", str(args.reader_max_concurrent_requests),
                "--prompt-build-max-workers", "1",
                "--evaluator-model", args.evaluator_model, "--evaluator-base-url", args.evaluator_base_url,
                "--evaluator-api-key-env", "OPENAI_API_KEY", "--evaluator-reasoning-effort", "medium",
                "--evaluator-max-completion-tokens", "4096"]
    from evaluation.harness import main as harness_main
    harness_main()


if __name__ == "__main__":
    main()
