"""Unified benchmark runner for ARWC Compute-for-Context Scaling Ladder.

Arms:
  - hybrid_rerank_raw  : Frozen v2.1 1-shot dense+rerank RAG (0 offline writes)
  - hybrid_rerank_cot  : Top-10 dense+rerank RAG using EXACT _V4_ANSWER_SYS prompt
  - v2_prose_recursive : Frozen v2.1 blind prose recursive memory (no write tools/reflection)
  - raw_agent_v3_ctrl  : Lossless raw archive navigation (0 offline writes, s2)
  - v4_det_only        : Deterministic compiled structural hooks (0 offline LLM calls)
  - arwc_pass1         : Depth-0 grounded episode writing (no cross-episode reflection)
  - arwc_recursive_d1  : Depth-1 incremental agentic reflect -> tool-verify -> solidify
  - arwc_recursive_d2  : Depth-2 recursive agentic meta-consolidation over Depth-1 graph
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p != _THIS_DIR]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ram_vnext.llm import LLMClient
from ram_vnext.run_v4_memory import load_done_ids, run_hybrid_rag_v4prompt
from ram_vnext.v2_bench import V2Question, load_v2_small
from ram_vnext.v2_ram import V2Archive, V2MemoryStore, V2RecursiveReader, run_v2_single_shot_rag, score_v2_result
from ram_vnext.v3_compiler import V3DeterministicIndex
from ram_vnext.v3_reader import V3HookReader
from ram_vnext.v4_memory import V4CompiledIndex, V4CompiledReader
from ram_vnext.v5_arwc import ARWCMemoryGraph, ARWCReader, ARWCWriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="data/_downloads/longmemeval_v2")
    ap.add_argument("--domain", required=True, choices=["enterprise", "web"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--backend", default="openai", choices=["codex", "openai", "anthropic"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--store-model", default="", help="Optional writer model for prebuilt stores")
    ap.add_argument("--effort", default="")
    ap.add_argument("--tag", default="v50")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write-workers", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=["arwc_pass1", "arwc_recursive_d1", "arwc_recursive_d2"])
    ap.add_argument("--v2-out-dir", default="outputs/ram_vnext_v2")
    ap.add_argument("--v3-out-dir", default="outputs/ram_vnext_v3")
    ap.add_argument("--v4-out-dir", default="outputs/ram_vnext_v4")
    ap.add_argument("--out-dir", default="outputs/ram_vnext_v5")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    safe_model = args.model.replace("/", "__")
    store_model = (args.store_model or args.model).replace("/", "__")
    v2_dom = Path(args.v2_out_dir) / args.domain
    v3_dom = Path(args.v3_out_dir) / args.domain
    v4_dom = Path(args.v4_out_dir) / args.domain
    out_dir = Path(args.out_dir) / args.domain
    for p in (v3_dom, v4_dom, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    split_stem = Path(args.split).stem
    qids = json.loads(Path(args.split).read_text(encoding="utf-8"))
    assert len(qids) == len(set(qids)), "Duplicate question IDs in split!"

    all_qs, trajs_by_dom = load_v2_small(args.v2_dir, domains=(args.domain,), text_only=True)
    by_id = {q.qid: q for q in all_qs}
    questions: List[V2Question] = [by_id[qid] for qid in qids]
    trajs = trajs_by_dom[args.domain]
    print(f"[v5/arwc] domain={args.domain} split={split_stem} n={len(questions)} arms={args.arms}", flush=True)

    t0 = time.perf_counter()
    archive = V2Archive(trajs, use_dense=True, use_reranker=True, low_vram=args.low_vram, cache_dir=v2_dom / "emb_cache")
    print(f"[v5/arwc] archive ready in {time.perf_counter() - t0:.1f}s", flush=True)

    needs_compiled = any(a.startswith(("v4_", "arwc_")) for a in args.arms)
    det_index: Optional[V3DeterministicIndex] = None
    compiled: Optional[V4CompiledIndex] = None
    if needs_compiled:
        det_path = v3_dom / f"{args.domain}_det.v3.json"
        det_index = V3DeterministicIndex.load(det_path, archive) if det_path.exists() else V3DeterministicIndex.build(archive)
        if not det_path.exists():
            det_index.save(det_path)
        comp_path = v4_dom / f"{args.domain}_v4_compiled.json"
        compiled = V4CompiledIndex.load(comp_path, archive) if comp_path.exists() else V4CompiledIndex.build(archive, det_index)
        if not comp_path.exists():
            compiled.save(comp_path)
        compiled.attach_neural_indexes(archive)

    v2_rec_store: Optional[V2MemoryStore] = None
    if "v2_prose_recursive" in args.arms:
        v2_rec_path = v2_dom / f"{args.domain}_recursive_gpt-6.2-sol.store.json"
        v2_rec_store = V2MemoryStore.load(v2_rec_path)
        archive.directory_index(v2_rec_store, "recursive")

    # Build/load ARWC recursive memory graphs (Pass-1 -> Depth-1 -> Depth-2)
    need_d0 = any(a in ("arwc_pass1", "arwc_recursive_d1", "arwc_recursive_d2") for a in args.arms)
    need_d1 = any(a in ("arwc_recursive_d1", "arwc_recursive_d2") for a in args.arms)
    need_d2 = "arwc_recursive_d2" in args.arms

    g0: Optional[ARWCMemoryGraph] = None
    g1: Optional[ARWCMemoryGraph] = None
    g2: Optional[ARWCMemoryGraph] = None

    if need_d0:
        assert det_index is not None and compiled is not None
        p0 = out_dir / f"{args.domain}_arwc_d0_{store_model}.json"
        p1 = out_dir / f"{args.domain}_arwc_d1_{store_model}.json"
        p2 = out_dir / f"{args.domain}_arwc_d2_{store_model}.json"
        wcache = out_dir / f"write_arwc_cache_{store_model}.jsonl"
        wllm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=wcache, budget=None, timeout=240, max_retries=3)
        writer = ARWCWriter(wllm, workers=args.write_workers)

        if p0.exists():
            g0 = ARWCMemoryGraph.load(p0, archive)
            print(f"[v5/arwc] loaded d0 graph ({p0.name}, nodes={len(g0.nodes)}, stats={g0.write_stats})", flush=True)
        else:
            print(f"[v5/arwc] building Depth-0 grounded episode cards ({len(trajs)} trajs)...", flush=True)
            g0 = writer.build_pass1(archive, det_index, compiled)
            g0.save(p0)
            print(f"[v5/arwc] built d0 graph: stats={g0.write_stats} bytes={p0.stat().st_size:,}", flush=True)

        if need_d1:
            if p1.exists():
                g1 = ARWCMemoryGraph.load(p1, archive)
                print(f"[v5/arwc] loaded d1 graph ({p1.name}, nodes={len(g1.nodes)}, stats={g1.write_stats})", flush=True)
            else:
                print(f"[v5/arwc] building Depth-1 incremental agentic reflection & solidification...", flush=True)
                g1 = writer.build_recursive_d1(archive, det_index, compiled, g0)
                g1.save(p1)
                print(f"[v5/arwc] built d1 graph: stats={g1.write_stats} bytes={p1.stat().st_size:,}", flush=True)

        if need_d2:
            if p2.exists():
                g2 = ARWCMemoryGraph.load(p2, archive)
                print(f"[v5/arwc] loaded d2 graph ({p2.name}, nodes={len(g2.nodes)}, stats={g2.write_stats})", flush=True)
            else:
                assert g1 is not None
                print(f"[v5/arwc] building Depth-2 recursive meta-consolidation...", flush=True)
                g2 = writer.build_recursive_d2(archive, det_index, compiled, g1)
                g2.save(p2)
                print(f"[v5/arwc] built d2 graph: stats={g2.write_stats} bytes={p2.stat().st_size:,}", flush=True)

    if args.build_only:
        print("[v5/arwc] build-only complete.", flush=True)
        return

    # Pre-warm neural indexes on main thread before ThreadPoolExecutor
    if g0 is not None and "arwc_pass1" in args.arms:
        g0.attach_neural_index(archive, depth_cap=0)
    if g1 is not None and "arwc_recursive_d1" in args.arms:
        g1.attach_neural_index(archive, depth_cap=1)
    if g2 is not None and "arwc_recursive_d2" in args.arms:
        g2.attach_neural_index(archive, depth_cap=2)

    read_cache = out_dir / f"read_arwc_cache_{safe_model}.jsonl"
    judge_cache = v3_dom / f"judge_v3_llm_cache_{safe_model}.jsonl"
    model_tag = f"{safe_model}.{args.tag}"

    for arm in args.arms:
        out_path = out_dir / f"{split_stem}__{arm}__{model_tag}.scored.jsonl"
        done = load_done_ids(out_path)
        todo = [q for q in questions if q.qid not in done]
        print(f"\n[v5/arwc] >>> ARM={arm} (done={len(done)}/{len(questions)}, todo={len(todo)})", flush=True)
        write_lock = threading.Lock()
        local = threading.local()

        def get_clients():
            if not hasattr(local, "read_llm"):
                local.read_llm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=str(read_cache), timeout=240, max_retries=3)
                local.judge_llm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=str(judge_cache), timeout=180, max_retries=3)
            if arm in ("hybrid_rerank_raw", "hybrid_rerank_cot"):
                return None, local.read_llm, local.judge_llm
            if arm == "v2_prose_recursive":
                assert v2_rec_store is not None
                return V2RecursiveReader(archive, v2_rec_store, local.read_llm, store_mode="recursive", use_verifier=False, reader_mode="recursive", max_steps=2, mode="hybrid_rerank"), local.read_llm, local.judge_llm
            if arm == "raw_agent_v3_ctrl":
                return V3HookReader(archive, local.read_llm, arm_mode="raw_ctrl", max_steps=2, mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            assert det_index is not None and compiled is not None
            if arm == "v4_det_only":
                return V4CompiledReader(archive, det_index, compiled, local.read_llm, arm_mode="v4_det_only", max_steps=0, mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            if arm == "arwc_pass1":
                assert g0 is not None
                return ARWCReader(archive, det_index, compiled, g0, local.read_llm, depth_cap=0, mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            if arm == "arwc_recursive_d1":
                assert g1 is not None
                return ARWCReader(archive, det_index, compiled, g1, local.read_llm, depth_cap=1, mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            if arm == "arwc_recursive_d2":
                assert g2 is not None
                return ARWCReader(archive, det_index, compiled, g2, local.read_llm, depth_cap=2, mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            raise ValueError(f"Unknown arm {arm!r}")

        def run_one(q: V2Question) -> Dict[str, Any]:
            reader, read_llm, judge_llm = get_clients()
            if arm == "hybrid_rerank_raw":
                res = run_v2_single_shot_rag(q, archive, archive.raw_index, read_llm, mode="hybrid_rerank", top_k=10, rerank_pool=40, max_evidence_chars=36000)
            elif arm == "hybrid_rerank_cot":
                res = run_hybrid_rag_v4prompt(q, archive, read_llm)
            elif arm == "v2_prose_recursive":
                res = reader.run(q)
            else:
                res = reader.answer(q)
            sc = score_v2_result(q, res, judge_llm=judge_llm)
            row = {
                "arm": arm,
                "domain": q.domain,
                "environment": q.environment,
                "question_id": q.qid,
                "opaque_id": q.opaque_id,
                "question_type": q.question_type,
                "is_abstention": q.is_abstention,
                "eval_function": q.eval_function,
                "question": q.question,
                "gold_answer": q.answer,
                "answer": res.get("answer", ""),
                "pred_abstained": bool(res.get("pred_abstained", False)),
                "correct": bool(sc["correct"]),
                "score": float(sc["score"]),
                "eval_name": sc.get("eval_name", ""),
                "parsed_answer": sc.get("parsed_answer", ""),
                "judge_reason": sc.get("judge_reason", ""),
                "online_ledger": res.get("online_ledger", {}),
                "online_wall_s": float(res.get("online_wall_s", 0.0)),
                "tool_counts": res.get("tool_counts", {}),
                "final_packet_char_count": int(res.get("final_packet_char_count", 0)),
            }
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tag = "OK" if row["correct"] else "XX"
            calls_n = len((row["online_ledger"] or {}).get("call_log") or [])
            print(f"  [{arm}] {tag} {q.qid} ({q.question_type:<23}) calls={calls_n} pkt={row['final_packet_char_count']:5d} t={row['online_wall_s']:.1f}s", flush=True)
            return row

        if todo:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(run_one, q) for q in todo]
                for fut in as_completed(futs):
                    fut.result()

        final_rows = list(load_done_ids(out_path).values())
        ok = sum(1 for r in final_rows if r["correct"])
        det = [r for r in final_rows if not r["is_abstention"]]
        abs_ = [r for r in final_rows if r["is_abstention"]]
        det_ok = sum(1 for r in det if r["correct"])
        abs_ok = sum(1 for r in abs_ if r["correct"])
        avg_calls = sum(len((r.get("online_ledger") or {}).get("call_log") or []) for r in final_rows) / max(1, len(final_rows))
        print(
            f"[v5/arwc] >>> DONE {arm}: ALL={ok}/{len(final_rows)} ({100*ok/max(1,len(final_rows)):.1f}%) | "
            f"DET={det_ok}/{len(det)} ({100*det_ok/max(1,len(det)):.1f}%) | ABS={abs_ok}/{len(abs_)} ({100*abs_ok/max(1,len(abs_)):.1f}%) | avg_calls={avg_calls:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
