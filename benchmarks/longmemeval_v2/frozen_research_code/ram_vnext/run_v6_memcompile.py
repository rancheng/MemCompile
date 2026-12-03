"""Unified benchmark runner for MemCompile-V6 (Lossless Full-Archive Atomic Write-Compilation & Verify-and-Prune).

Arms:
  - v6_atomic_1call       : Full-archive lossless bigram-complete store (ALL lines 1..N) + stratified retrieval + 1-call answerer
  - v6_atomic_verify      : Full-archive atomic store + In-Loop Obligation Verification & Noise Pruning + Gap-Fill -> fresh-context answerer
  - v6_anchored_1call     : Write-time Semantic Surface Anchors (Compute-for-Context) + full-archive store + 1-call answerer
  - v6_anchored_verify    : Write-time Semantic Surface Anchors + full-archive store + Verify-and-Augment reader
  - v6_full_1call         : Dual-Axis Write-Time Compilation (Axis 1 Surface Anchors + Axis 2 Recursive Playbooks/SOPs) + 1-call answerer
  - v6_full_verify        : Dual-Axis Write-Time Compilation + Additive Verify-and-Augment reader (FULL MEMCOMPILE-V6.2)
  - v6_atomic_arwc_verify : Full-archive atomic store + Verified ARWC Depth>=1 recursive synthesis units + Verify-and-Prune reader
  - Plus baseline pass-throughs for unified split evaluation:
      hybrid_rerank_raw, hybrid_rerank_cot, v2_prose_recursive, raw_agent_v3_ctrl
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
from ram_vnext.v4_memory import V4CompiledIndex
from ram_vnext.v5_arwc import ARWCMemoryGraph
from ram_vnext.v6_memcompile import V6AtomicMemoryStore, V6VerifyPruneReader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="data/_downloads/longmemeval_v2")
    ap.add_argument("--domain", required=True, choices=["enterprise", "web"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--backend", default="openai", choices=["codex", "openai", "anthropic"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--arwc-store-model", default="", help="Optional model name for prebuilt ARWC D2 graph")
    ap.add_argument("--effort", default="")
    ap.add_argument("--tag", default="v60")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write-workers", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=9)
    ap.add_argument("--max-packet-chars", type=int, default=18500)
    ap.add_argument("--arms", nargs="+", default=["v6_full_1call", "v6_full_verify"])
    ap.add_argument("--v2-out-dir", default="outputs/ram_vnext_v2")
    ap.add_argument("--v3-out-dir", default="outputs/ram_vnext_v3")
    ap.add_argument("--v4-out-dir", default="outputs/ram_vnext_v4")
    ap.add_argument("--v5-out-dir", default="outputs/ram_vnext_v5")
    ap.add_argument("--out-dir", default="outputs/ram_vnext_v6")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--rebuild-store", action="store_true")
    args = ap.parse_args()

    safe_model = args.model.replace("/", "__")
    arwc_model = (args.arwc_store_model or args.model).replace("/", "__")
    v2_dom = Path(args.v2_out_dir) / args.domain
    v3_dom = Path(args.v3_out_dir) / args.domain
    v4_dom = Path(args.v4_out_dir) / args.domain
    v5_dom = Path(args.v5_out_dir) / args.domain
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
    raw_bytes = sum(len(s.axtree.encode("utf-8")) for t in trajs for s in t.states)
    print(f"[v6/memcompile] domain={args.domain} split={split_stem} n={len(questions)} raw_axtree_MB={raw_bytes/1e6:.2f} arms={args.arms}", flush=True)

    t0 = time.perf_counter()
    archive = V2Archive(trajs, use_dense=True, use_reranker=True, low_vram=args.low_vram, cache_dir=v2_dom / "emb_cache")
    print(f"[v6/memcompile] archive ready in {time.perf_counter() - t0:.1f}s", flush=True)

    needs_v6 = any(a.startswith("v6_") for a in args.arms)
    needs_anchored = any(a in ("v6_anchored_1call", "v6_anchored_verify") for a in args.arms)
    needs_full = any(a in ("v6_full_1call", "v6_full_verify") for a in args.arms)
    needs_arwc = "v6_atomic_arwc_verify" in args.arms

    det_index: Optional[V3DeterministicIndex] = None
    compiled: Optional[V4CompiledIndex] = None
    store_base: Optional[V6AtomicMemoryStore] = None
    store_anchored: Optional[V6AtomicMemoryStore] = None
    store_full: Optional[V6AtomicMemoryStore] = None
    store_arwc: Optional[V6AtomicMemoryStore] = None

    if needs_v6:
        det_path = v3_dom / f"{args.domain}_det.v3.json"
        det_index = V3DeterministicIndex.load(det_path, archive) if det_path.exists() else V3DeterministicIndex.build(archive)
        if not det_path.exists():
            det_index.save(det_path)
        comp_path = v4_dom / f"{args.domain}_v4_compiled.json"
        compiled = V4CompiledIndex.load(comp_path, archive) if comp_path.exists() else V4CompiledIndex.build(archive, det_index)
        if not comp_path.exists():
            compiled.save(comp_path)

        if any(a in ("v6_atomic_1call", "v6_atomic_verify") for a in args.arms) or args.build_only:
            p_base = out_dir / f"{args.domain}_v6_atomic.json"
            if p_base.exists() and not args.rebuild_store:
                store_base = V6AtomicMemoryStore.load(p_base, archive)
                print(f"[v6/memcompile] loaded {p_base.name}: stats={store_base.build_stats} bytes={p_base.stat().st_size:,}", flush=True)
            else:
                store_base = V6AtomicMemoryStore.build(archive, det_index, compiled)
                store_base.save(p_base)
                print(
                    f"[v6/memcompile] built {p_base.name}: stats={store_base.build_stats} "
                    f"bytes={p_base.stat().st_size:,} ({100*p_base.stat().st_size/max(1,raw_bytes):.1f}% of raw)",
                    flush=True,
                )
            t_idx = time.perf_counter()
            store_base.attach_neural_index(archive)
            print(f"[v6/memcompile] base neural index attached in {time.perf_counter() - t_idx:.1f}s", flush=True)

        if needs_anchored:
            p_anc = out_dir / f"{args.domain}_v6_anchored_{safe_model}.json"
            if p_anc.exists() and not args.rebuild_store:
                store_anchored = V6AtomicMemoryStore.load(p_anc, archive)
                print(f"[v6/memcompile] loaded {p_anc.name}: stats={store_anchored.build_stats} bytes={p_anc.stat().st_size:,}", flush=True)
            else:
                store_anchored = V6AtomicMemoryStore.build(archive, det_index, compiled)
                wcache = out_dir / f"write_v6_anchor_cache_{safe_model}.jsonl"
                wllm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=str(wcache), budget=None, timeout=180, max_retries=3)
                print(f"[v6/memcompile] compiling Write-Time Semantic Surface Anchors ({len(compiled.surface_manifests)} surfaces)...", flush=True)
                astats = store_anchored.enrich_surface_anchors(compiled, wllm, workers=args.write_workers)
                store_anchored.save(p_anc)
                print(f"[v6/memcompile] built {p_anc.name}: anchor_stats={astats} bytes={p_anc.stat().st_size:,}", flush=True)
            t_idx = time.perf_counter()
            store_anchored.attach_neural_index(archive)
            print(f"[v6/memcompile] anchored neural index attached in {time.perf_counter() - t_idx:.1f}s", flush=True)

        if needs_full:
            p_full = out_dir / f"{args.domain}_v6_full_{safe_model}.json"
            if p_full.exists() and not args.rebuild_store:
                store_full = V6AtomicMemoryStore.load(p_full, archive)
                print(f"[v6/memcompile] loaded {p_full.name}: stats={store_full.build_stats} bytes={p_full.stat().st_size:,}", flush=True)
            else:
                store_full = V6AtomicMemoryStore.build(archive, det_index, compiled)
                acache = out_dir / f"write_v6_anchor_cache_{safe_model}.jsonl"
                allm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=str(acache), budget=None, timeout=180, max_retries=3)
                print(f"[v6/memcompile] Axis 1: compiling Write-Time Semantic Surface Anchors ({len(compiled.surface_manifests)} surfaces, cached)...", flush=True)
                astats = store_full.enrich_surface_anchors(compiled, allm, workers=args.write_workers)
                print(
                    f"[v6/memcompile] Axis 1 done: anchored={astats['surfaces_anchored']}/{astats['surfaces_total']} "
                    f"tagged={astats['units_tagged']} wall={astats['wall_s']}s",
                    flush=True,
                )
                pcache = out_dir / f"write_v6_playbook_cache_{safe_model}.jsonl"
                pllm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=str(pcache), budget=None, timeout=240, max_retries=3)
                print(f"[v6/memcompile] Axis 2: compiling 2-Pass Recursive Procedural Playbooks & SOPs ({len(trajs)} trajs)...", flush=True)
                pstats = store_full.enrich_recursive_playbooks(archive, pllm, workers=args.write_workers)
                store_full.save(p_full)
                print(
                    f"[v6/memcompile] Axis 2 done: playbooks={pstats['playbook_units']} multi_clusters={pstats['multi_clusters']} "
                    f"sops={pstats['sop_units']} matrix={pstats['matrix_units']} wall={pstats['wall_s']}s bytes={p_full.stat().st_size:,}",
                    flush=True,
                )
            t_idx = time.perf_counter()
            store_full.attach_neural_index(archive)
            print(f"[v6/memcompile] full dual-axis neural index attached in {time.perf_counter() - t_idx:.1f}s", flush=True)

        if needs_arwc:
            arwc_path = v5_dom / f"{args.domain}_arwc_d2_{arwc_model}.json"
            arwc_graph = ARWCMemoryGraph.load(arwc_path, archive)
            p_arwc = out_dir / f"{args.domain}_v6_atomic_arwc_{arwc_model}.json"
            if p_arwc.exists() and not args.rebuild_store:
                store_arwc = V6AtomicMemoryStore.load(p_arwc, archive)
                print(f"[v6/memcompile] loaded {p_arwc.name}: stats={store_arwc.build_stats} bytes={p_arwc.stat().st_size:,}", flush=True)
            else:
                store_arwc = V6AtomicMemoryStore.build(archive, det_index, compiled, arwc_graph=arwc_graph)
                store_arwc.save(p_arwc)
                print(f"[v6/memcompile] built {p_arwc.name}: stats={store_arwc.build_stats} bytes={p_arwc.stat().st_size:,}", flush=True)
            t_idx = time.perf_counter()
            store_arwc.attach_neural_index(archive)
            print(f"[v6/memcompile] arwc neural index attached in {time.perf_counter() - t_idx:.1f}s", flush=True)

    v2_rec_store: Optional[V2MemoryStore] = None
    if "v2_prose_recursive" in args.arms:
        v2_rec_path = v2_dom / f"{args.domain}_recursive_gpt-6.2-sol.store.json"
        v2_rec_store = V2MemoryStore.load(v2_rec_path)
        archive.directory_index(v2_rec_store, "recursive")

    if args.build_only:
        print("[v6/memcompile] build-only complete.", flush=True)
        return

    read_cache = out_dir / f"read_v6_cache_{safe_model}.jsonl"
    judge_cache = v3_dom / f"judge_v3_llm_cache_{safe_model}.jsonl"
    model_tag = f"{safe_model}.{args.tag}"

    for arm in args.arms:
        out_path = out_dir / f"{split_stem}__{arm}__{model_tag}.scored.jsonl"
        done = load_done_ids(out_path)
        todo = [q for q in questions if q.qid not in done]
        print(f"\n[v6/memcompile] >>> ARM={arm} (done={len(done)}/{len(questions)}, todo={len(todo)})", flush=True)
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
            assert det_index is not None
            if arm == "v6_atomic_1call":
                assert store_base is not None
                return V6VerifyPruneReader(archive, det_index, store_base, local.read_llm, verify_loop=False, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_atomic_verify":
                assert store_base is not None
                return V6VerifyPruneReader(archive, det_index, store_base, local.read_llm, verify_loop=True, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_anchored_1call":
                assert store_anchored is not None
                return V6VerifyPruneReader(archive, det_index, store_anchored, local.read_llm, verify_loop=False, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_anchored_verify":
                assert store_anchored is not None
                return V6VerifyPruneReader(archive, det_index, store_anchored, local.read_llm, verify_loop=True, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_full_1call":
                assert store_full is not None
                return V6VerifyPruneReader(archive, det_index, store_full, local.read_llm, verify_loop=False, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_full_verify":
                assert store_full is not None
                return V6VerifyPruneReader(archive, det_index, store_full, local.read_llm, verify_loop=True, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
            if arm == "v6_atomic_arwc_verify":
                assert store_arwc is not None
                return V6VerifyPruneReader(archive, det_index, store_arwc, local.read_llm, verify_loop=True, top_k=args.top_k, max_packet_chars=args.max_packet_chars), local.read_llm, local.judge_llm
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
                "verifier_triggered": bool(res.get("verifier_triggered", False)),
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
        avg_pkt = sum(int(r.get("final_packet_char_count", 0)) for r in final_rows) / max(1, len(final_rows))
        print(
            f"[v6/memcompile] >>> DONE {arm}: ALL={ok}/{len(final_rows)} ({100*ok/max(1,len(final_rows)):.1f}%) | "
            f"DET={det_ok}/{len(det)} ({100*det_ok/max(1,len(det)):.1f}%) | ABS={abs_ok}/{len(abs_)} ({100*abs_ok/max(1,len(abs_)):.1f}%) | "
            f"avg_calls={avg_calls:.2f} avg_pkt={avg_pkt:.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
