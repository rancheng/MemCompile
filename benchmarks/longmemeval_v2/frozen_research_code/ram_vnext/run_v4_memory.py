"""Benchmark runner for Hook-RAM v4 (Lossless Schema-Compiled Recursive Memory).

Supports:
  - v4_det_only   : Levels 0-2 Compiled Surface Manifests + Causal Diffs + Digests + Symbol Probe (0 offline LLM calls)
  - v4_one_pass   : v4_det_only + Pass-1 validated episode hooks (resolved strictly to verbatim diffs & digests)
  - v4_recursive  : v4_det_only + Pass-1 + Pass-2 validated relational joins (resolved strictly to verbatim branch diffs)
  - Plus fair baselines: hybrid_rerank_raw, v2_prose_recursive, raw_agent_v3_ctrl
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
from ram_vnext.v2_bench import V2Question, load_v2_small
from ram_vnext.v2_ram import V2Archive, V2MemoryStore, V2RecursiveReader, run_v2_single_shot_rag, score_v2_result
from ram_vnext.v3_compiler import V3DeterministicIndex, V3HookStore, V3RecursiveHookWriter
from ram_vnext.v3_reader import V3HookReader
from ram_vnext.v4_memory import V4CompiledIndex, V4CompiledReader, _V4_ANSWER_SYS
from ram_vnext.v2_ram import _Calls


def run_hybrid_rag_v4prompt(q: V2Question, archive: V2Archive, read_llm: LLMClient) -> Dict[str, Any]:
    """Fairness control: identical top-10 hybrid+rerank raw RAG using the EXACT same _V4_ANSWER_SYS prompt."""
    t0 = time.perf_counter()
    hits = archive.raw_index.search_raw(q.question, top_k=10, mode="hybrid_rerank", rerank_pool=40)
    evidence, used = [], 0
    fetched = []
    for h in hits:
        txt = h.text[:6000]
        if used + len(txt) > 34_000 and evidence:
            break
        used += len(txt)
        tid = h.meta.get("traj_id", "")
        idx = h.meta.get("state_index", 0)
        fetched.append({"traj_id": tid, "state_index": idx})
        evidence.append({"traj_id": tid, "state_index": idx, "route": h.meta.get("canonical_route", ""), "text": txt})
    packet = {"question": q.question, "raw_retrieved_states": evidence}
    calls = _Calls(read_llm)
    final = calls.object(_V4_ANSWER_SYS, packet, 1600)
    final = final if isinstance(final, dict) else {}
    raw_ans = final.get("answer", final.get("pred_answer", ""))
    raw_ans = "" if raw_ans is None else str(raw_ans).strip()
    boxed = raw_ans if ("\\boxed{" in raw_ans or not raw_ans) else f"\\boxed{{{raw_ans}}}"
    abstain = final.get("pred_abstained", final.get("abstained", False))
    return {
        "answer": boxed,
        "pred_answer": boxed,
        "raw_answer": raw_ans,
        "pred_abstained": abstain is True or not raw_ans,
        "cited_states": final.get("cited_states", []),
        "fetched_states": fetched,
        "tool_counts": {"search_raw": 1},
        "online_ledger": calls.ledger.to_dict(),
        "online_wall_s": time.perf_counter() - t0,
        "step0_wall_s": 0.0,
        "n_router_steps": 0,
        "direct_commit_step1": True,
        "final_packet_char_count": len(json.dumps(packet, ensure_ascii=False)),
    }


def load_done_ids(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                done[str(row["question_id"])] = row
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="data/_downloads/longmemeval_v2")
    ap.add_argument("--domain", required=True, choices=["enterprise", "web"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--backend", default="openai", choices=["codex", "openai", "anthropic"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--store-model", default="", help="Optional writer model for prebuilt V3HookStore / V2MemoryStore")
    ap.add_argument("--effort", default="")
    ap.add_argument("--max-steps", type=int, default=2, help="0 = 1-call compiled answer; 2 or 6 = recursive drill-down")
    ap.add_argument("--tag", default="v40")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write-workers", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=["v4_det_only", "v4_one_pass", "v4_recursive"])
    ap.add_argument("--v2-out-dir", default="outputs/ram_vnext_v2")
    ap.add_argument("--v3-out-dir", default="outputs/ram_vnext_v3")
    ap.add_argument("--out-dir", default="outputs/ram_vnext_v4")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    safe_model = args.model.replace("/", "__")
    store_model = (args.store_model or args.model).replace("/", "__")
    v2_dom = Path(args.v2_out_dir) / args.domain
    v3_dom = Path(args.v3_out_dir) / args.domain
    out_dir = Path(args.out_dir) / args.domain
    v3_dom.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_stem = Path(args.split).stem
    qids = json.loads(Path(args.split).read_text(encoding="utf-8"))
    assert len(qids) == len(set(qids)), "Duplicate question IDs in split!"

    all_qs, trajs_by_dom = load_v2_small(args.v2_dir, domains=(args.domain,), text_only=True)
    by_id = {q.qid: q for q in all_qs}
    questions: List[V2Question] = [by_id[qid] for qid in qids]
    trajs = trajs_by_dom[args.domain]
    print(f"[v4] domain={args.domain} split={split_stem} n={len(questions)} max_steps={args.max_steps} arms={args.arms}", flush=True)

    t0 = time.perf_counter()
    archive = V2Archive(trajs, use_dense=True, use_reranker=True, low_vram=args.low_vram, cache_dir=v2_dom / "emb_cache")
    print(f"[v4] archive ready in {time.perf_counter() - t0:.1f}s", flush=True)

    needs_v4 = any(a.startswith("v4_") for a in args.arms)
    det_index: Optional[V3DeterministicIndex] = None
    compiled: Optional[V4CompiledIndex] = None

    if needs_v4:
        det_path = v3_dom / f"{args.domain}_det.v3.json"
        if det_path.exists():
            det_index = V3DeterministicIndex.load(det_path, archive)
        else:
            det_index = V3DeterministicIndex.build(archive)
            det_index.save(det_path)
        comp_path = out_dir / f"{args.domain}_v4_compiled.json"
        if comp_path.exists():
            tc = time.perf_counter()
            compiled = V4CompiledIndex.load(comp_path, archive)
            print(f"[v4] loaded compiled index in {time.perf_counter() - tc:.1f}s ({compiled.build_stats})", flush=True)
        else:
            tc = time.perf_counter()
            compiled = V4CompiledIndex.build(archive, det_index)
            compiled.save(comp_path)
            print(f"[v4] built compiled index in {time.perf_counter() - tc:.1f}s ({compiled.build_stats}, bytes={comp_path.stat().st_size:,})", flush=True)
        compiled.attach_neural_indexes(archive)

    v2_rec_store: Optional[V2MemoryStore] = None
    if "v2_prose_recursive" in args.arms:
        v2_rec_path = v2_dom / f"{args.domain}_recursive_{store_model}.store.json"
        v2_rec_store = V2MemoryStore.load(v2_rec_path)
        archive.directory_index(v2_rec_store, "recursive")
        print(f"[v4] loaded v2 prose recursive store ({v2_rec_path.name})", flush=True)

    one_store: Optional[V3HookStore] = None
    rec_store: Optional[V3HookStore] = None
    if any(a in ("v4_one_pass", "v4_recursive") for a in args.arms):
        assert det_index is not None
        one_path = v3_dom / f"{args.domain}_one_pass_{store_model}.v3.store.json"
        rec_path = v3_dom / f"{args.domain}_recursive_{store_model}.v3.store.json"
        write_cache = v3_dom / f"write_v3_llm_cache_{store_model}.jsonl"
        wllm = LLMClient(args.backend, args.model, effort=args.effort, cache_path=write_cache, budget=None, timeout=240, max_retries=3)
        writer = V3RecursiveHookWriter(wllm, workers=args.write_workers)
        if one_path.exists():
            one_store = V3HookStore.load(one_path, archive)
            print(f"[v4] loaded one_pass hook store ({one_path.name}, ep={len(one_store.episode_hooks)})", flush=True)
        else:
            tw = time.perf_counter()
            one_store = writer.build(archive, det_index, mode="one_pass")
            one_store.write_stats["wall_s"] = time.perf_counter() - tw
            one_store.save(one_path)
            print(f"[v4] built one_pass hook store in {one_store.write_stats['wall_s']:.1f}s ({one_store.write_stats})", flush=True)
        if "v4_recursive" in args.arms:
            if rec_path.exists():
                rec_store = V3HookStore.load(rec_path, archive)
                print(f"[v4] loaded recursive hook store ({rec_path.name}, ep={len(rec_store.episode_hooks)}, rel={len(rec_store.relational_hooks)})", flush=True)
            else:
                tw = time.perf_counter()
                rec_store = writer.build(archive, det_index, mode="recursive", one_pass_store=one_store)
                rec_store.write_stats["wall_s"] = one_store.write_stats.get("wall_s", 0.0) + (time.perf_counter() - tw)
                rec_store.save(rec_path)
                print(f"[v4] built recursive hook store in {time.perf_counter() - tw:.1f}s ({rec_store.write_stats})", flush=True)

    if args.build_only:
        print("[v4] build-only complete.", flush=True)
        return

    if one_store is not None and "v4_one_pass" in args.arms:
        one_store.attach_neural_index(archive)
    if rec_store is not None and "v4_recursive" in args.arms:
        rec_store.attach_neural_index(archive)

    read_cache = out_dir / f"read_v4_llm_cache_{safe_model}.jsonl"
    judge_cache = v3_dom / f"judge_v3_llm_cache_{safe_model}.jsonl"
    step_suffix = f"s{args.max_steps}"
    model_tag = f"{safe_model}.{args.tag}.{step_suffix}"

    for arm in args.arms:
        out_path = out_dir / f"{split_stem}__{arm}__{model_tag}.scored.jsonl"
        done = load_done_ids(out_path)
        todo = [q for q in questions if q.qid not in done]
        print(f"\n[v4] >>> ARM={arm} max_steps={args.max_steps} (done={len(done)}/{len(questions)}, todo={len(todo)})", flush=True)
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
                return V2RecursiveReader(archive, v2_rec_store, local.read_llm, store_mode="recursive", use_verifier=False, reader_mode="recursive", max_steps=max(1, args.max_steps), mode="hybrid_rerank"), local.read_llm, local.judge_llm
            if arm == "raw_agent_v3_ctrl":
                return V3HookReader(archive, local.read_llm, arm_mode="raw_ctrl", max_steps=max(2, args.max_steps), mode="hybrid_rerank", rerank_pool=40), local.read_llm, local.judge_llm
            assert det_index is not None and compiled is not None
            store_for_arm = one_store if arm == "v4_one_pass" else (rec_store if arm == "v4_recursive" else None)
            reader = V4CompiledReader(
                archive, det_index, compiled, local.read_llm,
                arm_mode=arm, hook_store=store_for_arm, max_steps=args.max_steps, mode="hybrid_rerank", rerank_pool=40,
            )
            return reader, local.read_llm, local.judge_llm

        def run_one(q: V2Question) -> Dict[str, Any]:
            reader, read_llm, judge_llm = get_clients()
            if arm == "hybrid_rerank_raw":
                res = run_v2_single_shot_rag(q, archive, archive.raw_index, read_llm, mode="hybrid_rerank", top_k=10, rerank_pool=40, max_evidence_chars=36000)
            elif arm == "hybrid_rerank_cot":
                res = run_hybrid_rag_v4prompt(q, archive, read_llm)
            elif arm == "v2_prose_recursive":
                res = reader.run(q)
            else:
                res = reader.answer(q, max_steps=args.max_steps if arm.startswith("v4_") else max(2, args.max_steps))
            sc = score_v2_result(q, res, judge_llm=judge_llm)
            row = {
                "arm": arm,
                "max_steps": args.max_steps,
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
                "step0_wall_s": float(res.get("step0_wall_s", 0.0)),
                "n_router_steps": int(res.get("n_router_steps", 0)),
                "direct_commit_step1": bool(res.get("direct_commit_step1", False)),
                "tool_counts": res.get("tool_counts", {}),
                "final_packet_char_count": int(res.get("final_packet_char_count", 0)),
            }
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tag = "OK" if row["correct"] else "XX"
            calls_n = len((row["online_ledger"] or {}).get("call_log") or [])
            print(f"  [{arm}/{step_suffix}] {tag} {q.qid} ({q.question_type:<23}) calls={calls_n} pkt={row['final_packet_char_count']:5d} t={row['online_wall_s']:.1f}s", flush=True)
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
            f"[v4] >>> DONE {arm}/{step_suffix}: ALL={ok}/{len(final_rows)} ({100*ok/max(1,len(final_rows)):.1f}%) | "
            f"DET={det_ok}/{len(det)} ({100*det_ok/max(1,len(det)):.1f}%) | ABS={abs_ok}/{len(abs_)} ({100*abs_ok/max(1,len(abs_)):.1f}%) | avg_calls={avg_calls:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
