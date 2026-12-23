"""Post-hoc analyses for the MemCompile-V6 paper. NOT part of any frozen manifest.

Two modes, both on the locked splits, both labelled post hoc wherever they are reported:

  packets  Replay retrieval only (mock reader, zero LLM calls) for existing arms and save the exact
           evidence packet each arm hands to the reader, so answer-string recall can be measured.
  qa       Run store-ablation arms with the real reader. Every ablation arm uses the frozen V6
           1-call reader and prompt; only the set of units in the store changes:
             abl_naive_fulldepth   raw lines 1..N, fixed 36-line windows, normalised exact dedup
             abl_denoise_exact     denoised lines, boundary-snapped windows, normalised exact dedup
             abl_ui_bigram         the V6 ui_units alone (bigram gate), no diff/edge/schema/proc units
           (v6_atomic_1call, the frozen arm, is the next rung: abl_ui_bigram + the other unit kinds.)
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from ram_vnext.llm import LLMClient
from ram_vnext.run_v4_memory import load_done_ids, run_hybrid_rag_v4prompt
from ram_vnext.v2_bench import load_v2_small
from ram_vnext.v2_ram import V2Archive, run_v2_single_shot_rag, score_v2_result
from ram_vnext.v3_compiler import V3DeterministicIndex, _route_key
from ram_vnext.v6_memcompile import (
    _BOUNDARY_ROLES, _NODE_ID_RE, V6AtomicMemoryStore, V6VerifyPruneReader, _denoise_state_lines,
    _humanize_route, _norm_sig,
)

_MOCK_ANSWER = '{"reasoning": "replay", "answer": "replay", "pred_abstained": false}'


class CapturingClient:
    """Delegates to an LLMClient and remembers the last user payload per thread."""

    def __init__(self, inner: LLMClient):
        self._inner = inner
        self._tl = threading.local()

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def call(self, system, user, **kwargs):
        self._tl.last_user = user
        return self._inner.call(system, user, **kwargs)

    def last_user(self) -> str:
        return getattr(self._tl, "last_user", "")


def _header(rk: str, axtree: str) -> str:
    first = axtree.splitlines()[0] if axtree else ""
    m = re.search(r"RootWebArea\s+['\"]([^'\"]+)['\"]", first)
    title = m.group(1)[:90] if m else ""
    return f"[UI {_humanize_route(rk) or rk} | {title} | route={rk}]", title


def build_variant_units(archive: V2Archive, variant: str) -> List[Dict[str, Any]]:
    by_sig: Dict[str, Dict[str, Any]] = {}
    for tid, traj in sorted(archive.trajectory_map.items()):
        for st in traj.states:
            rk = _route_key(st.canonical_route or "")
            header, title = _header(rk, st.axtree)
            if variant == "abl_naive_fulldepth":
                lines = [(i + 1, "", f"L{i + 1}: {_NODE_ID_RE.sub('', ln.strip(), count=1)[:200]}")
                         for i, ln in enumerate(st.axtree.splitlines()) if ln.strip()]
                snap = False
            elif variant == "abl_denoise_exact":
                lines = _denoise_state_lines(st.axtree, skip_chrome=True)
                snap = True
            else:
                raise ValueError(variant)
            n, pos = len(lines), 0
            while pos < n:
                end = min(n, pos + 36)
                if snap and end < n:
                    for look in range(max(pos + 16, end - 14), end):
                        if lines[look][1] in _BOUNDARY_ROLES:
                            end = look
                            break
                chunk = lines[pos:end]
                if not chunk:
                    break
                body = "\n".join(x[2] for x in chunk)
                sig = _norm_sig(rk + "\n" + body)
                if sig not in by_sig:
                    by_sig[sig] = {
                        "unit_id": f"ui:{sig}", "kind": "ui_unit", "route": rk, "title": title, "visits": 1,
                        "witnesses": [{"traj_id": tid, "state_index": st.state_index,
                                       "line_lo": chunk[0][0], "line_hi": chunk[-1][0]}],
                        "text": f"{header}\n{body}"[:2200],
                    }
                if end >= n:
                    break
                pos = max(pos + 1, end - 5)
    return list(by_sig.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["packets", "qa"])
    ap.add_argument("--domain", required=True, choices=["enterprise", "web"])
    ap.add_argument("--split", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--v2-dir", default="data/_downloads/longmemeval_v2")
    ap.add_argument("--out-dir", default="outputs/ram_vnext_v6_posthoc")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-phrase-det", action="store_true")
    ap.add_argument("--only-det", action="store_true", help="deterministic (zero-judge) items only")
    ap.add_argument("--tag", default="locked_posthoc")
    args = ap.parse_args()

    dom = args.domain
    out_dir = Path(args.out_dir) / dom
    out_dir.mkdir(parents=True, exist_ok=True)
    qids = json.loads(Path(args.split).read_text(encoding="utf-8"))
    all_qs, trajs_by_dom = load_v2_small(args.v2_dir, domains=(dom,), text_only=True)
    by_id = {q.qid: q for q in all_qs}
    questions = [by_id[q] for q in qids]
    if args.only_phrase_det:
        questions = [q for q in questions if not q.is_abstention and q.eval_function.startswith("norm_phrase_set_match")]
    if args.only_det:
        questions = [q for q in questions if not q.is_abstention]
    archive = V2Archive(trajs_by_dom[dom], use_dense=True, use_reranker=True, low_vram=False,
                        cache_dir=Path("outputs/ram_vnext_v2") / dom / "emb_cache")
    det_index = V3DeterministicIndex.load(Path("outputs/ram_vnext_v3") / dom / f"{dom}_det.v3.json", archive)
    safe_model = args.model.replace("/", "__")
    v6 = Path("outputs/ram_vnext_v6") / dom

    stores: Dict[str, V6AtomicMemoryStore] = {}

    def store_for(arm: str) -> V6AtomicMemoryStore:
        if arm in stores:
            return stores[arm]
        if arm == "v6_atomic_1call":
            s = V6AtomicMemoryStore.load(v6 / f"{dom}_v6_atomic.json", archive)
        elif arm == "v6_full_1call":
            s = V6AtomicMemoryStore.load(v6 / f"{dom}_v6_full_{safe_model}.json", archive)
        elif arm == "abl_ui_bigram":
            base = V6AtomicMemoryStore.load(v6 / f"{dom}_v6_atomic.json", archive)
            units = [u for u in base.units if u["kind"] == "ui_unit"]
            s = V6AtomicMemoryStore(archive_fingerprint=archive.fingerprint, units=units,
                                    build_stats={"variant": arm, "total_units": len(units)})
        else:
            t0 = time.perf_counter()
            units = build_variant_units(archive, arm)
            s = V6AtomicMemoryStore(archive_fingerprint=archive.fingerprint, units=units,
                                    build_stats={"variant": arm, "total_units": len(units),
                                                 "chars": sum(len(u["text"]) for u in units),
                                                 "wall_s": round(time.perf_counter() - t0, 2)})
        t0 = time.perf_counter()
        s.attach_neural_index(archive)
        print(f"[posthoc] {dom} {arm}: units={len(s.units)} chars={sum(len(u['text']) for u in s.units):,} "
              f"index_s={time.perf_counter() - t0:.1f}", flush=True)
        (out_dir / f"{dom}__{arm}__store_stats.json").write_text(json.dumps(
            {"arm": arm, "units": len(s.units), "chars": sum(len(u["text"]) for u in s.units)}))
        stores[arm] = s
        return s

    for arm in args.arms:
        out_path = out_dir / f"{Path(args.split).stem}__{arm}__{safe_model}.{args.tag}.{args.mode}.jsonl"
        done = load_done_ids(out_path)
        todo = [q for q in questions if q.qid not in done]
        print(f"[posthoc] >>> mode={args.mode} arm={arm} done={len(done)} todo={len(todo)}", flush=True)
        store = None if arm.startswith("hybrid_rerank") else store_for(arm)
        lock = threading.Lock()
        local = threading.local()

        def clients():
            if not hasattr(local, "read"):
                if args.mode == "packets":
                    inner = LLMClient("mock", mock_fn=lambda system, user: _MOCK_ANSWER)
                    local.judge = None
                else:
                    inner = LLMClient("openai", args.model, cache_path=str(out_dir / f"read_cache_{safe_model}.jsonl"),
                                      timeout=240, max_retries=3)
                    local.judge = LLMClient("openai", args.model, cache_path=str(out_dir / f"judge_cache_{safe_model}.jsonl"),
                                            timeout=180, max_retries=3)
                local.read = CapturingClient(inner)
            return local.read, local.judge

        def run_one(q):
            read, judge = clients()
            if arm == "hybrid_rerank_raw":
                res = run_v2_single_shot_rag(q, archive, archive.raw_index, read, mode="hybrid_rerank", top_k=10,
                                             rerank_pool=40, max_evidence_chars=36000)
            elif arm == "hybrid_rerank_cot":
                res = run_hybrid_rag_v4prompt(q, archive, read)
            else:
                res = V6VerifyPruneReader(archive, det_index, store, read, verify_loop=False, top_k=9,
                                          max_packet_chars=18500).answer(q)
            packet = read.last_user()
            row = {
                "arm": arm, "domain": q.domain, "question_id": q.qid, "question_type": q.question_type,
                "is_abstention": q.is_abstention, "eval_function": q.eval_function, "gold_answer": q.answer,
                "packet_chars": len(packet), "packet": packet,
            }
            if args.mode == "qa":
                sc = score_v2_result(q, res, judge_llm=judge)
                row.update({
                    "question": q.question, "answer": res.get("answer", ""),
                    "pred_abstained": bool(res.get("pred_abstained", False)), "correct": bool(sc["correct"]),
                    "score": float(sc["score"]), "eval_name": sc.get("eval_name", ""),
                    "online_ledger": res.get("online_ledger", {}), "online_wall_s": float(res.get("online_wall_s", 0.0)),
                    "step0_wall_s": float(res.get("step0_wall_s", 0.0)),
                    "final_packet_char_count": int(res.get("final_packet_char_count", 0)),
                })
            with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

        if todo:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for i, fut in enumerate(as_completed([pool.submit(run_one, q) for q in todo])):
                    r = fut.result()
                    if args.mode == "qa" or i % 20 == 0:
                        print(f"  [{arm}] {i + 1}/{len(todo)} {r['question_id']} pkt={r['packet_chars']} "
                              f"{'OK' if r.get('correct') else ('XX' if 'correct' in r else '')}", flush=True)
        rows = list(load_done_ids(out_path).values())
        if args.mode == "qa":
            det = [r for r in rows if not r["is_abstention"]]
            print(f"[posthoc] >>> DONE {arm}: ALL={sum(r['correct'] for r in rows)}/{len(rows)} "
                  f"DET={sum(r['correct'] for r in det)}/{len(det)}", flush=True)


if __name__ == "__main__":
    main()
