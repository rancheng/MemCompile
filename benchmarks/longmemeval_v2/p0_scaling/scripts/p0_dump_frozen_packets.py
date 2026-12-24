"""Materialize frozen, deterministic (zero-LLM-call) evidence packets on Locked-302 DET-210.

Produces SHA-256-verifiable JSONL packet files in outputs/p0_scaling/packets/ for:
  - R1_raw_prefix        : top-10 hybrid+rerank raw states (6,000-char/state cutoff, <=34k packet; exact run_hybrid_rag_v4prompt retriever)
  - R2_raw_fulldepth     : full-depth raw 36-line windows across ALL lines 1..N (exact abl_naive_fulldepth retriever, <=18.5k packet)
  - R3_memcompile_a      : deterministic source-preserving atomic units (exact v6_atomic_1call retriever, <=18.5k packet)
  - R4_llm_summary_blind : query-blind write-time LLM prose cards (exact ram_flat_consolidated top-10 cards from gpt-6.2-sol store)

All four arms replay retrieval deterministically using frozen cached embeddings/rerankers and
existing frozen stores with a mock LLM client (zero model inference calls).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ram_vnext.llm import LLMClient
from ram_vnext.run_v4_memory import run_hybrid_rag_v4prompt
from ram_vnext.run_v6_posthoc import CapturingClient, build_variant_units
from ram_vnext.v2_bench import V2Question, load_v2_small
from ram_vnext.v2_ram import V2Archive, V2MemoryStore, V2RecursiveReader
from ram_vnext.v3_compiler import V3DeterministicIndex
from ram_vnext.v6_memcompile import V6AtomicMemoryStore, V6VerifyPruneReader

_MOCK_REPLY = '{"reasoning": "replay", "answer": "replay", "pred_abstained": false}'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_domain(domain: str, out_dir: Path, v2_dir: str, include_abstention: bool = False) -> Dict[str, Any]:
    split_path = ROOT / "data/ram_vnext_splits/longmemeval_v2_small" / f"{domain}_locked.json"
    qids: List[str] = json.loads(split_path.read_text(encoding="utf-8"))
    all_qs, trajs_by_dom = load_v2_small(v2_dir, domains=(domain,), text_only=True)
    by_id = {q.qid: q for q in all_qs}
    questions: List[V2Question] = [by_id[qid] for qid in qids]
    if not include_abstention:
        questions = [q for q in questions if not q.is_abstention]

    print(f"[p0_packets] domain={domain} n_questions={len(questions)}", flush=True)
    t0 = time.perf_counter()
    archive = V2Archive(
        trajs_by_dom[domain],
        use_dense=True,
        use_reranker=True,
        low_vram=False,
        cache_dir=ROOT / "outputs/ram_vnext_v2" / domain / "emb_cache",
    )
    print(f"[p0_packets] {domain} V2Archive ready in {time.perf_counter() - t0:.1f}s", flush=True)

    det_index = V3DeterministicIndex.load(
        ROOT / "outputs/ram_vnext_v3" / domain / f"{domain}_det.v3.json", archive
    )
    v6_store = V6AtomicMemoryStore.load(
        ROOT / "outputs/ram_vnext_v6" / domain / f"{domain}_v6_atomic.json", archive
    )
    t_idx = time.perf_counter()
    v6_store.attach_neural_index(archive)
    print(f"[p0_packets] {domain} v6_atomic neural index attached in {time.perf_counter() - t_idx:.1f}s", flush=True)

    # R4 write-time LLM prose store (gpt-6.2-sol recursive consolidated store)
    v2_rec_store = V2MemoryStore.load(
        ROOT / "outputs/ram_vnext_v2" / domain / f"{domain}_recursive_gpt-6.2-sol.store.json"
    )
    t_dir = time.perf_counter()
    archive.directory_index(v2_rec_store, "recursive")
    print(f"[p0_packets] {domain} v2 recursive prose directory attached in {time.perf_counter() - t_dir:.1f}s", flush=True)

    # Check if R2_raw_fulldepth exact packets already exist on disk from locked_posthoc.qa.jsonl
    existing_r2_path = (
        ROOT / "outputs/ram_vnext_v6_posthoc" / domain
        / f"{domain}_locked__abl_naive_fulldepth__Qwen__Qwen3-4B-Instruct-2507.locked_posthoc.qa.jsonl"
    )
    r2_cached: Dict[str, str] = {}
    if existing_r2_path.exists():
        with existing_r2_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    r2_cached[str(row["question_id"])] = row["packet"]
        print(f"[p0_packets] {domain} loaded {len(r2_cached)} cached R2_raw_fulldepth packets", flush=True)

    r2_store = None
    missing_r2 = [q.qid for q in questions if q.qid not in r2_cached]
    if missing_r2:
        print(f"[p0_packets] {domain} building R2_raw_fulldepth store for {len(missing_r2)} missing items...", flush=True)
        units = build_variant_units(archive, "abl_naive_fulldepth")
        r2_store = V6AtomicMemoryStore(
            archive_fingerprint=archive.fingerprint,
            units=units,
            build_stats={"variant": "abl_naive_fulldepth", "total_units": len(units)},
        )
        r2_store.attach_neural_index(archive)

    mock_inner = LLMClient("mock", mock_fn=lambda system, user: _MOCK_REPLY)
    cap = CapturingClient(mock_inner)

    v6_reader = V6VerifyPruneReader(
        archive, det_index, v6_store, cap, verify_loop=False, top_k=9, max_packet_chars=18500
    )
    r2_reader = (
        V6VerifyPruneReader(archive, det_index, r2_store, cap, verify_loop=False, top_k=9, max_packet_chars=18500)
        if r2_store is not None
        else None
    )
    r4_reader = V2RecursiveReader(
        archive, v2_rec_store, cap,
        store_mode="recursive", use_verifier=False, reader_mode="flat_consolidated",
        max_steps=1, mode="hybrid_rerank",
    )

    arms = ["R1_raw_prefix", "R2_raw_fulldepth", "R3_memcompile_a", "R4_llm_summary_blind"]
    manifest: Dict[str, Any] = {}
    dom_out = out_dir / domain
    dom_out.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        p_out = dom_out / f"{domain}_det__{arm}.packets.jsonl"
        t_arm = time.perf_counter()
        rows = []
        total_chars = 0
        for i, q in enumerate(questions):
            if arm == "R1_raw_prefix":
                run_hybrid_rag_v4prompt(q, archive, cap)
                pkt = cap.last_user()
            elif arm == "R2_raw_fulldepth":
                if q.qid in r2_cached:
                    pkt = r2_cached[q.qid]
                else:
                    assert r2_reader is not None
                    r2_reader.answer(q)
                    pkt = cap.last_user()
            elif arm == "R3_memcompile_a":
                v6_reader.answer(q)
                pkt = cap.last_user()
            elif arm == "R4_llm_summary_blind":
                r4_reader.run(q)
                pkt = cap.last_user()
            else:
                raise ValueError(arm)

            total_chars += len(pkt)
            rows.append({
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
                "packet_chars": len(pkt),
                "packet_sha256": hashlib.sha256(pkt.encode("utf-8")).hexdigest()[:16],
                "packet": pkt,
            })

        with p_out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_chars = total_chars / max(1, len(rows))
        file_sha = sha256_file(p_out)
        print(
            f"[p0_packets] DONE {domain}/{arm}: n={len(rows)} avg_chars={avg_chars:.0f} "
            f"wall={time.perf_counter() - t_arm:.1f}s sha256={file_sha[:16]}",
            flush=True,
        )
        manifest[arm] = {
            "path": str(p_out.relative_to(ROOT)),
            "n": len(rows),
            "avg_chars": round(avg_chars, 1),
            "sha256": file_sha,
        }
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="data/_downloads/longmemeval_v2")
    ap.add_argument("--out-dir", default="outputs/p0_scaling/packets")
    ap.add_argument("--domains", nargs="+", default=["web", "enterprise"])
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full_manifest: Dict[str, Any] = {}
    for dom in args.domains:
        full_manifest[dom] = dump_domain(dom, out_dir, args.v2_dir)

    mpath = out_dir / "PACKET_MANIFEST.json"
    mpath.write_text(json.dumps(full_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[p0_packets] Wrote manifest: {mpath}", flush=True)


if __name__ == "__main__":
    main()
