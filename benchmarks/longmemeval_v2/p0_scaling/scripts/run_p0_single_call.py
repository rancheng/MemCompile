"""Unified single-call runner for P0-1 (12 models x R1/R3) and P0-3 (5 models x R1..R5) + R5 compressor.

Strictly follows PREREGISTRATION_P0_SCALING_2026-12-24.md:
  - Deterministic item ordering & balanced arm interleaving seeded by MASTER_SEED=20261224
  - Shared cells stored once in outputs/p0_scaling/single_call/{safe_model}__{arm}.jsonl and reused
  - Exact unified_answer_system_prompt, temperature=0, top_p=1, max_tokens=1600, strict JSON extraction
  - Resumable per-cell (skips already completed question_ids; never resamples valid HTTP 200 responses)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p0_common import (
    MASTER_SEED,
    PROTOCOL_VERSION,
    build_user_message,
    call_chat_completion,
    extract_strict_answer,
    load_prereg_spec,
    normalize_evidence_payload,
    run_preflight_unit_tests,
    score_p0_item,
    sha256_text,
    validate_extractive_brief,
)

PACKETS_DIR = ROOT / "outputs/p0_scaling/packets"
SINGLE_CALL_DIR = ROOT / "outputs/p0_scaling/single_call"


def load_arm_packets(arm: str, domains: Tuple[str, ...] = ("web", "enterprise")) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dom in domains:
        p = PACKETS_DIR / dom / f"{dom}_det__{arm}.packets.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen packet file: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def load_done_keys(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("transport_ok", True):
                    done[str(row["item_id"])] = row
    return done


def generate_r5_briefs(base_url: str, api_key: str, workers: int = 8) -> None:
    """Section 6.2 & 6.3: Generate R5_qcond_compress_on_fulldepth briefs ONCE using gpt-6.2-sol."""
    spec = load_prereg_spec()
    comp_model = spec["p0_3_representation_spec"]["compressor_model"]
    comp_sys = spec["p0_3_representation_spec"]["compressor_system_prompt"]
    comp_sys_sha = sha256_text(comp_sys)

    r2_rows = load_arm_packets("R2_raw_fulldepth")
    out_log = PACKETS_DIR / "R5_compressor_trace.jsonl"
    done_trace: Dict[str, Dict[str, Any]] = {}
    if out_log.exists():
        with out_log.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("transport_ok", True):
                        done_trace[str(r["question_id"])] = r

    todo = [r for r in r2_rows if str(r["question_id"]) not in done_trace]
    print(f"[R5_compressor] model={comp_model} total={len(r2_rows)} done={len(done_trace)} todo={len(todo)}", flush=True)

    lock = threading.Lock()

    def compress_one(r2_row: Dict[str, Any]) -> Dict[str, Any]:
        # Byte-identical serialized R2 evidence packet as seen by R2 reader!
        exact_r2_evidence = normalize_evidence_payload("R2_raw_fulldepth", r2_row["packet"])
        user_msg = build_user_message(r2_row["question"], exact_r2_evidence)
        res = call_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model_id=comp_model,
            backend="openai_compatible_api",
            system_prompt=comp_sys,
            user_message=user_msg,
            max_tokens=1200,
            temperature=0.0,
            top_p=1.0,
            enable_thinking=False,
            timeout=180.0,
        )
        val = validate_extractive_brief(res.content, exact_r2_evidence, max_chars=4000) if res.ok else {
            "validated_brief": "",
            "brief_chars": 0,
            "raw_nonblank_lines": 0,
            "retained_lines": 0,
            "discarded_lines": 0,
            "had_discarded": False,
            "is_empty": True,
            "was_truncated": False,
            "source_offsets": [],
        }
        rec = {
            "protocol_version": PROTOCOL_VERSION,
            "arm": "R5_qcond_compress_on_fulldepth",
            "domain": r2_row["domain"],
            "environment": r2_row.get("environment", ""),
            "question_id": r2_row["question_id"],
            "opaque_id": r2_row.get("opaque_id", ""),
            "question_type": r2_row["question_type"],
            "is_abstention": r2_row["is_abstention"],
            "eval_function": r2_row["eval_function"],
            "question": r2_row["question"],
            "gold_answer": r2_row["gold_answer"],
            "source_r2_evidence_sha256": sha256_text(exact_r2_evidence)[:16],
            "source_r2_evidence_chars": len(exact_r2_evidence),
            "compressor_model": comp_model,
            "compressor_model_revision": res.model_revision,
            "compressor_prompt_sha256": comp_sys_sha[:16],
            "compressor_request_id": res.request_id,
            "compressor_prompt_tokens": res.prompt_tokens,
            "compressor_completion_tokens": res.completion_tokens,
            "compressor_reasoning_tokens": res.reasoning_tokens,
            "compressor_cached_input_tokens": res.cached_input_tokens,
            "compressor_latency_ms": res.latency_ms,
            "compressor_retry_count": res.retry_count,
            "compressor_finish_reason": res.finish_reason,
            "transport_ok": res.ok,
            "transport_error": res.error,
            "raw_compressor_output": res.content,
            **val,
            "packet_chars": val["brief_chars"],
            "packet_sha256": sha256_text(val["validated_brief"])[:16],
            "packet": val["validated_brief"],
        }
        with lock:
            with out_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(compress_one, r) for r in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                done_trace[str(rec["question_id"])] = rec
                if i % 20 == 0 or i == len(todo):
                    print(
                        f"  [R5_compressor] {i}/{len(todo)} qid={rec['question_id']} "
                        f"ok={rec['transport_ok']} chars={rec['brief_chars']} disc={rec['discarded_lines']}",
                        flush=True,
                    )

    # Write canonical per-domain frozen packet files in original order
    for dom in ("web", "enterprise"):
        dom_r2 = [r for r in r2_rows if r["domain"] == dom]
        dom_out = PACKETS_DIR / dom / f"{dom}_det__R5_qcond_compress_on_fulldepth.packets.jsonl"
        with dom_out.open("w", encoding="utf-8") as f:
            for r in dom_r2:
                rec = done_trace[str(r["question_id"])]
                assert rec["transport_ok"], f"Compressor transport failed for {r['question_id']}: {rec['transport_error']}"
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        chars = [done_trace[str(r["question_id"])]["brief_chars"] for r in dom_r2]
        empty_n = sum(1 for r in dom_r2 if done_trace[str(r["question_id"])]["is_empty"])
        disc_n = sum(1 for r in dom_r2 if done_trace[str(r["question_id"])]["had_discarded"])
        trunc_n = sum(1 for r in dom_r2 if done_trace[str(r["question_id"])]["was_truncated"])
        print(
            f"[R5_compressor] FROZEN {dom}: n={len(dom_r2)} avg_chars={sum(chars)/len(chars):.0f} "
            f"empty={empty_n} had_discarded={disc_n} truncated={trunc_n}",
            flush=True,
        )


def run_model_arms(
    *,
    model_id: str,
    backend: str,
    arms: List[str],
    base_url: str,
    api_key: str,
    workers: int,
    enable_thinking: bool = False,
) -> None:
    spec = load_prereg_spec()
    sys_prompt = spec["unified_answer_system_prompt"]
    sys_sha = sha256_text(sys_prompt)[:16]
    safe_model = model_id.replace("/", "__")
    SINGLE_CALL_DIR.mkdir(parents=True, exist_ok=True)

    # Load all packets and build reproducible seeded domain-stratified interleaved schedule (Section 3.5)
    packets_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: load_arm_packets(arm) for arm in arms}
    out_paths: Dict[str, Path] = {arm: SINGLE_CALL_DIR / f"{safe_model}__{arm}.jsonl" for arm in arms}
    done_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {arm: load_done_keys(out_paths[arm]) for arm in arms}
    locks: Dict[str, threading.Lock] = {arm: threading.Lock() for arm in arms}

    # Build interleaved worklist (balanced across domains & arms with MASTER_SEED)
    rng = random.Random(MASTER_SEED)
    web_ids = [str(r["question_id"]) for r in packets_by_arm[arms[0]] if r["domain"] == "web"]
    ent_ids = [str(r["question_id"]) for r in packets_by_arm[arms[0]] if r["domain"] == "enterprise"]
    rng.shuffle(web_ids)
    rng.shuffle(ent_ids)
    # Interleave web & enterprise items
    ordered_ids: List[str] = []
    for i in range(max(len(web_ids), len(ent_ids))):
        if i < len(web_ids):
            ordered_ids.append(web_ids[i])
        if i < len(ent_ids):
            ordered_ids.append(ent_ids[i])

    row_lookup = {arm: {str(r["question_id"]): r for r in rows} for arm, rows in packets_by_arm.items()}
    tasks: List[Tuple[str, Dict[str, Any]]] = []
    for idx, qid in enumerate(ordered_ids):
        # Rotate arm order per item for balanced interleaving
        rot = idx % len(arms)
        arm_order = arms[rot:] + arms[:rot]
        for arm in arm_order:
            if qid not in done_by_arm[arm]:
                tasks.append((arm, row_lookup[arm][qid]))

    print(
        f"[p0_single] model={model_id} backend={backend} arms={arms} "
        f"already_done={sum(len(d) for d in done_by_arm.values())} todo={len(tasks)}",
        flush=True,
    )

    cfg_hash = sha256_text(json.dumps({
        "protocol": PROTOCOL_VERSION,
        "model_id": model_id,
        "backend": backend,
        "sys_sha": sys_sha,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 1600,
        "enable_thinking": enable_thinking,
    }, sort_keys=True))[:16]

    def run_one(arm: str, pkt_row: Dict[str, Any]) -> Dict[str, Any]:
        ev_str = normalize_evidence_payload(arm, pkt_row["packet"])
        user_msg = build_user_message(pkt_row["question"], ev_str)
        res = call_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model_id=model_id,
            backend=backend,
            system_prompt=sys_prompt,
            user_message=user_msg,
            max_tokens=1600,
            temperature=0.0,
            top_p=1.0,
            enable_thinking=enable_thinking,
            timeout=240.0,
        )
        if res.ok:
            ans_ok, ans_str, ext_err = extract_strict_answer(res.content)
            grade = score_p0_item(pkt_row, ans_ok, ans_str)
        else:
            ans_ok, ans_str, ext_err = False, "", "transport_error"
            grade = {
                "official_correct": False,
                "score": 0.0,
                "eval_name": str(pkt_row["eval_function"]).split("|", 1)[0],
                "parsed_answer": "",
                "answer_format_failure": False,
            }

        row = {
            "experiment_version": PROTOCOL_VERSION,
            "domain": pkt_row["domain"],
            "item_id": str(pkt_row["question_id"]),
            "opaque_id": pkt_row.get("opaque_id", ""),
            "question_type": pkt_row["question_type"],
            "eval_function": pkt_row["eval_function"],
            "model_id": model_id,
            "backend": backend,
            "model_revision": res.model_revision,
            "arm_id": arm,
            "configuration_hash": cfg_hash,
            "system_prompt_sha256": sys_sha,
            "evidence_chars": len(ev_str),
            "evidence_sha256": sha256_text(ev_str)[:16],
            "request_id": res.request_id,
            "transport_ok": res.ok,
            "transport_error": res.error,
            "raw_output": res.content,
            "extractor_status": ext_err,
            "extracted_answer": ans_str,
            "gold_answer": pkt_row["gold_answer"],
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "reasoning_tokens": res.reasoning_tokens,
            "cached_input_tokens": res.cached_input_tokens,
            "total_online_tokens": res.prompt_tokens + res.completion_tokens,
            "finish_reason": res.finish_reason,
            "latency_ms": res.latency_ms,
            "retry_count": res.retry_count,
            **grade,
        }
        with locks[arm]:
            with out_paths[arm].open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    t0 = time.perf_counter()
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(run_one, arm, r) for arm, r in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                if i % 30 == 0 or i == len(tasks):
                    print(
                        f"  [{safe_model}] {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) "
                        f"arm={row['arm_id']} dom={row['domain']} ok={row['official_correct']} "
                        f"fmt_fail={row['answer_format_failure']} tok={row['prompt_tokens']}+{row['completion_tokens']}",
                        flush=True,
                    )

    # Print clean per-arm summary
    for arm in arms:
        final_rows = list(load_done_keys(out_paths[arm]).values())
        web = [r for r in final_rows if r["domain"] == "web"]
        ent = [r for r in final_rows if r["domain"] == "enterprise"]
        all_ok = sum(1 for r in final_rows if r["official_correct"])
        web_ok = sum(1 for r in web if r["official_correct"])
        ent_ok = sum(1 for r in ent if r["official_correct"])
        fmt_f = sum(1 for r in final_rows if r["answer_format_failure"])
        print(
            f"[p0_single] SUMMARY {model_id:30s} {arm:30s}: "
            f"DET-210={all_ok}/{len(final_rows)} ({100*all_ok/max(1,len(final_rows)):.2f}%) | "
            f"Web={web_ok}/{len(web)} ({100*web_ok/max(1,len(web)):.2f}%) | "
            f"Ent={ent_ok}/{len(ent)} ({100*ent_ok/max(1,len(ent)):.2f}%) | fmt_fail={fmt_f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-r5", action="store_true", help="Generate frozen R5 briefs via gpt-6.2-sol")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--arms", nargs="+", default=["R1_raw_prefix", "R3_memcompile_a"])
    ap.add_argument("--backend", default="openai_compatible_api", choices=["local_vllm", "openai_compatible_api"])
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    run_preflight_unit_tests()

    if args.backend == "local_vllm":
        base_url = args.base_url or "http://127.0.0.1:8000/v1"
        api_key = args.api_key or "local-vllm"
    else:
        base_url = args.base_url or os.environ.get("MAAS_BASE_URL", "https://gateway.theturbo.ai/v1")
        api_key = args.api_key or os.environ.get("ZL_PRIMARY_KEY", "")
        if not api_key:
            raise RuntimeError("Missing API key (source ~/memdb_home/run_tree/zenlayer.maas_env)")

    if args.generate_r5:
        generate_r5_briefs(base_url=base_url, api_key=api_key, workers=args.workers)
        if not args.models:
            return

    for model_id in args.models:
        run_model_arms(
            model_id=model_id,
            backend=args.backend,
            arms=args.arms,
            base_url=base_url,
            api_key=api_key,
            workers=args.workers,
            enable_thinking=False,
        )


if __name__ == "__main__":
    main()
