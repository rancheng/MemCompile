"""Shared frozen protocol utilities for P0-1, P0-2, and P0-3 (P0-SCALING-v1.0).

Strictly enforces PREREGISTRATION_P0_SCALING_2026-12-24.md:
  - Identical unified_answer_system_prompt across all single-call arms and P0-2 final answers
  - Identical common user-message template (QUESTION / EVIDENCE) with zero arm-name leakage
  - Strict single-key JSON extractor (rejects duplicate keys, trailing text, missing/non-string answer)
  - Official deterministic LME-V2 grading via evaluate_v2_prediction(..., judge_llm=None)
  - Exact retry policy (max 3 retries, 2/8/32s backoff on transient transport/5xx/429 errors only)
  - Unified OpenAI-compatible client for both local vLLM and API gateway with full token telemetry
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ram_vnext.v2_bench import V2Question, evaluate_v2_prediction

SPEC_PATH = ROOT / "outputs/p0_scaling/PREREG_SPEC.json"
PROTOCOL_VERSION = "P0-SCALING-v1.0"
MASTER_SEED = 20261224


def load_prereg_spec() -> Dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_evidence_payload(arm: str, raw_packet_str: str) -> str:
    """Normalize arm packet into a neutral EVIDENCE payload with zero arm-name/question duplication.

    - R1_raw_prefix / R2_raw_fulldepth / R3_memcompile_a: strip redundant 'question' key and
      rename arm-specific primary list key ('raw_retrieved_states' / 'verified_evidence_units')
      to neutral 'items'. Preserve auxiliary verbatim fields (e.g. exact_archive_greps, between_spans).
    - R4_llm_summary_blind: extract retrieved prose card items from observations, serialize
      neutrally under {"items": [...]} capped at registered 18,500 chars.
    - R5_qcond_compress_on_fulldepth: return validated verbatim brief string directly (<=4,000 chars).
    """
    if arm == "R5_qcond_compress_on_fulldepth":
        return raw_packet_str

    obj = json.loads(raw_packet_str)
    if arm in ("R1_raw_prefix", "R2_raw_fulldepth", "R3_memcompile_a"):
        neutral: Dict[str, Any] = {}
        if "raw_retrieved_states" in obj:
            neutral["items"] = obj["raw_retrieved_states"]
        elif "verified_evidence_units" in obj:
            neutral["items"] = obj["verified_evidence_units"]
        elif "evidence" in obj:
            neutral["items"] = obj["evidence"]
        else:
            neutral["items"] = []
        for k, v in obj.items():
            if k in ("question", "raw_retrieved_states", "verified_evidence_units", "evidence"):
                continue
            neutral[k] = v
        return json.dumps(neutral, ensure_ascii=False)

    if arm == "R4_llm_summary_blind":
        ev = obj.get("evidence", [])
        cards: List[Any] = []
        if isinstance(ev, list):
            for obs in ev:
                if isinstance(obs, dict) and isinstance(obs.get("rows"), list):
                    cards.extend(obs["rows"])
                else:
                    cards.append(obs)
        # Enforce registered 18,500-char ceiling for R4 in rank order
        kept: List[Any] = []
        for card in cards:
            trial = json.dumps({"items": [*kept, card]}, ensure_ascii=False)
            if len(trial) <= 18500:
                kept.append(card)
            else:
                if not kept:
                    # Truncate single oversized card deterministically
                    c_copy = dict(card) if isinstance(card, dict) else {"text": str(card)}
                    if "text" in c_copy and isinstance(c_copy["text"], str):
                        c_copy["text"] = c_copy["text"][:17000]
                    kept.append(c_copy)
                break
        return json.dumps({"items": kept}, ensure_ascii=False)

    raise ValueError(f"Unsupported arm for normalization: {arm}")


def build_user_message(question_text: str, evidence_str: str) -> str:
    """Exact Section 3.3 common user-message template."""
    return f"QUESTION\n{question_text}\n\nEVIDENCE\n{evidence_str}"


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


_SINGLE_FENCE_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n```$", re.S | re.I)


def extract_strict_answer(raw_text: str) -> Tuple[bool, str, str]:
    """Exact Section 3.4 strict final-answer JSON extractor.

    Rules:
      - Strip surrounding whitespace and at most ONE optional enclosing Markdown JSON fence.
      - Parse one complete JSON object with NO duplicate keys and NO trailing non-whitespace content.
      - Require exact key set == {"answer"} with string value.
      - Return (ok, answer_str, error_code).
    """
    if not isinstance(raw_text, str):
        return False, "", "non_string_output"
    s = raw_text.strip()
    if not s:
        return False, "", "empty_output"
    m = _SINGLE_FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as exc:
        return False, "", f"invalid_json:{type(exc).__name__}"
    if not isinstance(obj, dict):
        return False, "", "not_json_object"
    if set(obj.keys()) != {"answer"}:
        return False, "", f"invalid_keys:{sorted(obj.keys())}"
    ans = obj["answer"]
    if not isinstance(ans, str):
        return False, "", "non_string_answer"
    return True, ans, "ok"


def score_p0_item(q_row: Dict[str, Any], answer_ok: bool, answer_str: str) -> Dict[str, Any]:
    """Exact Section 3.4 official deterministic LME-V2 scoring (judge_llm=None)."""
    if not answer_ok:
        return {
            "official_correct": False,
            "score": 0.0,
            "eval_name": str(q_row["eval_function"]).split("|", 1)[0],
            "parsed_answer": "",
            "answer_format_failure": True,
        }
    q = V2Question(
        qid=str(q_row["question_id"]),
        opaque_id=str(q_row.get("opaque_id", "")),
        domain=str(q_row["domain"]),
        environment=str(q_row.get("environment", "")),
        question_type=str(q_row.get("question_type", "")),
        question=str(q_row["question"]),
        image=None,
        answer=str(q_row["gold_answer"]),
        eval_function=str(q_row["eval_function"]),
        is_abstention=bool(q_row.get("is_abstention", False)),
    )
    ans_clean = answer_str.strip()
    pred_boxed = ans_clean if ("\\boxed{" in ans_clean or not ans_clean) else f"\\boxed{{{ans_clean}}}"
    grade = evaluate_v2_prediction(q, pred_boxed, judge_llm=None)
    return {
        "official_correct": bool(grade["correct"]),
        "score": float(grade["score"]),
        "eval_name": str(grade["eval_name"]),
        "parsed_answer": str(grade["parsed_answer"]),
        "answer_format_failure": False,
    }


def validate_extractive_brief(raw_output: str, exact_r2_evidence: str, max_chars: int = 4000) -> Dict[str, Any]:
    """Exact Section 6.3 deterministic verbatim substring validator for R5 briefs."""
    raw_lines = raw_output.splitlines() if isinstance(raw_output, str) else []
    non_blank = [ln for ln in raw_lines if ln.strip()]
    retained: List[str] = []
    seen = set()
    offsets: List[Dict[str, Any]] = []
    discarded_count = 0

    for ln in non_blank:
        # Check exact contiguous substring match (try raw line first; also stripped only if identical)
        pos = exact_r2_evidence.find(ln)
        if pos == -1:
            discarded_count += 1
            continue
        if ln in seen:
            continue
        seen.add(ln)
        dup_count = exact_r2_evidence.count(ln)
        retained.append(ln)
        offsets.append({"offset": pos, "length": len(ln), "occurrences": dup_count})

    # Enforce hard max_chars ceiling keeping complete lines in generated order
    final_lines: List[str] = []
    final_offsets: List[Dict[str, Any]] = []
    truncated = False
    cur_len = 0
    for idx, ln in enumerate(retained):
        add_len = len(ln) if not final_lines else len(ln) + 1
        if cur_len + add_len <= max_chars:
            final_lines.append(ln)
            final_offsets.append(offsets[idx])
            cur_len += add_len
        else:
            truncated = True
            if not final_lines:
                piece = ln[:max_chars]
                assert piece in exact_r2_evidence
                final_lines.append(piece)
                final_offsets.append({"offset": exact_r2_evidence.find(piece), "length": len(piece), "occurrences": exact_r2_evidence.count(piece)})
            break

    brief = "\n".join(final_lines)
    return {
        "validated_brief": brief,
        "brief_chars": len(brief),
        "raw_nonblank_lines": len(non_blank),
        "retained_lines": len(final_lines),
        "discarded_lines": discarded_count,
        "had_discarded": discarded_count > 0,
        "is_empty": len(brief) == 0,
        "was_truncated": truncated,
        "source_offsets": final_offsets,
    }


@dataclass
class ChatCallResult:
    ok: bool
    content: str
    model_revision: str
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_input_tokens: int
    finish_reason: str
    latency_ms: float
    retry_count: int
    error: str


def call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model_id: str,
    backend: str,
    system_prompt: str,
    user_message: str,
    max_tokens: int = 1600,
    temperature: float = 0.0,
    top_p: float = 1.0,
    enable_thinking: bool = False,
    timeout: float = 180.0,
) -> ChatCallResult:
    """Unified OpenAI-compatible chat call with exact Section 3.4/3.5 controls and retry policy."""
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "n": 1,
        "max_tokens": max_tokens,
    }
    # Provider-specific non-thinking switch ONLY for Qwen deployments (Section 3.4)
    if not enable_thinking and "qwen" in model_id.lower():
        if backend == "local_vllm":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["enable_thinking"] = False

    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    backoffs = (2, 8, 32)
    last_err = ""
    t_start = time.perf_counter()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = resp.read().decode("utf-8")
                req_id = resp.headers.get("x-request-id", "")
            data = json.loads(raw_resp)
            choice = data["choices"][0]
            msg = choice.get("message", {})
            content = msg.get("content")
            if content is None:
                content = ""
            usage = data.get("usage") or {}
            comp_details = usage.get("completion_tokens_details") or {}
            prompt_details = usage.get("prompt_tokens_details") or {}
            reasoning_tok = int(comp_details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0)
            cached_tok = int(prompt_details.get("cached_tokens", usage.get("cached_tokens", 0)) or 0)
            return ChatCallResult(
                ok=True,
                content=str(content),
                model_revision=str(data.get("model", model_id)),
                request_id=str(data.get("id", req_id)),
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                reasoning_tokens=reasoning_tok,
                cached_input_tokens=cached_tok,
                finish_reason=str(choice.get("finish_reason", "")),
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                retry_count=attempt,
                error="",
            )
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            # Retry only transient 429 / 5xx / 408 errors (Section 3.5)
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(backoffs[attempt])
                continue
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < 3:
                time.sleep(backoffs[attempt])
                continue
            break

    return ChatCallResult(
        ok=False,
        content="",
        model_revision=model_id,
        request_id="",
        prompt_tokens=0,
        completion_tokens=0,
        reasoning_tokens=0,
        cached_input_tokens=0,
        finish_reason="transport_error",
        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
        retry_count=min(3, attempt),
        error=last_err,
    )


def run_preflight_unit_tests() -> None:
    """Section 3.4 & 6.3 synthetic preflight fixture verification."""
    # 1. Extractor tests
    assert extract_strict_answer('{"answer": "A"}') == (True, "A", "ok")
    assert extract_strict_answer('```json\n{"answer": "A, B"}\n```') == (True, "A, B", "ok")
    assert not extract_strict_answer('{"answer": "A"} trailing')[0]
    assert not extract_strict_answer('{"answer": "A", "extra": 1}')[0]
    assert not extract_strict_answer('{"answer": "A", "answer": "B"}')[0]
    assert not extract_strict_answer('{"answer": 42}')[0]
    assert not extract_strict_answer('not json')[0]

    # 2. All four deterministic LME-V2 grading types
    fixtures = [
        ("mc_choice_match|require_non_empty=true", "B", "B", True),
        ("mc_choice_match|require_non_empty=true", "B", "A", False),
        ("mc_choice_set_match|require_non_empty=true", "A, C", "C, A", True),
        ("norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true", "Orders, Products", "products, orders", True),
        ("norm_phrase_set_match_ordered|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true", "First, Second", "First, Second", True),
        ("norm_phrase_set_match_ordered|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true", "First, Second", "Second, First", False),
    ]
    for ef, gold, pred, expected in fixtures:
        res = score_p0_item(
            {"question_id": "fx", "domain": "web", "question": "q", "gold_answer": gold, "eval_function": ef},
            True,
            pred,
        )
        assert res["official_correct"] is expected, f"Fixture failed: {ef} pred={pred} got={res}"

    # 3. Extractive brief validator tests
    src = "alpha line one\nbeta line two\ngamma line three"
    val = validate_extractive_brief("beta line two\nparaphrased hallucination\nbeta line two\ngamma line three", src, max_chars=4000)
    assert val["validated_brief"] == "beta line two\ngamma line three"
    assert val["discarded_lines"] == 1
    assert not val["was_truncated"]
    val_trunc = validate_extractive_brief("alpha line one\nbeta line two", src, max_chars=20)
    assert val_trunc["validated_brief"] == "alpha line one"
    assert val_trunc["was_truncated"]
    print("[p0_common] All preflight synthetic fixture tests PASSED!", flush=True)


if __name__ == "__main__":
    run_preflight_unit_tests()
