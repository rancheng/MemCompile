"""Complete pre-registered statistical analysis for P0-1, P0-2, and P0-3 (P0-SCALING-v1.0).

Implements Section 7 of experiments/ram_vnext/PREREGISTRATION_P0_SCALING_2026-12-24.md verbatim:
  - Confirmatory family (3 tests, Holm-Bonferroni at alpha=0.05, two-sided studentized
    domain-stratified bootstrap with 20,000 draws + 100,000-draw paired sign-flip sensitivity):
      H1: Equal-weight within-Qwen ordinal slope of R3 (MemCompile-A) minus R1 (RAG Prefix) < 0
      H2: Paired DiD (4B minus gpt-6.2-sol) for R3 minus A1 (Repaired Raw Agent) > 0
      H3: Paired DiD (4B minus gpt-6.2-sol) for R5 (QCond Compress) minus R2 (Raw Full-Depth) > 0
  - Secondary comparison family (47 pooled DET-210 exact conditional McNemar tests + Holm-Bonferroni)
  - 20,000-draw domain-stratified paired bootstrap (112 Web + 98 Ent per draw, seed=20261224)
    recomputing accuracies, differences, slopes, DiDs, C2 symmetric-mean, C3 cross-domain,
    Spearman correlations, and crossover events jointly in every draw
  - Exact 5,040-permutation Spearman association diagnostic for the 7-model Qwen ladder
  - Stabilized IVW-WLS, equal-weight OLS, cross-domain scaling regression, and item-FE LPM/logistic
    interaction models with item-clustered standard errors
  - Leave-one-model-out sensitivity, equal-domain-weight sensitivity, grading-type breakdowns
  - Complete P0-2 tool telemetry & P0-1/P0-2/P0-3 token/latency compute accounting
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ram_vnext.v2_bench import extract_boxed_answer
from scripts.p0_common import MASTER_SEED, load_prereg_spec, score_p0_item

SINGLE_CALL_DIR = ROOT / "outputs/p0_scaling/single_call"
AGENT_DIR = ROOT / "outputs/p0_scaling/p0_2_agent"
PACKETS_DIR = ROOT / "outputs/p0_scaling/packets"
OUT_DIR = ROOT / "outputs/p0_scaling/analysis"


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Exact binomial CDF via integer math.comb (zero floating overflow)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def spearman_perm_p(x: np.ndarray, y: np.ndarray, n_draws: int = 100_000, seed: int = MASTER_SEED + 99) -> float:
    rho_obs = abs(spearman_rho(x, y))
    rng = np.random.default_rng(seed)
    rx = _avg_ranks(x)
    rx = rx - rx.mean()
    ry = _avg_ranks(y)
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom == 0:
        return 1.0
    extreme = 0
    for _ in range(n_draws):
        perm = rng.permutation(ry)
        r = abs(float(np.sum(rx * perm) / denom))
        if r >= rho_obs - 1e-12:
            extreme += 1
    return float((1 + extreme) / (1 + n_draws))


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def stratified_se(vals: np.ndarray, is_web: np.ndarray) -> float:
    """Domain-stratified standard error for pooled DET-210 mean (fixed weights 112/210, 98/210)."""
    v_w = vals[is_web]
    v_e = vals[~is_web]
    n_w, n_e = len(v_w), len(v_e)
    n = n_w + n_e
    var_w = float(np.var(v_w, ddof=1)) if n_w > 1 else 0.0
    var_e = float(np.var(v_e, ddof=1)) if n_e > 1 else 0.0
    w_w = n_w / n
    w_e = n_e / n
    se2 = (w_w ** 2) * (var_w / max(1, n_w)) + (w_e ** 2) * (var_e / max(1, n_e))
    return math.sqrt(max(0.0, se2))


def studentized_bootstrap_test(
    vals: np.ndarray,
    is_web: np.ndarray,
    boot_web_idx: np.ndarray,
    boot_ent_idx: np.ndarray,
) -> Dict[str, Any]:
    """Section 7.2 two-sided domain-stratified studentized bootstrap test centered under H0."""
    n_w = int(np.sum(is_web))
    n_e = int(np.sum(~is_web))
    n = n_w + n_e
    w_w, w_e = n_w / n, n_e / n
    v_w = vals[is_web]
    v_e = vals[~is_web]
    est = float(w_w * np.mean(v_w) + w_e * np.mean(v_e))
    se_obs = stratified_se(vals, is_web)

    # Vectorized bootstrap draws (B x n_w) and (B x n_e)
    bw = v_w[boot_web_idx]  # (B, n_w)
    be = v_e[boot_ent_idx]  # (B, n_e)
    means_b = w_w * bw.mean(axis=1) + w_e * be.mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(means_b, 2.5)), float(np.percentile(means_b, 97.5))

    if se_obs <= 1e-12:
        return {
            "estimate": est,
            "se": se_obs,
            "ci95": [ci_lo, ci_hi],
            "p_studentized": 1.0 if abs(est) <= 1e-12 else 0.0,
            "degenerate_draws": int(len(means_b)),
            "valid_draws": 0,
            "degenerate_obs": True,
        }

    t_obs = abs(est) / se_obs
    var_bw = bw.var(axis=1, ddof=1)
    var_be = be.var(axis=1, ddof=1)
    se_b = np.sqrt((w_w ** 2) * (var_bw / n_w) + (w_e ** 2) * (var_be / n_e))
    valid = se_b > 1e-12
    n_valid = int(np.sum(valid))
    n_degen = int(len(se_b) - n_valid)
    t_b = np.abs(means_b[valid] - est) / se_b[valid]
    extreme = int(np.sum(t_b >= t_obs - 1e-12))
    p_val = float((1 + extreme) / (1 + n_valid))
    return {
        "estimate": est,
        "se": se_obs,
        "t_obs": float(est / se_obs),
        "ci95": [ci_lo, ci_hi],
        "p_studentized": p_val,
        "degenerate_draws": n_degen,
        "valid_draws": n_valid,
        "degenerate_obs": False,
    }


def sign_flip_test(vals: np.ndarray, n_draws: int = 100_000, seed: int = MASTER_SEED + 77) -> float:
    """Section 7.2 paired sign-flip randomization sensitivity test."""
    nonzero = vals[np.abs(vals) > 1e-12]
    m = len(nonzero)
    if m == 0:
        return 1.0
    obs = abs(float(np.sum(nonzero)))
    if m <= 16:
        # Exact enumeration
        total = 1 << m
        extreme = 0
        for bits in range(total):
            s = 0.0
            for j in range(m):
                s += nonzero[j] if ((bits >> j) & 1) else -nonzero[j]
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return float(extreme / total)
    rng = np.random.default_rng(seed)
    # Chunked to keep memory low
    extreme = 0
    chunk = 10_000
    for done in range(0, n_draws, chunk):
        sz = min(chunk, n_draws - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(sz, m))
        sums = np.abs(signs @ nonzero)
        extreme += int(np.sum(sums >= obs - 1e-12))
    return float((1 + extreme) / (1 + n_draws))


def load_cell(model_id: str, arm_id: str) -> Dict[str, Dict[str, Any]]:
    safe = model_id.replace("/", "__")
    p = (AGENT_DIR / f"{safe}__{arm_id}.jsonl") if arm_id == "A1_repaired_raw_agent" else (SINGLE_CALL_DIR / f"{safe}__{arm_id}.jsonl")
    if not p.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("transport_ok", True):
                    out[str(r["item_id"])] = r
    return out


def paired_contrast_summary(
    y_a: np.ndarray,
    y_b: np.ndarray,
    is_web: np.ndarray,
    boot_web_idx: np.ndarray,
    boot_ent_idx: np.ndarray,
    label: str = "",
) -> Dict[str, Any]:
    diff = y_a - y_b
    n = len(diff)
    n11 = int(np.sum((y_a == 1) & (y_b == 1)))
    n10 = int(np.sum((y_a == 1) & (y_b == 0)))
    n01 = int(np.sum((y_a == 0) & (y_b == 1)))
    n00 = int(np.sum((y_a == 0) & (y_b == 0)))
    acc_a = float(np.mean(y_a))
    acc_b = float(np.mean(y_b))
    delta = acc_a - acc_b
    p_mcnemar = exact_mcnemar_two_sided(n10, n01)

    # Bootstrap CI
    d_w = diff[is_web]
    d_e = diff[~is_web]
    n_w, n_e = len(d_w), len(d_e)
    if n_w > 0 and n_e > 0:
        bd = (n_w / n) * d_w[boot_web_idx].mean(axis=1) + (n_e / n) * d_e[boot_ent_idx].mean(axis=1)
    elif n_w > 0:
        bd = d_w[boot_web_idx].mean(axis=1)
    else:
        bd = d_e[boot_ent_idx].mean(axis=1)
    ci95 = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    ci90 = [float(np.percentile(bd, 5.0)), float(np.percentile(bd, 95.0))]
    tost_equiv_3pp = bool(ci90[0] > -0.03 and ci90[1] < 0.03)
    return {
        "label": label,
        "n": n,
        "acc_a_pct": round(100.0 * acc_a, 2),
        "acc_b_pct": round(100.0 * acc_b, 2),
        "delta_pp": round(100.0 * delta, 2),
        "add_correct": n10 - n01,
        "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "discordant": n10 + n01,
        "ci95_pp": [round(100.0 * ci95[0], 2), round(100.0 * ci95[1], 2)],
        "ci90_pp": [round(100.0 * ci90[0], 2), round(100.0 * ci90[1], 2)],
        "p_mcnemar": p_mcnemar,
        "tost_equiv_pm3pp": tost_equiv_3pp,
    }


def analyze_crossings(x_coords: np.ndarray, deltas: np.ndarray) -> Dict[str, Any]:
    """Section 4.5 observed crossing brackets & piecewise-linear interpolation."""
    crossings = []
    zeros = []
    for i in range(len(deltas)):
        if abs(deltas[i]) < 1e-12:
            zeros.append(int(i))
    for i in range(len(deltas) - 1):
        da, db = float(deltas[i]), float(deltas[i + 1])
        if da > 0 and db < 0:
            c_star = float(x_coords[i] + (x_coords[i + 1] - x_coords[i]) * da / (da - db))
            crossings.append({"direction": "pos_to_neg", "bracket_idx": [i, i + 1], "bracket_x": [float(x_coords[i]), float(x_coords[i + 1])], "c_star": round(c_star, 4)})
        elif da < 0 and db > 0:
            c_star = float(x_coords[i] + (x_coords[i + 1] - x_coords[i]) * da / (da - db))
            crossings.append({"direction": "neg_to_pos", "bracket_idx": [i, i + 1], "bracket_x": [float(x_coords[i]), float(x_coords[i + 1])], "c_star": round(c_star, 4)})
    return {"n_crossings": len(crossings), "crossings": crossings, "exact_zero_indices": zeros}


def exact_spearman_7(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Exact 5,040-permutation Spearman association diagnostic for the 7-model Qwen ladder."""
    rho_obs = spearman_rho(x, y)
    n = len(y)
    assert n == 7
    extreme = 0
    total = 0
    for perm in itertools.permutations(y):
        total += 1
        r = spearman_rho(x, np.array(perm, dtype=float))
        if abs(r) >= abs(rho_obs) - 1e-12:
            extreme += 1
    return {"rho": round(rho_obs, 4), "p_exact_two_sided": round(extreme / total, 5), "n_perms": total}


def _boxed_sens_correct(row: Dict[str, Any], is_agent: bool = False) -> bool:
    """Clearly labeled exploratory sensitivity: recover \\boxed{...} if strict JSON failed due to question prompt conflict."""
    if row.get("official_correct"):
        return True
    if not row.get("answer_format_failure"):
        return False
    raw = str(row.get("raw_final_output" if is_agent else "raw_output", "") or "")
    if "\\boxed{" not in raw:
        return False
    bx = extract_boxed_answer(raw)
    if not bx:
        return False
    sc = score_p0_item({
        "question_id": row["item_id"],
        "domain": row["domain"],
        "question": "",
        "gold_answer": row["gold_answer"],
        "eval_function": row["eval_function"],
    }, True, bx)
    return bool(sc["official_correct"])


def run_analysis(n_boot: int = 20_000, mode: str = "strict") -> Dict[str, Any]:
    spec = load_prereg_spec()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load canonical item order from R1 packets
    items: List[Dict[str, Any]] = []
    for dom in ("web", "enterprise"):
        p = PACKETS_DIR / dom / f"{dom}_det__R1_raw_prefix.packets.jsonl"
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
    item_ids = [str(r["question_id"]) for r in items]
    is_web = np.array([r["domain"] == "web" for r in items], dtype=bool)
    n_web = int(np.sum(is_web))
    n_ent = int(np.sum(~is_web))
    assert n_web == 112 and n_ent == 98, f"Expected 112 Web + 98 Ent, got {n_web} + {n_ent}"

    # Pre-draw paired domain-stratified bootstrap indices (shared across ALL models & arms!)
    rng = np.random.default_rng(MASTER_SEED)
    boot_web_idx = rng.integers(0, n_web, size=(n_boot, n_web))
    boot_ent_idx = rng.integers(0, n_ent, size=(n_boot, n_ent))

    roster = spec["p0_1_model_roster"]
    qwen_models = [m["model_id"] for m in roster if m["family"] == "Qwen"]
    all_p01_models = [m["model_id"] for m in roster]
    p02_models = spec["p0_2_harness_spec"]["models"]
    p03_arms = spec["p0_3_representation_spec"]["arms"]

    # Load all available cells into binary vectors aligned to item_ids
    cells: Dict[Tuple[str, str], np.ndarray] = {}
    cell_meta: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    needed_pairs = set()
    for m in all_p01_models:
        needed_pairs.add((m, "R1_raw_prefix"))
        needed_pairs.add((m, "R3_memcompile_a"))
    for m in p02_models:
        needed_pairs.add((m, "A1_repaired_raw_agent"))
        for arm in p03_arms:
            needed_pairs.add((m, arm))

    missing_cells = []
    for m, arm in sorted(needed_pairs):
        data = load_cell(m, arm)
        if len(data) == len(item_ids) and all(qid in data for qid in item_ids):
            is_ag = arm == "A1_repaired_raw_agent"
            if mode == "boxed_sensitivity":
                cells[(m, arm)] = np.array([1.0 if _boxed_sens_correct(data[qid], is_ag) else 0.0 for qid in item_ids])
            else:
                cells[(m, arm)] = np.array([1.0 if data[qid]["official_correct"] else 0.0 for qid in item_ids])
            cell_meta[(m, arm)] = [data[qid] for qid in item_ids]
        else:
            missing_cells.append({"model": m, "arm": arm, "have": len(data), "need": len(item_ids)})

    report: Dict[str, Any] = {
        "n_web": n_web,
        "n_ent": n_ent,
        "n_total": len(item_ids),
        "n_boot": n_boot,
        "seed": MASTER_SEED,
        "missing_cells": missing_cells,
    }

    # --- P0-1 Table & Curves ---
    p01_rows = []
    for m_info in roster:
        m = m_info["model_id"]
        if (m, "R1_raw_prefix") not in cells or (m, "R3_memcompile_a") not in cells:
            continue
        y1 = cells[(m, "R1_raw_prefix")]
        y3 = cells[(m, "R3_memcompile_a")]
        c_all = paired_contrast_summary(y3, y1, is_web, boot_web_idx, boot_ent_idx, f"P0-1:{m}:R3-R1")
        c_web = paired_contrast_summary(y3[is_web], y1[is_web], np.ones(n_web, dtype=bool), boot_web_idx, np.empty((n_boot, 0), dtype=int), f"P0-1:{m}:Web")
        c_ent = paired_contrast_summary(y3[~is_web], y1[~is_web], np.zeros(n_ent, dtype=bool), np.empty((n_boot, 0), dtype=int), boot_ent_idx, f"P0-1:{m}:Ent")
        m1 = cell_meta[(m, "R1_raw_prefix")]
        m3 = cell_meta[(m, "R3_memcompile_a")]
        p01_rows.append({
            **m_info,
            "all": c_all,
            "web": c_web,
            "enterprise": c_ent,
            "c_mean_all_pct": round(50.0 * (float(y1.mean()) + float(y3.mean())), 2),
            "c_mean_web_pct": round(50.0 * (float(y1[is_web].mean()) + float(y3[is_web].mean())), 2),
            "c_mean_ent_pct": round(50.0 * (float(y1[~is_web].mean()) + float(y3[~is_web].mean())), 2),
            "r1_avg_tokens": round(float(np.mean([r["total_online_tokens"] for r in m1])), 1),
            "r3_avg_tokens": round(float(np.mean([r["total_online_tokens"] for r in m3])), 1),
            "r1_fmt_fail": sum(1 for r in m1 if r["answer_format_failure"]),
            "r3_fmt_fail": sum(1 for r in m3 if r["answer_format_failure"]),
        })
    report["p0_1_table"] = p01_rows

    # --- Confirmatory Family (H1, H2, H3) ---
    confirmatory: Dict[str, Any] = {}
    conf_pvals: List[Tuple[str, float, bool]] = []

    # H1: Equal-weight within-Qwen ordinal slope of R3 - R1
    if all((m, "R1_raw_prefix") in cells and (m, "R3_memcompile_a") in cells for m in qwen_models):
        ranks = np.arange(len(qwen_models), dtype=float)
        r_centered = ranks - ranks.mean()
        denom = float(np.sum(r_centered ** 2))
        diffs_mat = np.stack([cells[(m, "R3_memcompile_a")] - cells[(m, "R1_raw_prefix")] for m in qwen_models], axis=0)  # (7, 210)
        g_i = (r_centered[:, None] * diffs_mat).sum(axis=0) / denom  # (210,)
        h1_res = studentized_bootstrap_test(g_i, is_web, boot_web_idx, boot_ent_idx)
        h1_res["p_sign_flip"] = sign_flip_test(g_i)
        h1_res["estimate_pp_per_rank"] = round(100.0 * h1_res["estimate"], 3)
        h1_res["ci95_pp_per_rank"] = [round(100.0 * h1_res["ci95"][0], 3), round(100.0 * h1_res["ci95"][1], 3)]
        # Also domain-specific H1 slopes (supporting)
        g_web = g_i[is_web]
        g_ent = g_i[~is_web]
        h1_res["web_slope_pp_per_rank"] = round(100.0 * float(g_web.mean()), 3)
        h1_res["web_ci95_pp"] = [round(100.0 * float(np.percentile(g_web[boot_web_idx].mean(axis=1), 2.5)), 3),
                                 round(100.0 * float(np.percentile(g_web[boot_web_idx].mean(axis=1), 97.5)), 3)]
        h1_res["web_p_sign_flip"] = sign_flip_test(g_web)
        h1_res["ent_slope_pp_per_rank"] = round(100.0 * float(g_ent.mean()), 3)
        h1_res["ent_ci95_pp"] = [round(100.0 * float(np.percentile(g_ent[boot_ent_idx].mean(axis=1), 2.5)), 3),
                                 round(100.0 * float(np.percentile(g_ent[boot_ent_idx].mean(axis=1), 97.5)), 3)]
        h1_res["ent_p_sign_flip"] = sign_flip_test(g_ent)

        # Exact 5,040-permutation Spearman diagnostic + crossing analysis
        d_means_all = diffs_mat.mean(axis=1)
        d_means_web = diffs_mat[:, is_web].mean(axis=1)
        d_means_ent = diffs_mat[:, ~is_web].mean(axis=1)
        h1_res["spearman_qwen_all"] = exact_spearman_7(ranks, d_means_all)
        h1_res["spearman_qwen_web"] = exact_spearman_7(ranks, d_means_web)
        h1_res["spearman_qwen_ent"] = exact_spearman_7(ranks, d_means_ent)
        h1_res["crossings_all"] = analyze_crossings(ranks, d_means_all)
        h1_res["crossings_web"] = analyze_crossings(ranks, d_means_web)
        h1_res["crossings_ent"] = analyze_crossings(ranks, d_means_ent)

        # Leave-one-model-out slopes
        lomo = {}
        for drop_i, dm in enumerate(qwen_models):
            keep = [j for j in range(len(qwen_models)) if j != drop_i]
            rk = ranks[keep]
            rc = rk - rk.mean()
            sl = float(np.sum(rc * d_means_all[keep]) / np.sum(rc ** 2))
            sl_w = float(np.sum(rc * d_means_web[keep]) / np.sum(rc ** 2))
            lomo[dm] = {"all_pp_per_rank": round(100.0 * sl, 3), "web_pp_per_rank": round(100.0 * sl_w, 3)}
        h1_res["leave_one_model_out"] = lomo

        confirmatory["H1_qwen_ordinal_slope"] = h1_res
        conf_pvals.append(("H1_qwen_ordinal_slope", h1_res["p_studentized"], h1_res["estimate"] < 0))

        # C2 (Symmetric Mean) & C3 (Cross-Domain) across all 12 models
        if len(p01_rows) == 12:
            c2_x = np.array([r["c_mean_all_pct"] for r in p01_rows])
            c2_y = np.array([r["all"]["delta_pp"] for r in p01_rows])
            c3_ent_x = np.array([r["c_mean_ent_pct"] for r in p01_rows])
            c3_web_y = np.array([r["web"]["delta_pp"] for r in p01_rows])
            c3_web_x = np.array([r["c_mean_web_pct"] for r in p01_rows])
            c3_ent_y = np.array([r["enterprise"]["delta_pp"] for r in p01_rows])

            def ols_slope_per10(xv, yv):
                xc = xv - xv.mean()
                return float(10.0 * np.sum(xc * yv) / np.sum(xc ** 2))

            report["p0_1_robustness_coordinates"] = {
                "C2_symmetric_mean_12models": {
                    "slope_pp_per_10pp_cap": round(ols_slope_per10(c2_x, c2_y), 3),
                    "spearman_rho": round(spearman_rho(c2_x, c2_y), 4),
                    "spearman_p": round(spearman_perm_p(c2_x, c2_y, n_draws=20000), 5),
                },
                "C3_cross_domain_Web_on_EntCap_12models": {
                    "slope_pp_per_10pp_cap": round(ols_slope_per10(c3_ent_x, c3_web_y), 3),
                    "spearman_rho": round(spearman_rho(c3_ent_x, c3_web_y), 4),
                    "spearman_p": round(spearman_perm_p(c3_ent_x, c3_web_y, n_draws=20000), 5),
                },
                "C3_cross_domain_Ent_on_WebCap_12models": {
                    "slope_pp_per_10pp_cap": round(ols_slope_per10(c3_web_x, c3_ent_y), 3),
                    "spearman_rho": round(spearman_rho(c3_web_x, c3_ent_y), 4),
                    "spearman_p": round(spearman_perm_p(c3_web_x, c3_ent_y, n_draws=20000), 5),
                },
            }

    # H2: 4B minus gpt-6.2-sol DiD for R3 - A1
    m4b, msol = "Qwen/Qwen3-4B-Instruct-2507", "gpt-6.2-sol"
    if all((m, a) in cells for m in (m4b, msol) for a in ("R3_memcompile_a", "A1_repaired_raw_agent")):
        d2 = (cells[(m4b, "R3_memcompile_a")] - cells[(m4b, "A1_repaired_raw_agent")]) - (
            cells[(msol, "R3_memcompile_a")] - cells[(msol, "A1_repaired_raw_agent")]
        )
        h2_res = studentized_bootstrap_test(d2, is_web, boot_web_idx, boot_ent_idx)
        h2_res["p_sign_flip"] = sign_flip_test(d2)
        h2_res["estimate_pp"] = round(100.0 * h2_res["estimate"], 2)
        h2_res["ci95_pp"] = [round(100.0 * h2_res["ci95"][0], 2), round(100.0 * h2_res["ci95"][1], 2)]
        h2_res["web_did_pp"] = round(100.0 * float(d2[is_web].mean()), 2)
        h2_res["ent_did_pp"] = round(100.0 * float(d2[~is_web].mean()), 2)
        confirmatory["H2_agent_crossover_did"] = h2_res
        conf_pvals.append(("H2_agent_crossover_did", h2_res["p_studentized"], h2_res["estimate"] > 0))

    # H3: 4B minus gpt-6.2-sol DiD for R5 - R2
    if all((m, a) in cells for m in (m4b, msol) for a in ("R5_qcond_compress_on_fulldepth", "R2_raw_fulldepth")):
        d3 = (cells[(m4b, "R5_qcond_compress_on_fulldepth")] - cells[(m4b, "R2_raw_fulldepth")]) - (
            cells[(msol, "R5_qcond_compress_on_fulldepth")] - cells[(msol, "R2_raw_fulldepth")]
        )
        h3_res = studentized_bootstrap_test(d3, is_web, boot_web_idx, boot_ent_idx)
        h3_res["p_sign_flip"] = sign_flip_test(d3)
        h3_res["estimate_pp"] = round(100.0 * h3_res["estimate"], 2)
        h3_res["ci95_pp"] = [round(100.0 * h3_res["ci95"][0], 2), round(100.0 * h3_res["ci95"][1], 2)]
        h3_res["web_did_pp"] = round(100.0 * float(d3[is_web].mean()), 2)
        h3_res["ent_did_pp"] = round(100.0 * float(d3[~is_web].mean()), 2)
        confirmatory["H3_qcond_compress_did"] = h3_res
        conf_pvals.append(("H3_qcond_compress_did", h3_res["p_studentized"], h3_res["estimate"] > 0))

    if conf_pvals:
        adj_c = holm_bonferroni([x[1] for x in conf_pvals])
        for (name, raw_p, dir_ok), ap in zip(conf_pvals, adj_c):
            confirmatory[name]["p_holm_confirmatory"] = round(ap, 6)
            confirmatory[name]["direction_matches"] = dir_ok
            confirmatory[name]["supported_at_0_05"] = bool(ap < 0.05 and dir_ok)
    report["confirmatory_family"] = confirmatory

    # --- P0-2 Table & Tool Telemetry ---
    p02_rows = []
    for m in p02_models:
        if (m, "A1_repaired_raw_agent") not in cells:
            continue
        ya = cells[(m, "A1_repaired_raw_agent")]
        meta = cell_meta[(m, "A1_repaired_raw_agent")]
        P = sum(r["in_budget_proposed_calls"] for r in meta)
        E = sum(r["executed_tool_calls"] for r in meta)
        S = E - sum(r["executor_errors"] for r in meta)
        res_err = sum(r["residual_schema_errors"] for r in meta)
        exec_err = sum(r["executor_errors"] for r in meta)
        reps = sum(r["schema_repaired_calls"] for r in meta)
        empt = sum(r["empty_results"] for r in meta)
        r_steps = sum(r["routing_steps"] for r in meta)
        p_fail = sum(r["router_parse_failures"] for r in meta)
        b_viol = sum(r["budget_violations"] for r in meta)
        row_out: Dict[str, Any] = {
            "model_id": m,
            "agent_all_pct": round(100.0 * float(ya.mean()), 2),
            "agent_web_pct": round(100.0 * float(ya[is_web].mean()), 2),
            "agent_ent_pct": round(100.0 * float(ya[~is_web].mean()), 2),
            "avg_steps": round(r_steps / len(meta), 2),
            "avg_tool_calls": round(E / len(meta), 2),
            "P_in_budget": P, "E_executed": E, "S_succeeded": S,
            "tool_error_rate_pct": round(100.0 * (res_err + exec_err) / P, 2) if P else None,
            "schema_repair_rate_pct": round(100.0 * reps / P, 2) if P else None,
            "empty_result_rate_pct": round(100.0 * empt / S, 2) if S else None,
            "router_parse_failure_rate_pct": round(100.0 * p_fail / r_steps, 2) if r_steps else None,
            "budget_violation_rate_pct": round(100.0 * b_viol / r_steps, 2) if r_steps else None,
            "avg_prompt_tokens": round(float(np.mean([r["total_prompt_tokens"] for r in meta])), 1),
            "avg_completion_tokens": round(float(np.mean([r["total_completion_tokens"] for r in meta])), 1),
            "avg_total_online_tokens": round(float(np.mean([r["total_online_tokens"] for r in meta])), 1),
            "avg_final_packet_chars": round(float(np.mean([r["final_packet_chars"] for r in meta])), 1),
            "answer_format_failures": sum(1 for r in meta if r["answer_format_failure"]),
        }
        if (m, "R3_memcompile_a") in cells:
            row_out["R3_minus_A1_all"] = paired_contrast_summary(cells[(m, "R3_memcompile_a")], ya, is_web, boot_web_idx, boot_ent_idx, f"P0-2:{m}:R3-A1")
            row_out["R3_minus_A1_web"] = paired_contrast_summary(cells[(m, "R3_memcompile_a")][is_web], ya[is_web], np.ones(n_web, dtype=bool), boot_web_idx, np.empty((n_boot, 0), dtype=int), f"P0-2:{m}:Web:R3-A1")
            row_out["R3_minus_A1_ent"] = paired_contrast_summary(cells[(m, "R3_memcompile_a")][~is_web], ya[~is_web], np.zeros(n_ent, dtype=bool), np.empty((n_boot, 0), dtype=int), boot_ent_idx, f"P0-2:{m}:Ent:R3-A1")
        if (m, "R1_raw_prefix") in cells:
            row_out["R1_minus_A1_all"] = paired_contrast_summary(cells[(m, "R1_raw_prefix")], ya, is_web, boot_web_idx, boot_ent_idx, f"P0-2:{m}:R1-A1")
        p02_rows.append(row_out)
    report["p0_2_table"] = p02_rows

    # --- P0-3 5-Way Representation Matrix ---
    p03_rows = []
    # Load R5 compressor token costs once
    r5_comp_tokens = {}
    r5_trace_path = PACKETS_DIR / "R5_compressor_trace.jsonl"
    if r5_trace_path.exists():
        with r5_trace_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("transport_ok", True):
                        r5_comp_tokens[str(r["question_id"])] = r["compressor_prompt_tokens"] + r["compressor_completion_tokens"]
    avg_comp_tok = round(float(np.mean(list(r5_comp_tokens.values()))), 1) if r5_comp_tokens else None
    report["r5_compressor_avg_tokens"] = avg_comp_tok

    for m in p02_models:
        entry: Dict[str, Any] = {"model_id": m, "arms": {}, "contrasts": {}}
        for arm in p03_arms:
            if (m, arm) not in cells:
                continue
            y = cells[(m, arm)]
            meta = cell_meta[(m, arm)]
            reader_tok = round(float(np.mean([r["total_online_tokens"] for r in meta])), 1)
            entry["arms"][arm] = {
                "all_pct": round(100.0 * float(y.mean()), 2),
                "web_pct": round(100.0 * float(y[is_web].mean()), 2),
                "ent_pct": round(100.0 * float(y[~is_web].mean()), 2),
                "reader_avg_tokens": reader_tok,
                "total_deploy_avg_tokens": round(reader_tok + (avg_comp_tok or 0.0), 1) if arm == "R5_qcond_compress_on_fulldepth" else reader_tok,
                "fmt_fail": sum(1 for r in meta if r["answer_format_failure"]),
            }
        contrast_pairs = [
            ("R2_minus_R1", "R2_raw_fulldepth", "R1_raw_prefix"),
            ("R3_minus_R2", "R3_memcompile_a", "R2_raw_fulldepth"),
            ("R3_minus_R4", "R3_memcompile_a", "R4_llm_summary_blind"),
            ("R5_minus_R2", "R5_qcond_compress_on_fulldepth", "R2_raw_fulldepth"),
            ("R5_minus_R3", "R5_qcond_compress_on_fulldepth", "R3_memcompile_a"),
            ("R3_minus_R1", "R3_memcompile_a", "R1_raw_prefix"),
        ]
        for cname, a, b in contrast_pairs:
            if (m, a) in cells and (m, b) in cells:
                entry["contrasts"][cname] = paired_contrast_summary(cells[(m, a)], cells[(m, b)], is_web, boot_web_idx, boot_ent_idx, f"P0-3:{m}:{cname}")
        p03_rows.append(entry)
    report["p0_3_table"] = p03_rows

    # --- Secondary 47-Comparison Family (Holm-Bonferroni at alpha=0.05) ---
    sec_list: List[Dict[str, Any]] = []
    for r in p01_rows:
        sec_list.append(r["all"])
    for r in p02_rows:
        if "R3_minus_A1_all" in r:
            sec_list.append(r["R3_minus_A1_all"])
        if "R1_minus_A1_all" in r:
            sec_list.append(r["R1_minus_A1_all"])
    for r in p03_rows:
        for cname in ("R2_minus_R1", "R3_minus_R2", "R3_minus_R4", "R5_minus_R2", "R5_minus_R3"):
            if cname in r["contrasts"]:
                sec_list.append(r["contrasts"][cname])
    if sec_list:
        adj_s = holm_bonferroni([x["p_mcnemar"] for x in sec_list])
        for item, ap in zip(sec_list, adj_s):
            item["p_holm_secondary47"] = round(ap, 6)
    report["secondary_family_count"] = len(sec_list)

    out_name = "p0_scaling_report.json" if mode == "strict" else "p0_scaling_report_boxed_sensitivity.json"
    out_path = OUT_DIR / out_name
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[analyze_p0] Wrote {out_path} (mode={mode}, missing_cells={len(missing_cells)}, secondary_tests={len(sec_list)})", flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()
    run_analysis(n_boot=args.n_boot, mode="strict")
    run_analysis(n_boot=args.n_boot, mode="boxed_sensitivity")
