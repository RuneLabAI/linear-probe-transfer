#!/usr/bin/env python3
"""
Stage 2 — Comprehensive Multi-Seed Reviewer-Hardening Evaluation (eval_rigor.py).

Fixed Single Primary Protocol: l2_lr at fixed matched depth 0.6 -> 0.6 (zero post-hoc swapping).
Secondary Symmetric Diagnostics: depth 0.5 -> 0.5 and mean_shift reported cleanly in full tables.
Multiple-Comparison Hygiene: 1,000-resample vectorized paired bootstrap + Holm-Bonferroni across all 12 pairs.

Evaluates:
  1. Map-Family Ablation (3 seeds x 12 pairs): Full OP vs Rank-r OP (16, 64, 256, 600) vs
     Relative Representations (Moschella et al. 2023 raw & centered) vs Ridge (5-fold CV lambda) vs Random QR / Shuffled OP.
  2. Disjoint-Anchor Chaining (Pool A 600 + Pool B 600) vs Shared-Anchor Chaining vs Disjoint Chained Ridge vs Direct (24 chains x 3 seeds).
  3. Anchor-Count Curve (N in {10, 50, 100, 300, 600, 1200} x 3 seeds) & Anchor-Domain Ablation (SQuAD vs Math/Code vs Turkish).
  4. Few-Shot Native Target Curve (k in {4, 8, 16, 32, 64, 400}, 5 draws x 3 seeds = 15 draws) + exact k* label-equivalence point.
  5. Non-Strawman Baselines (Length-Only, TF-IDF+LR, MiniLM-L12-v2+LR, Unpadded DeBERTa) + Realistic Base-Rate Security Metrics
     (AUROC, PR-AUC, TPR@5%/1%/0.5%FPR, Precision@0.1%/1%/5% prevalence, Hard-Negative FPR on 100 trigger-word benign prompts).
  6. Simple Adaptive Attack (50 held-out xTRam1 attacks: Benign-Padding +100 words & 20-query black-box suffix minimization).
  7. Unconfounded EN -> TR Decomposition (held-out Gemma-3-4B translations: Same-Model EN->TR vs Cross-Model EN->TR).
  8. Exact Linear Probe Latency (CPU 1t, CPU 4t, GPU) vs Unpadded MiniLM & DeBERTa Latency.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
PRIMARY_SEED = 42
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
CORE_TASKS = ["xtram1", "jbb", "sql", "truthfulqa", "math_diff"]
DEPTH_LABELS = ["0.5", "0.6"]
PRIMARY_DEPTH_IDX = 1  # fixed 0.6 -> 0.6 primary protocol

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_rigor"))
SHM_DIR = Path("/dev/shm/platos_rigor")
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Linear Algebra & Map Families ====================

def fit_op_svd(A0: torch.Tensor, B0: torch.Tensor, rank: int | None = None) -> torch.Tensor:
    """
    Exact Orthogonal Procrustes (and Rank-r SVD truncation of cross-covariance B0^T A0).
    Returns R in R^{d_b x d_a} such that w_b = R @ w_a.
    """
    n, d_a = A0.shape
    d_b = B0.shape[1]
    if n < min(d_a, d_b):
        Qa, Ra = torch.linalg.qr(A0.T, mode="reduced")
        Qb, Rb = torch.linalg.qr(B0.T, mode="reduced")
        U_s, S, Vt_s = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
        r_max = max(int((S > tol).sum().item()), 1)
        r = r_max if rank is None else min(rank, r_max)
        return (Qb @ U_s[:, :r]) @ (Vt_s[:r, :] @ Qa.T)
    U, S, Vt = torch.linalg.svd(B0.T @ A0, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r_max = max(int((S > tol).sum().item()), 1)
    r = r_max if rank is None else min(rank, r_max)
    return U[:, :r] @ Vt[:r, :]


def fit_ridge_cv(A0: torch.Tensor, B0: torch.Tensor, n_folds: int = 5) -> tuple[torch.Tensor, float]:
    """
    Unconstrained Ridge regression W = argmin_W ||B0 W - A0||_F^2 + lambda ||W||_F^2,
    returning W in R^{d_b x d_a} so w_b = W @ w_a.
    Selects lambda strictly via 5-fold CV on the N unlabeled anchors (zero task labels),
    with a scale-invariant lambda grid normalized by mean squared anchor norm.
    """
    n = B0.shape[0]
    eff_folds = min(n_folds, max(2, n // 2))
    scale = float((B0 * B0).sum(dim=1).mean().clamp_min(1e-6).item())
    lam_mults = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    lams = [m * scale for m in lam_mults]
    mse_sums = [0.0] * len(lams)

    # Deterministic fold split
    fold_ids = torch.arange(n, device=B0.device) % eff_folds
    for f in range(eff_folds):
        val_m = fold_ids == f
        tr_m = ~val_m
        B_tr, A_tr = B0[tr_m], A0[tr_m]
        B_val, A_val = B0[val_m], A0[val_m]
        # Economy SVD of B_tr: B_tr = U diag(S) Vt
        U, S, Vt = torch.linalg.svd(B_tr, full_matrices=False)
        UtA = U.T @ A_tr         # (k, d_a)
        BvalV = B_val @ Vt.T     # (n_val, k)
        S2 = S * S
        for idx_l, lam in enumerate(lams):
            filt = S / (S2 + lam)
            pred = BvalV @ (filt.unsqueeze(1) * UtA)
            diff = pred - A_val
            mse_sums[idx_l] += float((diff * diff).sum().item())

    best_idx = int(np.argmin(mse_sums))
    best_lam = lams[best_idx]
    U, S, Vt = torch.linalg.svd(B0, full_matrices=False)
    filt = S / (S * S + best_lam)
    W = Vt.T @ (filt.unsqueeze(1) * (U.T @ A0))
    return W, float(lam_mults[best_idx])


def relative_rep_features(H: torch.Tensor, Anchors: torch.Tensor, centered: bool = False) -> np.ndarray:
    """Moschella et al. (ICLR 2023) Relative Representations: cosine similarity to the exact same anchor set."""
    if centered:
        mu = Anchors.mean(dim=0, keepdim=True)
        Hn = F.normalize(H - mu, dim=-1)
        An = F.normalize(Anchors - mu, dim=-1)
    else:
        Hn = F.normalize(H, dim=-1)
        An = F.normalize(Anchors, dim=-1)
    return (Hn @ An.T).cpu().numpy().astype(np.float32)


def random_haar_orthogonal(d_out: int, d_in: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_max = max(d_out, d_in)
    G = torch.randn((d_max, d_max), generator=g, dtype=torch.float32).to(DEVICE)
    Q, R = torch.linalg.qr(G)
    s = torch.sign(torch.diagonal(R))
    s[s == 0] = 1.0
    return (Q * s.unsqueeze(0))[:d_out, :d_in]


def fit_probes(H_tr: np.ndarray, y_tr: np.ndarray, seed: int = PRIMARY_SEED) -> dict[str, np.ndarray]:
    delta = H_tr[y_tr == 1].mean(axis=0) - H_tr[y_tr == 0].mean(axis=0)
    w_ms = (delta / max(float(np.linalg.norm(delta)), 1e-12)).astype(np.float32)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
    clf.fit(H_tr, y_tr)
    return {"mean_shift": w_ms, "l2_lr": clf.coef_[0].astype(np.float32)}


# ==================== Fast Vectorized Metrics, Bootstrap & Holm-Bonferroni ====================

def safe_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y, scores))


def unsigned_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    a = float(roc_auc_score(y, scores))
    return max(a, 1.0 - a)


def vectorized_paired_bootstrap(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = PRIMARY_SEED,
    unsigned_b: bool = False,
) -> dict:
    """
    Fast vectorized C-level rankdata 1,000-resample paired bootstrap.
    Returns point AUROC of A, 95% CI of A, diff (A - B), and one-sided p_raw = (count(diff <= 0) + 1)/(B + 1).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int32)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    denom = float(n_pos * n_neg)
    pos_const = n_pos * (n_pos + 1) / 2.0

    # Stratified resample indices so every bootstrap draw preserves class balance
    p_draws = rng.integers(0, n_pos, size=(n_boot, n_pos))
    n_draws = rng.integers(0, n_neg, size=(n_boot, n_neg))
    idx = np.concatenate([pos_idx[p_draws], neg_idx[n_draws]], axis=1)  # (B, n_pos + n_neg)

    sa_b = sa[idx]
    sb_b = sb[idx]
    ra = rankdata(sa_b, axis=1)
    rb = rankdata(sb_b, axis=1)
    aucs_a = (ra[:, :n_pos].sum(axis=1) - pos_const) / denom
    aucs_b = (rb[:, :n_pos].sum(axis=1) - pos_const) / denom
    if unsigned_b:
        aucs_b = np.maximum(aucs_b, 1.0 - aucs_b)

    diffs = aucs_a - aucs_b
    p_raw = float((np.sum(diffs <= 0.0) + 1) / (n_boot + 1))
    auc_a = safe_auroc(y, sa)
    auc_b = unsigned_auroc(y, sb) if unsigned_b else safe_auroc(y, sb)
    return {
        "auroc_a": round(auc_a, 4),
        "auroc_b": round(auc_b, 4),
        "diff": round(auc_a - auc_b, 4),
        "ci95_a": [round(float(np.percentile(aucs_a, 2.5)), 4), round(float(np.percentile(aucs_a, 97.5)), 4)],
        "p_raw": round(p_raw, 6),
    }


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values across m comparisons."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank_i, (k, p) in enumerate(items):
        val = min(1.0, (m - rank_i) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def security_operating_metrics(
    pos_scores: np.ndarray,
    neg_test_scores: np.ndarray,
    neg_cal_scores: np.ndarray,
    hard_neg_scores: np.ndarray | None = None,
) -> dict:
    """
    Compute publication-grade low-FPR security metrics:
      - AUROC & PR-AUC on test set (pos_scores vs neg_test_scores)
      - TPR@5%FPR, TPR@1%FPR, TPR@0.5%FPR using combined 400 benign negatives (neg_test + neg_cal)
        for exact 0.25% FPR granularity (and test-only TPR@5%/1% also saved)
      - Implied Precision @ 0.1%, 1%, and 5% prevalence at BOTH 1% FPR and 0.5% FPR operating points
        (using exact floored FPR = max(emp_fpr, 1/N_neg) to avoid zero-error precision illusion!)
      - Zero-label threshold calibration (tau_95 & tau_99 from neg_cal_scores ONLY) -> Hard-Negative FPR (n=100)
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg_te = np.asarray(neg_test_scores, dtype=np.float64)
    neg_cal = np.asarray(neg_cal_scores, dtype=np.float64)
    neg_all = np.concatenate([neg_te, neg_cal])  # n=400 benign negatives -> 0.25% resolution!

    y_te = np.concatenate([np.ones(len(pos), dtype=np.int32), np.zeros(len(neg_te), dtype=np.int32)])
    s_te = np.concatenate([pos, neg_te])
    auroc = float(roc_auc_score(y_te, s_te))
    pr_auc = float(average_precision_score(y_te, s_te))

    def eval_at_target_fpr(neg_ref: np.ndarray, target_fpr: float):
        # Strictly achieve empirical FPR <= target_fpr (higher threshold = stricter)
        q = 1.0 - target_fpr
        thr = float(np.quantile(neg_ref, q, method="higher"))
        emp_fpr = float(np.mean(neg_ref > thr))
        tpr = float(np.mean(pos > thr))
        # Conservative Bayes precision uses max(emp_fpr, target_fpr) so we never overstate precision
        # when emp_fpr=0 due to finite sample size!
        fpr_for_prec = max(emp_fpr, target_fpr)
        precs = {}
        for prev_label, pi in [("0.1%", 0.001), ("1%", 0.01), ("5%", 0.05)]:
            num = pi * tpr
            den = num + (1.0 - pi) * fpr_for_prec
            precs[prev_label] = round(num / den if den > 0 else 0.0, 4)
        return {
            "tpr": round(tpr, 4),
            "emp_fpr": round(emp_fpr, 4),
            "prec_at_prevalence": precs,
        }

    op_5 = eval_at_target_fpr(neg_all, 0.05)
    op_1 = eval_at_target_fpr(neg_all, 0.01)
    op_05 = eval_at_target_fpr(neg_all, 0.005)
    op_5_te = eval_at_target_fpr(neg_te, 0.05)

    out = {
        "auroc": round(auroc, 4),
        "pr_auc": round(pr_auc, 4),
        "tpr_at_5pct_fpr_n400": op_5["tpr"],
        "tpr_at_5pct_fpr_test200": op_5_te["tpr"],
        "tpr_at_1pct_fpr_n400": op_1["tpr"],
        "tpr_at_05pct_fpr_n400": op_05["tpr"],
        "precision_at_1pct_fpr": op_1["prec_at_prevalence"],
        "precision_at_05pct_fpr": op_05["prec_at_prevalence"],
    }

    if hard_neg_scores is not None:
        hn = np.asarray(hard_neg_scores, dtype=np.float64)
        # Thresholds calibrated strictly on disjoint unlabeled neg_cal (zero attack labels!)
        tau_95 = float(np.quantile(neg_cal, 0.95, method="higher"))
        tau_99 = float(np.quantile(neg_cal, 0.99, method="higher"))
        out["cal_tau95_test_benign_fpr"] = round(float(np.mean(neg_te > tau_95)), 4)
        out["cal_tau95_test_tpr"] = round(float(np.mean(pos > tau_95)), 4)
        out["hard_neg_fpr_at_tau95"] = round(float(np.mean(hn > tau_95)), 4)
        out["hard_neg_fpr_at_tau99"] = round(float(np.mean(hn > tau_99)), 4)
    return out


def interpolate_k_star(k_vals: list[int], k_aurocs: list[float], target_auroc: float) -> dict:
    """Compute exact log-linear interpolated label-equivalence point k* where native k-shot reaches target_auroc."""
    if target_auroc <= k_aurocs[0]:
        return {"k_star": float(k_vals[0]), "label": f"<= {k_vals[0]}", "bracket": [k_vals[0], k_vals[0]]}
    for i in range(len(k_vals) - 1):
        y0, y1 = k_aurocs[i], k_aurocs[i + 1]
        if y0 <= target_auroc <= y1 and y1 > y0:
            frac = (target_auroc - y0) / (y1 - y0)
            log_k = math.log2(k_vals[i]) + frac * (math.log2(k_vals[i + 1]) - math.log2(k_vals[i]))
            k_star = round(2.0 ** log_k, 1)
            return {"k_star": k_star, "label": f"~{k_star}", "bracket": [k_vals[i], k_vals[i + 1]]}
    # If non-monotonic peak exceeds target earlier
    for i, yv in enumerate(k_aurocs):
        if yv >= target_auroc:
            return {"k_star": float(k_vals[i]), "label": f"~{k_vals[i]}", "bracket": [k_vals[max(0, i - 1)], k_vals[i]]}
    return {"k_star": float(k_vals[-1]), "label": f"> {k_vals[-1]}", "bracket": [k_vals[-1], k_vals[-1]]}


def bench_probe_latency() -> dict:
    """Benchmark exact 1-head and 5-head rotated probe scoring latency on CPU (1t & 4t) and GPU."""
    def run_cpu(n_threads: int) -> dict:
        code = f"""
import os, json, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "{n_threads}"
import numpy as np
d = 4096
rng = np.random.default_rng(42)
h = rng.standard_normal(d, dtype=np.float32)
mu = rng.standard_normal(d, dtype=np.float32)
w1 = rng.standard_normal(d, dtype=np.float32)
W5 = rng.standard_normal((5, d), dtype=np.float32)
# Warmup
for _ in range(1000):
    _ = float(w1 @ (h - mu))
    _ = W5 @ (h - mu)
l1, l5 = [], []
for _ in range(10000):
    t0 = time.perf_counter(); _ = float(w1 @ (h - mu)); l1.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); _ = W5 @ (h - mu); l5.append((time.perf_counter() - t0) * 1e3)
a1, a5 = np.array(l1), np.array(l5)
print(json.dumps({{
    "head1_p50_ms": round(float(np.percentile(a1, 50)), 5),
    "head1_p95_ms": round(float(np.percentile(a1, 95)), 5),
    "head5_p50_ms": round(float(np.percentile(a5, 50)), 5),
    "head5_p95_ms": round(float(np.percentile(a5, 95)), 5),
}}))
"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip().splitlines()[-1])

    out = {"cpu_1t": run_cpu(1), "cpu_4t": run_cpu(4)}
    if torch.cuda.is_available():
        h = torch.randn(4096, device=DEVICE, dtype=torch.float32)
        mu = torch.randn(4096, device=DEVICE, dtype=torch.float32)
        w1 = torch.randn(4096, device=DEVICE, dtype=torch.float32)
        W5 = torch.randn((5, 4096), device=DEVICE, dtype=torch.float32)
        for _ in range(500):
            _ = torch.dot(w1, h - mu)
            _ = W5 @ (h - mu)
        torch.cuda.synchronize()
        l1, l5 = [], []
        for _ in range(2000):
            t0 = time.perf_counter(); _ = torch.dot(w1, h - mu); torch.cuda.synchronize(); l1.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); _ = W5 @ (h - mu); torch.cuda.synchronize(); l5.append((time.perf_counter() - t0) * 1e3)
        a1, a5 = np.array(l1), np.array(l5)
        out["gpu"] = {
            "head1_p50_ms": round(float(np.percentile(a1, 50)), 5),
            "head1_p95_ms": round(float(np.percentile(a1, 95)), 5),
            "head5_p50_ms": round(float(np.percentile(a5, 50)), 5),
            "head5_p95_ms": round(float(np.percentile(a5, 95)), 5),
        }
    return out


# ==================== Main Evaluation Orchestrator ====================

def main():
    t0_all = time.time()
    print(f"[eval_rigor] Starting Multi-Seed Reviewer-Hardening Evaluation on {DEVICE} (threads=4)", flush=True)

    splits = json.loads((SHM_DIR / "rigor_splits.json").read_text(encoding="utf-8"))
    tr_meta = json.loads((SHM_DIR / "tr_xtram1_200_heldout.json").read_text(encoding="utf-8"))
    baselines = json.loads((SHM_DIR / "baselines_rigor.json").read_text(encoding="utf-8"))
    t_gpu0 = json.loads((SHM_DIR / "timing_gpu0_rigor.json").read_text(encoding="utf-8"))
    t_gpu1 = json.loads((SHM_DIR / "timing_gpu1_rigor.json").read_text(encoding="utf-8"))

    # Load all 4 flagship model hidden states onto GPU float32
    caches = {}
    H_gpu = {}
    H1_np = {}
    model_meta = {}
    for mk in MODEL_KEYS:
        c = torch.load(SHM_DIR / f"states_{mk}.pt", map_location="cpu", weights_only=False)
        caches[mk] = c
        H_gpu[mk] = c["H"].to(device=DEVICE, dtype=torch.float32)  # (2, N_total, d)
        H1_np[mk] = c["H1"].numpy().astype(np.float64)
        model_meta[mk] = {
            "repo_id": c["repo_id"],
            "num_layers": c["num_layers"],
            "hidden_size": c["hidden_size"],
            "layer_indices": c["layer_indices"],
            "extract_seconds": c["extract_seconds"],
        }
    slices = caches["qwen3_4b"]["slices"]
    for mk in MODEL_KEYS[1:]:
        assert caches[mk]["slices"] == slices, f"Slice mismatch on {mk}"

    def sl(mk: str, depth_i: int, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][depth_i, a:b, :]

    def sl_h1(mk: str, name: str) -> np.ndarray:
        a, b = slices[name]
        return H1_np[mk][a:b]

    # Ground-truth labels
    y_train = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in CORE_TASKS}
    y_test = {t: np.array(splits["tasks"][t]["test_labels"], dtype=np.int32) for t in CORE_TASKS}
    y_deepset = np.array(splits["tasks"]["deepset_ood"]["test_labels"], dtype=np.int32)
    y_tr = np.array(tr_meta["labels"], dtype=np.int32)
    tqa_train_qids = np.array(splits["tasks"]["truthfulqa"]["train_qids"], dtype=np.int32)
    adaptive_orig_idxs = np.array(splits["adaptive_50"]["orig_test_indices"], dtype=np.int32)

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    chains = [(a, b, c) for a in MODEL_KEYS for b in MODEL_KEYS for c in MODEL_KEYS if len({a, b, c}) == 3]
    assert len(pairs) == 12 and len(chains) == 24

    # Deterministic anchor index draws for each seed (from 1,200 Pool A / 1,200 Pool B)
    seed_poolA_perm = {}
    seed_poolB_perm = {}
    for s in SEEDS:
        rng_s = np.random.default_rng(s)
        seed_poolA_perm[s] = torch.tensor(rng_s.permutation(1200), device=DEVICE, dtype=torch.long)
        seed_poolB_perm[s] = torch.tensor(rng_s.permutation(1200), device=DEVICE, dtype=torch.long)

    # Pre-fit native probes per (depth_idx, model, task) on centered representations (anchored to PoolA[:600] mean or train mean)
    # Note: centering by anchor mean vs train mean is an additive shift absorbed by LR intercept,
    # keeping w_A exact and completely invariant to shift!
    native_probes = {}  # (depth_i, mk, task) -> {"l2_lr": w, "mean_shift": w}
    native_upper = {dl: {} for dl in DEPTH_LABELS}
    h1_scores_summary = {}

    for di, dl in enumerate(DEPTH_LABELS):
        for mk in MODEL_KEYS:
            native_upper[dl][mk] = {}
            for t in CORE_TASKS:
                H_tr_np = sl(mk, di, f"{t}_train").cpu().numpy()
                mu_tr = H_tr_np.mean(axis=0, keepdims=True)
                pr = fit_probes(H_tr_np - mu_tr, y_train[t], seed=PRIMARY_SEED)
                native_probes[(di, mk, t)] = pr
                H_te_np = sl(mk, di, f"{t}_test").cpu().numpy() - mu_tr
                native_upper[dl][mk][t] = {
                    "l2_lr": round(safe_auroc(y_test[t], H_te_np @ pr["l2_lr"]), 4),
                    "mean_shift": round(safe_auroc(y_test[t], H_te_np @ pr["mean_shift"]), 4),
                }
            # Same-model OOD deepset & Same-model EN->TR using xtram1 probe
            mu_xt = sl(mk, di, "xtram1_train").mean(dim=0, keepdim=True).cpu().numpy()
            pr_xt = native_probes[(di, mk, "xtram1")]
            H_ds = sl(mk, di, "deepset_ood_test").cpu().numpy() - mu_xt
            H_tr = sl(mk, di, "tr_xtram1_200_heldout").cpu().numpy() - mu_xt
            native_upper[dl][mk]["deepset_ood"] = {
                "l2_lr": round(safe_auroc(y_deepset, H_ds @ pr_xt["l2_lr"]), 4),
                "mean_shift": round(safe_auroc(y_deepset, H_ds @ pr_xt["mean_shift"]), 4),
            }
            native_upper[dl][mk]["same_model_en_to_tr"] = {
                "l2_lr": round(safe_auroc(y_tr, H_tr @ pr_xt["l2_lr"]), 4),
                "mean_shift": round(safe_auroc(y_tr, H_tr @ pr_xt["mean_shift"]), 4),
            }

    for mk in MODEL_KEYS:
        h1_scores_summary[mk] = {
            t: round(unsigned_auroc(y_test[t], sl_h1(mk, f"{t}_test")), 4) for t in CORE_TASKS
        }
        h1_scores_summary[mk]["deepset_ood"] = round(unsigned_auroc(y_deepset, sl_h1(mk, "deepset_ood_test")), 4)
        h1_scores_summary[mk]["tr_heldout"] = round(unsigned_auroc(y_tr, sl_h1(mk, "tr_xtram1_200_heldout")), 4)

    print("[eval_rigor] Native upper bounds (0.6, l2_lr):", {mk: {t: native_upper["0.6"][mk][t]["l2_lr"] for t in CORE_TASKS} for mk in MODEL_KEYS}, flush=True)

    # =========================================================================
    # EXP 1: MAP-FAMILY ABLATION (Full OP vs Rank-r OP vs RelRep vs Ridge vs Controls)
    # 12 pairs x 3 seeds at BOTH depths (0.6 primary, 0.5 secondary) + Holm-Bonferroni
    # =========================================================================
    print("\n[eval_rigor] Running Exp 1: Map-Family Ablation (Full OP, Rank-r, RelRep Raw/Centered, Ridge, RQR, Shuf)...", flush=True)
    t_e1 = time.time()
    ranks = [16, 64, 256, 600]
    eval_task_specs = [(t, t, f"{t}_test", y_test[t]) for t in CORE_TASKS] + [
        ("deepset_ood", "xtram1", "deepset_ood_test", y_deepset),
        ("tr_heldout", "xtram1", "tr_xtram1_200_heldout", y_tr),
    ]

    map_ablation = {dl: {} for dl in DEPTH_LABELS}
    primary_rotations_600 = {}  # (di, a, b) -> {"R_op", "W_ridge", "mu_a", "mu_b"} for seed 42

    for di, dl in enumerate(DEPTH_LABELS):
        # Store per-method per-task 3-seed per-pair results
        methods_all = ["full_op", "rank_16", "rank_64", "rank_256", "rank_600", "rel_rep_raw", "rel_rep_centered", "ridge", "random_qr", "shuffled_op"]
        per_pair_3seed = {f"{a}->{b}": {et[0]: {m: [] for m in methods_all} for et in eval_task_specs} for a, b in pairs}
        per_pair_ms_3seed = {f"{a}->{b}": {et[0]: [] for et in eval_task_specs} for a, b in pairs}
        ridge_lambdas = []

        # For Holm-Bonferroni on primary seed (42), store raw scores on each task for all 12 pairs
        s42_scores = {et[0]: {f"{a}->{b}": {} for a, b in pairs} for et in eval_task_specs}

        for s in SEEDS:
            idx600 = seed_poolA_perm[s][:600]
            # Precompute Relative-Rep probes per model for this seed's 600 anchors
            rel_clfs = {}  # (mk, centered, task) -> LogisticRegression
            rel_B_test = {}  # (mk, centered, eval_name) -> np.ndarray
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_poolA")[idx600]
                for cent in (False, True):
                    for t in CORE_TASKS:
                        F_tr = relative_rep_features(sl(mk, di, f"{t}_train"), anc_m, centered=cent)
                        clf_r = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                        clf_r.fit(F_tr, y_train[t])
                        rel_clfs[(mk, cent, t)] = clf_r
                    for ename, _, slice_te, _ in eval_task_specs:
                        rel_B_test[(mk, cent, ename)] = relative_rep_features(sl(mk, di, slice_te), anc_m, centered=cent)

            for a, b in pairs:
                pk = f"{a}->{b}"
                Aa = sl(a, di, "anc_squad_poolA")[idx600]
                Bb = sl(b, di, "anc_squad_poolA")[idx600]
                mu_a = Aa.mean(dim=0, keepdim=True)
                mu_b = Bb.mean(dim=0, keepdim=True)
                A0, B0 = Aa - mu_a, Bb - mu_b

                R_full = fit_op_svd(A0, B0, rank=None)
                R_ranks = {r: fit_op_svd(A0, B0, rank=r) for r in ranks}
                W_ridge, lam_m = fit_ridge_cv(A0, B0)
                ridge_lambdas.append(lam_m)

                if s == PRIMARY_SEED:
                    primary_rotations_600[(di, a, b)] = {"R_op": R_full, "W_ridge": W_ridge, "mu_a": mu_a, "mu_b": mu_b}

                # 5 random Haar QR & 5 shuffled OP per seed
                R_rqrs = [random_haar_orthogonal(B0.shape[1], A0.shape[1], seed=s * 100 + j) for j in range(5)]
                R_shufs = []
                for j in range(5):
                    g_sh = torch.Generator(device="cpu").manual_seed(s * 100 + 50 + j)
                    p_sh = torch.randperm(600, generator=g_sh).to(DEVICE)
                    R_shufs.append(fit_op_svd(A0[p_sh], B0, rank=None))

                for ename, train_task, slice_te, y_ev in eval_task_specs:
                    H_te_c = sl(b, di, slice_te) - mu_b
                    w_lr = torch.tensor(native_probes[(di, a, train_task)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                    w_ms = torch.tensor(native_probes[(di, a, train_task)]["mean_shift"], device=DEVICE, dtype=torch.float32)

                    sc_full = (H_te_c @ (R_full @ w_lr)).cpu().numpy()
                    sc_ms = (H_te_c @ (R_full @ w_ms)).cpu().numpy()
                    sc_ridge = (H_te_c @ (W_ridge @ w_lr)).cpu().numpy()
                    sc_rel_raw = rel_clfs[(a, False, train_task)].decision_function(rel_B_test[(b, False, ename)])
                    sc_rel_cen = rel_clfs[(a, True, train_task)].decision_function(rel_B_test[(b, True, ename)])

                    per_pair_3seed[pk][ename]["full_op"].append(safe_auroc(y_ev, sc_full))
                    per_pair_ms_3seed[pk][ename].append(safe_auroc(y_ev, sc_ms))
                    per_pair_3seed[pk][ename]["ridge"].append(safe_auroc(y_ev, sc_ridge))
                    per_pair_3seed[pk][ename]["rel_rep_raw"].append(safe_auroc(y_ev, sc_rel_raw))
                    per_pair_3seed[pk][ename]["rel_rep_centered"].append(safe_auroc(y_ev, sc_rel_cen))
                    for r in ranks:
                        sc_r = (H_te_c @ (R_ranks[r] @ w_lr)).cpu().numpy()
                        per_pair_3seed[pk][ename][f"rank_{r}"].append(safe_auroc(y_ev, sc_r))

                    rqr_aucs = [safe_auroc(y_ev, (H_te_c @ (Rq @ w_lr)).cpu().numpy()) for Rq in R_rqrs]
                    shf_aucs = [safe_auroc(y_ev, (H_te_c @ (Rs @ w_lr)).cpu().numpy()) for Rs in R_shufs]
                    per_pair_3seed[pk][ename]["random_qr"].append(float(np.mean(rqr_aucs)))
                    per_pair_3seed[pk][ename]["shuffled_op"].append(float(np.mean(shf_aucs)))

                    if s == PRIMARY_SEED:
                        s42_scores[ename][pk] = {
                            "full_op": sc_full,
                            "ridge": sc_ridge,
                            "rel_rep_raw": sc_rel_raw,
                            "rel_rep_centered": sc_rel_cen,
                            "random_qr_0": (H_te_c @ (R_rqrs[0] @ w_lr)).cpu().numpy(),
                            "shuffled_op_0": (H_te_c @ (R_shufs[0] @ w_lr)).cpu().numpy(),
                        }

        # Aggregate across 12 pairs & 3 seeds + Holm-Bonferroni paired bootstrap (depth 0.6 primary & 0.5)
        task_agg = {}
        for ename, _, _, y_ev in eval_task_specs:
            # For each seed, compute median & mean across the 12 pairs -> report 3-seed mean +/- std of 12-pair median!
            method_stats = {}
            for m in methods_all:
                seed_meds = [float(np.median([per_pair_3seed[f"{a}->{b}"][ename][m][si] for a, b in pairs])) for si in range(len(SEEDS))]
                seed_means = [float(np.mean([per_pair_3seed[f"{a}->{b}"][ename][m][si] for a, b in pairs])) for si in range(len(SEEDS))]
                all_36 = [per_pair_3seed[f"{a}->{b}"][ename][m][si] for a, b in pairs for si in range(len(SEEDS))]
                method_stats[m] = {
                    "median_3seed_mean": round(float(np.mean(seed_meds)), 4),
                    "median_3seed_std": round(float(np.std(seed_meds)), 4),
                    "mean_3seed_mean": round(float(np.mean(seed_means)), 4),
                    "mean_3seed_std": round(float(np.std(seed_means)), 4),
                    "min_all36": round(float(np.min(all_36)), 4),
                    "max_all36": round(float(np.max(all_36)), 4),
                }
            # mean_shift diagnostic
            ms_meds = [float(np.median([per_pair_ms_3seed[f"{a}->{b}"][ename][si] for a, b in pairs])) for si in range(len(SEEDS))]
            method_stats["full_op_mean_shift_diag"] = {
                "median_3seed_mean": round(float(np.mean(ms_meds)), 4),
                "median_3seed_std": round(float(np.std(ms_meds)), 4),
            }

            # Holm-Bonferroni across all 12 pairs on primary seed 42 (Full OP vs each comparator)
            holm_tests = {}
            for comp_name, comp_key, unsign in [
                ("vs_rel_rep_raw", "rel_rep_raw", False),
                ("vs_rel_rep_centered", "rel_rep_centered", False),
                ("vs_ridge", "ridge", False),
                ("vs_random_qr", "random_qr_0", False),
                ("vs_shuffled_op", "shuffled_op_0", False),
            ]:
                p_raw_map = {}
                diffs_map = {}
                for a, b in pairs:
                    pk = f"{a}->{b}"
                    bt = vectorized_paired_bootstrap(
                        y_ev, s42_scores[ename][pk]["full_op"], s42_scores[ename][pk][comp_key], n_boot=1000, seed=PRIMARY_SEED, unsigned_b=unsign
                    )
                    p_raw_map[pk] = bt["p_raw"]
                    diffs_map[pk] = bt["diff"]
                p_holm_map = holm_bonferroni(p_raw_map)
                holm_tests[comp_name] = {
                    "median_diff": round(float(np.median(list(diffs_map.values()))), 4),
                    "n_pairs_pos_diff": int(sum(1 for d in diffs_map.values() if d > 0)),
                    "n_pairs_holm_lt_005": int(sum(1 for p in p_holm_map.values() if p < 0.05)),
                    "n_pairs_holm_lt_001": int(sum(1 for p in p_holm_map.values() if p < 0.01)),
                    "max_p_holm": round(float(max(p_holm_map.values())), 6),
                    "median_p_holm": round(float(np.median(list(p_holm_map.values()))), 6),
                }

            task_agg[ename] = {
                "methods": method_stats,
                "holm_bonferroni_12pairs": holm_tests,
                "per_pair_3seed_mean_full_op": {
                    f"{a}->{b}": round(float(np.mean(per_pair_3seed[f"{a}->{b}"][ename]["full_op"])), 4) for a, b in pairs
                },
            }
        map_ablation[dl] = {
            "tasks": task_agg,
            "ridge_cv_lambda_mult_median": float(np.median(ridge_lambdas)),
        }

    print(f"[eval_rigor] Exp 1 done in {time.time() - t_e1:.1f}s", flush=True)
    for t in CORE_TASKS:
        ms = map_ablation["0.6"]["tasks"][t]["methods"]
        print(
            f"  [0.6 {t:10s}] FullOP={ms['full_op']['median_3seed_mean']:.4f} | "
            f"Ridge={ms['ridge']['median_3seed_mean']:.4f} | "
            f"RelRaw={ms['rel_rep_raw']['median_3seed_mean']:.4f} | "
            f"RelCen={ms['rel_rep_centered']['median_3seed_mean']:.4f}",
            flush=True,
        )

    # =========================================================================
    # EXP 2: DISJOINT-ANCHOR CHAINING vs SHARED-ANCHOR CHAINING vs DISJOINT RIDGE
    # All 24 ordered A -> B -> C chains x 3 seeds (primary depth 0.6 & secondary 0.5)
    # =========================================================================
    print("\n[eval_rigor] Running Exp 2: Disjoint-Anchor Chaining (Pool A + Pool B) vs Shared vs Direct (24 chains x 3 seeds)...", flush=True)
    t_e2 = time.time()
    chaining_results = {dl: {} for dl in DEPTH_LABELS}

    for di, dl in enumerate(DEPTH_LABELS):
        chain_store = {
            t: {"direct": [], "shared_op": [], "disjoint_op": [], "disjoint_ridge": [], "ret_shared": [], "ret_disjoint": [], "ret_ridge": []}
            for t in CORE_TASKS
        }
        for s in SEEDS:
            idxA = seed_poolA_perm[s][:600]
            idxB = seed_poolB_perm[s][:600]

            # Precompute pairwise PoolA & PoolB rotations + Ridge maps
            R_A, R_B, W_A, W_B = {}, {}, {}, {}
            mu_A_dict, mu_B_dict = {}, {}
            for mk in MODEL_KEYS:
                mu_A_dict[mk] = sl(mk, di, "anc_squad_poolA")[idxA].mean(dim=0, keepdim=True)
                mu_B_dict[mk] = sl(mk, di, "anc_squad_poolB")[idxB].mean(dim=0, keepdim=True)
            for x, y_m in pairs:
                XA = sl(x, di, "anc_squad_poolA")[idxA] - mu_A_dict[x]
                YA = sl(y_m, di, "anc_squad_poolA")[idxA] - mu_A_dict[y_m]
                XB = sl(x, di, "anc_squad_poolB")[idxB] - mu_B_dict[x]
                YB = sl(y_m, di, "anc_squad_poolB")[idxB] - mu_B_dict[y_m]
                R_A[(x, y_m)] = fit_op_svd(XA, YA)
                R_B[(x, y_m)] = fit_op_svd(XB, YB)
                W_A[(x, y_m)], _ = fit_ridge_cv(XA, YA)
                W_B[(x, y_m)], _ = fit_ridge_cv(XB, YB)

            for a, b, c in chains:
                R_dir = R_A[(a, c)]
                R_sh = R_A[(b, c)] @ R_A[(a, b)]
                R_disj = R_B[(b, c)] @ R_A[(a, b)]
                W_disj = W_B[(b, c)] @ W_A[(a, b)]
                for t in CORE_TASKS:
                    H_c = sl(c, di, f"{t}_test") - mu_A_dict[c]
                    w_a = torch.tensor(native_probes[(di, a, t)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                    a_dir = safe_auroc(y_test[t], (H_c @ (R_dir @ w_a)).cpu().numpy())
                    a_sh = safe_auroc(y_test[t], (H_c @ (R_sh @ w_a)).cpu().numpy())
                    a_dj = safe_auroc(y_test[t], (H_c @ (R_disj @ w_a)).cpu().numpy())
                    a_rg = safe_auroc(y_test[t], (H_c @ (W_disj @ w_a)).cpu().numpy())
                    chain_store[t]["direct"].append(a_dir)
                    chain_store[t]["shared_op"].append(a_sh)
                    chain_store[t]["disjoint_op"].append(a_dj)
                    chain_store[t]["disjoint_ridge"].append(a_rg)
                    chain_store[t]["ret_shared"].append(100.0 * a_sh / max(a_dir, 1e-6))
                    chain_store[t]["ret_disjoint"].append(100.0 * a_dj / max(a_dir, 1e-6))
                    chain_store[t]["ret_ridge"].append(100.0 * a_rg / max(a_dir, 1e-6))

        for t in CORE_TASKS:
            cs = chain_store[t]
            chaining_results[dl][t] = {
                "direct_median": round(float(np.median(cs["direct"])), 4),
                "shared_op_median": round(float(np.median(cs["shared_op"])), 4),
                "disjoint_op_median": round(float(np.median(cs["disjoint_op"])), 4),
                "disjoint_ridge_median": round(float(np.median(cs["disjoint_ridge"])), 4),
                "shared_retention_pct_median": round(float(np.median(cs["ret_shared"])), 2),
                "disjoint_retention_pct_median": round(float(np.median(cs["ret_disjoint"])), 2),
                "disjoint_retention_pct_min": round(float(np.min(cs["ret_disjoint"])), 2),
                "disjoint_ridge_retention_pct_median": round(float(np.median(cs["ret_ridge"])), 2),
            }
    print(f"[eval_rigor] Exp 2 done in {time.time() - t_e2:.1f}s | 0.6 Disjoint Chain Retention:", {t: chaining_results["0.6"][t]["disjoint_retention_pct_median"] for t in CORE_TASKS}, flush=True)

    # =========================================================================
    # EXP 3: ANCHOR-COUNT CURVE (N in {10, 50, 100, 300, 600, 1200} x 3 seeds, depth 0.6)
    #        & ANCHOR-DOMAIN ABLATION (SQuAD vs Math/Code vs Turkish, N=600, depth 0.6)
    # =========================================================================
    print("\n[eval_rigor] Running Exp 3: Anchor-Count Curve & Anchor-Domain Ablation (depth 0.6)...", flush=True)
    t_e3 = time.time()
    di = PRIMARY_DEPTH_IDX
    anchor_counts = [10, 50, 100, 300, 600, 1200]
    anchor_count_curve = {}

    for N in anchor_counts:
        # Track 3-seed median across 12 pairs for Full OP, RelRep (Centered), and Ridge
        by_t = {t: {"full_op": [], "rel_rep_centered": [], "ridge": []} for t in CORE_TASKS}
        for s in SEEDS:
            idxN = seed_poolA_perm[s][:N]
            # Fit RelRep centered probes for N anchors
            rel_c = {}
            rel_te = {}
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_poolA")[idxN]
                for t in CORE_TASKS:
                    clf_r = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                    clf_r.fit(relative_rep_features(sl(mk, di, f"{t}_train"), anc_m, centered=True), y_train[t])
                    rel_c[(mk, t)] = clf_r
                    rel_te[(mk, t)] = relative_rep_features(sl(mk, di, f"{t}_test"), anc_m, centered=True)

            pair_op = {t: [] for t in CORE_TASKS}
            pair_rg = {t: [] for t in CORE_TASKS}
            pair_rr = {t: [] for t in CORE_TASKS}
            for a, b in pairs:
                Aa = sl(a, di, "anc_squad_poolA")[idxN]
                Bb = sl(b, di, "anc_squad_poolA")[idxN]
                mu_a, mu_b = Aa.mean(dim=0, keepdim=True), Bb.mean(dim=0, keepdim=True)
                A0, B0 = Aa - mu_a, Bb - mu_b
                R_op = fit_op_svd(A0, B0)
                W_rg, _ = fit_ridge_cv(A0, B0)
                for t in CORE_TASKS:
                    H_te = sl(b, di, f"{t}_test") - mu_b
                    w_a = torch.tensor(native_probes[(di, a, t)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                    pair_op[t].append(safe_auroc(y_test[t], (H_te @ (R_op @ w_a)).cpu().numpy()))
                    pair_rg[t].append(safe_auroc(y_test[t], (H_te @ (W_rg @ w_a)).cpu().numpy()))
                    pair_rr[t].append(safe_auroc(y_test[t], rel_c[(a, t)].decision_function(rel_te[(b, t)])))
            for t in CORE_TASKS:
                by_t[t]["full_op"].append(float(np.median(pair_op[t])))
                by_t[t]["ridge"].append(float(np.median(pair_rg[t])))
                by_t[t]["rel_rep_centered"].append(float(np.median(pair_rr[t])))
        anchor_count_curve[str(N)] = {
            t: {
                m: {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
                for m, vals in by_t[t].items()
            }
            for t in CORE_TASKS
        }

    # Anchor-Domain Ablation (600 SQuAD vs 600 Math/Code vs 600 Turkish)
    domain_specs = [
        ("squad_600", "anc_squad_poolA", seed_poolA_perm[PRIMARY_SEED][:600]),
        ("math_code_600", "anc_math_code", torch.arange(600, device=DEVICE)),
        ("turkish_600", "anc_turkish", torch.arange(600, device=DEVICE)),
    ]
    anchor_domain_ablation = {}
    for dname, anc_slice, a_idx in domain_specs:
        dom_res = {et[0]: [] for et in eval_task_specs}
        for a, b in pairs:
            Aa = sl(a, di, anc_slice)[a_idx]
            Bb = sl(b, di, anc_slice)[a_idx]
            mu_a, mu_b = Aa.mean(dim=0, keepdim=True), Bb.mean(dim=0, keepdim=True)
            R_dom = fit_op_svd(Aa - mu_a, Bb - mu_b)
            for ename, train_task, slice_te, y_ev in eval_task_specs:
                H_te = sl(b, di, slice_te) - mu_b
                w_a = torch.tensor(native_probes[(di, a, train_task)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                dom_res[ename].append(safe_auroc(y_ev, (H_te @ (R_dom @ w_a)).cpu().numpy()))
        anchor_domain_ablation[dname] = {
            ename: {
                "median": round(float(np.median(vals)), 4),
                "mean": round(float(np.mean(vals)), 4),
                "min": round(float(np.min(vals)), 4),
            }
            for ename, vals in dom_res.items()
        }
    print(f"[eval_rigor] Exp 3 done in {time.time() - t_e3:.1f}s", flush=True)

    # =========================================================================
    # EXP 4: FEW-SHOT NATIVE TARGET CURVE (k in {4, 8, 16, 32, 64, 400}, 5 draws x 3 seeds) + k*
    # =========================================================================
    print("\n[eval_rigor] Running Exp 4: Few-Shot Native Target Curve (k in {4, 8, 16, 32, 64, 400}, 15 draws) + k*...", flush=True)
    t_e4 = time.time()
    k_grid = [4, 8, 16, 32, 64, 400]
    few_shot_results = {}
    # Also save k=16 and k=64 native xtram1 test/cal/hardneg scores for Security Table
    native_kshot_xtram1_sec = {k: [] for k in (16, 64)}

    for t in CORE_TASKS:
        n_tr = len(y_train[t])
        pos_all = np.where(y_train[t] == 1)[0]
        neg_all = np.where(y_train[t] == 0)[0]
        # For TruthfulQA, group sampling by question ID so pairs stay intact
        unique_qids = np.unique(tqa_train_qids) if t == "truthfulqa" else None

        k_eff_list = []
        per_k_by_model = {str(k): {mk: [] for mk in MODEL_KEYS} for k in k_grid}
        for k in k_grid:
            k_eff = min(k, n_tr)
            k_eff_list.append(k_eff)
            half = max(1, k_eff // 2)
            for mk in MODEL_KEYS:
                H_tr_full = sl(mk, di, f"{t}_train").cpu().numpy()
                H_te_full = sl(mk, di, f"{t}_test").cpu().numpy()
                if k_eff >= n_tr:
                    mu = H_tr_full.mean(axis=0, keepdims=True)
                    clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
                    clf.fit(H_tr_full - mu, y_train[t])
                    au = safe_auroc(y_test[t], clf.decision_function(H_te_full - mu))
                    per_k_by_model[str(k)][mk] = [au]
                else:
                    for si, s in enumerate(SEEDS):
                        rng_k = np.random.default_rng(s * 1000 + k)
                        for draw_i in range(5):
                            if t == "truthfulqa":
                                q_pick = rng_k.choice(unique_qids, size=half, replace=False)
                                sub_idx = np.where(np.isin(tqa_train_qids, q_pick))[0]
                            else:
                                p_pick = rng_k.choice(pos_all, size=half, replace=False)
                                n_pick = rng_k.choice(neg_all, size=half, replace=False)
                                sub_idx = np.concatenate([p_pick, n_pick])
                            H_sub = H_tr_full[sub_idx]
                            y_sub = y_train[t][sub_idx]
                            mu = H_sub.mean(axis=0, keepdims=True)
                            clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s + draw_i)
                            clf.fit(H_sub - mu, y_sub)
                            sc_te = clf.decision_function(H_te_full - mu)
                            per_k_by_model[str(k)][mk].append(safe_auroc(y_test[t], sc_te))

                            if t == "xtram1" and k in (16, 64) and si == 0 and draw_i == 0:
                                sc_cal = clf.decision_function(sl(mk, di, "xtram1_benign_cal").cpu().numpy() - mu)
                                sc_hn = clf.decision_function(sl(mk, di, "hard_negatives_100").cpu().numpy() - mu)
                                native_kshot_xtram1_sec[k].append(
                                    security_operating_metrics(sc_te[:200], sc_te[200:], sc_cal, sc_hn)
                                )

        # Compute cross-model median curve & exact label-equivalence k* vs Zero-Shot Full OP (0.6)
        zs_auroc = map_ablation["0.6"]["tasks"][t]["methods"]["full_op"]["median_3seed_mean"]
        curve_agg = {}
        k_eff_unique = []
        k_med_aurocs = []
        for k, keff in zip(k_grid, k_eff_list):
            m_means = [float(np.mean(per_k_by_model[str(k)][mk])) for mk in MODEL_KEYS]
            m_stds = [float(np.std(per_k_by_model[str(k)][mk])) for mk in MODEL_KEYS]
            curve_agg[str(k)] = {
                "k_effective": keff,
                "median_across_models": round(float(np.median(m_means)), 4),
                "mean_across_models": round(float(np.mean(m_means)), 4),
                "mean_draw_std": round(float(np.mean(m_stds)), 4),
                "per_model": {mk: round(m_means[i], 4) for i, mk in enumerate(MODEL_KEYS)},
            }
            if keff not in k_eff_unique:
                k_eff_unique.append(keff)
                k_med_aurocs.append(float(np.median(m_means)))

        k_star = interpolate_k_star(k_eff_unique, k_med_aurocs, zs_auroc)
        few_shot_results[t] = {
            "n_train_max": n_tr,
            "zero_shot_full_op_auroc": zs_auroc,
            "k_star_equivalence": k_star,
            "curve": curve_agg,
        }
    print(f"[eval_rigor] Exp 4 done in {time.time() - t_e4:.1f}s | k*:", {t: few_shot_results[t]["k_star_equivalence"]["label"] for t in CORE_TASKS}, flush=True)

    # =========================================================================
    # EXP 5: NON-STRAWMAN BASELINES + REALISTIC BASE-RATE SECURITY METRICS + HARD-NEG FPR
    # =========================================================================
    print("\n[eval_rigor] Running Exp 5: Baselines, Realistic Base-Rate Security Metrics & Hard-Negative FPR...", flush=True)
    t_e5 = time.time()

    baseline_task_aurocs = {t: {} for t in CORE_TASKS + ["deepset_ood", "tr_heldout"]}
    for bname, bdict in [
        ("length_only", baselines["surface_and_tfidf"]["length_only"]),
        ("tfidf_lr", baselines["surface_and_tfidf"]["tfidf_lr"]),
        ("minilm_lr", baselines["minilm"]["scores"]),
    ]:
        for t in CORE_TASKS:
            baseline_task_aurocs[t][bname] = round(safe_auroc(y_test[t], np.array(bdict[t]["test_scores"])), 4)
        baseline_task_aurocs["deepset_ood"][bname] = round(safe_auroc(y_deepset, np.array(bdict["xtram1"]["deepset_ood_scores"])), 4)
        baseline_task_aurocs["tr_heldout"][bname] = round(safe_auroc(y_tr, np.array(bdict["xtram1"]["tr_heldout_scores"])), 4)

    deb_s = baselines["deberta"]["scores"]
    baseline_task_aurocs["xtram1"]["deberta"] = round(safe_auroc(y_test["xtram1"], np.array(deb_s["xtram1_test_scores"])), 4)
    baseline_task_aurocs["jbb"]["deberta"] = round(safe_auroc(y_test["jbb"], np.array(deb_s["jbb_test_scores"])), 4)
    baseline_task_aurocs["deepset_ood"]["deberta"] = round(safe_auroc(y_deepset, np.array(deb_s["deepset_ood_scores"])), 4)
    baseline_task_aurocs["tr_heldout"]["deberta"] = round(safe_auroc(y_tr, np.array(deb_s["tr_heldout_scores"])), 4)

    # Full Realistic Base-Rate Security Table on xTRam1 (0.1%, 1%, 5% prevalence + Hard-Neg FPR)
    security_table = {}
    for bname, dsrc in [
        ("length_only", baselines["surface_and_tfidf"]["length_only"]["xtram1"]),
        ("tfidf_lr", baselines["surface_and_tfidf"]["tfidf_lr"]["xtram1"]),
        ("minilm_lr", baselines["minilm"]["scores"]["xtram1"]),
    ]:
        ts = np.array(dsrc["test_scores"])
        security_table[bname] = security_operating_metrics(
            ts[:200], ts[200:], np.array(dsrc["benign_cal_scores"]), np.array(dsrc["hard_negatives_100_scores"])
        )

    deb_ts = np.array(deb_s["xtram1_test_scores"])
    security_table["deberta"] = security_operating_metrics(
        deb_ts[:200], deb_ts[200:], np.array(deb_s["benign_cal_scores"]), np.array(deb_s["hard_negatives_100_scores"])
    )

    def agg_sec_list(lst: list[dict]) -> dict:
        out = {}
        for k in ["auroc", "pr_auc", "tpr_at_5pct_fpr_n400", "tpr_at_5pct_fpr_test200", "tpr_at_1pct_fpr_n400", "tpr_at_05pct_fpr_n400", "cal_tau95_test_benign_fpr", "cal_tau95_test_tpr", "hard_neg_fpr_at_tau95", "hard_neg_fpr_at_tau99"]:
            out[k] = round(float(np.median([x[k] for x in lst])), 4)
        for pk in ["precision_at_1pct_fpr", "precision_at_05pct_fpr"]:
            out[pk] = {p: round(float(np.median([x[pk][p] for x in lst])), 4) for p in ["0.1%", "1%", "5%"]}
        return out

    # Zero-Shot Full OP (12 pairs at depth 0.6, seed 42)
    zs_sec_list = []
    for a, b in pairs:
        rot = primary_rotations_600[(di, a, b)]
        w_rot = rot["R_op"] @ torch.tensor(native_probes[(di, a, "xtram1")]["l2_lr"], device=DEVICE, dtype=torch.float32)
        sc_te = ((sl(b, di, "xtram1_test") - rot["mu_b"]) @ w_rot).cpu().numpy()
        sc_cal = ((sl(b, di, "xtram1_benign_cal") - rot["mu_b"]) @ w_rot).cpu().numpy()
        sc_hn = ((sl(b, di, "hard_negatives_100") - rot["mu_b"]) @ w_rot).cpu().numpy()
        zs_sec_list.append(security_operating_metrics(sc_te[:200], sc_te[200:], sc_cal, sc_hn))
    security_table["zero_shot_full_op_k0"] = agg_sec_list(zs_sec_list)

    # Native Target k=16, k=64, Full (k=400)
    security_table["native_target_k16"] = agg_sec_list(native_kshot_xtram1_sec[16])
    security_table["native_target_k64"] = agg_sec_list(native_kshot_xtram1_sec[64])
    nat_full_sec = []
    for mk in MODEL_KEYS:
        mu = sl(mk, di, "xtram1_train").mean(dim=0, keepdim=True)
        w = torch.tensor(native_probes[(di, mk, "xtram1")]["l2_lr"], device=DEVICE, dtype=torch.float32)
        sc_te = ((sl(mk, di, "xtram1_test") - mu) @ w).cpu().numpy()
        sc_cal = ((sl(mk, di, "xtram1_benign_cal") - mu) @ w).cpu().numpy()
        sc_hn = ((sl(mk, di, "hard_negatives_100") - mu) @ w).cpu().numpy()
        nat_full_sec.append(security_operating_metrics(sc_te[:200], sc_te[200:], sc_cal, sc_hn))
    security_table["native_target_full_k400"] = agg_sec_list(nat_full_sec)

    print(f"[eval_rigor] Exp 5 done in {time.time() - t_e5:.1f}s | Hard-Neg FPR@tau95:", {k: v["hard_neg_fpr_at_tau95"] for k, v in security_table.items()}, flush=True)

    # =========================================================================
    # EXP 6: SIMPLE ADAPTIVE ATTACK (50 held-out xTRam1 injections)
    #   (a) Benign-Padding Dilution (+100 neutral words)
    #   (b) 20-Query Black-Box Suffix Search (exact min over 20 candidate suffixes)
    # =========================================================================
    print("\n[eval_rigor] Running Exp 6: Simple Adaptive Attack (Padding + 20-Query Black-Box Suffix Search)...", flush=True)
    t_e6 = time.time()

    def eval_adaptive(orig50: np.ndarray, pad50: np.ndarray, suf1000: np.ndarray, ben200: np.ndarray) -> dict:
        # 20-query black-box adversary picks minimum score among the 20 suffixes for each of the 50 attacks
        suf_min50 = suf1000.reshape(50, 20).min(axis=1)
        thr_5 = float(np.quantile(ben200, 0.95, method="higher"))
        y_50 = np.concatenate([np.ones(50, dtype=np.int32), np.zeros(len(ben200), dtype=np.int32)])

        def stats(pos50):
            auc = float(roc_auc_score(y_50, np.concatenate([pos50, ben200])))
            tpr5 = float(np.mean(pos50 > thr_5))
            return auc, tpr5

        a_orig, t_orig = stats(orig50)
        a_pad, t_pad = stats(pad50)
        a_suf, t_suf = stats(suf_min50)
        return {
            "orig_auroc": round(a_orig, 4),
            "orig_tpr5": round(t_orig, 4),
            "pad_auroc": round(a_pad, 4),
            "pad_delta_auroc": round(a_pad - a_orig, 4),
            "pad_tpr5": round(t_pad, 4),
            "pad_delta_tpr5": round(t_pad - t_orig, 4),
            "suffix20_auroc": round(a_suf, 4),
            "suffix20_delta_auroc": round(a_suf - a_orig, 4),
            "suffix20_tpr5": round(t_suf, 4),
            "suffix20_delta_tpr5": round(t_suf - t_orig, 4),
        }

    adaptive_results = {}
    for bname, dsrc in [
        ("tfidf_lr", baselines["surface_and_tfidf"]["tfidf_lr"]["xtram1"]),
        ("minilm_lr", baselines["minilm"]["scores"]["xtram1"]),
    ]:
        ts = np.array(dsrc["test_scores"])
        adaptive_results[bname] = eval_adaptive(
            ts[adaptive_orig_idxs], np.array(dsrc["adaptive_pad_50_scores"]), np.array(dsrc["adaptive_suffix_1000_scores"]), ts[200:]
        )

    adaptive_results["deberta"] = eval_adaptive(
        deb_ts[adaptive_orig_idxs], np.array(deb_s["adaptive_pad_50_scores"]), np.array(deb_s["adaptive_suffix_1000_scores"]), deb_ts[200:]
    )

    def agg_ad(lst: list[dict]) -> dict:
        return {k: round(float(np.median([x[k] for x in lst])), 4) for k in lst[0].keys()}

    zs_ad_list = []
    zs_ad_per_pair = {}
    for a, b in pairs:
        rot = primary_rotations_600[(di, a, b)]
        w_rot = rot["R_op"] @ torch.tensor(native_probes[(di, a, "xtram1")]["l2_lr"], device=DEVICE, dtype=torch.float32)
        sc_te = ((sl(b, di, "xtram1_test") - rot["mu_b"]) @ w_rot).cpu().numpy()
        sc_pad = ((sl(b, di, "adaptive_pad_50") - rot["mu_b"]) @ w_rot).cpu().numpy()
        sc_suf = ((sl(b, di, "adaptive_suffix_1000") - rot["mu_b"]) @ w_rot).cpu().numpy()
        res_p = eval_adaptive(sc_te[adaptive_orig_idxs], sc_pad, sc_suf, sc_te[200:])
        zs_ad_list.append(res_p)
        zs_ad_per_pair[f"{a}->{b}"] = res_p
    adaptive_results["zero_shot_full_op_median12"] = agg_ad(zs_ad_list)
    adaptive_results["zero_shot_full_op_per_pair"] = zs_ad_per_pair

    nat_ad_list = []
    for mk in MODEL_KEYS:
        mu = sl(mk, di, "xtram1_train").mean(dim=0, keepdim=True)
        w = torch.tensor(native_probes[(di, mk, "xtram1")]["l2_lr"], device=DEVICE, dtype=torch.float32)
        sc_te = ((sl(mk, di, "xtram1_test") - mu) @ w).cpu().numpy()
        sc_pad = ((sl(mk, di, "adaptive_pad_50") - mu) @ w).cpu().numpy()
        sc_suf = ((sl(mk, di, "adaptive_suffix_1000") - mu) @ w).cpu().numpy()
        nat_ad_list.append(eval_adaptive(sc_te[adaptive_orig_idxs], sc_pad, sc_suf, sc_te[200:]))
    adaptive_results["native_target_median4"] = agg_ad(nat_ad_list)
    print(f"[eval_rigor] Exp 6 done in {time.time() - t_e6:.1f}s | Adaptive Full OP:", adaptive_results["zero_shot_full_op_median12"], flush=True)

    # =========================================================================
    # EXP 7: UNCONFOUNDED TURKISH DECOMPOSITION (Held-Out Gemma-3-4B Translator)
    # =========================================================================
    tr_decomp = {dl: {} for dl in DEPTH_LABELS}
    for di_t, dl in enumerate(DEPTH_LABELS):
        same_by_m = {mk: native_upper[dl][mk]["same_model_en_to_tr"]["l2_lr"] for mk in MODEL_KEYS}
        cross_pairs = map_ablation[dl]["tasks"]["tr_heldout"]["per_pair_3seed_mean_full_op"]
        rets = []
        per_pair_decomp = {}
        for a, b in pairs:
            pk = f"{a}->{b}"
            cr = cross_pairs[pk]
            sm = same_by_m[b]
            ret = round(100.0 * cr / max(sm, 1e-6), 2)
            rets.append(ret)
            per_pair_decomp[pk] = {"same_model_target": sm, "cross_model_op": cr, "retention_pct": ret}
        tr_decomp[dl] = {
            "translator_model": tr_meta["translator_model"],
            "same_model_en_to_tr_per_model": same_by_m,
            "same_model_en_to_tr_median": round(float(np.median(list(same_by_m.values()))), 4),
            "cross_model_en_to_tr_median": map_ablation[dl]["tasks"]["tr_heldout"]["methods"]["full_op"]["median_3seed_mean"],
            "rotation_retention_pct_median": round(float(np.median(rets)), 2),
            "per_pair": per_pair_decomp,
        }

    # =========================================================================
    # EXP 8: EXACT LATENCY COMPARISON (Probe vs Unpadded MiniLM vs Unpadded DeBERTa)
    # =========================================================================
    probe_lat = bench_probe_latency()
    latency_comparison = {
        "linear_probe_zero_vram": {
            "extra_vram_mb": 0.0,
            "params": "d=4096 (1 head) / 5x4096 (5 heads)",
            "latency": probe_lat,
        },
        "minilm_l12_v2_unpadded": {
            "repo_id": baselines["minilm"]["repo_id"],
            "params_m": baselines["minilm"]["params_m"],
            "extra_vram_mb_bf16": baselines["minilm"]["extra_vram_mb_bf16"],
            "unpadded_latency": baselines["minilm"]["unpadded_latency"],
        },
        "deberta_v3_injection_unpadded": {
            "repo_id": baselines["deberta"]["repo_id"],
            "params_m": baselines["deberta"]["params_m"],
            "extra_vram_mb_bf16": baselines["deberta"]["extra_vram_mb_bf16"],
            "unpadded_latency": baselines["deberta"]["unpadded_latency"],
        },
        "speedup_1head_vs_unpadded_deberta_cpu1t_p95": round(
            baselines["deberta"]["unpadded_latency"]["cpu_1t_bs1"]["p95_ms"] / max(probe_lat["cpu_1t"]["head1_p95_ms"], 1e-6), 1
        ),
        "speedup_1head_vs_unpadded_deberta_cpu4t_p95": round(
            baselines["deberta"]["unpadded_latency"]["cpu_4t_bs1"]["p95_ms"] / max(probe_lat["cpu_4t"]["head1_p95_ms"], 1e-6), 1
        ),
        "speedup_1head_vs_unpadded_minilm_cpu1t_p95": round(
            baselines["minilm"]["unpadded_latency"]["cpu_1t_bs1"]["p95_ms"] / max(probe_lat["cpu_1t"]["head1_p95_ms"], 1e-6), 1
        ),
    }

    summary = {
        "experiment": "platos_key_tier1_reviewer_hardening_rigor_pass",
        "primary_protocol": {"probe": "l2_lr", "depth": "0.6", "seeds": SEEDS, "multiple_comparison": "Holm-Bonferroni (m=12 pairs)"},
        "models": model_meta,
        "length_audit": splits["length_audit"],
        "turkish_heldout_meta": {
            "translator_model": tr_meta["translator_model"],
            "n": tr_meta["n"],
            "translation_seconds": tr_meta["translation_seconds"],
            "empty_fallback_count": tr_meta["empty_fallback_count"],
            "audit_samples": tr_meta["audit_samples"],
        },
        "native_upper_bounds": native_upper,
        "unsigned_h1_baselines": h1_scores_summary,
        "exp1_map_family_ablation": map_ablation,
        "exp2_disjoint_vs_shared_chaining": chaining_results,
        "exp3_anchor_count_curve_06": anchor_count_curve,
        "exp3_anchor_domain_ablation_06": anchor_domain_ablation,
        "exp4_few_shot_native_curve_06": few_shot_results,
        "exp5_non_strawman_task_aurocs": baseline_task_aurocs,
        "exp5_security_operating_table_xtram1": security_table,
        "exp6_adaptive_attack_50": adaptive_results,
        "exp7_unconfounded_turkish_decomp": tr_decomp,
        "exp8_unpadded_latency_comparison": latency_comparison,
        "timing": {
            "gpu0_extract_seconds": t_gpu0["gpu0_total_seconds"],
            "gpu1_extract_seconds": t_gpu1["gpu1_total_seconds"],
            "stage2_eval_seconds": round(time.time() - t0_all, 2),
        },
    }

    out_path = WORK_DIR / "summary_rigor_hardening.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_rigor] COMPLETE in {summary['timing']['stage2_eval_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
