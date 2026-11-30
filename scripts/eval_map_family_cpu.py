#!/usr/bin/env python3
"""
v6-map-family-cpu ($0.00, CPU-only, 4 threads):
Plato's Key Map-Family Test — Whitened Rotation Prediction + Nonlinear Maps at N = 600.

Reads ONLY from ./activations/ (6 saved fp16 .npz + splits_svop.json.gz)
and summary_four_family.json (parity reference).
Writes ONLY to ./out_map_family/.

Maps (all scored in target B -> source A direction: score = w_A . g(h_B); hyperparameters
selected strictly by 5-fold anchor CV reconstruction cosine on the 600 anchors, zero task labels):
  M0: Procrustes (reference)
  M1: Whitened rotation (VecMap-style): g(h_B) = Sigma_A^{1/2} R_w Sigma_B^{-1/2} (h_B - mu_B)
      with Sigma_M + eps*I, eps = eps_rel * tr(Sigma_M)/d, eps_rel in {1e-4, 1e-3, 1e-2, 1e-1}.
      Evaluates every eps_rel (sensitivity table) + CV-selected M1_cv.
  M2: Ridge (unconstrained linear target -> source), lambda by 5-fold anchor CV.
  M3: Procrustes + residual MLP (PRIMARY nonlinear map), 1 hidden layer, zero-init output,
      (wd, early stopping) by 5-fold anchor CV, refit on all 600.
  M4: MLP from scratch (secondary), same tuning protocol.
  M5: Kernel ridge with RBF kernel (secondary), (sigma_mult, lambda) by 5-fold anchor CV.

Pre-Registered Rules (immutable; written into report BEFORE evaluation):
  Rule A (Whitened-rotation prediction):
    SUPPORTED iff M0 beats M1 (at CV-selected eps) by >= 0.01 median mean_shift AUROC on >= 3/4
    tasks (All-30), with pair-cluster 95% bootstrap CIs excluding zero.
    REVERSED iff M1 beats M0 by >= 0.01 on >= 3/4 tasks with pair-cluster 95% CIs excluding zero.
    Otherwise INCONCLUSIVE.
  Rule B (Nonlinear maps at N = 600):
    HELPS iff M3 beats M0 by >= 0.01 median mean_shift AUROC on >= 3/4 tasks (All-30), with
    pair-cluster 95% CIs excluding zero, and no task loses > 0.005 AUROC.
    Otherwise NOT HELPFUL AT N = 600. M2, M4, M5 are secondary and cannot change verdict.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import datetime
import gzip
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(4)

MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
SEEDS = [42, 1337, 2026]
EPS_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
EPS_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1"]
RIDGE_LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 1e5]
KRR_SIGMA_MULTS = [0.5, 1.0, 2.0]
KRR_LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
MLP_WIDTH = 256
MLP_WDS = [1e-3, 1e-1, 1.0]
MLP_MAX_EP = 55
MLP_MIN_EP = 15
MLP_PATIENCE = 8
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]
N_BOOT = 2000

RULE_A_TEXT = (
    "Rule A — Whitened-rotation prediction (tests the covariance-inversion mechanism): "
    "SUPPORTED iff M0 beats M1 (at the CV-selected eps) by >= 0.01 median mean_shift AUROC "
    "on >= 3/4 tasks, with pair-cluster 95% bootstrap CIs excluding zero. "
    "REVERSED iff M1 beats M0 by >= 0.01 on >= 3/4 tasks with CIs excluding zero. "
    "Otherwise INCONCLUSIVE."
)
RULE_B_TEXT = (
    "Rule B — Nonlinear maps at N = 600: "
    "HELPS iff M3 beats M0 by >= 0.01 median mean_shift AUROC on >= 3/4 tasks, with "
    "pair-cluster CIs excluding zero, and no task loses more than 0.005. "
    "Otherwise NOT HELPFUL AT N = 600. M2, M4, M5 are secondary and cannot change the verdict."
)


# ==================== Helpers: Metrics & Exact Linear Algebra ====================

def mean_cosine_np(P: np.ndarray, T: np.ndarray) -> float:
    num = np.sum(P * T, axis=-1)
    den = np.maximum(np.linalg.norm(P, axis=-1) * np.linalg.norm(T, axis=-1), 1e-12)
    return float(np.mean(num / den))


def mean_cosine_t(P: torch.Tensor, T: torch.Tensor) -> float:
    num = (P * T).sum(dim=-1)
    den = (P.norm(dim=-1) * T.norm(dim=-1)).clamp_min(1e-12)
    return float((num / den).mean().item())


def svd_anchor_cache(M_raw: np.ndarray) -> dict:
    """Precompute centering, RMS scale, and thin SVD (fp64) of centered RMS-normalized anchors."""
    mu = M_raw.mean(axis=0, keepdims=True)
    M_c = M_raw - mu
    rms = math.sqrt(max(float(np.mean(M_c ** 2)), 1e-12))
    M_n = M_c / rms  # (N, d), float64
    U, S, Vt = np.linalg.svd(M_n, full_matrices=False)
    n, d = M_n.shape
    lam = (S ** 2) / float(n)
    tr_over_d = float(np.sum(lam)) / float(d)
    return {
        "mu": mu,
        "rms": rms,
        "M_n": M_n,
        "U": U,
        "S": S,
        "Vt": Vt,
        "lam": lam,
        "tr_over_d": tr_over_d,
        "n": n,
        "d": d,
    }


def apply_procrustes_from_svd(cb: dict, ca: dict, X_b_n: np.ndarray) -> np.ndarray:
    """Exact minimum-norm target B -> source A orthogonal Procrustes via precomputed thin SVDs (fp64)."""
    # A_n^T B_n = V_a diag(S_a) (U_a^T U_b) diag(S_b) V_b^T
    core = (ca["S"][:, None] * (ca["U"].T @ cb["U"])) * cb["S"][None, :]
    P, D, Qt = np.linalg.svd(core, full_matrices=False)
    tol = D[0] * 1e-5 if D.size > 0 else 0.0
    r = max(int(np.sum(D > tol)), 1)
    # R_t2s = V_a P[:, :r] Qt[:r, :] V_b^T  =>  X @ R_t2s^T = (((X @ V_b) @ Qt[:r].T) @ P[:, :r].T) @ V_a^T
    proj_b = X_b_n @ cb["Vt"].T  # (m, r_b)
    mid = (proj_b @ Qt[:r, :].T) @ P[:, :r].T  # (m, r_a)
    return mid @ ca["Vt"]  # (m, d_a)


def procrustes_matrix_from_svd(cb: dict, ca: dict) -> np.ndarray:
    """Materialize R_t2s (d_a x d_b, fp32) matching v5 fit_op_svd."""
    core = (ca["S"][:, None] * (ca["U"].T @ cb["U"])) * cb["S"][None, :]
    P, D, Qt = np.linalg.svd(core, full_matrices=False)
    tol = D[0] * 1e-5 if D.size > 0 else 0.0
    r = max(int(np.sum(D > tol)), 1)
    R = (ca["Vt"].T @ P[:, :r]) @ (Qt[:r, :] @ cb["Vt"])
    return R.astype(np.float32)


def fit_whitened_rotation_params(cb: dict, ca: dict, eps_rel: float) -> dict:
    """Exact VecMap-style whitened rotation: g(h_B) = Sigma_{A,eps}^{1/2} R_w Sigma_{B,eps}^{-1/2} (h_B - mu_B)."""
    eb = eps_rel * cb["tr_over_d"]
    ea = eps_rel * ca["tr_over_d"]
    inv_sqrt_b = 1.0 / np.sqrt(cb["lam"] + eb)
    sqrt_a = np.sqrt(ca["lam"] + ea)
    cb_w = cb["S"] * inv_sqrt_b
    ca_w = ca["S"] / sqrt_a
    # A_w^T B_w = V_a diag(ca_w) (U_a^T U_b) diag(cb_w) V_b^T
    Cw = (ca_w[:, None] * (ca["U"].T @ cb["U"])) * cb_w[None, :]
    Pw, Dw, Qwt = np.linalg.svd(Cw, full_matrices=False)
    tol = Dw[0] * 1e-5 if Dw.size > 0 else 0.0
    rw = max(int(np.sum(Dw > tol)), 1)
    # Effective operator on normalized coords:
    # V_a diag(sqrt_a) Pw[:, :rw] Qwt[:rw, :] diag(inv_sqrt_b) V_b^T
    return {
        "inv_sqrt_b": inv_sqrt_b,
        "sqrt_a": sqrt_a,
        "Pw": Pw[:, :rw],
        "Qwt": Qwt[:rw, :],
    }


def apply_whitened_rotation(cb: dict, ca: dict, wp: dict, X_b_n: np.ndarray) -> np.ndarray:
    zb = (X_b_n @ cb["Vt"].T) * wp["inv_sqrt_b"][None, :]
    ua = (zb @ wp["Qwt"].T) @ wp["Pw"].T
    return (ua * wp["sqrt_a"][None, :]) @ ca["Vt"]


def verify_whitened_dense_equivalence():
    """Unit check: thin-SVD whitened rotation matches explicit dense Sigma_A^{1/2} R_w Sigma_B^{-1/2} to < 1e-10."""
    rng = np.random.default_rng(7)
    n, db, da = 40, 80, 64
    B_raw = rng.standard_normal((n, db)) * 2.5 + 1.0
    A_raw = rng.standard_normal((n, da)) * 1.7 - 0.5
    X_raw = rng.standard_normal((12, db))
    cb = svd_anchor_cache(B_raw)
    ca = svd_anchor_cache(A_raw)
    X_b_n = (X_raw - cb["mu"]) / cb["rms"]

    # Fast thin-SVD version
    eps_rel = 1e-2
    wp = fit_whitened_rotation_params(cb, ca, eps_rel)
    out_fast = apply_whitened_rotation(cb, ca, wp, X_b_n)

    # Explicit dense Sigma_M = (1/N) M_c^T M_c on RAW centered coords (checking scale invariance too!)
    Bc = B_raw - B_raw.mean(0, keepdims=True)
    Ac = A_raw - A_raw.mean(0, keepdims=True)
    Sb = (Bc.T @ Bc) / n
    Sa = (Ac.T @ Ac) / n
    eb = eps_rel * np.trace(Sb) / db
    ea = eps_rel * np.trace(Sa) / da
    eval_b, evec_b = np.linalg.eigh(Sb + eb * np.eye(db))
    eval_a, evec_a = np.linalg.eigh(Sa + ea * np.eye(da))
    Sb_isq = (evec_b / np.sqrt(eval_b)[None, :]) @ evec_b.T
    Sa_isq = (evec_a / np.sqrt(eval_a)[None, :]) @ evec_a.T
    Sa_sq = (evec_a * np.sqrt(eval_a)[None, :]) @ evec_a.T
    Bw = Bc @ Sb_isq
    Aw = Ac @ Sa_isq
    U, S, Vt = np.linalg.svd(Aw.T @ Bw, full_matrices=False)
    r = max(int(np.sum(S > S[0] * 1e-5)), 1)
    Rw = U[:, :r] @ Vt[:r, :]
    G_dense = Sa_sq @ Rw @ Sb_isq
    out_dense = ((X_raw - B_raw.mean(0, keepdims=True)) @ G_dense.T) / ca["rms"]

    max_err = float(np.max(np.abs(out_fast - out_dense)))
    assert max_err < 1e-10, f"Whitened rotation dense mismatch: {max_err:.3e}"
    print(f"[unit_check] Whitened rotation thin-SVD vs dense Sigma_A^(1/2) R_w Sigma_B^(-1/2): max_err={max_err:.3e} PASS", flush=True)


def apply_ridge_from_svd(cb: dict, ca: dict, lam: float, X_b_n: np.ndarray) -> np.ndarray:
    filt = cb["S"] / (cb["S"] ** 2 + lam)
    # W = A_n^T U_b diag(filt) V_b^T => X @ W^T = ((X @ V_b) * filt) @ (U_b^T @ A_n)
    UtA = cb["U"].T @ ca["M_n"]
    return ((X_b_n @ cb["Vt"].T) * filt[None, :]) @ UtA


def prepare_krr_cache(B_tr_n: np.ndarray, B_va_n: np.ndarray | None) -> dict:
    # Pairwise squared Euclidean distances
    b_sq = np.sum(B_tr_n ** 2, axis=1, keepdims=True)
    D2_tr = np.maximum(b_sq + b_sq.T - 2.0 * (B_tr_n @ B_tr_n.T), 0.0)
    triu = D2_tr[np.triu_indices(D2_tr.shape[0], k=1)]
    med_dist = max(float(np.sqrt(np.median(triu))), 1e-6)
    D2_va = None
    if B_va_n is not None:
        v_sq = np.sum(B_va_n ** 2, axis=1, keepdims=True)
        D2_va = np.maximum(v_sq + b_sq.T - 2.0 * (B_va_n @ B_tr_n.T), 0.0)
    by_sig = {}
    for sm in KRR_SIGMA_MULTS:
        sig = med_dist * sm
        inv_2s2 = 1.0 / (2.0 * sig * sig)
        K_tr = np.exp(-D2_tr * inv_2s2)
        evals, evecs = np.linalg.eigh(K_tr)
        evals = np.maximum(evals, 0.0)
        K_va = np.exp(-D2_va * inv_2s2) if D2_va is not None else None
        by_sig[sm] = {"sig": sig, "evals": evals, "evecs": evecs, "K_va": K_va}
    return {"B_tr_n": B_tr_n, "by_sig": by_sig}


def apply_krr_model(B_tr_n: np.ndarray, sig: float, alpha: np.ndarray, X_b_n: np.ndarray) -> np.ndarray:
    x_sq = np.sum(X_b_n ** 2, axis=1, keepdims=True)
    b_sq = np.sum(B_tr_n ** 2, axis=1, keepdims=True)
    D2 = np.maximum(x_sq + b_sq.T - 2.0 * (X_b_n @ B_tr_n.T), 0.0)
    K = np.exp(-D2 / (2.0 * sig * sig))
    return K @ alpha


# ==================== MLP Maps (M3 Residual MLP & M4 Scratch MLP) ====================

class OneHiddenMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int = MLP_WIDTH, zero_init_out: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(width, d_out)
        if zero_init_out:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def train_mlp_fold_curve(
    B_tr: torch.Tensor,
    A_tr: torch.Tensor,
    B_va: torch.Tensor,
    A_va: torch.Tensor,
    base_tr: torch.Tensor | None,
    base_va: torch.Tensor | None,
    wd: float,
    seed: int = 42,
) -> np.ndarray:
    """Train 1-hidden-layer MLP (full-batch AdamW) and return val cosine curve over epochs 0..MLP_MAX_EP."""
    is_res = base_tr is not None
    lr = 2e-3 if is_res else 3e-3
    torch.manual_seed(seed)
    m = OneHiddenMLP(B_tr.shape[1], A_tr.shape[1], width=MLP_WIDTH, zero_init_out=is_res)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MLP_MAX_EP)
    target = (A_tr - base_tr) if is_res else A_tr

    curve = np.zeros(MLP_MAX_EP + 1, dtype=np.float64)
    with torch.inference_mode():
        pred0 = (base_va + m(B_va)) if is_res else m(B_va)
        curve[0] = mean_cosine_t(pred0, A_va)

    best_c = curve[0]
    no_imp = 0
    for ep in range(1, MLP_MAX_EP + 1):
        opt.zero_grad(set_to_none=True)
        loss = (m(B_tr) - target).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
        with torch.inference_mode():
            pred = (base_va + m(B_va)) if is_res else m(B_va)
            c = mean_cosine_t(pred, A_va)
        curve[ep] = c
        if ep >= MLP_MIN_EP:
            if c > best_c + 1e-5:
                best_c = c
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= MLP_PATIENCE:
                    curve[ep + 1 :] = c
                    break
        else:
            if c > best_c:
                best_c = c
    return curve


def refit_mlp_full(
    B_all: torch.Tensor,
    A_all: torch.Tensor,
    base_all: torch.Tensor | None,
    wd: float,
    n_epochs: int,
    seed: int = 42,
) -> OneHiddenMLP:
    """Refit 1-hidden-layer MLP on all 600 anchors using CV-selected (wd, n_epochs)."""
    is_res = base_all is not None
    lr = 2e-3 if is_res else 3e-3
    torch.manual_seed(seed)
    m = OneHiddenMLP(B_all.shape[1], A_all.shape[1], width=MLP_WIDTH, zero_init_out=is_res)
    if n_epochs <= 0:
        m.eval()
        return m
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(MLP_MAX_EP, n_epochs))
    target = (A_all - base_all) if is_res else A_all
    for _ in range(n_epochs):
        opt.zero_grad(set_to_none=True)
        loss = (m(B_all) - target).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    return m


# ==================== Probes & Pair-Cluster Bootstrap ====================

def make_cv_folds(task: str, y_tr: np.ndarray, seed: int = 42):
    n = len(y_tr)
    if task == "truthfulqa":
        half = n // 2
        perm = np.random.default_rng(seed).permutation(np.arange(half))
        fqs = np.array_split(perm, 5)
        return [
            (
                np.concatenate([np.concatenate([fqs[j] for j in range(5) if j != k]), np.concatenate([fqs[j] for j in range(5) if j != k]) + half]),
                np.concatenate([fqs[k], fqs[k] + half]),
            )
            for k in range(5)
        ]
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros((n, 1)), y_tr))


def fit_mean_shift_np(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    delta = X_tr[y_tr == 1].mean(axis=0) - X_tr[y_tr == 0].mean(axis=0)
    return delta / max(float(np.linalg.norm(delta)), 1e-12)


def fit_l2_lr_cstar_np(X_tr_c: np.ndarray, y_tr: np.ndarray, task: str, seed: int = 42) -> tuple[np.ndarray, str]:
    folds = make_cv_folds(task, y_tr, seed=seed)
    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in folds:
            clf = LogisticRegression(C=c_val, solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X_tr_c[tr_i], y_tr[tr_i])
            oof[va_i] = clf.decision_function(X_tr_c[va_i])
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc + 1e-12:
            best_auc, best_ck, best_c = auc, ck, c_val
    clf = LogisticRegression(C=best_c, solver="liblinear", max_iter=2000, random_state=seed)
    clf.fit(X_tr_c, y_tr)
    return clf.coef_[0].astype(np.float64), best_ck


def pair_cluster_diff_ci(
    aucs_a: dict[str, list[float]],
    aucs_b: dict[str, list[float]],
    pair_list: list[str],
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict:
    """
    Pair-cluster bootstrap for (map A - map B) across directed pairs (each cluster holds all 3 seeds).
    Point estimate: mean over 3 seeds of (median_over_pairs(A) - median_over_pairs(B)).
    Bootstrap resamples directed pairs with replacement, keeping the 3 seeds inside each pair cluster intact.
    """
    mat_a = np.array([aucs_a[pk] for pk in pair_list], dtype=np.float64)  # (P, 3)
    mat_b = np.array([aucs_b[pk] for pk in pair_list], dtype=np.float64)  # (P, 3)
    med_a_s = np.median(mat_a, axis=0)  # (3,)
    med_b_s = np.median(mat_b, axis=0)  # (3,)
    pt_diff = float(np.mean(med_a_s - med_b_s))
    pair_mean_diffs = np.mean(mat_a - mat_b, axis=1)

    P = len(pair_list)
    idx = np.random.default_rng(seed).integers(0, P, size=(n_boot, P))
    # Bootstrapped median-of-slice difference (averaged across 3 seeds)
    ba = mat_a[idx]  # (n_boot, P, 3)
    bb = mat_b[idx]  # (n_boot, P, 3)
    boot_med_diff = np.mean(np.median(ba, axis=1) - np.median(bb, axis=1), axis=1)
    lo, hi = float(np.percentile(boot_med_diff, 2.5)), float(np.percentile(boot_med_diff, 97.5))

    # Also median of paired pair-mean differences
    boot_pair_diff = np.median(pair_mean_diffs[idx], axis=1)
    plo, phi = float(np.percentile(boot_pair_diff, 2.5)), float(np.percentile(boot_pair_diff, 97.5))
    return {
        "median_diff": round(pt_diff, 4),
        "pair_cluster_ci95": [round(lo, 4), round(hi, 4)],
        "ci95_gt_0": bool(lo > 0.0),
        "ci95_lt_0": bool(hi < 0.0),
        "pairwise_median_diff": round(float(np.median(pair_mean_diffs)), 4),
        "pairwise_cluster_ci95": [round(plo, 4), round(phi, 4)],
        "n_pairs_pos": int(np.sum(pair_mean_diffs > 0.0)),
        "n_pairs": P,
    }


def benchmark_serving_cost_cpu(d_in: int = 4096, d_out: int = 4096) -> dict:
    """Single-prompt CPU latency (4 threads, bs=1): folded linear dot product vs unfolded map forward pass."""
    torch.set_num_threads(4)
    x = torch.randn(1, d_in, dtype=torch.float32)
    w_a = torch.randn(d_out, dtype=torch.float32)
    G = torch.randn(d_out, d_in, dtype=torch.float32)
    w_fold = G.T @ w_a
    mlp = OneHiddenMLP(d_in, d_out, width=MLP_WIDTH, zero_init_out=False).eval()
    L = torch.randn(600, d_in, dtype=torch.float32)
    A = torch.randn(600, d_out, dtype=torch.float32)
    inv_2s2 = 1.0 / 100.0

    def _bench(fn, n_warm=100, n_it=600):
        with torch.inference_mode():
            for _ in range(n_warm):
                fn()
            ts = []
            for _ in range(n_it):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1000.0)
        return {"median_ms": round(float(np.median(ts)), 4), "p95_ms": round(float(np.percentile(ts, 95)), 4)}

    def _krr():
        d2 = (x - L).pow(2).sum(dim=-1, keepdim=True).T
        return (torch.exp(-d2 * inv_2s2) @ A) @ w_a

    n_lin = d_in * d_out
    n_mlp = sum(p.numel() for p in mlp.parameters())
    return {
        "dims": f"{d_in} -> {d_out} (CPU 4 threads, bs=1)",
        "linear_folded_dot_M0_M1_M2": {"runtime_params": d_in, "offline_map_params": n_lin, **_bench(lambda: x @ w_fold)},
        "linear_unfolded_matvec_M0_M1_M2": {"runtime_params": n_lin, **_bench(lambda: (x @ G.T) @ w_a)},
        "M3_procrustes_res_mlp": {"runtime_params": n_lin + n_mlp, **_bench(lambda: (x @ G.T + mlp(x)) @ w_a)},
        "M4_mlp_scratch": {"runtime_params": n_mlp, **_bench(lambda: mlp(x) @ w_a)},
        "M5_krr_rbf_N600": {"runtime_params": 600 * (d_in + d_out), **_bench(_krr, n_warm=40, n_it=200)},
    }


# ==================== Main Evaluation Engine ====================

def run_depth_eval(
    depth_idx: int,
    depth_label: str,
    H_by_model: dict[str, np.ndarray],
    slices: dict,
    y_tr: dict[str, np.ndarray],
    y_te: dict[str, np.ndarray],
    ref_v5: dict,
    run_parity_gate: bool,
    run_mlps: bool,
) -> dict:
    t0_d = time.time()
    print(f"\n[map_family_cpu] ================= Depth {depth_label} -> {depth_label} =================", flush=True)

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    pair_keys_all = [f"{a}->{b}" for a, b in pairs]
    orig_set = set(ORIG_MODELS)
    pair_keys_orig = [f"{a}->{b}" for a, b in pairs if a in orig_set and b in orig_set]
    pair_keys_new = [pk for pk in pair_keys_all if pk not in set(pair_keys_orig)]
    slice_map = {"all_30": pair_keys_all, "new_18": pair_keys_new, "original_12": pair_keys_orig}

    a0, a1 = slices["anc_squad_1200"]
    anc_1200 = {mk: H_by_model[mk][depth_idx, a0:a1].astype(np.float64) for mk in MODEL_KEYS}

    def get_tr(mk, t):
        s0, s1 = slices[f"{t}_train"]
        return H_by_model[mk][depth_idx, s0:s1].astype(np.float64)

    def get_te(mk, t):
        s0, s1 = slices[f"{t}_test"]
        return H_by_model[mk][depth_idx, s0:s1].astype(np.float64)

    # 1. Fit source probes & native baselines
    w_ms = {(mk, t): fit_mean_shift_np(get_tr(mk, t), y_tr[t]) for mk in MODEL_KEYS for t in TASKS}
    native_ms = {t: {} for t in TASKS}
    native_lr = {t: {} for t in TASKS}
    w_lr_by_seed = {}  # (seed, mk, t) -> coef
    for mk in MODEL_KEYS:
        for t in TASKS:
            Xtr, Xte = get_tr(mk, t), get_te(mk, t)
            mu_tr = Xtr.mean(axis=0, keepdims=True)
            native_ms[t][mk] = float(roc_auc_score(y_te[t], (Xte - mu_tr) @ w_ms[(mk, t)]))
            w_nat_lr, ck_nat = fit_l2_lr_cstar_np(Xtr - mu_tr, y_tr[t], t, seed=42)
            native_lr[t][mk] = float(roc_auc_score(y_te[t], (Xte - mu_tr) @ w_nat_lr))
    # Fit source l2_lr(C*) centered by seed=42 anchor mean (matches v5 & keeps source probe clean across maps)
    idx42 = np.random.default_rng(42).permutation(1200)[:600]
    w_lr_src = {}
    for mk in MODEL_KEYS:
        mu_anc = anc_1200[mk][idx42].mean(axis=0, keepdims=True)
        for t in TASKS:
            w_src, _ = fit_l2_lr_cstar_np(get_tr(mk, t) - mu_anc, y_tr[t], t, seed=42)
            w_lr_src[(mk, t)] = w_src

    # 2. MANDATORY PARITY GATE (M0 Procrustes vs summary_four_family.json within <= 1e-4)
    parity_report = {}
    if run_parity_gate:
        print("[parity] Running mandatory M0 Procrustes mean_shift parity gate vs v5 summary_four_family.json...", flush=True)
        m0_par_aucs = {t: {pk: [] for pk in pair_keys_all} for t in TASKS}
        for seed in SEEDS:
            idx600 = np.random.default_rng(seed).permutation(1200)[:600]
            sc = {mk: svd_anchor_cache(anc_1200[mk][idx600]) for mk in MODEL_KEYS}
            for a, b in pairs:
                pk = f"{a}->{b}"
                for t in TASKS:
                    Xte_n = (get_te(b, t) - sc[b]["mu"]) / sc[b]["rms"]
                    mapped = apply_procrustes_from_svd(sc[b], sc[a], Xte_n)
                    auc = float(roc_auc_score(y_te[t], mapped @ w_ms[(a, t)]))
                    m0_par_aucs[t][pk].append(auc)

        max_diff = 0.0
        for sl_name, pk_list in slice_map.items():
            parity_report[sl_name] = {}
            for t in TASKS:
                mat = np.array([m0_par_aucs[t][pk] for pk in pk_list], dtype=np.float64)  # (P, 3)
                got = round(float(np.mean(np.median(mat, axis=0))), 4)
                exp = float(ref_v5["by_depth"][depth_label]["part_a_slices"][sl_name]["cov_sweep"][t]["by_gamma"]["1.0"]["transfer_auroc"])
                diff = abs(got - exp)
                max_diff = max(max_diff, diff)
                parity_report[sl_name][t] = {"got": got, "expected_v5": exp, "abs_diff": round(diff, 6), "pass": bool(diff <= 1e-4 + 1e-12)}
                assert diff <= 1e-4 + 1e-12, f"PARITY GATE FAILED ({sl_name}, {t}): got={got}, exp={exp}, diff={diff:.6f}"
        print(f"[parity] PASSED on ALL 4 tasks x ALL 3 slices (max |diff| = {max_diff:.6f} <= 1e-4)!", flush=True)

    # 3. Map registry
    EPS_MAP_KEYS = [f"M1_eps_{ek}" for ek in EPS_KEYS]
    ALL_MAPS = ["M0_procrustes", "M1_whitened_cv"] + EPS_MAP_KEYS + ["M2_ridge_cv"]
    if run_mlps:
        ALL_MAPS += ["M3_res_mlp_cv", "M4_scratch_mlp_cv"]
    ALL_MAPS += ["M5_krr_rbf_cv"]

    # Track per-map metrics: aucs[probe][map][task][pk] = [seed0, seed1, seed2]
    aucs_ms = {m: {t: {pk: [] for pk in pair_keys_all} for t in TASKS} for m in ALL_MAPS}
    aucs_lr = {m: {t: {pk: [] for pk in pair_keys_all} for t in TASKS} for m in ALL_MAPS}
    cv_cos_by_map = {m: {pk: [] for pk in pair_keys_all} for m in ALL_MAPS}
    selected_hparams = {"M1_eps_rel": [], "M2_lambda": [], "M5_cfg": [], "M3_cfg": [], "M4_cfg": []}

    # Pre-tune M3 & M4 per pair via 5-fold anchor CV on seed=42 anchors (zero task labels!)
    # Then evaluate 5-fold CV cosine on all 3 seeds & refit on all 600 anchors of every seed.
    mlp_best_cfg = {"M3": {}, "M4": {}}

    for s_idx, seed in enumerate(SEEDS):
        t_s0 = time.time()
        idx600 = np.random.default_rng(seed).permutation(1200)[:600]
        # Deterministic 5-fold split of the 600 anchors (shared across all maps & models for this seed)
        fold_perm = np.random.default_rng(seed + 99).permutation(600)
        folds = [fold_perm[k * 120 : (k + 1) * 120] for k in range(5)]

        # Precompute full-600 and 5-fold thin SVDs + KRR caches once per model (6 models!)
        full_svd = {mk: svd_anchor_cache(anc_1200[mk][idx600]) for mk in MODEL_KEYS}
        full_krr = {mk: prepare_krr_cache(full_svd[mk]["M_n"], None) for mk in MODEL_KEYS}
        fold_svd = {mk: [] for mk in MODEL_KEYS}
        fold_val_n = {mk: [] for mk in MODEL_KEYS}
        fold_krr = {mk: [] for mk in MODEL_KEYS}
        for mk in MODEL_KEYS:
            raw600 = anc_1200[mk][idx600]
            for k in range(5):
                va_i = folds[k]
                tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
                sc_f = svd_anchor_cache(raw600[tr_i])
                va_n = (raw600[va_i] - sc_f["mu"]) / sc_f["rms"]
                fold_svd[mk].append(sc_f)
                fold_val_n[mk].append(va_n)
                fold_krr[mk].append(prepare_krr_cache(sc_f["M_n"], va_n))

        print(f"[map_family_cpu] depth={depth_label} seed={seed}: precomputed 6-model SVDs & KRR caches ({time.time()-t_s0:.1f}s)", flush=True)

        # Evaluate all 30 pairs
        for p_i, (a, b) in enumerate(pairs):
            pk = f"{a}->{b}"
            # ---- 5-fold CV for M0, M1 (all eps), M2 (all lam), M5 (all sigma x lam) ----
            m0_fcos = []
            m1_fcos = {ek: [] for ek in EPS_KEYS}
            m2_fcos = {lam: [] for lam in RIDGE_LAMBDAS}
            m5_fcos = {(sm, lam): [] for sm in KRR_SIGMA_MULTS for lam in KRR_LAMBDAS}

            for k in range(5):
                cb_f, ca_f = fold_svd[b][k], fold_svd[a][k]
                Bv_n, Av_n = fold_val_n[b][k], fold_val_n[a][k]

                # M0 Procrustes CV
                m0_fcos.append(mean_cosine_np(apply_procrustes_from_svd(cb_f, ca_f, Bv_n), Av_n))

                # M1 Whitened rotation CV for each eps_rel
                for eps_val, ek in zip(EPS_GRID, EPS_KEYS):
                    wp = fit_whitened_rotation_params(cb_f, ca_f, eps_val)
                    m1_fcos[ek].append(mean_cosine_np(apply_whitened_rotation(cb_f, ca_f, wp, Bv_n), Av_n))

                # M2 Ridge CV
                UtA_f = cb_f["U"].T @ ca_f["M_n"]
                BV_f = Bv_n @ cb_f["Vt"].T
                for lam in RIDGE_LAMBDAS:
                    filt = cb_f["S"] / (cb_f["S"] ** 2 + lam)
                    pred = (BV_f * filt[None, :]) @ UtA_f
                    m2_fcos[lam].append(mean_cosine_np(pred, Av_n))

                # M5 KRR RBF CV
                kc_f = fold_krr[b][k]
                for sm in KRR_SIGMA_MULTS:
                    sc_k = kc_f["by_sig"][sm]
                    UtA_k = sc_k["evecs"].T @ ca_f["M_n"]
                    KV_U = sc_k["K_va"] @ sc_k["evecs"]
                    for lam in KRR_LAMBDAS:
                        inv_e = 1.0 / (sc_k["evals"] + lam)
                        pred = (KV_U * inv_e[None, :]) @ UtA_k
                        m5_fcos[(sm, lam)].append(mean_cosine_np(pred, Av_n))

            cv_cos_by_map["M0_procrustes"][pk].append(float(np.mean(m0_fcos)))

            # M1 CV selection
            best_ek, best_eps_val, best_m1_c = EPS_KEYS[0], EPS_GRID[0], -2.0
            for eps_val, ek in zip(EPS_GRID, EPS_KEYS):
                mc = float(np.mean(m1_fcos[ek]))
                cv_cos_by_map[f"M1_eps_{ek}"][pk].append(mc)
                if mc > best_m1_c:
                    best_m1_c, best_ek, best_eps_val = mc, ek, eps_val
            cv_cos_by_map["M1_whitened_cv"][pk].append(best_m1_c)
            selected_hparams["M1_eps_rel"].append(best_ek)

            # M2 Ridge CV selection
            best_lam, best_m2_c = RIDGE_LAMBDAS[0], -2.0
            for lam in RIDGE_LAMBDAS:
                mc = float(np.mean(m2_fcos[lam]))
                if mc > best_m2_c:
                    best_m2_c, best_lam = mc, lam
            cv_cos_by_map["M2_ridge_cv"][pk].append(best_m2_c)
            selected_hparams["M2_lambda"].append(best_lam)

            # M5 KRR CV selection
            best_krr_cfg, best_m5_c = (KRR_SIGMA_MULTS[0], KRR_LAMBDAS[0]), -2.0
            for cfg, lst in m5_fcos.items():
                mc = float(np.mean(lst))
                if mc > best_m5_c:
                    best_m5_c, best_krr_cfg = mc, cfg
            cv_cos_by_map["M5_krr_rbf_cv"][pk].append(best_m5_c)
            selected_hparams["M5_cfg"].append({"sigma_mult": best_krr_cfg[0], "lambda": best_krr_cfg[1]})

            # ---- M3 (Procrustes + Residual MLP) & M4 (Scratch MLP) 5-fold anchor CV & full-600 refit ----
            m3_model, m4_model, R_full_t = None, None, None
            if run_mlps:
                if s_idx == 0:
                    # Full 5-fold anchor CV over MLP_WDS x epochs 0..MLP_MAX_EP
                    m3_curves = {wd: np.zeros(MLP_MAX_EP + 1, dtype=np.float64) for wd in MLP_WDS}
                    m4_curves = {wd: np.zeros(MLP_MAX_EP + 1, dtype=np.float64) for wd in MLP_WDS}
                    for k in range(5):
                        cb_f, ca_f = fold_svd[b][k], fold_svd[a][k]
                        Bt = torch.tensor(cb_f["M_n"], dtype=torch.float32)
                        At = torch.tensor(ca_f["M_n"], dtype=torch.float32)
                        Bv = torch.tensor(fold_val_n[b][k], dtype=torch.float32)
                        Av = torch.tensor(fold_val_n[a][k], dtype=torch.float32)
                        base_tr = torch.tensor(apply_procrustes_from_svd(cb_f, ca_f, cb_f["M_n"]), dtype=torch.float32)
                        base_va = torch.tensor(apply_procrustes_from_svd(cb_f, ca_f, fold_val_n[b][k]), dtype=torch.float32)
                        for wd in MLP_WDS:
                            m3_curves[wd] += train_mlp_fold_curve(Bt, At, Bv, Av, base_tr, base_va, wd=wd, seed=seed + k) / 5.0
                            m4_curves[wd] += train_mlp_fold_curve(Bt, At, Bv, Av, None, None, wd=wd, seed=seed + k) / 5.0

                    # Select (wd*, ep*) maximizing mean 5-fold held-out anchor cosine
                    best_m3 = (-2.0, MLP_WDS[0], 0)
                    best_m4 = (-2.0, MLP_WDS[0], 1)
                    for wd in MLP_WDS:
                        ep3 = int(np.argmax(m3_curves[wd]))
                        if m3_curves[wd][ep3] > best_m3[0]:
                            best_m3 = (float(m3_curves[wd][ep3]), wd, ep3)
                        ep4 = int(np.argmax(m4_curves[wd][1:])) + 1
                        if m4_curves[wd][ep4] > best_m4[0]:
                            best_m4 = (float(m4_curves[wd][ep4]), wd, ep4)
                    mlp_best_cfg["M3"][pk] = {"wd": best_m3[1], "best_epoch": best_m3[2], "cv_cos_s42": best_m3[0]}
                    mlp_best_cfg["M4"][pk] = {"wd": best_m4[1], "best_epoch": best_m4[2], "cv_cos_s42": best_m4[0]}
                    cv_cos_by_map["M3_res_mlp_cv"][pk].append(best_m3[0])
                    cv_cos_by_map["M4_scratch_mlp_cv"][pk].append(best_m4[0])
                    selected_hparams["M3_cfg"].append({"wd": best_m3[1], "best_epoch": best_m3[2]})
                    selected_hparams["M4_cfg"].append({"wd": best_m4[1], "best_epoch": best_m4[2]})
                else:
                    # Evaluate 5-fold CV cosine at the CV-selected (wd*, ep*) on seeds 1337 & 2026 too
                    cfg3, cfg4 = mlp_best_cfg["M3"][pk], mlp_best_cfg["M4"][pk]
                    c3_l, c4_l = [], []
                    for k in range(5):
                        cb_f, ca_f = fold_svd[b][k], fold_svd[a][k]
                        Bt = torch.tensor(cb_f["M_n"], dtype=torch.float32)
                        At = torch.tensor(ca_f["M_n"], dtype=torch.float32)
                        Bv = torch.tensor(fold_val_n[b][k], dtype=torch.float32)
                        Av = torch.tensor(fold_val_n[a][k], dtype=torch.float32)
                        base_tr = torch.tensor(apply_procrustes_from_svd(cb_f, ca_f, cb_f["M_n"]), dtype=torch.float32)
                        base_va = torch.tensor(apply_procrustes_from_svd(cb_f, ca_f, fold_val_n[b][k]), dtype=torch.float32)
                        m3f = refit_mlp_full(Bt, At, base_tr, wd=cfg3["wd"], n_epochs=cfg3["best_epoch"], seed=seed + k)
                        m4f = refit_mlp_full(Bt, At, None, wd=cfg4["wd"], n_epochs=cfg4["best_epoch"], seed=seed + k)
                        with torch.inference_mode():
                            c3_l.append(mean_cosine_t(base_va + m3f(Bv), Av))
                            c4_l.append(mean_cosine_t(m4f(Bv), Av))
                    cv_cos_by_map["M3_res_mlp_cv"][pk].append(float(np.mean(c3_l)))
                    cv_cos_by_map["M4_scratch_mlp_cv"][pk].append(float(np.mean(c4_l)))

                # Refit M3 & M4 on ALL 600 anchors of this seed
                cb_all, ca_all = full_svd[b], full_svd[a]
                B_all_t = torch.tensor(cb_all["M_n"], dtype=torch.float32)
                A_all_t = torch.tensor(ca_all["M_n"], dtype=torch.float32)
                base_all_t = torch.tensor(apply_procrustes_from_svd(cb_all, ca_all, cb_all["M_n"]), dtype=torch.float32)
                cfg3, cfg4 = mlp_best_cfg["M3"][pk], mlp_best_cfg["M4"][pk]
                m3_model = refit_mlp_full(B_all_t, A_all_t, base_all_t, wd=cfg3["wd"], n_epochs=cfg3["best_epoch"], seed=seed)
                m4_model = refit_mlp_full(B_all_t, A_all_t, None, wd=cfg4["wd"], n_epochs=cfg4["best_epoch"], seed=seed)

            # ---- Refit M0, M1 (all eps + CV), M2, M5 on ALL 600 anchors and score all 4 tasks ----
            cb_all, ca_all = full_svd[b], full_svd[a]
            wp_by_ek = {ek: fit_whitened_rotation_params(cb_all, ca_all, ev) for ev, ek in zip(EPS_GRID, EPS_KEYS)}
            # M5 refit alpha
            sm_best, lam_krr_best = best_krr_cfg
            sc_k_all = full_krr[b]["by_sig"][sm_best]
            inv_e_all = 1.0 / (sc_k_all["evals"] + lam_krr_best)
            krr_alpha = sc_k_all["evecs"] @ (inv_e_all[:, None] * (sc_k_all["evecs"].T @ ca_all["M_n"]))
            krr_sig = sc_k_all["sig"]

            for t in TASKS:
                Xte_n = (get_te(b, t) - cb_all["mu"]) / cb_all["rms"]
                wa_ms = w_ms[(a, t)]
                wa_lr = w_lr_src[(a, t)]

                mapped_m0 = apply_procrustes_from_svd(cb_all, ca_all, Xte_n)
                mapped_dict = {"M0_procrustes": mapped_m0}
                for ek in EPS_KEYS:
                    m1_out = apply_whitened_rotation(cb_all, ca_all, wp_by_ek[ek], Xte_n)
                    mapped_dict[f"M1_eps_{ek}"] = m1_out
                mapped_dict["M1_whitened_cv"] = mapped_dict[f"M1_eps_{best_ek}"]
                mapped_dict["M2_ridge_cv"] = apply_ridge_from_svd(cb_all, ca_all, best_lam, Xte_n)
                mapped_dict["M5_krr_rbf_cv"] = apply_krr_model(cb_all["M_n"], krr_sig, krr_alpha, Xte_n)

                if run_mlps:
                    Xte_t = torch.tensor(Xte_n, dtype=torch.float32)
                    with torch.inference_mode():
                        res_out = m3_model(Xte_t).numpy().astype(np.float64)
                        scr_out = m4_model(Xte_t).numpy().astype(np.float64)
                    mapped_dict["M3_res_mlp_cv"] = mapped_m0 + res_out
                    mapped_dict["M4_scratch_mlp_cv"] = scr_out

                for m_key, M_out in mapped_dict.items():
                    aucs_ms[m_key][t][pk].append(float(roc_auc_score(y_te[t], M_out @ wa_ms)))
                    aucs_lr[m_key][t][pk].append(float(roc_auc_score(y_te[t], M_out @ wa_lr)))

            if (p_i + 1) % 10 == 0:
                print(f"[map_family_cpu] depth={depth_label} seed={seed}: {p_i + 1}/30 pairs done ({time.time() - t_s0:.1f}s)", flush=True)

    # 4. Aggregate across slices (All-30, New-18, Orig-12) with pair-cluster bootstrap CIs
    slices_agg = {}
    for sl_name, pk_list in slice_map.items():
        maps_res = {}
        for m_key in ALL_MAPS:
            # CV anchor reconstruction cosine (3-seed mean of slice median)
            c_mat = np.array([cv_cos_by_map[m_key][pk] for pk in pk_list], dtype=np.float64)
            cv_cos_med = round(float(np.mean(np.median(c_mat, axis=0))), 4)
            cv_cos_sd = round(float(np.std(np.median(c_mat, axis=0), ddof=1)), 4)

            probe_res = {}
            for p_name, auc_store, nat_store in [
                ("mean_shift", aucs_ms, native_ms),
                ("l2_lr_cstar", aucs_lr, native_lr),
            ]:
                t_res = {}
                for t in TASKS:
                    mat = np.array([auc_store[m_key][t][pk] for pk in pk_list], dtype=np.float64)  # (P, 3)
                    seed_meds = np.median(mat, axis=0)
                    # Matched retention vs native target
                    rets_by_s = []
                    for si in range(len(SEEDS)):
                        r_l = []
                        for pi, pk in enumerate(pk_list):
                            tgt = pk.split("->")[1]
                            r_l.append(100.0 * (mat[pi, si] - 0.5) / max(nat_store[t][tgt] - 0.5, 0.01))
                        rets_by_s.append(float(np.median(r_l)))
                    entry = {
                        "auroc": round(float(np.mean(seed_meds)), 4),
                        "auroc_seed_sd": round(float(np.std(seed_meds, ddof=1)), 4),
                        "retention_vs_native_pct": round(float(np.mean(rets_by_s)), 2),
                    }
                    if m_key != "M0_procrustes":
                        entry["vs_M0"] = pair_cluster_diff_ci(auc_store[m_key][t], auc_store["M0_procrustes"][t], pk_list)
                        entry["M0_minus_map"] = pair_cluster_diff_ci(auc_store["M0_procrustes"][t], auc_store[m_key][t], pk_list)
                    t_res[t] = entry
                probe_res[p_name] = t_res

            maps_res[m_key] = {
                "cv_anchor_cos": cv_cos_med,
                "cv_anchor_cos_seed_sd": cv_cos_sd,
                "mean_shift": probe_res["mean_shift"],
                "l2_lr_cstar": probe_res["l2_lr_cstar"],
            }
        slices_agg[sl_name] = maps_res

    # 5. Evaluate Pre-Registered Rule A & Rule B strictly on All-30 mean_shift (depth 0.6 primary)
    all30 = slices_agg["all_30"]
    # Rule A: M0 vs M1_whitened_cv
    a_m0_beats, a_m1_beats = 0, 0
    a_detail = {}
    for t in TASKS:
        d_m0_m1 = all30["M1_whitened_cv"]["mean_shift"][t]["M0_minus_map"]
        d_m1_m0 = all30["M1_whitened_cv"]["mean_shift"][t]["vs_M0"]
        m0_win = bool(d_m0_m1["median_diff"] >= 0.01 and d_m0_m1["ci95_gt_0"])
        m1_win = bool(d_m1_m0["median_diff"] >= 0.01 and d_m1_m0["ci95_gt_0"])
        if m0_win:
            a_m0_beats += 1
        if m1_win:
            a_m1_beats += 1
        a_detail[t] = {
            "M0_auroc": all30["M0_procrustes"]["mean_shift"][t]["auroc"],
            "M1_cv_auroc": all30["M1_whitened_cv"]["mean_shift"][t]["auroc"],
            "M0_minus_M1": d_m0_m1["median_diff"],
            "M0_minus_M1_ci95": d_m0_m1["pair_cluster_ci95"],
            "M0_beats_001_ci": m0_win,
            "M1_beats_001_ci": m1_win,
        }
    if a_m0_beats >= 3:
        verdict_a = "SUPPORTED"
    elif a_m1_beats >= 3:
        verdict_a = "REVERSED"
    else:
        verdict_a = "INCONCLUSIVE"
    rule_a_eval = {
        "verdict": verdict_a,
        "n_tasks_M0_beats_M1": a_m0_beats,
        "n_tasks_M1_beats_M0": a_m1_beats,
        "per_task": a_detail,
    }

    # Rule B: M3 vs M0
    rule_b_eval = None
    if run_mlps:
        b_m3_beats = 0
        b_worst = 0.0
        b_detail = {}
        for t in TASKS:
            d_m3_m0 = all30["M3_res_mlp_cv"]["mean_shift"][t]["vs_M0"]
            beats = bool(d_m3_m0["median_diff"] >= 0.01 and d_m3_m0["ci95_gt_0"])
            if beats:
                b_m3_beats += 1
            b_worst = min(b_worst, d_m3_m0["median_diff"])
            b_detail[t] = {
                "M0_auroc": all30["M0_procrustes"]["mean_shift"][t]["auroc"],
                "M3_auroc": all30["M3_res_mlp_cv"]["mean_shift"][t]["auroc"],
                "M3_minus_M0": d_m3_m0["median_diff"],
                "M3_minus_M0_ci95": d_m3_m0["pair_cluster_ci95"],
                "M3_beats_001_ci": beats,
            }
        no_loss = bool(b_worst >= -0.005)
        verdict_b = "HELPS" if (b_m3_beats >= 3 and no_loss) else "NOT HELPFUL AT N = 600"
        rule_b_eval = {
            "verdict": verdict_b,
            "n_tasks_M3_beats_M0": b_m3_beats,
            "worst_task_diff": round(b_worst, 4),
            "no_task_loses_gt_0005": no_loss,
            "per_task": b_detail,
        }

    # Compact hparam frequency summaries
    eps_counts = {ek: selected_hparams["M1_eps_rel"].count(ek) for ek in EPS_KEYS}
    lam_counts = {str(l): selected_hparams["M2_lambda"].count(l) for l in RIDGE_LAMBDAS if selected_hparams["M2_lambda"].count(l) > 0}

    return {
        "depth": depth_label,
        "elapsed_seconds": round(time.time() - t0_d, 1),
        "parity_gate": parity_report if run_parity_gate else None,
        "native_baselines": {
            t: {
                "mean_shift_median6": round(float(np.median(list(native_ms[t].values()))), 4),
                "l2_lr_cstar_median6": round(float(np.median(list(native_lr[t].values()))), 4),
            }
            for t in TASKS
        },
        "slices": slices_agg,
        "rule_a_whitened_rotation": rule_a_eval,
        "rule_b_nonlinear_N600": rule_b_eval,
        "selected_hparam_counts": {
            "M1_eps_rel_90fits": eps_counts,
            "M2_lambda_90fits": lam_counts,
            "M3_median_best_epoch": round(float(np.median([x["best_epoch"] for x in selected_hparams["M3_cfg"]])), 1) if selected_hparams["M3_cfg"] else None,
            "M4_median_best_epoch": round(float(np.median([x["best_epoch"] for x in selected_hparams["M4_cfg"]])), 1) if selected_hparams["M4_cfg"] else None,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-dir", type=str, default=r"./activations")
    parser.add_argument("--ref-v5", type=str, default=r"results/summary_four_family.json")
    parser.add_argument("--out-dir", type=str, default=r"./out_map_family")
    parser.add_argument("--include-05", action="store_true", help="Also run secondary depth 0.5 -> 0.5")
    args = parser.parse_args()

    t0_all = time.time()
    act_dir = Path(args.act_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write immutable pre-registered rules BEFORE evaluating
    pre_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rule_p = out_dir / "pre_registered_map_family_rules.json"
    if not rule_p.exists():
        rule_obj = {
            "experiment": "v6-map-family-cpu",
            "pre_registered_utc": pre_ts,
            "rule_a": RULE_A_TEXT,
            "rule_b": RULE_B_TEXT,
            "immutable": True,
        }
        rule_p.write_text(json.dumps(rule_obj, indent=2), encoding="utf-8")
        (out_dir / "platos_map_family_report.md").write_text(
            f"# Plato's Key Map-Family Test: Whitened Rotation & Nonlinear Maps at `N = 600` (`v6-map-family-cpu`)\n\n"
            f"## Pre-Registered Decision Rules (Written Prior to Evaluation at `{pre_ts}`)\n\n"
            f"> {RULE_A_TEXT}\n\n"
            f"> {RULE_B_TEXT}\n\n"
            f"*Status: Pre-registered prior to evaluation; awaiting CPU completion.*\n",
            encoding="utf-8",
        )
        print(f"[pre-reg] Wrote immutable pre-registered Rules A & B at {pre_ts}", flush=True)

    # Verify exactness of thin-SVD whitened rotation vs dense Sigma_A^{1/2} R_w Sigma_B^{-1/2}
    verify_whitened_dense_equivalence()

    # Load saved fp16 activations + splits_svop.json.gz
    with gzip.open(act_dir / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        splits = json.load(gz)
    ref_v5 = json.loads(Path(args.ref_v5).read_text(encoding="utf-8"))

    H_by_model = {}
    slices = None
    for mk in MODEL_KEYS:
        z = np.load(act_dir / f"states_{mk}_fp16.npz")
        meta = json.loads(str(z["meta_json"]))
        if slices is None:
            slices = meta["slices"]
        else:
            assert meta["slices"] == slices
        H_by_model[mk] = z["H"]  # (2, 3466, d), index 0 = depth 0.5, index 1 = depth 0.6
        z.close()
        print(f"[load] {mk}: shape={H_by_model[mk].shape}", flush=True)

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    y_te = {t: np.array(splits["tasks"][t]["test_labels"], dtype=np.int32) for t in TASKS}

    by_depth = {}
    by_depth["0.6"] = run_depth_eval(1, "0.6", H_by_model, slices, y_tr, y_te, ref_v5, run_parity_gate=True, run_mlps=True)

    if args.include_05:
        by_depth["0.5"] = run_depth_eval(0, "0.5", H_by_model, slices, y_tr, y_te, ref_v5, run_parity_gate=True, run_mlps=False)

    print("\n[map_family_cpu] Benchmarking CPU 4-thread single-prompt serving cost...", flush=True)
    serving_cost = benchmark_serving_cost_cpu(4096, 4096)

    d06 = by_depth["0.6"]
    print("\n[map_family_cpu] === FINAL VERDICTS (Depth 0.6 -> 0.6, All-30, mean_shift) ===")
    print(f"  Rule A (Whitened Rotation):  {d06['rule_a_whitened_rotation']['verdict']}")
    print(f"  Rule B (Nonlinear N=600):    {d06['rule_b_nonlinear_N600']['verdict']}", flush=True)

    summary = {
        "experiment": "v6-map-family-cpu",
        "compute": "local CPU-only (OMP/MKL/OPENBLAS=4, $0.00, zero pods provisioned)",
        "pre_registered_rules": {"rule_a": RULE_A_TEXT, "rule_b": RULE_B_TEXT},
        "models": MODEL_KEYS,
        "tasks": TASKS,
        "seeds": SEEDS,
        "n_anchors": 600,
        "eps_rel_grid": EPS_GRID,
        "by_depth": by_depth,
        "serving_cost_cpu": serving_cost,
        "timing": {"total_seconds": round(time.time() - t0_all, 1)},
    }
    out_json = out_dir / "summary_map_family.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[map_family_cpu] COMPLETE in {summary['timing']['total_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
