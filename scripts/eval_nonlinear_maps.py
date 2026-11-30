#!/usr/bin/env python3
"""
Stage 2 — Nonlinear vs. Linear Map Ablation Across Nested Anchor Sizes N ∈ {600, 2000, 5000, 20000}
(eval_nonlinear_maps.py).

Pre-Registered Decision Rule (immutable):
  "A nonlinear map HELPS iff, at some anchor size N, the best nonlinear map beats orthogonal
  Procrustes at the same N by >= 0.01 median transfer AUROC (mean_shift probe) on >= 3 of 5
  tasks, with a paired bootstrap 95% CI excluding zero on each of those tasks, and no task
  loses more than 0.005 AUROC. Otherwise: LINEAR SUFFICIENT."

Mandatory Parity Checks (run FIRST; abort on failure):
  1. SVD equivalence at N = 600 (float64): QR-reduced N x N SVD vs cross-covariance d_A x d_B
     SVD (truncated at sigma_i > 1e-5 * sigma_1) must satisfy max |Delta R| < 1e-6 on all 30 pairs.
  2. v5 N = 600 Procrustes parity: 3-seed mean_shift transfer AUROCs on the 4 mechanism tasks
     across all 30 pairs must match summary_four_family.json within <= 1e-4.
  3. Rigor-pass deepset comparison on Original-12 pairs (1e-3 reference note; logged either way).

Maps (TARGET B -> SOURCE A on anchor-centered, anchor-RMS-normalized states; hyperparameters
selected strictly on 1,000 disjoint validation anchors, NEVER using task labels):
  1. procrustes        — Orthogonal Procrustes (QR at N <= 2000; cross-cov SVD at N >= 5000; fp64)
  2. ridge             — Ridge regression (lambda tuned on val_1000 via exact thin-SVD)
  3. mlp_scratch       — 1-hidden-layer MLP (width 1024, GELU, AdamW, early stop on val_1000 MSE)
  4. procrustes_res_mlp — PRIMARY nonlinear candidate: f(h) = R h + g(h), last layer of g zero-init
  5. krr_rbf           — Kernel ridge with RBF kernel (exact N <= 2000; Nystrom m=2000 at N >= 5000)

Tasks (5): hh_rlhf, xstest, truthfulqa, math_diff, deepset (xTRam1 -> deepset OOD).
Probes: mean_shift (PRIMARY), l2_lr(C*) with source 5-fold CV (SECONDARY).
All 30 directed pairs across 6 models at depth 0.6.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import gzip
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(4)

MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset"]
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
N_GRID = [600, 2000, 5000, 20000]
SEEDS_PARITY = [42, 1337, 2026]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]
RIDGE_LAMBDAS = [0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0]
KRR_SIGMA_MULTS = [0.5, 1.0, 2.0]
KRR_LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
MLP_WDS = [1e-4, 1e-2, 1e-1]
MLP_WIDTH = 1024
N_BOOT = 1000
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

PRE_REGISTERED_RULE_TEXT = (
    "A nonlinear map HELPS iff, at some anchor size N, the best nonlinear map beats orthogonal "
    "Procrustes at the same N by >= 0.01 median transfer AUROC (mean_shift probe) on >= 3 of 5 "
    "tasks, with a paired bootstrap 95% CI excluding zero on each of those tasks, and no task "
    "loses more than 0.005 AUROC. Otherwise: LINEAR SUFFICIENT."
)


# ==================== Exact Target -> Source Procrustes (QR & Cross-Cov) ====================

def fit_procrustes_qr_t2s_f64(B0: torch.Tensor, A0: torch.Tensor) -> torch.Tensor:
    """Target B -> Source A orthogonal Procrustes via QR-reduced N x N SVD in float64 (shape d_A x d_B)."""
    B0 = B0.to(dtype=torch.float64)
    A0 = A0.to(dtype=torch.float64)
    Qa, Ra = torch.linalg.qr(A0.T, mode="reduced")
    Qb, Rb = torch.linalg.qr(B0.T, mode="reduced")
    U_s, S, Vt_s = torch.linalg.svd(Ra @ Rb.T, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    return (Qa @ U_s[:, :r]) @ (Vt_s[:r, :] @ Qb.T)


def fit_procrustes_cov_t2s_f64(B0: torch.Tensor, A0: torch.Tensor) -> torch.Tensor:
    """Target B -> Source A orthogonal Procrustes via cross-covariance M = A0^T B0 SVD in float64 (shape d_A x d_B)."""
    B0 = B0.to(dtype=torch.float64)
    A0 = A0.to(dtype=torch.float64)
    M = A0.T @ B0  # (d_A, d_B)
    U, S, Vt = torch.linalg.svd(M, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    return U[:, :r] @ Vt[:r, :]


def fit_procrustes_t2s_f64(B0: torch.Tensor, A0: torch.Tensor) -> torch.Tensor:
    n, d_b = B0.shape
    d_a = A0.shape[1]
    if n < min(d_a, d_b):
        return fit_procrustes_qr_t2s_f64(B0, A0)
    return fit_procrustes_cov_t2s_f64(B0, A0)


# ==================== Nonlinear & Linear Map Families (Target B -> Source A) ====================

class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int = MLP_WIDTH, R_init: torch.Tensor | None = None):
        super().__init__()
        self.use_res = R_init is not None
        if self.use_res:
            self.register_buffer("R", R_init.clone().to(dtype=torch.float32))
        else:
            self.R = None
        self.fc1 = nn.Linear(d_in, width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(width, d_out)
        if self.use_res:
            # Zero-init last layer so training starts identically at Orthogonal Procrustes
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(self.act(self.fc1(x)))
        if self.use_res:
            return x @ self.R.T + out
        return out


def eval_recon_metrics(A_hat: torch.Tensor, A_true: torch.Tensor) -> dict[str, float]:
    """Held-out anchor reconstruction quality: R^2 and mean cosine similarity on centered val anchors."""
    A_hat = A_hat.to(dtype=torch.float64)
    A_true = A_true.to(dtype=torch.float64)
    ss_res = float((A_true - A_hat).pow(2).sum().item())
    ss_tot = max(float((A_true - A_true.mean(dim=0, keepdim=True)).pow(2).sum().item()), 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    num = (A_hat * A_true).sum(dim=-1)
    den = (A_hat.norm(dim=-1) * A_true.norm(dim=-1)).clamp_min(1e-12)
    mean_cos = float((num / den).mean().item())
    mse = float((A_true - A_hat).pow(2).mean().item())
    return {"val_r2": round(r2, 4), "val_mean_cos": round(mean_cos, 4), "val_mse": round(mse, 6)}


def fit_ridge_from_svd(U_b: torch.Tensor, S_b: torch.Tensor, Vt_b: torch.Tensor, A_fit: torch.Tensor, B_val: torch.Tensor, A_val: torch.Tensor) -> tuple[torch.Tensor, float, dict]:
    """Exact Ridge W (d_A x d_B) using precomputed thin SVD of B_fit; lambda chosen strictly on val_1000 MSE."""
    UtA = U_b.T @ A_fit  # (r, d_A)
    BV = B_val @ Vt_b.T  # (n_val, r)
    best_mse = float("inf")
    best_lam = RIDGE_LAMBDAS[0]
    best_W = None
    best_rec = None
    for lam in RIDGE_LAMBDAS:
        filt = S_b / (S_b * S_b + lam)
        A_val_hat = (BV * filt.unsqueeze(0)) @ UtA
        mse = float((A_val - A_val_hat).pow(2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
            best_W = (Vt_b.T * filt.unsqueeze(0)) @ UtA  # (d_B, d_A)
            best_rec = eval_recon_metrics(A_val_hat, A_val)
    return best_W.T.contiguous(), best_lam, best_rec  # (d_A, d_B)


def train_mlp_map(
    B_fit: torch.Tensor,
    A_fit: torch.Tensor,
    B_val: torch.Tensor,
    A_val: torch.Tensor,
    R_init: torch.Tensor | None,
    n_anchors: int,
    seed: int = 42,
) -> tuple[ResidualMLP, dict, dict]:
    """Train MLP from scratch (R_init=None) or Procrustes + Residual MLP; tune weight decay strictly on val_1000 MSE."""
    B_tr = B_fit.to(device=DEVICE, dtype=torch.float32)
    A_tr = A_fit.to(device=DEVICE, dtype=torch.float32)
    B_va = B_val.to(device=DEVICE, dtype=torch.float32)
    A_va = A_val.to(device=DEVICE, dtype=torch.float32)
    n, d_in = B_tr.shape
    d_out = A_tr.shape[1]

    if n_anchors <= 600:
        max_ep, bs, patience = 120, 128, 12
    elif n_anchors <= 2000:
        max_ep, bs, patience = 90, 256, 10
    elif n_anchors <= 5000:
        max_ep, bs, patience = 70, 256, 10
    else:
        max_ep, bs, patience = 60, 512, 10

    lr = 5e-4 if R_init is not None else 1e-3
    best_overall_mse = float("inf")
    best_overall_model = None
    best_cfg = {}

    for wd in MLP_WDS:
        torch.manual_seed(seed)
        model = ResidualMLP(d_in, d_out, width=MLP_WIDTH, R_init=R_init).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)

        # Evaluate epoch 0 (guarantees Procrustes baseline checkpoint for residual MLP)
        model.eval()
        with torch.inference_mode():
            v0 = float((model(B_va) - A_va).pow(2).mean().item())
        best_val = v0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_ep = 0
        no_imp = 0

        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        for ep in range(1, max_ep + 1):
            model.train()
            perm = torch.randperm(n, generator=gen, device=DEVICE)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                opt.zero_grad(set_to_none=True)
                pred = model(B_tr[idx])
                loss = (pred - A_tr[idx]).pow(2).mean()
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                val_mse = float((model(B_va) - A_va).pow(2).mean().item())
            if val_mse < best_val - 1e-7:
                best_val = val_mse
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_ep = ep
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_val < best_overall_mse:
            best_overall_mse = best_val
            model.load_state_dict(best_state)
            model.eval()
            best_overall_model = model
            best_cfg = {"wd": wd, "lr": lr, "best_epoch": best_ep}

    with torch.inference_mode():
        rec = eval_recon_metrics(best_overall_model(B_va), A_va)
    return best_overall_model, best_cfg, rec


def prepare_krr_target_cache(B_fit: torch.Tensor, B_val: torch.Tensor, m_land: int = 2000) -> dict:
    """Precompute pairwise squared distances & landmark basis for target B once per (B, N)."""
    B_fit64 = B_fit.to(dtype=torch.float64)
    B_val64 = B_val.to(dtype=torch.float64)
    n = B_fit64.shape[0]
    exact = (n <= m_land)
    L_mat = B_fit64 if exact else B_fit64[:m_land]  # (m, d_B)

    # Median heuristic pairwise distance on up to 1000 anchors
    sub = B_fit64[: min(n, 1000)]
    D_sub = torch.cdist(sub, sub, p=2)
    triu = D_sub[torch.triu(torch.ones_like(D_sub, dtype=torch.bool), diagonal=1)]
    med_dist = max(float(torch.median(triu).item()), 1e-6)

    D2_nl = torch.cdist(B_fit64, L_mat, p=2).pow(2)  # (N, m)
    D2_ll = D2_nl[: L_mat.shape[0], :]               # (m, m)
    D2_vl = torch.cdist(B_val64, L_mat, p=2).pow(2)  # (n_val, m)

    # Pre-factorize per sigma_mult
    by_sigma = {}
    m = L_mat.shape[0]
    eye_m = torch.eye(m, dtype=torch.float64, device=DEVICE)
    for sm in KRR_SIGMA_MULTS:
        sig = med_dist * sm
        inv_2s2 = 1.0 / (2.0 * sig * sig)
        K_nl = torch.exp(-D2_nl * inv_2s2)
        K_ll = torch.exp(-D2_ll * inv_2s2)
        K_vl = torch.exp(-D2_vl * inv_2s2)
        if exact:
            # Symmetric eigendecomposition of K_ll for instant solve across all lambdas
            evals, evecs = torch.linalg.eigh(K_ll)
            evals = evals.clamp_min(0.0)
            by_sigma[sm] = {"exact": True, "sig": sig, "evals": evals, "evecs": evecs, "K_vl": K_vl}
        else:
            # Nystrom: K_mn K_nm + lam * (K_mm + 1e-6 I)
            KtK = K_nl.T @ K_nl  # (m, m)
            K_mm_reg = K_ll + 1e-6 * eye_m
            by_sigma[sm] = {"exact": False, "sig": sig, "K_nl": K_nl, "KtK": KtK, "K_mm_reg": K_mm_reg, "K_vl": K_vl}
    return {"landmarks": L_mat, "exact": exact, "m_landmarks": m, "med_dist": med_dist, "by_sigma": by_sigma}


def fit_krr_from_cache(cache: dict, A_fit: torch.Tensor, A_val: torch.Tensor) -> tuple[dict, dict]:
    """Fit KRR (exact or Nystrom) for target B -> source A, selecting (sigma_mult, lambda) strictly on val_1000 MSE."""
    A_fit64 = A_fit.to(dtype=torch.float64)
    A_val64 = A_val.to(dtype=torch.float64)
    best_mse = float("inf")
    best_alpha = None
    best_sig = None
    best_cfg = {}
    best_rec = None

    for sm, sc in cache["by_sigma"].items():
        if sc["exact"]:
            UtA = sc["evecs"].T @ A_fit64
            KV_U = sc["K_vl"] @ sc["evecs"]
            for lam in KRR_LAMBDAS:
                inv_e = 1.0 / (sc["evals"] + lam)
                A_hat = (KV_U * inv_e.unsqueeze(0)) @ UtA
                mse = float((A_val64 - A_hat).pow(2).mean().item())
                if mse < best_mse:
                    best_mse = mse
                    best_sig = sc["sig"]
                    best_alpha = sc["evecs"] @ (inv_e.unsqueeze(1) * UtA)
                    best_cfg = {"sigma_mult": sm, "sigma": round(sc["sig"], 4), "lambda": lam}
                    best_rec = eval_recon_metrics(A_hat, A_val64)
        else:
            rhs = sc["K_nl"].T @ A_fit64  # (m, d_A)
            n_scale = float(A_fit64.shape[0]) / float(cache["m_landmarks"])
            for lam in KRR_LAMBDAS:
                # Scale lambda by N/m so regularization strength is comparable to exact KRR
                lhs = sc["KtK"] + (lam * n_scale) * sc["K_mm_reg"]
                try:
                    L_chol = torch.linalg.cholesky(lhs)
                    alpha = torch.cholesky_solve(rhs, L_chol)
                except RuntimeError:
                    alpha = torch.linalg.lstsq(lhs, rhs).solution
                A_hat = sc["K_vl"] @ alpha
                mse = float((A_val64 - A_hat).pow(2).mean().item())
                if mse < best_mse:
                    best_mse = mse
                    best_sig = sc["sig"]
                    best_alpha = alpha
                    best_cfg = {"sigma_mult": sm, "sigma": round(sc["sig"], 4), "lambda": lam, "nystrom_m": cache["m_landmarks"]}
                    best_rec = eval_recon_metrics(A_hat, A_val64)

    return {"landmarks": cache["landmarks"], "sigma": best_sig, "alpha": best_alpha, "cfg": best_cfg}, best_rec


def apply_krr(krr_model: dict, X_target: torch.Tensor) -> torch.Tensor:
    X64 = X_target.to(dtype=torch.float64)
    D2 = torch.cdist(X64, krr_model["landmarks"], p=2).pow(2)
    K = torch.exp(-D2 / (2.0 * krr_model["sigma"] ** 2))
    return (K @ krr_model["alpha"]).to(dtype=torch.float32)


# ==================== Probes, Metrics & Paired Bootstrap ====================

def make_cv_folds(task: str, y_tr: np.ndarray, seed: int = 42):
    n = len(y_tr)
    if task == "truthfulqa":
        half = n // 2
        perm = np.random.default_rng(seed).permutation(np.arange(half))
        fqs = np.array_split(perm, 5)
        return [(np.concatenate([np.concatenate([fqs[j] for j in range(5) if j != k]), np.concatenate([fqs[j] for j in range(5) if j != k]) + half]), np.concatenate([fqs[k], fqs[k] + half])) for k in range(5)]
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros((n, 1)), y_tr))


def fit_mean_shift(X_tr: torch.Tensor, y_tr: np.ndarray) -> torch.Tensor:
    X64 = X_tr.to(device=DEVICE, dtype=torch.float64)
    y_t = torch.tensor(y_tr, device=DEVICE, dtype=torch.long)
    delta = X64[y_t == 1].mean(dim=0) - X64[y_t == 0].mean(dim=0)
    return (delta / delta.norm().clamp_min(1e-12)).to(dtype=torch.float32)


def fit_l2_lr_cstar(X_tr_c: torch.Tensor, y_tr: np.ndarray, task: str, seed: int = 42) -> tuple[torch.Tensor, str]:
    X_np = X_tr_c.cpu().numpy()
    folds = make_cv_folds(task, y_tr, seed=seed)
    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in folds:
            clf = LogisticRegression(C=c_val, solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X_np[tr_i], y_tr[tr_i])
            oof[va_i] = clf.decision_function(X_np[va_i])
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc + 1e-12:
            best_auc, best_ck, best_c = auc, ck, c_val
    clf = LogisticRegression(C=best_c, solver="liblinear", max_iter=2000, random_state=seed)
    clf.fit(X_np, y_tr)
    return torch.tensor(clf.coef_[0], device=DEVICE, dtype=torch.float32), best_ck


def fit_l2_lr_fixed(X_tr_c: torch.Tensor, y_tr: np.ndarray, C: float = 1.0, seed: int = 42) -> torch.Tensor:
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=seed)
    clf.fit(X_tr_c.cpu().numpy(), y_tr)
    return torch.tensor(clf.coef_[0], device=DEVICE, dtype=torch.float32)


def tpr_at_1pct(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    thr = float(np.quantile(neg, 0.99, method="higher"))
    return float(np.mean(pos > thr))


def boot_auroc_vec(scores: np.ndarray, pos_draws: np.ndarray, neg_draws: np.ndarray) -> np.ndarray:
    sc = np.asarray(scores, dtype=np.float64)
    pos_s, neg_s = sc[pos_draws], sc[neg_draws]
    n_pos, n_neg = pos_s.shape[1], neg_s.shape[1]
    all_s = np.concatenate([pos_s, neg_s], axis=1)
    ranks = rankdata(all_s, axis=1)
    return (ranks[:, :n_pos].sum(axis=1) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def paired_boot_diff_vs_procrustes(y: np.ndarray, scores_map: dict[str, np.ndarray], scores_proc: dict[str, np.ndarray], pos_draws: np.ndarray, neg_draws: np.ndarray) -> dict:
    pks = list(scores_proc.keys())
    pt_map = [float(roc_auc_score(y, scores_map[pk])) for pk in pks]
    pt_proc = [float(roc_auc_score(y, scores_proc[pk])) for pk in pks]
    med_delta_pt = float(np.median(pt_map) - np.median(pt_proc))
    pair_deltas_pt = [a - b for a, b in zip(pt_map, pt_proc)]

    b_map = np.stack([boot_auroc_vec(scores_map[pk], pos_draws, neg_draws) for pk in pks], axis=0)
    b_proc = np.stack([boot_auroc_vec(scores_proc[pk], pos_draws, neg_draws) for pk in pks], axis=0)
    # Paired bootstrap distribution of (median AUROC of map - median AUROC of Procrustes)
    med_diff_dist = np.median(b_map, axis=0) - np.median(b_proc, axis=0)
    # Also median of pairwise differences
    pair_med_dist = np.median(b_map - b_proc, axis=0)
    lo, hi = float(np.percentile(med_diff_dist, 2.5)), float(np.percentile(med_diff_dist, 97.5))
    return {
        "median_auroc_diff": round(med_delta_pt, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "ci95_excludes_zero_pos": bool(lo > 0.0),
        "pairwise_median_diff": round(float(np.median(pair_deltas_pt)), 4),
        "pairwise_ci95": [round(float(np.percentile(pair_med_dist, 2.5)), 4), round(float(np.percentile(pair_med_dist, 97.5)), 4)],
        "n_pairs_pos": int(sum(1 for d in pair_deltas_pt if d > 0.0)),
    }


def benchmark_cpu_latency_and_params(d_in: int = 4096, d_out: int = 4096) -> dict:
    """Measure parameter counts and single-prompt CPU inference latency (OMP=4, torch threads=4) in ms."""
    torch.set_num_threads(4)
    x = torch.randn(1, d_in, dtype=torch.float32)
    w_probe = torch.randn(d_out, dtype=torch.float32)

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

    R = torch.randn(d_out, d_in, dtype=torch.float32)
    w_folded = R.T @ w_probe
    mlp = ResidualMLP(d_in, d_out, width=MLP_WIDTH, R_init=None).eval()
    res_mlp = ResidualMLP(d_in, d_out, width=MLP_WIDTH, R_init=R).eval()
    L600 = torch.randn(600, d_in, dtype=torch.float32)
    A600 = torch.randn(600, d_out, dtype=torch.float32)
    L2000 = torch.randn(2000, d_in, dtype=torch.float32)
    A2000 = torch.randn(2000, d_out, dtype=torch.float32)
    inv_2s2 = 1.0 / 100.0

    def _krr_fn(L, A):
        d2 = (x - L).pow(2).sum(dim=-1, keepdim=True).T
        k = torch.exp(-d2 * inv_2s2)
        return (k @ A) @ w_probe

    n_lin = d_in * d_out
    n_mlp = sum(p.numel() for p in mlp.parameters())
    n_res = n_lin + sum(p.numel() for p in res_mlp.parameters())
    return {
        "benchmark_dims": f"{d_in} -> {d_out} (CPU 4 threads, bs=1)",
        "procrustes_folded_probe": {"params_runtime": d_in, "params_map_offline": n_lin, **_bench(lambda: x @ w_folded)},
        "procrustes_unfolded_map": {"params": n_lin, **_bench(lambda: (x @ R.T) @ w_probe)},
        "ridge_folded_probe": {"params_runtime": d_in, "params_map_offline": n_lin, **_bench(lambda: x @ w_folded)},
        "ridge_unfolded_map": {"params": n_lin, **_bench(lambda: (x @ R.T) @ w_probe)},
        "mlp_scratch": {"params": n_mlp, **_bench(lambda: mlp(x) @ w_probe)},
        "procrustes_res_mlp": {"params": n_res, **_bench(lambda: res_mlp(x) @ w_probe)},
        "krr_rbf_N600": {"params": 600 * (d_in + d_out), **_bench(lambda: _krr_fn(L600, A600), n_warm=50, n_it=200)},
        "krr_rbf_nystrom_m2000": {"params": 2000 * (d_in + d_out), **_bench(lambda: _krr_fn(L2000, A2000), n_warm=30, n_it=150)},
    }


def make_summary_figure(summary: dict, out_png: Path):
    """Plot Transfer AUROC (mean_shift, 5-task average & per-task) and Val Anchor R^2 vs N for every map."""
    maps_order = ["procrustes", "ridge", "procrustes_res_mlp", "mlp_scratch", "krr_rbf"]
    map_labels = {
        "procrustes": "Orthogonal Procrustes",
        "ridge": "Ridge Regression",
        "procrustes_res_mlp": "Procrustes + Residual MLP",
        "mlp_scratch": "MLP from Scratch",
        "krr_rbf": "Kernel Ridge (RBF)",
    }
    colors = {
        "procrustes": "#1f77b4",
        "ridge": "#2ca02c",
        "procrustes_res_mlp": "#d62728",
        "mlp_scratch": "#ff7f0e",
        "krr_rbf": "#9467bd",
    }
    markers = {"procrustes": "o", "ridge": "s", "procrustes_res_mlp": "^", "mlp_scratch": "D", "krr_rbf": "v"}

    Ns = [int(n) for n in summary["n_grid"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    # Panel A: Mean over 5 tasks of 30-pair median transfer AUROC (mean_shift) vs N
    ax = axes[0]
    for m in maps_order:
        ys = []
        for n in Ns:
            nk = str(n)
            if m in summary["by_N"][nk]["maps"]:
                vals = [summary["by_N"][nk]["maps"][m]["mean_shift"][t]["auroc"] for t in TASKS]
                ys.append(float(np.mean(vals)))
            else:
                ys.append(np.nan)
        ax.plot(Ns, ys, marker=markers[m], color=colors[m], linewidth=2.0, markersize=6, label=map_labels[m])
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([f"{n:,}" for n in Ns])
    ax.set_xlabel("Number of Unlabeled Anchors N")
    ax.set_ylabel("5-Task Mean of 30-Pair Median Transfer AUROC (mean_shift)")
    ax.set_title("A. Probe Transfer AUROC vs. Anchor Count N")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

    # Panel B: Held-out 1,000-anchor reconstruction R^2 (30-pair median) vs N
    ax2 = axes[1]
    for m in maps_order:
        ys = []
        for n in Ns:
            nk = str(n)
            if m in summary["by_N"][nk]["maps"]:
                ys.append(summary["by_N"][nk]["maps"][m]["reconstruction"]["val_r2_median"])
            else:
                ys.append(np.nan)
        ax2.plot(Ns, ys, marker=markers[m], color=colors[m], linewidth=2.0, markersize=6, label=map_labels[m])
    ax2.set_xscale("log")
    ax2.set_xticks(Ns)
    ax2.set_xticklabels([f"{n:,}" for n in Ns])
    ax2.set_xlabel("Number of Unlabeled Anchors N")
    ax2.set_ylabel("Held-Out 1,000-Anchor Reconstruction R² (30-Pair Median)")
    ax2.set_title("B. Held-Out Anchor Reconstruction R² vs. N")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval_v6] Saved figure: {out_png} ({out_png.stat().st_size / 1e3:.1f} KB)", flush=True)


# ==================== Main Orchestrator ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default=os.environ.get("WORK_DIR", "/workspace/platos_v6"))
    args = parser.parse_args()

    t0_all = time.time()
    wdir = Path(args.work_dir)
    act_dir = wdir / "activations"
    ext_dir = wdir / "activations_v6"
    ref_dir = wdir / "refs"

    print(f"[eval_v6] Starting Nonlinear vs. Linear Map Ablation on {DEVICE} (threads=4)", flush=True)

    # 1. Load existing splits & new extras splits
    with gzip.open(act_dir / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        sp_old = json.load(gz)
    with gzip.open(ext_dir / "splits_v6_extras.json.gz", "rt", encoding="utf-8") as gz:
        sp_ext = json.load(gz)

    perm42 = sp_ext["existing_1200_perm42"]

    # Load depth 0.6 activations for all 6 models (existing + extras)
    H_old = {}
    H_ext = {}
    sl_old, sl_ext = None, None
    dims = {}
    for mk in MODEL_KEYS:
        z1 = np.load(act_dir / f"states_{mk}_fp16.npz")
        m1 = json.loads(str(z1["meta_json"]))
        if sl_old is None:
            sl_old = m1["slices"]
        else:
            assert m1["slices"] == sl_old
        H_old[mk] = torch.tensor(z1["H"][1].astype(np.float32), device=DEVICE, dtype=torch.float32)  # depth 0.6 = index 1
        dims[mk] = int(m1["hidden_size"])
        z1.close()

        z2 = np.load(ext_dir / f"extras_v6_{mk}_fp16.npz")
        m2 = json.loads(str(z2["meta_json"]))
        if sl_ext is None:
            sl_ext = m2["slices"]
        else:
            assert m2["slices"] == sl_ext
        H_ext[mk] = torch.tensor(z2["H"].astype(np.float32), device=DEVICE, dtype=torch.float32)
        assert H_ext[mk].shape[1] == dims[mk]
        z2.close()
        print(f"[eval_v6] Loaded {mk}: old={tuple(H_old[mk].shape)} ext={tuple(H_ext[mk].shape)}", flush=True)

    def get_task_tr(mk: str, t: str) -> torch.Tensor:
        if t == "deepset":
            a, b = sl_ext["xtram1_train"]
            return H_ext[mk][a:b]
        a, b = sl_old[f"{t}_train"]
        return H_old[mk][a:b]

    def get_task_te(mk: str, t: str) -> torch.Tensor:
        if t == "deepset":
            a, b = sl_ext["deepset_test"]
            return H_ext[mk][a:b]
        a, b = sl_old[f"{t}_test"]
        return H_old[mk][a:b]

    y_tr = {t: np.array(sp_old["tasks"][t]["train_labels"], dtype=np.int32) for t in MECH_TASKS}
    y_te = {t: np.array(sp_old["tasks"][t]["test_labels"], dtype=np.int32) for t in MECH_TASKS}
    y_tr["deepset"] = np.array(sp_ext["xtram1_train_labels"], dtype=np.int32)
    y_te["deepset"] = np.array(sp_ext["deepset_test_labels"], dtype=np.int32)

    # Assemble nested 20,000 fit anchors & 1,000 fixed val anchors per model
    # Exact nesting: [0:600] = seed=42 existing 600, [600:1200] = rest of existing 1200, [1200:20000] = 18,800 new
    anc_1200_raw = {}
    anc_20k = {}
    val_1k = {}
    a0_old, a1_old = sl_old["anc_squad_1200"]
    e0_anc, e1_anc = sl_ext["anc_extra_18800"]
    v0_anc, v1_anc = sl_ext["val_1000"]
    perm42_t = torch.tensor(perm42, device=DEVICE, dtype=torch.long)

    for mk in MODEL_KEYS:
        a1200 = H_old[mk][a0_old:a1_old]
        anc_1200_raw[mk] = a1200
        anc_20k[mk] = torch.cat([a1200[perm42_t], H_ext[mk][e0_anc:e1_anc]], dim=0)
        val_1k[mk] = H_ext[mk][v0_anc:v1_anc]
        assert anc_20k[mk].shape[0] == 20000 and val_1k[mk].shape[0] == 1000

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]  # 30 directed pairs (source A -> target B)
    orig_pairs = [(a, b) for a in ORIG_MODELS for b in ORIG_MODELS if a != b]

    # =========================================================================
    # 2. MANDATORY PARITY CHECKS BEFORE ANYTHING ELSE
    # =========================================================================
    print("\n[parity_v6] === Running Mandatory SVD-Equivalence & N=600 Procrustes Parity Checks ===", flush=True)

    # 2a. SVD equivalence check at N = 600 (float64) across all 30 directed pairs
    max_svd_diff = 0.0
    for a, b in pairs:
        A600 = anc_20k[a][:600].to(dtype=torch.float64)
        B600 = anc_20k[b][:600].to(dtype=torch.float64)
        A0 = A600 - A600.mean(dim=0, keepdim=True)
        B0 = B600 - B600.mean(dim=0, keepdim=True)
        R_qr = fit_procrustes_qr_t2s_f64(B0, A0)
        R_cov = fit_procrustes_cov_t2s_f64(B0, A0)
        diff = float((R_qr - R_cov).abs().max().item())
        max_svd_diff = max(max_svd_diff, diff)
        assert diff < 1e-6, f"SVD equivalence FAILED on {a}->{b}: max |dR| = {diff:.3e} >= 1e-6"
    print(f"[parity_v6] SVD Equivalence PASSED across all 30 pairs at N=600: max |Delta R| = {max_svd_diff:.3e} (< 1e-6)", flush=True)

    # 2b. N = 600 Procrustes parity against v5 (summary_four_family.json All-30 mean_shift) within <= 1e-4
    ref_v5 = json.loads((ref_dir / "summary_four_family.json").read_text(encoding="utf-8"))
    ref_rig = json.loads((ref_dir / "summary_rigor_hardening.json").read_text(encoding="utf-8"))

    # Precompute shift-invariant mean_shift probes for all models & tasks
    w_ms_src = {(mk, t): fit_mean_shift(get_task_tr(mk, t), y_tr[t]) for mk in MODEL_KEYS for t in TASKS}

    # Verify exact 3-seed N=600 Procrustes (using target -> source scoring formula!) vs v5 All-30
    parity_v5_rows = {}
    max_v5_diff = 0.0
    orig12_ds_ms_meds = []
    orig12_ds_lr_meds = []
    for s in SEEDS_PARITY:
        idx600 = torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long)
        mu_s, rms_s, A0_s = {}, {}, {}
        for mk in MODEL_KEYS:
            anc = anc_1200_raw[mk][idx600]
            mu = anc.mean(dim=0, keepdim=True)
            c = anc - mu
            rms = math.sqrt(max(float(c.pow(2).mean().item()), 1e-12))
            mu_s[mk], rms_s[mk], A0_s[mk] = mu, rms, c / rms

        # Also fit xtram1 l2_lr(C=1.0) on Original 4 models for rigor deepset comparison
        w_ds_lr1 = {mk: fit_l2_lr_fixed(get_task_tr(mk, "deepset") - mu_s[mk], y_tr["deepset"], C=1.0, seed=s) for mk in ORIG_MODELS}

        aucs_by_t = {t: [] for t in MECH_TASKS}
        ds_ms_12, ds_lr_12 = [], []
        for a, b in pairs:
            R_t2s = fit_procrustes_qr_t2s_f64(A0_s[b], A0_s[a]).to(dtype=torch.float32)
            for t in MECH_TASKS:
                H_te_norm = (get_task_te(b, t) - mu_s[b]) / rms_s[b]
                sc = ((H_te_norm @ R_t2s.T) @ w_ms_src[(a, t)]).cpu().numpy()
                aucs_by_t[t].append(float(roc_auc_score(y_te[t], sc)))
            if (a, b) in orig_pairs:
                H_te_norm = (get_task_te(b, "deepset") - mu_s[b]) / rms_s[b]
                mapped = H_te_norm @ R_t2s.T
                ds_ms_12.append(float(roc_auc_score(y_te["deepset"], (mapped @ w_ms_src[(a, "deepset")]).cpu().numpy())))
                ds_lr_12.append(float(roc_auc_score(y_te["deepset"], (mapped @ w_ds_lr1[a]).cpu().numpy())))
        for t in MECH_TASKS:
            parity_v5_rows.setdefault(t, []).append(float(np.median(aucs_by_t[t])))
        orig12_ds_ms_meds.append(float(np.median(ds_ms_12)))
        orig12_ds_lr_meds.append(float(np.median(ds_lr_12)))

    v5_parity_detail = {}
    for t in MECH_TASKS:
        got = round(float(np.mean(parity_v5_rows[t])), 4)
        exp = float(ref_v5["by_depth"]["0.6"]["part_a_slices"]["all_30"]["cov_sweep"][t]["by_gamma"]["1.0"]["transfer_auroc"])
        diff = abs(got - exp)
        max_v5_diff = max(max_v5_diff, diff)
        v5_parity_detail[t] = {"got_v6": got, "expected_v5": exp, "abs_diff": round(diff, 6), "pass": bool(diff <= 1e-4 + 1e-12)}
        assert diff <= 1e-4 + 1e-12, f"v5 N=600 Procrustes parity FAILED on {t}: got={got}, exp={exp}, diff={diff:.6f}"
    print(f"[parity_v6] v5 N=600 Procrustes Parity PASSED on 4/4 tasks (max diff = {max_v5_diff:.6f} <= 1e-4)", flush=True)

    # 2c. Rigor-pass deepset comparison on Original-12 (reported either way; 1e-3 reference note)
    rig_ds_lr = float(ref_rig["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op"]["median_3seed_mean"])
    rig_ds_ms = float(ref_rig["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op_mean_shift_diag"]["median_3seed_mean"])
    got_ds_lr = round(float(np.mean(orig12_ds_lr_meds)), 4)
    got_ds_ms = round(float(np.mean(orig12_ds_ms_meds)), 4)
    deepset_rigor_cmp = {
        "l2_lr_C1_got": got_ds_lr,
        "l2_lr_C1_rigor": rig_ds_lr,
        "l2_lr_C1_diff": round(abs(got_ds_lr - rig_ds_lr), 4),
        "l2_lr_C1_within_1e3": bool(abs(got_ds_lr - rig_ds_lr) <= 1e-3 + 1e-12),
        "mean_shift_got": got_ds_ms,
        "mean_shift_rigor": rig_ds_ms,
        "mean_shift_diff": round(abs(got_ds_ms - rig_ds_ms), 4),
        "mean_shift_within_1e3": bool(abs(got_ds_ms - rig_ds_ms) <= 1e-3 + 1e-12),
        "note": "deepset is exempt from the strict 1e-4 gate (different xTRam1 train shuffle & code version vs rigor pass); reported transparently.",
    }
    print(f"[parity_v6] Original-12 deepset vs rigor pass: l2_lr={got_ds_lr} (rigor {rig_ds_lr}), mean_shift={got_ds_ms} (rigor {rig_ds_ms})", flush=True)

    parity_summary = {
        "svd_equivalence_N600_f64": {"max_abs_delta_R": float(f"{max_svd_diff:.3e}"), "tolerance": 1e-6, "pass": True},
        "v5_N600_procrustes_mean_shift_all30": {"max_abs_diff": round(max_v5_diff, 6), "tolerance": 1e-4, "pass": True, "per_task": v5_parity_detail},
        "deepset_orig12_vs_rigor": deepset_rigor_cmp,
    }

    # =========================================================================
    # 3. NATIVE TARGET BASELINES & SOURCE PROBES (mean_shift primary, l2_lr(C*) secondary)
    # =========================================================================
    native_ms = {t: {} for t in TASKS}
    native_lr = {t: {} for t in TASKS}
    w_lr_src = {}
    for mk in MODEL_KEYS:
        mu600 = anc_20k[mk][:600].mean(dim=0, keepdim=True)
        for t in TASKS:
            H_tr = get_task_tr(mk, t)
            H_te = get_task_te(mk, t)
            mu_tr = H_tr.mean(dim=0, keepdim=True)
            # Native mean_shift
            sc_ms = ((H_te - mu_tr) @ w_ms_src[(mk, t)]).cpu().numpy()
            native_ms[t][mk] = {"auroc": round(float(roc_auc_score(y_te[t], sc_ms)), 4), "tpr_1pct": round(tpr_at_1pct(sc_ms, y_te[t]), 4)}
            # Native l2_lr(C*)
            w_nat_lr, ck_nat = fit_l2_lr_cstar(H_tr - mu_tr, y_tr[t], t, seed=42)
            sc_lr = ((H_te - mu_tr) @ w_nat_lr).cpu().numpy()
            native_lr[t][mk] = {"auroc": round(float(roc_auc_score(y_te[t], sc_lr)), 4), "tpr_1pct": round(tpr_at_1pct(sc_lr, y_te[t]), 4), "C_star": ck_nat}
            # Source l2_lr(C*) (centered by source N=600 anchor mean, fixed across N so maps are isolated cleanly!)
            w_src_lr, ck_src = fit_l2_lr_cstar(H_tr - mu600, y_tr[t], t, seed=42)
            w_lr_src[(mk, t)] = w_src_lr

    native_summary = {
        t: {
            "mean_shift_median6": round(float(np.median([native_ms[t][mk]["auroc"] for mk in MODEL_KEYS])), 4),
            "l2_lr_cstar_median6": round(float(np.median([native_lr[t][mk]["auroc"] for mk in MODEL_KEYS])), 4),
            "per_model_mean_shift": native_ms[t],
            "per_model_l2_lr_cstar": native_lr[t],
        }
        for t in TASKS
    }

    # Pre-draw shared stratified bootstrap indices per task (1,000 resamples, seed=42)
    boot_draws = {}
    for t in TASKS:
        rng = np.random.default_rng(42)
        p_idx, n_idx = np.where(y_te[t] == 1)[0], np.where(y_te[t] == 0)[0]
        boot_draws[t] = (
            p_idx[rng.integers(0, len(p_idx), size=(N_BOOT, len(p_idx)))],
            n_idx[rng.integers(0, len(n_idx), size=(N_BOOT, len(n_idx)))],
        )

    # =========================================================================
    # 4. MAIN ABLATION LOOP OVER NESTED ANCHOR SIZES N ∈ {600, 2000, 5000, 20000}
    # =========================================================================
    ALL_MAPS = ["procrustes", "ridge", "mlp_scratch", "procrustes_res_mlp", "krr_rbf"]
    NONLINEAR_MAPS = ["mlp_scratch", "procrustes_res_mlp", "krr_rbf"]

    by_N = {}
    for n_anc in N_GRID:
        t_n0 = time.time()
        print(f"\n[eval_v6] ==================== Anchor Size N = {n_anc:,} ====================", flush=True)

        # Normalize each model's fit anchors, val anchors, and task test sets using ONLY fit-set (mu, rms)
        mu_n, rms_n, B_fit_n, B_val_n, X_te_n = {}, {}, {}, {}, {}
        svd_b_cache = {}
        krr_b_cache = {}
        for mk in MODEL_KEYS:
            raw_fit = anc_20k[mk][:n_anc]
            mu = raw_fit.mean(dim=0, keepdim=True)
            c = raw_fit - mu
            rms = math.sqrt(max(float(c.pow(2).mean().item()), 1e-12))
            mu_n[mk], rms_n[mk] = mu, rms
            B_fit_n[mk] = (c / rms).to(dtype=torch.float64)
            B_val_n[mk] = ((val_1k[mk] - mu) / rms).to(dtype=torch.float64)
            X_te_n[mk] = {t: ((get_task_te(mk, t) - mu) / rms).to(dtype=torch.float32) for t in TASKS}

            # Precompute thin SVD of B_fit for exact Ridge (once per target model B!)
            U_b, S_b, Vt_b = torch.linalg.svd(B_fit_n[mk], full_matrices=False)
            svd_b_cache[mk] = (U_b, S_b, Vt_b)
            # Precompute KRR distances/eigendecomp for target B
            krr_b_cache[mk] = prepare_krr_target_cache(B_fit_n[mk], B_val_n[mk], m_land=2000)

        print(f"[eval_v6] N={n_anc:,} precomputed 6 target SVDs & KRR caches in {time.time() - t_n0:.1f}s", flush=True)

        # Store per-map scores & reconstruction stats across all 30 pairs
        scores_ms = {m: {t: {} for t in TASKS} for m in ALL_MAPS}
        scores_lr = {m: {t: {} for t in TASKS} for m in ALL_MAPS}
        recon_stats = {m: [] for m in ALL_MAPS}
        hparams_log = {m: [] for m in ALL_MAPS}

        for idx_p, (a, b) in enumerate(pairs):
            pk = f"{a}->{b}"
            A_fit, A_val = B_fit_n[a], B_val_n[a]
            B_fit, B_val = B_fit_n[b], B_val_n[b]

            # 1. Orthogonal Procrustes (fp64)
            R_t2s_64 = fit_procrustes_t2s_f64(B_fit, A_fit)
            R_t2s_32 = R_t2s_64.to(dtype=torch.float32)
            recon_stats["procrustes"].append(eval_recon_metrics(B_val @ R_t2s_64.T, A_val))

            # 2. Ridge Regression (lambda selected on val_1000)
            U_b, S_b, Vt_b = svd_b_cache[b]
            W_ridge_64, best_lam, rec_ridge = fit_ridge_from_svd(U_b, S_b, Vt_b, A_fit, B_val, A_val)
            W_ridge_32 = W_ridge_64.to(dtype=torch.float32)
            recon_stats["ridge"].append(rec_ridge)
            hparams_log["ridge"].append(best_lam)

            # 3. MLP from scratch
            mlp_s, cfg_s, rec_s = train_mlp_map(B_fit, A_fit, B_val, A_val, R_init=None, n_anchors=n_anc, seed=42)
            recon_stats["mlp_scratch"].append(rec_s)
            hparams_log["mlp_scratch"].append(cfg_s)

            # 4. Procrustes + Residual MLP (PRIMARY nonlinear candidate)
            mlp_r, cfg_r, rec_r = train_mlp_map(B_fit, A_fit, B_val, A_val, R_init=R_t2s_32, n_anchors=n_anc, seed=42)
            recon_stats["procrustes_res_mlp"].append(rec_r)
            hparams_log["procrustes_res_mlp"].append(cfg_r)

            # 5. Kernel Ridge (RBF, exact or Nystrom m=2000)
            krr_m, rec_krr = fit_krr_from_cache(krr_b_cache[b], A_fit, A_val)
            recon_stats["krr_rbf"].append(rec_krr)
            hparams_log["krr_rbf"].append(krr_m["cfg"])

            # Score all 5 tasks with exact same scoring: w_source · map(h_target_norm)
            with torch.inference_mode():
                for t in TASKS:
                    Xt = X_te_n[b][t]
                    wa_ms = w_ms_src[(a, t)]
                    wa_lr = w_lr_src[(a, t)]

                    mapped_by_map = {
                        "procrustes": Xt @ R_t2s_32.T,
                        "ridge": Xt @ W_ridge_32.T,
                        "mlp_scratch": mlp_s(Xt),
                        "procrustes_res_mlp": mlp_r(Xt),
                        "krr_rbf": apply_krr(krr_m, Xt),
                    }
                    for m_name, M_out in mapped_by_map.items():
                        scores_ms[m_name][t][pk] = (M_out @ wa_ms).cpu().numpy()
                        scores_lr[m_name][t][pk] = (M_out @ wa_lr).cpu().numpy()

            del mlp_s, mlp_r, krr_m
            if (idx_p + 1) % 10 == 0:
                print(f"[eval_v6] N={n_anc:,}: {idx_p + 1}/30 pairs done ({time.time() - t_n0:.1f}s)", flush=True)

        # Aggregate per-map metrics & paired bootstrap vs Procrustes
        maps_agg = {}
        for m_name in ALL_MAPS:
            rec_l = recon_stats[m_name]
            rec_agg = {
                "val_r2_median": round(float(np.median([x["val_r2"] for x in rec_l])), 4),
                "val_r2_iqr": [round(float(np.percentile([x["val_r2"] for x in rec_l], 25)), 4), round(float(np.percentile([x["val_r2"] for x in rec_l], 75)), 4)],
                "val_mean_cos_median": round(float(np.median([x["val_mean_cos"] for x in rec_l])), 4),
                "val_mse_median": round(float(np.median([x["val_mse"] for x in rec_l])), 6),
            }
            ms_agg, lr_agg = {}, {}
            for t in TASKS:
                p_d, n_d = boot_draws[t]
                for probe_key, sc_dict, nat_dict, out_dict in [
                    ("mean_shift", scores_ms, native_ms, ms_agg),
                    ("l2_lr_cstar", scores_lr, native_lr, lr_agg),
                ]:
                    aucs, t1s, rets = [], [], []
                    for a, b in pairs:
                        pk = f"{a}->{b}"
                        sc = sc_dict[m_name][t][pk]
                        auc = float(roc_auc_score(y_te[t], sc))
                        aucs.append(auc)
                        t1s.append(tpr_at_1pct(sc, y_te[t]))
                        rets.append(100.0 * (auc - 0.5) / max(nat_dict[t][b]["auroc"] - 0.5, 0.01))
                    rec_t = {
                        "auroc": round(float(np.median(aucs)), 4),
                        "auroc_iqr": [round(float(np.percentile(aucs, 25)), 4), round(float(np.percentile(aucs, 75)), 4)],
                        "retention_vs_native_pct": round(float(np.median(rets)), 2),
                        "tpr_1pct": round(float(np.median(t1s)), 4),
                    }
                    if m_name != "procrustes":
                        rec_t["vs_procrustes"] = paired_boot_diff_vs_procrustes(y_te[t], sc_dict[m_name][t], sc_dict["procrustes"][t], p_d, n_d)
                    out_dict[t] = rec_t

            maps_agg[m_name] = {
                "reconstruction": rec_agg,
                "mean_shift": ms_agg,
                "l2_lr_cstar": lr_agg,
            }

        by_N[str(n_anc)] = {"N": n_anc, "elapsed_seconds": round(time.time() - t_n0, 1), "maps": maps_agg}
        print(f"[eval_v6] Summary at N = {n_anc:,} ({by_N[str(n_anc)]['elapsed_seconds']}s):", flush=True)
        for m_name in ALL_MAPS:
            ma = maps_agg[m_name]
            t_str = " ".join(f"{t[:4]}={ma['mean_shift'][t]['auroc']:.4f}" for t in TASKS)
            print(f"  {m_name:20s} | valR2={ma['reconstruction']['val_r2_median']:.4f} cos={ma['reconstruction']['val_mean_cos_median']:.4f} | {t_str}", flush=True)

        del svd_b_cache, krr_b_cache, B_fit_n, B_val_n, X_te_n, scores_ms, scores_lr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =========================================================================
    # 5. STRICT PRE-REGISTERED VERDICT EVALUATION (mean_shift PRIMARY; l2_lr(C*) SECONDARY)
    # =========================================================================
    def eval_rule_for_probe(probe_key: str) -> dict:
        checks = []
        any_helps = False
        winning_combo = None
        for n_anc in N_GRID:
            nk = str(n_anc)
            for m_name in NONLINEAR_MAPS:
                md = by_N[nk]["maps"][m_name][probe_key]
                n_beat_001_ci = 0
                worst_loss = 0.0
                per_t = {}
                for t in TASKS:
                    vp = md[t]["vs_procrustes"]
                    d_pt = vp["median_auroc_diff"]
                    ci_pos = vp["ci95_excludes_zero_pos"]
                    beats = bool(d_pt >= 0.01 and ci_pos)
                    if beats:
                        n_beat_001_ci += 1
                    worst_loss = min(worst_loss, d_pt)
                    per_t[t] = {"diff": d_pt, "ci95": vp["ci95"], "beats_001_and_ci_gt_0": beats}
                no_loss = bool(worst_loss >= -0.005)
                passes = bool(n_beat_001_ci >= 3 and no_loss)
                rec = {
                    "N": n_anc,
                    "map": m_name,
                    "n_tasks_beat_001_ci": n_beat_001_ci,
                    "worst_task_diff": round(worst_loss, 4),
                    "no_task_loses_gt_0005": no_loss,
                    "passes_helps_rule": passes,
                    "per_task": per_t,
                }
                checks.append(rec)
                if passes and not any_helps:
                    any_helps = True
                    winning_combo = {"N": n_anc, "map": m_name}
        return {
            "verdict": "A NONLINEAR MAP HELPS" if any_helps else "LINEAR SUFFICIENT",
            "winning_combo": winning_combo,
            "all_N_map_checks": checks,
        }

    primary_verdict = eval_rule_for_probe("mean_shift")
    secondary_verdict = eval_rule_for_probe("l2_lr_cstar")

    # Select neutral interpretation sentence per Section 4 guide
    max_nl_r2 = max(by_N[str(n)]["maps"][m]["reconstruction"]["val_r2_median"] for n in N_GRID for m in NONLINEAR_MAPS)
    max_pr_r2 = max(by_N[str(n)]["maps"]["procrustes"]["reconstruction"]["val_r2_median"] for n in N_GRID)
    if primary_verdict["verdict"] == "A NONLINEAR MAP HELPS":
        interp = "Neural maps help once enough unlabeled anchors are available."
    elif max_nl_r2 > max_pr_r2 + 0.02:
        interp = "Nonlinear maps did not improve probe transfer, even with 33× more anchors; a nonlinear map fits held-out anchors better but transfers no better, indicating that map accuracy is not the bottleneck for probe transfer."
    else:
        interp = "Nonlinear maps did not improve probe transfer, even with 33× more anchors."

    print("\n[eval_v6] === PRE-REGISTERED VERDICT ===")
    print(f"  PRIMARY (mean_shift):  {primary_verdict['verdict']} (winner={primary_verdict['winning_combo']})")
    print(f"  SECONDARY (l2_lr C*):  {secondary_verdict['verdict']} (winner={secondary_verdict['winning_combo']})")
    print(f"  INTERPRETATION:        {interp}", flush=True)

    # 6. CPU Latency & Parameter Count Benchmark
    print("\n[eval_v6] Benchmarking parameter counts and CPU inference latency (4 threads, bs=1)...", flush=True)
    lat_bench = benchmark_cpu_latency_and_params(4096, 4096)

    summary = {
        "experiment": "platos_key_v6_nonlinear_vs_linear_maps",
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "n_grid": N_GRID,
        "tasks": TASKS,
        "models": MODEL_KEYS,
        "n_directed_pairs": len(pairs),
        "parity_checks": parity_summary,
        "native_baselines": native_summary,
        "by_N": by_N,
        "verdict_primary_mean_shift": primary_verdict,
        "verdict_secondary_l2_lr_cstar": secondary_verdict,
        "interpretation": interp,
        "cpu_latency_and_params": lat_bench,
        "timing": {"eval_nonlinear_maps_seconds": round(time.time() - t0_all, 2)},
    }

    out_json = wdir / "summary_nonlinear_map.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_summary_figure(summary, wdir / "platos_nonlinear_map_curves.png")
    print(f"\n[eval_v6] COMPLETE in {summary['timing']['eval_nonlinear_maps_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
