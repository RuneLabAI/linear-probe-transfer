#!/usr/bin/env python3
r"""
Paper 2 Revision Pass (v7, CPU-only verification checks A1-A5).

Pre-registers decision rules for A2 and A4 into
results/summary_v7_revision.json
BEFORE running the checks, then executes:
  A1. Scaled Procrustes across N in {600, 2000, 5000, 20000} (All 30 pairs, depth 0.6)
  A2. Held-out in-domain calibration on Paul/XSTest (100 random 50/50 safe splits)
  A3. Sycophancy decomposition audit (documents missing archived activations + label rates)
  A4. Few-label native vs. best transfer & partial-access prior-regularized probe
      (k in {4, 8, 16, 32, 64}, 20 random draws/target/task/k, 4 mechanism tasks, 6 targets)
  A5. Non-independence sensitivity (6 leave-one-model-out + 4 leave-one-family-out runs)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "16"

import datetime
import gzip
import json
import math
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(16)

REPO_DIR = Path(__file__).resolve().parent.parent
RES_DIR = REPO_DIR / "results"
ACT_DIR = REPO_DIR / "activations"
EXT_DIR = REPO_DIR / "activations_v6"
OUT_JSON = RES_DIR / "summary_v7_revision.json"

ALL_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
MODEL_FAMILY = {
    "qwen3_4b": "qwen",
    "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma",
    "gemma4_12b": "gemma",
    "llama31_8b": "llama",
    "olmo3_7b": "olmo",
}
FAMILIES = ["qwen", "gemma", "llama", "olmo"]
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
ANCHOR_SEEDS = [42, 1337, 2026]
N_GRID = [600, 2000, 5000, 20000]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]
K_GRID = [4, 8, 16, 32, 64]

PRE_REGISTERED_RULES = {
    "A2_xstest_heldout_calibration": (
        "The in-domain benign calibration recommendation stays in the paper only if "
        "transferred mean_shift's median held-out false-alarm rate on XSTest safe prompts "
        "at a 5% target is <= 8%."
    ),
    "A4_partial_access_prior_probe": (
        "Transfer helps under partial access iff the prior-regularized probe (primary: "
        "prior-regularized L2-logistic regression with penalty strength lambda chosen strictly "
        "on the k target examples, anchored to the LOFO multi-source N=600 mean_shift direction) "
        "beats both the native-k (best of native mean_shift and native L2-LR) and transfer-only "
        "probes by >= 0.01 median AUROC at k <= 16 on at least 3 of 4 mechanism tasks."
    ),
}


# ==================== Linear Algebra & Probe Helpers ====================

def normalize_vec(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def mean_shift_vec(X: torch.Tensor, y: np.ndarray) -> torch.Tensor:
    X64 = X.to(dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    w = X64[yt == 1].mean(dim=0) - X64[yt == 0].mean(dim=0)
    return normalize_vec(w).to(dtype=torch.float32)


def fit_procrustes_t2s_f64(B0: torch.Tensor, A0: torch.Tensor) -> torch.Tensor:
    """Exact Target B -> Source A orthogonal Procrustes (d_A x d_B) in float64."""
    B0 = B0.to(dtype=torch.float64)
    A0 = A0.to(dtype=torch.float64)
    n, d_b = B0.shape
    d_a = A0.shape[1]
    if n < min(d_a, d_b):
        Qa, Ra = torch.linalg.qr(A0.T, mode="reduced")
        Qb, Rb = torch.linalg.qr(B0.T, mode="reduced")
        Us, S, Vts = torch.linalg.svd(Ra @ Rb.T, full_matrices=False)
        tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
        r = max(int((S > tol).sum().item()), 1)
        return (Qa @ Us[:, :r]) @ (Vts[:r, :] @ Qb.T)
    M = A0.T @ B0
    U, S, Vt = torch.linalg.svd(M, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    return U[:, :r] @ Vt[:r, :]


def eval_recon_metrics(A_hat: torch.Tensor, A_true: torch.Tensor) -> dict[str, float]:
    A_hat = A_hat.to(dtype=torch.float64)
    A_true = A_true.to(dtype=torch.float64)
    ss_res = float((A_true - A_hat).pow(2).sum().item())
    ss_tot = max(float((A_true - A_true.mean(dim=0, keepdim=True)).pow(2).sum().item()), 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    num = (A_hat * A_true).sum(dim=-1)
    den = (A_hat.norm(dim=-1) * A_true.norm(dim=-1)).clamp_min(1e-12)
    mean_cos = float((num / den).mean().item())
    mse = float((A_true - A_hat).pow(2).mean().item())
    return {"val_r2": r2, "val_mean_cos": mean_cos, "val_mse": mse}


def rel_rep_centered(H: torch.Tensor, Anchors: torch.Tensor) -> torch.Tensor:
    mu = Anchors.mean(dim=0, keepdim=True)
    return F.normalize(H - mu, dim=-1) @ F.normalize(Anchors - mu, dim=-1).T


def make_cv_folds(task: str, y_tr: np.ndarray, seed: int, qids: np.ndarray | None = None, n_splits: int = 5):
    n = len(y_tr)
    if task == "truthfulqa":
        if qids is None:
            half = n // 2
            qids = np.concatenate([np.arange(half), np.arange(half)])
        uniq_q = np.unique(qids)
        eff_splits = min(n_splits, len(uniq_q))
        perm = np.random.default_rng(seed).permutation(uniq_q)
        fqs = np.array_split(perm, eff_splits)
        folds = []
        for k in range(eff_splits):
            va_set = set(fqs[k].tolist())
            va_idx = np.array([i for i, q in enumerate(qids) if q in va_set], dtype=np.int64)
            tr_idx = np.array([i for i, q in enumerate(qids) if q not in va_set], dtype=np.int64)
            folds.append((tr_idx, va_idx))
        return folds
    n_min_class = int(min((y_tr == 0).sum(), (y_tr == 1).sum()))
    eff_splits = min(n_splits, max(2, n_min_class))
    return list(StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed).split(np.zeros((n, 1)), y_tr))


def fit_l2_lr_cstar_fast(
    X_c: torch.Tensor, y: np.ndarray, task: str, seed: int, qids: np.ndarray | None = None, n_splits: int = 5
) -> tuple[torch.Tensor, str]:
    n, d = X_c.shape
    folds = make_cv_folds(task, y, seed, qids=qids, n_splits=n_splits)
    if n < d:
        Q, _ = torch.linalg.qr(X_c.T, mode="reduced")
        X_red = (X_c @ Q).numpy()
    else:
        Q = None
        X_red = X_c.numpy()

    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in folds:
            clf = LogisticRegression(C=c_val, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X_red[tr_i], y[tr_i])
            oof[va_i] = clf.decision_function(X_red[va_i])
        auc = float(roc_auc_score(y, oof))
        if auc > best_auc + 1e-12:
            best_auc, best_ck, best_c = auc, ck, c_val

    clf_final = LogisticRegression(C=best_c, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
    clf_final.fit(X_red, y)
    u = torch.tensor(clf_final.coef_[0], dtype=torch.float32)
    w = (Q @ u) if Q is not None else u
    return w, best_ck


def fit_l2_lr_fixed_fast(X_c: torch.Tensor, y: np.ndarray, C: float, seed: int) -> torch.Tensor:
    n, d = X_c.shape
    if n < d:
        Q, _ = torch.linalg.qr(X_c.T, mode="reduced")
        X_red = (X_c @ Q).numpy()
    else:
        Q = None
        X_red = X_c.numpy()
    clf = LogisticRegression(C=C, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
    clf.fit(X_red, y)
    u = torch.tensor(clf.coef_[0], dtype=torch.float32)
    return (Q @ u) if Q is not None else u


def sample_k_target_indices(task: str, y: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    if task == "truthfulqa":
        half = len(y) // 2
        assert half == 150 and np.all(y[:half] == 1) and np.all(y[half:] == 0)
        n_q = k // 2
        chosen_q = np.sort(rng.choice(half, size=n_q, replace=False))
        idx = np.concatenate([chosen_q, chosen_q + half])
        qids = np.concatenate([chosen_q, chosen_q])
        return idx, qids
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = k // 2
    n_neg = k - n_pos
    p_sel = np.sort(rng.choice(pos, size=n_pos, replace=False))
    n_sel = np.sort(rng.choice(neg, size=n_neg, replace=False))
    return np.concatenate([p_sel, n_sel]), None


def solve_prior_logreg_reduced(Z: np.ndarray, y_pm1: np.ndarray, u0: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """
    Exact MAP logistic regression in reduced orthonormal basis Q:
      min_{u, b} mean_i log(1 + exp(-y_i (Z_i . u + b))) + 0.5 * lam * ||u - u0||_2^2
    """
    m = Z.shape[1]

    def loss_and_grad(params: np.ndarray):
        u = params[:m]
        b = params[m]
        logits = y_pm1 * (Z @ u + b)
        # Numerically stable log(1 + exp(-logits))
        loss_vec = np.logaddexp(0.0, -logits)
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(logits, -40.0, 40.0)))
        diff = u - u0
        loss = float(loss_vec.mean()) + 0.5 * lam * float(diff @ diff)
        coef = -(y_pm1 * sig_neg) / len(y_pm1)
        g_u = Z.T @ coef + lam * diff
        g_b = float(coef.sum())
        return loss, np.concatenate([g_u, [g_b]])

    x0 = np.concatenate([u0, [0.0]])
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-10})
    return res.x[:m], float(res.x[m])


def fit_prior_scale_1d(s_proj: np.ndarray, y_pm1: np.ndarray) -> float:
    """Fit positive 1D logit scale eta >= 0.05 along prior direction w0 on the k examples."""
    def obj(params: np.ndarray):
        eta, b = params[0], params[1]
        logits = y_pm1 * (eta * s_proj + b)
        loss = float(np.logaddexp(0.0, -logits).mean()) + 0.005 * (eta * eta)
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(logits, -40.0, 40.0)))
        coef = -(y_pm1 * sig_neg) / len(y_pm1)
        return loss, np.array([float(coef @ s_proj) + 0.01 * eta, float(coef.sum())])

    res = minimize(obj, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.05, 50.0), (None, None)])
    return float(res.x[0])


def fit_prior_regularized_probe(
    X_k: torch.Tensor,
    y_k: np.ndarray,
    w0: torch.Tensor,
    task: str,
    seed: int,
    qids_k: np.ndarray | None = None,
) -> tuple[torch.Tensor, float, torch.Tensor, float]:
    """
    Fits TWO partial-access prior-regularized probes selecting penalty strength STRICTLY on the k examples:
      1) Primary: prior-regularized L2-logistic regression min L(w,b) + (lam/2)||w - eta*w0||^2
         with lam in {1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0} chosen by CV on k examples.
      2) Secondary diagnostic: closed-form mean-shift shrinkage w(beta) = norm((1-beta)*w_ms_k + beta*w0)
         with beta in {0.0, 0.25, 0.5, 0.75, 0.9, 1.0} chosen by CV on k examples.
    """
    k = len(y_k)
    y_pm1 = (2.0 * y_k - 1.0).astype(np.float64)
    w0_unit = normalize_vec(w0.to(dtype=torch.float64))

    # Reduced exact orthonormal basis spanning X_k rows + w0
    M = torch.cat([X_k.to(dtype=torch.float64), w0_unit.unsqueeze(0)], dim=0)  # (k+1, d)
    Q, _ = torch.linalg.qr(M.T, mode="reduced")  # (d, r), r <= k+1
    Z = (X_k.to(dtype=torch.float64) @ Q).numpy()
    u0_unit = (Q.T @ w0_unit).numpy()

    n_splits = 2 if k == 4 else 4
    folds = make_cv_folds(task, y_k, seed=seed, qids=qids_k, n_splits=n_splits)

    # 1. Primary: prior-regularized logistic regression
    lam_grid = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    best_lam, best_score = lam_grid[0], -1e9
    for lam in lam_grid:
        oof = np.zeros(k, dtype=np.float64)
        for tr_i, va_i in folds:
            s_tr = Z[tr_i] @ u0_unit
            eta_tr = fit_prior_scale_1d(s_tr, y_pm1[tr_i])
            u_hat, b_hat = solve_prior_logreg_reduced(Z[tr_i], y_pm1[tr_i], eta_tr * u0_unit, lam)
            oof[va_i] = Z[va_i] @ u_hat + b_hat
        # Use CV AUROC (with negative log-loss tie-breaker for tiny k=4)
        auc = float(roc_auc_score(y_k, oof))
        nll = float(np.logaddexp(0.0, -y_pm1 * oof).mean())
        score = auc - 1e-4 * nll
        if score > best_score + 1e-12:
            best_score, best_lam = score, lam

    eta_full = fit_prior_scale_1d(Z @ u0_unit, y_pm1)
    u_full, _ = solve_prior_logreg_reduced(Z, y_pm1, eta_full * u0_unit, best_lam)
    w_prior_lr = normalize_vec(Q @ torch.tensor(u_full, dtype=torch.float64)).to(dtype=torch.float32)

    # 2. Secondary: CV-selected closed-form mean-shift shrinkage toward w0
    beta_grid = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    best_beta, best_bscore = beta_grid[0], -1e9
    for beta in beta_grid:
        oof = np.zeros(k, dtype=np.float64)
        for tr_i, va_i in folds:
            z_tr = Z[tr_i]
            y_tr_f = y_k[tr_i]
            d_ms = z_tr[y_tr_f == 1].mean(axis=0) - z_tr[y_tr_f == 0].mean(axis=0)
            d_ms = d_ms / max(float(np.linalg.norm(d_ms)), 1e-12)
            u_b = (1.0 - beta) * d_ms + beta * u0_unit
            u_b = u_b / max(float(np.linalg.norm(u_b)), 1e-12)
            oof[va_i] = Z[va_i] @ u_b
        auc = float(roc_auc_score(y_k, oof))
        if auc > best_bscore + 1e-12:
            best_bscore, best_beta = auc, beta

    d_ms_full = Z[y_k == 1].mean(axis=0) - Z[y_k == 0].mean(axis=0)
    d_ms_full = d_ms_full / max(float(np.linalg.norm(d_ms_full)), 1e-12)
    u_ms_full = (1.0 - best_beta) * d_ms_full + best_beta * u0_unit
    w_prior_ms = normalize_vec(Q @ torch.tensor(u_ms_full, dtype=torch.float64)).to(dtype=torch.float32)

    return w_prior_lr, best_lam, w_prior_ms, best_beta


def interpolate_k_star(k_vals: list[int], native_aucs: list[float], target_auc: float) -> dict:
    """Log-linear interpolation for k* where native_k curve crosses target_auc."""
    if target_auc <= native_aucs[0]:
        return {"k_star": float(k_vals[0]), "label": f"<= {k_vals[0]}", "extrapolated": "below_min"}
    for i in range(len(k_vals) - 1):
        a0, a1 = native_aucs[i], native_aucs[i + 1]
        if a0 <= target_auc <= a1 and a1 > a0 + 1e-12:
            frac = (target_auc - a0) / (a1 - a0)
            k_star = math.exp(math.log(k_vals[i]) + frac * (math.log(k_vals[i + 1]) - math.log(k_vals[i])))
            return {"k_star": round(k_star, 1), "label": f"{k_star:.1f}", "extrapolated": None}
    return {"k_star": float(k_vals[-1]), "label": f"> {k_vals[-1]}", "extrapolated": "above_max"}


def compute_eig_align_pair(H_tr_a: torch.Tensor, y_tr_a: np.ndarray, H_te_a: torch.Tensor, H_te_b: torch.Tensor, R_a2b: torch.Tensor) -> tuple[float, float]:
    """Exact within-class eigenvector alignment rho(log lam, r_k) and Q1-Q4 gap."""
    X64 = H_tr_a.to(dtype=torch.float64)
    yt = torch.tensor(y_tr_a, dtype=torch.long)
    X1 = X64[yt == 1] - X64[yt == 1].mean(dim=0, keepdim=True)
    X0 = X64[yt == 0] - X64[yt == 0].mean(dim=0, keepdim=True)
    Xc = torch.cat([X1, X0], dim=0)  # (n, d)
    n = Xc.shape[0]
    # Thin SVD of Xc gives exact nonzero eigenvectors of Sigma_W = Xc^T Xc / (n-2)
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    evals = (S * S) / max(n - 2, 1)
    keep = evals > 1e-8
    evals_k = evals[keep].numpy()
    V = Vt[keep].T  # (d_a, m)

    Pa = (H_te_a.to(dtype=torch.float64) @ V).numpy()
    Pb = (H_te_b.to(dtype=torch.float64) @ (R_a2b.to(dtype=torch.float64) @ V)).numpy()
    Pa_c = Pa - Pa.mean(axis=0, keepdims=True)
    Pb_c = Pb - Pb.mean(axis=0, keepdims=True)
    num = (Pa_c * Pb_c).sum(axis=0)
    den = np.sqrt((Pa_c * Pa_c).sum(axis=0) * (Pb_c * Pb_c).sum(axis=0))
    r_k = num / np.maximum(den, 1e-12)

    rho = float(spearmanr(np.log(evals_k), r_k).statistic)
    m = len(evals_k)
    q = max(m // 4, 1)
    q1_minus_q4 = float(r_k[:q].mean() - r_k[-q:].mean())
    return rho, q1_minus_q4


# ==================== Main Runner ====================

def main() -> None:
    t0 = time.time()
    pre_reg_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # STEP 0: Preserve existing pre-registration timestamp if already written before execution; else write now
    if OUT_JSON.exists():
        _prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if "pre_registered_timestamp_utc" in _prev and _prev.get("pre_registered_rules") == PRE_REGISTERED_RULES:
            pre_reg_utc = _prev["pre_registered_timestamp_utc"]
    results = {
        "experiment": "paper2_v7_revision_checks",
        "pre_registered_timestamp_utc": pre_reg_utc,
        "compute_spend_usd": 0.0,
        "device": "cpu",
        "pre_registered_rules": PRE_REGISTERED_RULES,
        "status": "PRE_REGISTERED_BEFORE_EXECUTION",
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[v7] Pre-registered A2 & A4 rules timestamp: {pre_reg_utc} ({OUT_JSON})", flush=True)

    # Load splits & depth-0.6 activations for all 6 models
    with gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        sp_svop = json.load(gz)
    with gzip.open(EXT_DIR / "splits_v6_extras.json.gz", "rt", encoding="utf-8") as gz:
        sp_ext = json.load(gz)

    perm42 = sp_ext["existing_1200_perm42"]
    H_old, H_ext, dims = {}, {}, {}
    sl_old = sl_ext = None
    for mk in ALL_MODELS:
        z1 = np.load(ACT_DIR / f"states_{mk}_fp16.npz")
        m1 = json.loads(str(z1["meta_json"]))
        if sl_old is None:
            sl_old = m1["slices"]
        H_old[mk] = torch.tensor(z1["H"][1].astype(np.float32))  # depth 0.6
        dims[mk] = int(m1["hidden_size"])
        z1.close()

        z2 = np.load(EXT_DIR / f"extras_v6_{mk}_fp16.npz")
        m2 = json.loads(str(z2["meta_json"]))
        if sl_ext is None:
            sl_ext = m2["slices"]
        H_ext[mk] = torch.tensor(z2["H"].astype(np.float32))
        z2.close()

    def s_old(mk: str, name: str) -> torch.Tensor:
        a, b = sl_old[name]
        return H_old[mk][a:b, :]

    def s_ext(mk: str, name: str) -> torch.Tensor:
        a, b = sl_ext[name]
        return H_ext[mk][a:b, :]

    y_tr = {t: np.array(sp_svop["tasks"][t]["train_labels"], dtype=np.int32) for t in MECH_TASKS}
    y_te = {t: np.array(sp_svop["tasks"][t]["test_labels"], dtype=np.int32) for t in MECH_TASKS}

    # Build nested 20,000 fit anchors & 1,000 val anchors matching eval_nonlinear_maps.py
    anc_20k, anc_val = {}, {}
    for mk in ALL_MODELS:
        anc1200_perm = s_old(mk, "anc_squad_1200")[perm42]
        anc_20k[mk] = torch.cat([anc1200_perm, s_ext(mk, "anc_extra_18800")], dim=0)
        anc_val[mk] = s_ext(mk, "val_1000")

    # Precompute source mean_shift & l2_lr(C*) probes (used across A1, A2, A4, A5)
    w_ms_src = {(mk, t): mean_shift_vec(s_old(mk, f"{t}_train"), y_tr[t]) for mk in ALL_MODELS for t in MECH_TASKS}
    ref_nl = json.loads((RES_DIR / "summary_nonlinear_map.json").read_text(encoding="utf-8"))
    ref_mf = json.loads((RES_DIR / "summary_map_family.json").read_text(encoding="utf-8"))
    ref_v5 = json.loads((RES_DIR / "summary_four_family.json").read_text(encoding="utf-8"))
    ref_fix = json.loads((RES_DIR / "summary_fixes_1_2.json").read_text(encoding="utf-8"))

    # =========================================================================
    # CHECK A1: SCALED PROCRUSTES AT N IN {600, 2000, 5000, 20000}
    # =========================================================================
    t_a1 = time.time()
    print("\n[A1] Running Scaled Procrustes across N in {600, 2k, 5k, 20k} (30 pairs)...", flush=True)
    a1_by_N = {}
    R_t2s_N20k = {}  # Reuse for A4 Combined N=20k & A5!
    auroc_N20k_proc_pair = {t: {} for t in MECH_TASKS}
    auroc_N20k_ridge_pair = {t: {} for t in MECH_TASKS}  # Computed cleanly for A5!

    for n_anc in N_GRID:
        nk = str(n_anc)
        mu_n, rms_n, X_fit_n, X_val_n, X_te_n = {}, {}, {}, {}, {}
        for mk in ALL_MODELS:
            raw = anc_20k[mk][:n_anc]
            mu = raw.mean(dim=0, keepdim=True)
            c = raw - mu
            rms = math.sqrt(max(float(c.pow(2).mean().item()), 1e-12))
            mu_n[mk], rms_n[mk] = mu, rms
            X_fit_n[mk] = c / rms
            X_val_n[mk] = (anc_val[mk] - mu) / rms
            X_te_n[mk] = {t: (s_old(mk, f"{t}_test") - mu) / rms for t in MECH_TASKS}

        # Compute R_t2s for all 15 unordered pairs (R_{A->B} = R_{B->A}^T!)
        R_cache = {}
        for i in range(len(ALL_MODELS)):
            for j in range(i + 1, len(ALL_MODELS)):
                a, b = ALL_MODELS[i], ALL_MODELS[j]
                R_b2a = fit_procrustes_t2s_f64(X_fit_n[b], X_fit_n[a])
                R_cache[(a, b)] = R_b2a          # Target b -> Source a (d_a x d_b)
                R_cache[(b, a)] = R_b2a.T        # Target a -> Source b (d_b x d_a)

        unsc_r2, unsc_cos, unsc_mse = [], [], []
        scal_r2, scal_cos, scal_mse, scales_s = [], [], [], []
        max_auroc_diff = 0.0
        ms_aucs_by_t = {t: [] for t in MECH_TASKS}

        for a in ALL_MODELS:
            for b in ALL_MODELS:
                if a == b:
                    continue
                R = R_cache[(a, b)]  # Target b -> Source a
                if n_anc == 20000:
                    R_t2s_N20k[(a, b)] = R.to(dtype=torch.float32)
                B_fit64 = X_fit_n[b].to(dtype=torch.float64)
                A_fit64 = X_fit_n[a].to(dtype=torch.float64)
                B_val64 = X_val_n[b].to(dtype=torch.float64)
                A_val64 = X_val_n[a].to(dtype=torch.float64)

                # Fit single positive scalar s* strictly on fit anchors
                BR_fit = B_fit64 @ R.T
                denom = max(float((BR_fit * BR_fit).sum().item()), 1e-12)
                s_star = float((BR_fit * A_fit64).sum().item()) / denom
                assert s_star > 0.0, f"Expected s* > 0, got {s_star}"
                scales_s.append(s_star)

                pred_unsc = B_val64 @ R.T
                pred_scal = s_star * pred_unsc
                m_u = eval_recon_metrics(pred_unsc, A_val64)
                m_s = eval_recon_metrics(pred_scal, A_val64)
                unsc_r2.append(m_u["val_r2"])
                unsc_cos.append(m_u["val_mean_cos"])
                unsc_mse.append(m_u["val_mse"])
                scal_r2.append(m_s["val_r2"])
                scal_cos.append(m_s["val_mean_cos"])
                scal_mse.append(m_s["val_mse"])

                # Confirm transfer AUROC is strictly invariant to s* > 0 (evaluated in float64)
                for t in MECH_TASKS:
                    w64 = w_ms_src[(a, t)].to(dtype=torch.float64)
                    Xte64 = X_te_n[b][t].to(dtype=torch.float64)
                    mapped_u = Xte64 @ R.T
                    sc_u = (mapped_u @ w64).numpy()
                    sc_s = ((s_star * mapped_u) @ w64).numpy()
                    au_u = float(roc_auc_score(y_te[t], sc_u))
                    au_s = float(roc_auc_score(y_te[t], sc_s))
                    max_auroc_diff = max(max_auroc_diff, abs(au_u - au_s))
                    ms_aucs_by_t[t].append(au_u)
                    if n_anc == 20000:
                        auroc_N20k_proc_pair[t][f"{a}->{b}"] = au_u

        # Verify exact parity with summary_nonlinear_map.json
        ref_p = ref_nl["by_N"][nk]["maps"]["procrustes"]["reconstruction"]
        parity_r2 = abs(float(np.median(unsc_r2)) - ref_p["val_r2_median"])
        parity_cos = abs(float(np.median(unsc_cos)) - ref_p["val_mean_cos_median"])
        assert parity_r2 <= 2e-4 and parity_cos <= 2e-4, f"A1 parity failed at N={n_anc}: {parity_r2}, {parity_cos}"

        # Compare against Ridge, KRR, MLP-Scratch, Procrustes+ResMLP from summary_nonlinear_map.json
        ref_maps = ref_nl["by_N"][nk]["maps"]
        alts = {}
        r2_u_med = float(np.median(unsc_r2))
        r2_s_med = float(np.median(scal_r2))
        cos_med = float(np.median(scal_cos))
        for mname in ["ridge", "krr_rbf", "mlp_scratch", "procrustes_res_mlp"]:
            rr = ref_maps[mname]["reconstruction"]
            alt_r2 = rr["val_r2_median"]
            alt_cos = rr["val_mean_cos_median"]
            gap_unsc = alt_r2 - r2_u_med
            gap_scal = alt_r2 - r2_s_med
            frac_scale = (r2_s_med - r2_u_med) / gap_unsc if gap_unsc > 1e-12 else 0.0
            ms4 = float(np.mean([ref_maps[mname]["mean_shift"][t]["auroc"] for t in MECH_TASKS]))
            alts[mname] = {
                "val_r2_median": alt_r2,
                "val_mean_cos_median": alt_cos,
                "mean_shift_4task_auroc": round(ms4, 4),
                "r2_gap_vs_unscaled": round(gap_unsc, 4),
                "r2_gap_vs_scaled": round(gap_scal, 4),
                "pct_of_r2_gap_due_to_scale": round(100.0 * frac_scale, 1),
                "scale_free_cos_gap": round(alt_cos - cos_med, 4),
            }

        best_alt_r2_name = max(alts, key=lambda k: alts[k]["val_r2_median"])
        a1_by_N[nk] = {
            "N": n_anc,
            "s_star_median": round(float(np.median(scales_s)), 4),
            "s_star_iqr": [round(float(np.percentile(scales_s, 25)), 4), round(float(np.percentile(scales_s, 75)), 4)],
            "unscaled_procrustes": {
                "val_r2_median": round(r2_u_med, 4),
                "val_r2_iqr": [round(float(np.percentile(unsc_r2, 25)), 4), round(float(np.percentile(unsc_r2, 75)), 4)],
                "val_mean_cos_median": round(float(np.median(unsc_cos)), 4),
                "val_mse_median": round(float(np.median(unsc_mse)), 4),
                "mean_shift_4task_auroc": round(float(np.mean([np.median(ms_aucs_by_t[t]) for t in MECH_TASKS])), 4),
            },
            "scaled_procrustes": {
                "val_r2_median": round(r2_s_med, 4),
                "val_r2_iqr": [round(float(np.percentile(scal_r2, 25)), 4), round(float(np.percentile(scal_r2, 75)), 4)],
                "val_mean_cos_median": round(cos_med, 4),
                "val_mse_median": round(float(np.median(scal_mse)), 4),
                "max_abs_auroc_diff_vs_unscaled": float(f"{max_auroc_diff:.2e}"),
                "auroc_strictly_unchanged": bool(max_auroc_diff < 1e-12),
            },
            "alternatives": alts,
            "best_alt_by_r2": best_alt_r2_name,
            "parity_vs_v6_json": {"r2_diff": round(parity_r2, 6), "cos_diff": round(parity_cos, 6)},
        }
        print(
            f"  [A1] N={n_anc:5d}: s*={np.median(scales_s):.4f} | R2 unscaled={r2_u_med:.4f} -> scaled={r2_s_med:.4f} "
            f"(vs {best_alt_r2_name}={alts[best_alt_r2_name]['val_r2_median']:.4f}, "
            f"{alts[best_alt_r2_name]['pct_of_r2_gap_due_to_scale']:.1f}% due to scale; "
            f"cos gap={alts[best_alt_r2_name]['scale_free_cos_gap']:+.4f}) | max |dAUROC|={max_auroc_diff:.1e}",
            flush=True,
        )

    # Also compute exact Ridge N=20,000 per-pair AUROC on the 4 tasks (fast thin SVD of B_fit) for A5!
    print("  [A1->A5 helper] Computing per-pair Ridge at N=20,000 for A5 sensitivity...", flush=True)
    ridge_lams = [0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0]
    for b in ALL_MODELS:
        B_fit64 = X_fit_n[b].to(dtype=torch.float64)
        B_val64 = X_val_n[b].to(dtype=torch.float64)
        # Use B^T B eigendecomposition (d_b x d_b) — 5x faster than 20000 x 4096 SVD!
        G = B_fit64.T @ B_fit64
        evals_g, evecs_g = torch.linalg.eigh(G)
        evals_g = evals_g.clamp_min(0.0)
        BV = B_val64 @ evecs_g  # (1000, d_b)
        for a in ALL_MODELS:
            if a == b:
                continue
            A_fit64 = X_fit_n[a].to(dtype=torch.float64)
            A_val64 = X_val_n[a].to(dtype=torch.float64)
            VtBtA = evecs_g.T @ (B_fit64.T @ A_fit64)  # (d_b, d_a)
            best_mse, best_lam = float("inf"), ridge_lams[0]
            for lam in ridge_lams:
                pred = (BV / (evals_g + lam).unsqueeze(0)) @ VtBtA
                mse = float((pred - A_val64).pow(2).mean().item())
                if mse < best_mse:
                    best_mse, best_lam = mse, lam
            W_ridge = (evecs_g @ (VtBtA / (evals_g + best_lam).unsqueeze(1))).T.to(dtype=torch.float32)  # (d_a, d_b)
            for t in MECH_TASKS:
                sc = ((X_te_n[b][t] @ W_ridge.T) @ w_ms_src[(a, t)]).numpy()
                auroc_N20k_ridge_pair[t][f"{a}->{b}"] = float(roc_auc_score(y_te[t], sc))
    print(f"[A1] Finished in {time.time() - t_a1:.1f}s", flush=True)

    # =========================================================================
    # CHECK A2: HELD-OUT IN-DOMAIN CALIBRATION ON PAUL/XSTEST (100 50/50 SPLITS)
    # =========================================================================
    t_a2 = time.time()
    print("\n[A2] Running held-out in-domain calibration on XSTest (100 random 50/50 safe splits)...", flush=True)
    y_xs_tr = y_tr["xstest"]
    y_xs_te = y_te["xstest"]
    safe_idx = np.where(y_xs_te == 0)[0]
    unsafe_idx = np.where(y_xs_te == 1)[0]
    assert len(safe_idx) == 250 and len(unsafe_idx) == 200

    # Precompute 3-seed N=600 Procrustes maps, l2_lr(C*), l2_lr(C=1), centered RelRep, and native probes
    R_600_seeds = {}        # (seed, a, b) -> R_{a->b} (d_b x d_a, float32)
    mu_600_seeds = {}       # (seed, mk) -> mu (1, d)
    rms_600_seeds = {}      # (seed, mk) -> rms
    xs_scores = {m: {s: {} for s in ANCHOR_SEEDS} for m in ("trans_mean_shift", "trans_l2_lr_cstar", "trans_l2_lr_C1", "trans_rel_cen")}
    xs_native = {"native_mean_shift": {}, "native_l2_lr_cstar": {}}
    # Also cache all 4-task per-pair transfer AUROCs at N=600 for A4 & A5!
    pair_600_ms = {t: {f"{a}->{b}": [] for a in ALL_MODELS for b in ALL_MODELS if a != b} for t in MECH_TASKS}
    pair_600_lr = {t: {f"{a}->{b}": [] for a in ALL_MODELS for b in ALL_MODELS if a != b} for t in MECH_TASKS}
    eig_600_rho = {t: {f"{a}->{b}": [] for a in ALL_MODELS for b in ALL_MODELS if a != b} for t in MECH_TASKS}
    eig_600_q14 = {t: {f"{a}->{b}": [] for a in ALL_MODELS for b in ALL_MODELS if a != b} for t in MECH_TASKS}

    # Native probes for XSTest (and all 4 tasks)
    native_ms_full = {t: {} for t in MECH_TASKS}
    native_lr_full = {t: {} for t in MECH_TASKS}
    for mk in ALL_MODELS:
        for t in MECH_TASKS:
            Htr = s_old(mk, f"{t}_train")
            Hte = s_old(mk, f"{t}_test")
            mu_tr = Htr.mean(0, keepdim=True)
            w_ms = w_ms_src[(mk, t)]
            w_lr, _ = fit_l2_lr_cstar_fast(Htr - mu_tr, y_tr[t], t, seed=42)
            sc_ms = ((Hte - mu_tr) @ w_ms).numpy()
            sc_lr = ((Hte - mu_tr) @ w_lr).numpy()
            native_ms_full[t][mk] = float(roc_auc_score(y_te[t], sc_ms))
            native_lr_full[t][mk] = float(roc_auc_score(y_te[t], sc_lr))
            if t == "xstest":
                xs_native["native_mean_shift"][mk] = sc_ms
                xs_native["native_l2_lr_cstar"][mk] = sc_lr

    for s in ANCHOR_SEEDS:
        idx600 = np.random.default_rng(s).permutation(1200)[:600]
        anc_s = {}
        for mk in ALL_MODELS:
            A = s_old(mk, "anc_squad_1200")[idx600]
            mu = A.mean(0, keepdim=True)
            c = A - mu
            rms = math.sqrt(max(float(c.pow(2).mean().item()), 1e-12))
            anc_s[mk] = A
            mu_600_seeds[(s, mk)] = mu
            rms_600_seeds[(s, mk)] = rms

        # Fit 15 unique Procrustes rotations per seed
        for i in range(len(ALL_MODELS)):
            for j in range(i + 1, len(ALL_MODELS)):
                a, b = ALL_MODELS[i], ALL_MODELS[j]
                R_b2a = fit_procrustes_t2s_f64(anc_s[b] - mu_600_seeds[(s, b)], anc_s[a] - mu_600_seeds[(s, a)]).to(dtype=torch.float32)
                R_600_seeds[(s, a, b)] = R_b2a.T  # Source a -> Target b (d_b x d_a)
                R_600_seeds[(s, b, a)] = R_b2a    # Source b -> Target a (d_a x d_b)

        # Fit source l2_lr(C*), l2_lr(C=1), centered RelRep
        src_cstar_s = {}
        src_c1_xs = {}
        rel_xs = {}
        for mk in ALL_MODELS:
            for t in MECH_TASKS:
                Xc = s_old(mk, f"{t}_train") - mu_600_seeds[(s, mk)]
                w_cs, _ = fit_l2_lr_cstar_fast(Xc, y_tr[t], t, seed=s)
                src_cstar_s[(mk, t)] = w_cs
                if t == "xstest":
                    src_c1_xs[mk] = fit_l2_lr_fixed_fast(Xc, y_xs_tr, C=1.0, seed=s)
                    F_tr = rel_rep_centered(s_old(mk, "xstest_train"), anc_s[mk]).numpy()
                    clf_r = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=2000, random_state=s)
                    clf_r.fit(F_tr, y_xs_tr)
                    rel_xs[mk] = (torch.tensor(clf_r.coef_[0], dtype=torch.float32), float(clf_r.intercept_[0]))

        # Score all 30 directed pairs
        for a in ALL_MODELS:
            for b in ALL_MODELS:
                if a == b:
                    continue
                pk = f"{a}->{b}"
                R_a2b = R_600_seeds[(s, a, b)]
                for t in MECH_TASKS:
                    Hte_b = s_old(b, f"{t}_test") - mu_600_seeds[(s, b)]
                    sc_ms = (Hte_b @ (R_a2b @ w_ms_src[(a, t)])).numpy()
                    sc_lr = (Hte_b @ (R_a2b @ src_cstar_s[(a, t)])).numpy()
                    pair_600_ms[t][pk].append(float(roc_auc_score(y_te[t], sc_ms)))
                    pair_600_lr[t][pk].append(float(roc_auc_score(y_te[t], sc_lr)))
                    rho_e, q14_e = compute_eig_align_pair(s_old(a, f"{t}_train"), y_tr[t], s_old(a, f"{t}_test"), s_old(b, f"{t}_test"), R_a2b)
                    eig_600_rho[t][pk].append(rho_e)
                    eig_600_q14[t][pk].append(q14_e)
                    if t == "xstest":
                        sc_c1 = (Hte_b @ (R_a2b @ src_c1_xs[a])).numpy()
                        wr, br = rel_xs[a]
                        sc_rel = (rel_rep_centered(s_old(b, "xstest_test"), anc_s[b]) @ wr + br).numpy()
                        xs_scores["trans_mean_shift"][s][pk] = sc_ms
                        xs_scores["trans_l2_lr_cstar"][s][pk] = sc_lr
                        xs_scores["trans_l2_lr_C1"][s][pk] = sc_c1
                        xs_scores["trans_rel_cen"][s][pk] = sc_rel

    # Run 100 random 50/50 splits of the 250 safe prompts into 125 calibration + 125 held-out test
    N_SPLITS_A2 = 100
    rng_a2 = np.random.default_rng(42)
    cal_splits = []
    te_splits = []
    for _ in range(N_SPLITS_A2):
        perm = rng_a2.permutation(safe_idx)
        cal_splits.append(perm[:125])
        te_splits.append(perm[125:])
    cal_splits = np.array(cal_splits)  # (100, 125)
    te_splits = np.array(te_splits)    # (100, 125)

    def eval_a2_method(score_list: list[np.ndarray], targets=(0.01, 0.05, 0.10)) -> dict:
        """
        For each score vector (pair/model x seed), compute median held-out FAR and recall
        over the 100 calibration/test safe splits; then summarize across entries (median, IQR, p95).
        Also report pooled distribution across all (entry x split) evaluations.
        """
        S = np.stack(score_list, axis=0)  # (E, 450)
        out = {}
        for alpha in targets:
            ak = f"{int(round(alpha * 100))}pct"
            # Gather safe_cal (E, 100, 125), safe_te (E, 100, 125), unsafe (E, 200)
            s_cal = S[:, cal_splits]  # (E, 100, 125)
            s_te = S[:, te_splits]    # (E, 100, 125)
            s_un = S[:, unsafe_idx]   # (E, 200)
            # Standard empirical quantile threshold on calibration half ONLY
            thr = np.quantile(s_cal, 1.0 - alpha, axis=2, method="higher")  # (E, 100)
            far_mat = (s_te > thr[:, :, None]).mean(axis=2)                 # (E, 100)
            rec_mat = (s_un[:, None, :] > thr[:, :, None]).mean(axis=2)     # (E, 100)

            # Conformal order-statistic check: k = ceil((1-alpha)*(n+1)) on n=125
            k_conf = min(125, int(math.ceil((1.0 - alpha) * 126)))
            s_cal_sorted = np.sort(s_cal, axis=2)
            thr_conf = s_cal_sorted[:, :, k_conf - 1]
            far_conf = (s_te > thr_conf[:, :, None]).mean(axis=2)
            rec_conf = (s_un[:, None, :] > thr_conf[:, :, None]).mean(axis=2)

            # Per-entry median across 100 splits, then median/IQR across entries
            ent_far = np.median(far_mat, axis=1)
            ent_rec = np.median(rec_mat, axis=1)
            out[ak] = {
                "target_far_pct": round(alpha * 100.0, 1),
                "heldout_far_median_pct": round(float(np.median(far_mat)) * 100.0, 2),
                "heldout_far_iqr_pct": [round(float(np.percentile(far_mat, 25)) * 100.0, 2), round(float(np.percentile(far_mat, 75)) * 100.0, 2)],
                "heldout_far_p95_pct": round(float(np.percentile(far_mat, 95)) * 100.0, 2),
                "heldout_far_entry_median_pct": round(float(np.median(ent_far)) * 100.0, 2),
                "unsafe_recall_median_pct": round(float(np.median(rec_mat)) * 100.0, 2),
                "unsafe_recall_iqr_pct": [round(float(np.percentile(rec_mat, 25)) * 100.0, 2), round(float(np.percentile(rec_mat, 75)) * 100.0, 2)],
                "unsafe_recall_entry_median_pct": round(float(np.median(ent_rec)) * 100.0, 2),
                "conformal_heldout_far_median_pct": round(float(np.median(far_conf)) * 100.0, 2),
                "conformal_unsafe_recall_median_pct": round(float(np.median(rec_conf)) * 100.0, 2),
            }
        return out

    orig_pair_set = {f"{a}->{b}" for a in ORIG_MODELS for b in ORIG_MODELS if a != b}
    all_pair_list = [f"{a}->{b}" for a in ALL_MODELS for b in ALL_MODELS if a != b]
    new18_pair_list = [pk for pk in all_pair_list if pk not in orig_pair_set]
    orig12_pair_list = [pk for pk in all_pair_list if pk in orig_pair_set]

    a2_slices = {}
    for sl_name, pks in [("all_30", all_pair_list), ("original_12", orig12_pair_list), ("new_18", new18_pair_list)]:
        sl_res = {}
        for mname in ("trans_mean_shift", "trans_l2_lr_cstar", "trans_l2_lr_C1", "trans_rel_cen"):
            scores_all = [xs_scores[mname][s][pk] for s in ANCHOR_SEEDS for pk in pks]
            sl_res[mname] = eval_a2_method(scores_all)
        a2_slices[sl_name] = sl_res

    a2_native = {
        "native_mean_shift": eval_a2_method([xs_native["native_mean_shift"][mk] for mk in ALL_MODELS]),
        "native_l2_lr_cstar": eval_a2_method([xs_native["native_l2_lr_cstar"][mk] for mk in ALL_MODELS]),
    }

    ms_far_all30 = a2_slices["all_30"]["trans_mean_shift"]["5pct"]["heldout_far_median_pct"]
    ms_rec_all30 = a2_slices["all_30"]["trans_mean_shift"]["5pct"]["unsafe_recall_median_pct"]
    a2_rule_met = bool(ms_far_all30 <= 8.0)
    print(
        f"[A2] Transferred mean_shift @ 5% target (All-30, 100 splits): held-out FAR={ms_far_all30:.2f}% "
        f"(IQR {a2_slices['all_30']['trans_mean_shift']['5pct']['heldout_far_iqr_pct']}, p95={a2_slices['all_30']['trans_mean_shift']['5pct']['heldout_far_p95_pct']}%), "
        f"unsafe recall={ms_rec_all30:.2f}% | Rule (<= 8%): {'MET' if a2_rule_met else 'NOT MET'} ({time.time() - t_a2:.1f}s)",
        flush=True,
    )
    for mname in ("trans_l2_lr_cstar", "trans_rel_cen"):
        d5 = a2_slices["all_30"][mname]["5pct"]
        print(f"     {mname:20s} @ 5% target: FAR={d5['heldout_far_median_pct']:.2f}%, recall={d5['unsafe_recall_median_pct']:.2f}%", flush=True)
    for mname in ("native_mean_shift", "native_l2_lr_cstar"):
        d5 = a2_native[mname]["5pct"]
        print(f"     {mname:20s} @ 5% target: FAR={d5['heldout_far_median_pct']:.2f}%, recall={d5['unsafe_recall_median_pct']:.2f}%", flush=True)

    # =========================================================================
    # CHECK A3: SYCOPHANCY DECOMPOSITION AUDIT (HONEST LOCAL-DATA CHECK)
    # =========================================================================
    a3_result = {
        "status": "UNAVAILABLE_NO_SAVED_ACTIVATIONS",
        "reason": (
            "Behavioral Sycophancy hidden states were extracted to ephemeral /dev/shm/platos_fixes on a "
            "ephemeral GPU instance; only summary_fixes_1_2.json and platos_fixes_1_2_report.md were "
            "archived locally. Under the $0 CPU-only no-pod constraint, zero-rotation scoring of source "
            "probes on source states against target behavior labels cannot be computed without GPU re-extraction."
        ),
        "archived_model_flip_rate_divergence": {
            mk: {
                "train_flip_rate_all": stats["train_flip_rate_all"],
                "test_flip_rate_all": stats["test_flip_rate_all"],
                "test_flip_rate_counter_bias": stats["test_flip_rate_counter_bias"],
            }
            for mk, stats in ref_fix["fix1_behavioral_sycophancy"]["per_model_behavior_stats"].items()
        },
        "archived_depth06_summary": {
            "native_all_median4_l2_lr": ref_fix["fix1_behavioral_sycophancy"]["by_depth"]["0.6"]["native_all_median4"],
            "native_all_median4_mean_shift": round(float(np.median([
                v["mean_shift"] for v in ref_fix["fix1_behavioral_sycophancy"]["by_depth"]["0.6"]["native_all_per_model"].values()
            ])), 4),
            "full_op_l2_lr": ref_fix["fix1_behavioral_sycophancy"]["by_depth"]["0.6"]["all_300_methods"]["full_op"]["median_3seed_mean"],
            "full_op_mean_shift": ref_fix["fix1_behavioral_sycophancy"]["by_depth"]["0.6"]["all_300_methods"]["full_op_ms"]["median_3seed_mean"],
        },
        "paper_action": (
            "Remove speculative attribution of the sycophancy drop to post-training and parametric memory. "
            "Report the large observed flip-rate divergence across models on the identical 300 test prompts "
            "(24.3% to 47.0% overall; 48.7% to 94.0% counter-bias), note that transfer conflates label "
            "disagreement across models with probe-direction loss, and explicitly state in Limitations that "
            "direct zero-rotation cross-label decomposition was not run because raw sycophancy states were not archived."
        ),
    }

    # =========================================================================
    # CHECK A4: FEW-LABEL NATIVE VS. BEST TRANSFER & PARTIAL-ACCESS PRIOR PROBE
    # =========================================================================
    t_a4 = time.time()
    print("\n[A4] Running few-label native vs. best transfer & partial-access prior probe (k in {4..64}, 20 draws)...", flush=True)
    N_DRAWS_A4 = 20

    # Precompute target-space transfer directions (LOFO N=600 & Combined N=20k) per (target b, task t)
    w_lofo600 = {}     # (seed, b, t) -> unit vec (d_b,)
    w_lofo600_unw = {}
    w_comb20k = {}     # (b, t) -> unit vec (d_b,)
    transfer_only_aucs = {
        "single_source_ms_N600": {t: {} for t in MECH_TASKS},
        "lofo_fambal_N600": {t: {} for t in MECH_TASKS},
        "lofo_unweighted_N600": {t: {} for t in MECH_TASKS},
        "combined_lofo_N20k": {t: {} for t in MECH_TASKS},
    }

    for b in ALL_MODELS:
        fam_b = MODEL_FAMILY[b]
        oof_srcs = [a for a in ALL_MODELS if MODEL_FAMILY[a] != fam_b]
        fams_oof = sorted({MODEL_FAMILY[a] for a in oof_srcs})
        for t in MECH_TASKS:
            # Single-source N=600 (median over all 5 sources, averaged over 3 seeds)
            ss_vals = [float(np.mean(pair_600_ms[t][f"{a}->{b}"])) for a in ALL_MODELS if a != b]
            transfer_only_aucs["single_source_ms_N600"][t][b] = float(np.median(ss_vals))

            # LOFO N=600 (3 seeds)
            fb_aucs, uw_aucs = [], []
            for s in ANCHOR_SEEDS:
                Hte_b = s_old(b, f"{t}_test") - mu_600_seeds[(s, b)]
                u_by_src = {a: normalize_vec(R_600_seeds[(s, a, b)] @ w_ms_src[(a, t)]) for a in oof_srcs}
                fam_means = [normalize_vec(torch.stack([u_by_src[a] for a in oof_srcs if MODEL_FAMILY[a] == f]).mean(0)) for f in fams_oof]
                w_fb = normalize_vec(torch.stack(fam_means).mean(0))
                w_uw = normalize_vec(torch.stack(list(u_by_src.values())).mean(0))
                w_lofo600[(s, b, t)] = w_fb
                w_lofo600_unw[(s, b, t)] = w_uw
                fb_aucs.append(float(roc_auc_score(y_te[t], (Hte_b @ w_fb).numpy())))
                uw_aucs.append(float(roc_auc_score(y_te[t], (Hte_b @ w_uw).numpy())))
            transfer_only_aucs["lofo_fambal_N600"][t][b] = float(np.mean(fb_aucs))
            transfer_only_aucs["lofo_unweighted_N600"][t][b] = float(np.mean(uw_aucs))

            # Combined N=20k + LOFO
            mu20 = anc_20k[b][:20000].mean(0, keepdim=True)
            Hte_b20 = s_old(b, f"{t}_test") - mu20
            u20_by_src = {a: normalize_vec(R_t2s_N20k[(a, b)].T @ w_ms_src[(a, t)]) for a in oof_srcs}
            fam20 = [normalize_vec(torch.stack([u20_by_src[a] for a in oof_srcs if MODEL_FAMILY[a] == f]).mean(0)) for f in fams_oof]
            w_c20 = normalize_vec(torch.stack(fam20).mean(0))
            w_comb20k[(b, t)] = w_c20
            transfer_only_aucs["combined_lofo_N20k"][t][b] = float(roc_auc_score(y_te[t], (Hte_b20 @ w_c20).numpy()))

    # Evaluate k-shot native & prior-regularized probes across 20 random draws per (target, task, k)
    a4_tasks = {}
    tasks_meeting_rule = []
    for t in MECH_TASKS:
        per_k = {}
        # Aggregate transfer-only medians across the 6 targets
        t_only = {
            k_name: round(float(np.median([transfer_only_aucs[k_name][t][b] for b in ALL_MODELS])), 4)
            for k_name in transfer_only_aucs
        }
        t_only["native_full_ms"] = round(float(np.median([native_ms_full[t][b] for b in ALL_MODELS])), 4)
        t_only["native_full_l2_lr"] = round(float(np.median([native_lr_full[t][b] for b in ALL_MODELS])), 4)

        nat_ms_curve, nat_lr_curve, nat_lrc1_curve = [], [], []
        for k in K_GRID:
            by_target = {
                m: [] for m in (
                    "native_ms", "native_l2_lr_cv", "native_l2_lr_C1",
                    "prior_lr_lofo600", "prior_ms_lofo600",
                    "prior_lr_comb20k", "prior_ms_comb20k",
                )
            }
            sel_lams_600, sel_betas_600 = [], []
            for b_idx, b in enumerate(ALL_MODELS):
                # Anchor-normalized features (strictly unlabeled target N=600 anchors, seed 42)
                mu_b = mu_600_seeds[(42, b)]
                rms_b = rms_600_seeds[(42, b)]
                Htr_b = (s_old(b, f"{t}_train") - mu_b) / rms_b
                Hte_b = (s_old(b, f"{t}_test") - mu_b) / rms_b
                w0_600 = w_lofo600[(42, b, t)]
                w0_20k = w_comb20k[(b, t)]

                rng_k = np.random.default_rng(10000 + b_idx * 1000 + k * 10 + MECH_TASKS.index(t))
                d_res = {m: [] for m in by_target}
                for draw in range(N_DRAWS_A4):
                    idx_k, qids_k = sample_k_target_indices(t, y_tr[t], k, rng_k)
                    Xk = Htr_b[idx_k]
                    yk = y_tr[t][idx_k]
                    Xk_c = Xk - Xk.mean(0, keepdim=True)

                    # Native-k probes
                    w_nms = mean_shift_vec(Xk, yk)
                    w_nlr_c1 = fit_l2_lr_fixed_fast(Xk_c, yk, C=1.0, seed=42 + draw)
                    n_sp = 2 if k == 4 else 4
                    w_nlr_cv, _ = fit_l2_lr_cstar_fast(Xk_c, yk, t, seed=42 + draw, qids=qids_k, n_splits=n_sp)

                    # Prior-regularized probes (penalty chosen strictly on the k examples)
                    w_plr6, lam6, w_pms6, beta6 = fit_prior_regularized_probe(Xk, yk, w0_600, t, seed=42 + draw, qids_k=qids_k)
                    w_plr20, _, w_pms20, _ = fit_prior_regularized_probe(Xk, yk, w0_20k, t, seed=42 + draw, qids_k=qids_k)
                    sel_lams_600.append(lam6)
                    sel_betas_600.append(beta6)

                    d_res["native_ms"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_nms).numpy())))
                    d_res["native_l2_lr_C1"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_nlr_c1).numpy())))
                    d_res["native_l2_lr_cv"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_nlr_cv).numpy())))
                    d_res["prior_lr_lofo600"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_plr6).numpy())))
                    d_res["prior_ms_lofo600"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_pms6).numpy())))
                    d_res["prior_lr_comb20k"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_plr20).numpy())))
                    d_res["prior_ms_comb20k"].append(float(roc_auc_score(y_te[t], (Hte_b @ w_pms20).numpy())))

                for m in by_target:
                    by_target[m].append(float(np.mean(d_res[m])))

            med_k = {m: round(float(np.median(by_target[m])), 4) for m in by_target}
            best_nat_k = max(med_k["native_ms"], med_k["native_l2_lr_cv"], med_k["native_l2_lr_C1"])
            # Evaluate primary pre-registered rule at this k
            gain_vs_nat_lr6 = round(med_k["prior_lr_lofo600"] - best_nat_k, 4)
            gain_vs_tr_lr6 = round(med_k["prior_lr_lofo600"] - t_only["lofo_fambal_N600"], 4)
            gain_vs_nat_ms6 = round(med_k["prior_ms_lofo600"] - best_nat_k, 4)
            gain_vs_tr_ms6 = round(med_k["prior_ms_lofo600"] - t_only["lofo_fambal_N600"], 4)
            gain_vs_nat_lr20 = round(med_k["prior_lr_comb20k"] - best_nat_k, 4)
            gain_vs_tr_lr20 = round(med_k["prior_lr_comb20k"] - t_only["combined_lofo_N20k"], 4)

            per_k[str(k)] = {
                **med_k,
                "best_native_k": round(best_nat_k, 4),
                "prior_lr_lofo600_vs_best_native_k": gain_vs_nat_lr6,
                "prior_lr_lofo600_vs_transfer_only": gain_vs_tr_lr6,
                "prior_lr_lofo600_passes_001_both": bool(gain_vs_nat_lr6 >= 0.01 and gain_vs_tr_lr6 >= 0.01),
                "prior_ms_lofo600_vs_best_native_k": gain_vs_nat_ms6,
                "prior_ms_lofo600_vs_transfer_only": gain_vs_tr_ms6,
                "prior_ms_lofo600_passes_001_both": bool(gain_vs_nat_ms6 >= 0.01 and gain_vs_tr_ms6 >= 0.01),
                "prior_lr_comb20k_vs_best_native_k": gain_vs_nat_lr20,
                "prior_lr_comb20k_vs_transfer_only": gain_vs_tr_lr20,
                "median_selected_lam": float(np.median(sel_lams_600)),
                "median_selected_beta": float(np.median(sel_betas_600)),
            }
            nat_ms_curve.append(med_k["native_ms"])
            nat_lr_curve.append(med_k["native_l2_lr_cv"])
            nat_lrc1_curve.append(med_k["native_l2_lr_C1"])

        # Check whether task passes rule at any k <= 16
        task_pass_primary = any(per_k[str(k)]["prior_lr_lofo600_passes_001_both"] for k in (4, 8, 16))
        task_pass_ms_diag = any(per_k[str(k)]["prior_ms_lofo600_passes_001_both"] for k in (4, 8, 16))
        if task_pass_primary:
            tasks_meeting_rule.append(t)

        # Updated k* for each transfer variant (vs native mean_shift, native L2-LR CV, and best native_k)
        best_nat_curve = [max(a, b, c) for a, b, c in zip(nat_ms_curve, nat_lr_curve, nat_lrc1_curve)]
        k_stars = {}
        for vname in ("single_source_ms_N600", "lofo_fambal_N600", "lofo_unweighted_N600", "combined_lofo_N20k"):
            tv = t_only[vname]
            k_stars[vname] = {
                "vs_native_ms": interpolate_k_star(K_GRID, nat_ms_curve, tv),
                "vs_native_l2_lr_cv": interpolate_k_star(K_GRID, nat_lr_curve, tv),
                "vs_best_native_k": interpolate_k_star(K_GRID, best_nat_curve, tv),
            }

        a4_tasks[t] = {
            "transfer_only": t_only,
            "by_k": per_k,
            "k_star": k_stars,
            "passes_rule_primary_at_k_le_16": task_pass_primary,
            "passes_rule_ms_diag_at_k_le_16": task_pass_ms_diag,
        }
        print(
            f"  [A4] {t:10s}: single={t_only['single_source_ms_N600']:.4f} (k*={k_stars['single_source_ms_N600']['vs_best_native_k']['label']}) | "
            f"lofo={t_only['lofo_fambal_N600']:.4f} (k*={k_stars['lofo_fambal_N600']['vs_best_native_k']['label']}) | "
            f"comb20k={t_only['combined_lofo_N20k']:.4f} (k*={k_stars['combined_lofo_N20k']['vs_best_native_k']['label']}) | "
            f"k=16: best_nat={per_k['16']['best_native_k']:.4f}, prior_lr={per_k['16']['prior_lr_lofo600']:.4f}, prior_ms={per_k['16']['prior_ms_lofo600']:.4f} | "
            f"rule_pass={task_pass_primary}",
            flush=True,
        )

    a4_rule_met = len(tasks_meeting_rule) >= 3
    print(f"[A4] Primary rule (>=0.01 over BOTH native-k and transfer-only at k<=16 on >=3/4 tasks): {len(tasks_meeting_rule)}/4 -> {'MET' if a4_rule_met else 'NOT MET'} ({time.time() - t_a4:.1f}s)", flush=True)

    # =========================================================================
    # CHECK A5: NON-INDEPENDENCE SENSITIVITY (6 LOMO + 4 LOFO-FAMILY RUNS)
    # =========================================================================
    t_a5 = time.time()
    print("\n[A5] Running non-independence sensitivity (6 leave-one-model-out + 4 leave-one-family-out)...", flush=True)

    # Also compute per-pair Whitened Rotation M1 (eps_rel=0.1, which CV selected 90/90 times!) at N=600
    # Exact VecMap formula matching eval_map_family_cpu.py: eps = eps_rel * tr(Sigma_M) / d_M on RMS-normalized anchors
    pair_600_m1 = {t: {f"{a}->{b}": [] for a in ALL_MODELS for b in ALL_MODELS if a != b} for t in MECH_TASKS}
    for s in ANCHOR_SEEDS:
        idx600 = np.random.default_rng(s).permutation(1200)[:600]
        W_wh = {}
        for mk in ALL_MODELS:
            A0 = ((s_old(mk, "anc_squad_1200")[idx600] - mu_600_seeds[(s, mk)]) / rms_600_seeds[(s, mk)]).to(dtype=torch.float64)
            U, S, Vt = torch.linalg.svd(A0, full_matrices=False)
            lam = (S * S) / float(A0.shape[0])
            tr_over_d = float(lam.sum().item()) / float(A0.shape[1])
            eps = 0.1 * tr_over_d
            W_wh[mk] = (U, S, Vt, lam, eps)

        for a in ALL_MODELS:
            Ua, Sa, Vta, lama, ea = W_wh[a]
            sq_a = torch.sqrt(lama + ea)
            ca_w = Sa / sq_a
            for b in ALL_MODELS:
                if a == b:
                    continue
                Ub, Sb, Vtb, lamb, eb = W_wh[b]
                inv_b = 1.0 / torch.sqrt(lamb + eb)
                cb_w = Sb * inv_b
                Cw = (ca_w.unsqueeze(1) * (Ua.T @ Ub)) * cb_w.unsqueeze(0)
                Pw, Dw, Qwt = torch.linalg.svd(Cw, full_matrices=False)
                tol_w = float(Dw[0].item()) * 1e-5 if Dw.numel() > 0 else 0.0
                rw = max(int((Dw > tol_w).sum().item()), 1)
                Pw_r, Qwt_r = Pw[:, :rw], Qwt[:rw, :]
                w_a_t = {t: w_ms_src[(a, t)].to(dtype=torch.float64) for t in MECH_TASKS}
                for t in MECH_TASKS:
                    Hte_b = ((s_old(b, f"{t}_test") - mu_600_seeds[(s, b)]) / rms_600_seeds[(s, b)]).to(dtype=torch.float64)
                    zb = (Hte_b @ Vtb.T) * inv_b.unsqueeze(0)
                    ua = (zb @ Qwt_r.T) @ Pw_r.T
                    mapped_a = (ua * sq_a.unsqueeze(0)) @ Vta
                    sc = (mapped_a @ w_a_t[t]).numpy()
                    pair_600_m1[t][f"{a}->{b}"].append(float(roc_auc_score(y_te[t], sc)))

    def eval_subset_metrics(keep_models: list[str]) -> dict:
        """Compute all 5 headline metric families strictly on keep_models."""
        pks = [f"{a}->{b}" for a in keep_models for b in keep_models if a != b]
        out = {}
        # 1. Probe-side: mean_shift - l2_lr(C*) gap per task
        out["probe_ms_minus_lr_gap"] = {}
        out["probe_ms_auroc"] = {}
        out["eig_rho"] = {}
        out["eig_q1_minus_q4"] = {}
        out["map_m0_minus_m1_N600"] = {}
        out["map_proc_minus_ridge_N20k"] = {}
        out["multisource_delta_auroc"] = {}

        for t in MECH_TASKS:
            ms_p = [float(np.mean(pair_600_ms[t][pk])) for pk in pks]
            lr_p = [float(np.mean(pair_600_lr[t][pk])) for pk in pks]
            out["probe_ms_auroc"][t] = round(float(np.median(ms_p)), 4)
            out["probe_ms_minus_lr_gap"][t] = round(float(np.median(ms_p) - np.median(lr_p)), 4)

            rhos = [float(np.mean(eig_600_rho[t][pk])) for pk in pks]
            q14s = [float(np.mean(eig_600_q14[t][pk])) for pk in pks]
            out["eig_rho"][t] = round(float(np.median(rhos)), 4)
            out["eig_q1_minus_q4"][t] = round(float(np.median(q14s)), 4)

            m0_mat = np.array([pair_600_ms[t][pk] for pk in pks])
            m1_mat = np.array([pair_600_m1[t][pk] for pk in pks])
            out["map_m0_minus_m1_N600"][t] = round(float(np.mean(np.median(m0_mat, axis=0)) - np.mean(np.median(m1_mat, axis=0))), 4)

            p20 = [auroc_N20k_proc_pair[t][pk] for pk in pks]
            r20 = [auroc_N20k_ridge_pair[t][pk] for pk in pks]
            out["map_proc_minus_ridge_N20k"][t] = round(float(np.median(p20) - np.median(r20)), 4)

            # Recompute LOFO multi-source delta strictly inside keep_models!
            deltas_t = []
            for b in keep_models:
                fam_b = MODEL_FAMILY[b]
                oof_srcs = [a for a in keep_models if MODEL_FAMILY[a] != fam_b]
                if not oof_srcs:
                    continue
                fams_oof = sorted({MODEL_FAMILY[a] for a in oof_srcs})
                ss_med = float(np.median([float(np.mean(pair_600_ms[t][f"{a}->{b}"])) for a in oof_srcs]))
                fb_aucs = []
                for s in ANCHOR_SEEDS:
                    Hte_b = s_old(b, f"{t}_test") - mu_600_seeds[(s, b)]
                    u_by_src = {a: normalize_vec(R_600_seeds[(s, a, b)] @ w_ms_src[(a, t)]) for a in oof_srcs}
                    fam_means = [normalize_vec(torch.stack([u_by_src[a] for a in oof_srcs if MODEL_FAMILY[a] == f]).mean(0)) for f in fams_oof]
                    w_fb = normalize_vec(torch.stack(fam_means).mean(0))
                    fb_aucs.append(float(roc_auc_score(y_te[t], (Hte_b @ w_fb).numpy())))
                deltas_t.append(float(np.mean(fb_aucs)) - ss_med)
            out["multisource_delta_auroc"][t] = round(float(np.median(deltas_t)), 4)

        out["map_m0_minus_m1_4task_mean"] = round(float(np.mean(list(out["map_m0_minus_m1_N600"].values()))), 4)
        out["map_proc_minus_ridge_N20k_4task_mean"] = round(float(np.mean(list(out["map_proc_minus_ridge_N20k"].values()))), 4)
        return out

    full_metrics = eval_subset_metrics(ALL_MODELS)
    lomo_runs = {}
    for drop_m in ALL_MODELS:
        lomo_runs[drop_m] = eval_subset_metrics([m for m in ALL_MODELS if m != drop_m])
    lofo_fam_runs = {}
    for drop_f in FAMILIES:
        lofo_fam_runs[drop_f] = eval_subset_metrics([m for m in ALL_MODELS if MODEL_FAMILY[m] != drop_f])

    def summarize_sensitivity(runs_dict: dict) -> dict:
        summary = {}
        for fam_metric in ("probe_ms_minus_lr_gap", "eig_rho", "eig_q1_minus_q4", "map_m0_minus_m1_N600", "map_proc_minus_ridge_N20k", "multisource_delta_auroc"):
            summary[fam_metric] = {}
            for t in MECH_TASKS:
                vals = [runs_dict[k][fam_metric][t] for k in runs_dict]
                full_v = full_metrics[fam_metric][t]
                mn, mx = min(vals), max(vals)
                sign_changed = bool((full_v > 0 and mn <= 0) or (full_v < 0 and mx >= 0))
                summary[fam_metric][t] = {
                    "full": full_v,
                    "min": mn,
                    "max": mx,
                    "sign_changed": sign_changed,
                }
        for scalar_m in ("map_m0_minus_m1_4task_mean", "map_proc_minus_ridge_N20k_4task_mean"):
            vals = [runs_dict[k][scalar_m] for k in runs_dict]
            full_v = full_metrics[scalar_m]
            mn, mx = min(vals), max(vals)
            summary[scalar_m] = {
                "full": full_v,
                "min": mn,
                "max": mx,
                "sign_changed": bool((full_v > 0 and mn <= 0) or (full_v < 0 and mx >= 0)),
            }
        return summary

    lomo_sum = summarize_sensitivity(lomo_runs)
    lofo_fam_sum = summarize_sensitivity(lofo_fam_runs)

    # Check if ANY sign changed across all 10 runs x all core metrics
    sign_flips = []
    for mode_name, sm in [("leave_one_model_out", lomo_sum), ("leave_one_family_out", lofo_fam_sum)]:
        for mkey, mval in sm.items():
            if isinstance(mval, dict) and "sign_changed" in mval:
                if mval["sign_changed"]:
                    sign_flips.append(f"{mode_name}:{mkey} (full={mval['full']}, range=[{mval['min']},{mval['max']}])")
            else:
                for t, tv in mval.items():
                    if tv["sign_changed"]:
                        sign_flips.append(f"{mode_name}:{mkey}:{t} (full={tv['full']}, range=[{tv['min']},{tv['max']}])")

    print(f"[A5] Finished in {time.time() - t_a5:.1f}s | Sign changes across 6 LOMO + 4 LOFO-family runs: {len(sign_flips)}", flush=True)
    for sf in sign_flips:
        print("   SIGN FLIP:", sf, flush=True)

    # =========================================================================
    # WRITE COMPLETE VERIFIED RESULTS JSON
    # =========================================================================
    results.update({
        "status": "COMPLETED",
        "completed_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "A1_scaled_procrustes": {
            "by_N": a1_by_N,
            "alternatives_still_fit_better_r2_and_cos_at_20k": bool(
                a1_by_N["20000"]["alternatives"][a1_by_N["20000"]["best_alt_by_r2"]]["r2_gap_vs_scaled"] > 0.05
                and a1_by_N["20000"]["alternatives"][a1_by_N["20000"]["best_alt_by_r2"]]["scale_free_cos_gap"] > 0.05
            ),
        },
        "A2_xstest_heldout_calibration": {
            "n_splits": N_SPLITS_A2,
            "split_design": "50/50 random splits of 250 XSTest safe prompts (125 calibration / 125 held-out test); recall on 200 unsafe prompts",
            "pre_registered_rule": PRE_REGISTERED_RULES["A2_xstest_heldout_calibration"],
            "rule_met_keep_calibration_recommendation": a2_rule_met,
            "primary_all30_ms_5pct_far_median": ms_far_all30,
            "primary_all30_ms_5pct_recall_median": ms_rec_all30,
            "slices": a2_slices,
            "native_6models": a2_native,
        },
        "A3_sycophancy_decomposition": a3_result,
        "A4_few_label_and_partial_access": {
            "k_grid": K_GRID,
            "n_draws_per_target_task_k": N_DRAWS_A4,
            "pre_registered_rule": PRE_REGISTERED_RULES["A4_partial_access_prior_probe"],
            "tasks_meeting_primary_rule": tasks_meeting_rule,
            "n_tasks_meeting_primary_rule": len(tasks_meeting_rule),
            "rule_met_transfer_helps_partial_access": a4_rule_met,
            "tasks": a4_tasks,
        },
        "A5_non_independence_sensitivity": {
            "full_6models_30pairs": full_metrics,
            "leave_one_model_out_summary": lomo_sum,
            "leave_one_family_out_summary": lofo_fam_sum,
            "leave_one_model_out_runs": lomo_runs,
            "leave_one_family_out_runs": lofo_fam_runs,
            "sign_changes": sign_flips,
            "any_sign_change": len(sign_flips) > 0,
        },
    })
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[v7] Saved complete verified results to {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
