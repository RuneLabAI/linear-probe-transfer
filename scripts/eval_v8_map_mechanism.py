#!/usr/bin/env python3
"""
Stream 1 (Local CPU, $0.00) — Experiment 1: Map-Side Dissociation Mechanism (v8-icml2027)

Explains why Ridge (M2), Procrustes+ResMLP (M3), MLP (M4), and KRR-RBF (M5) beat
Scaled Procrustes (M0s) in anchor R^2 and scale-free cosine yet trail Orthogonal
Procrustes (M0) in probe transfer at both N=600 and N=20,000.

Measures across All-30 directed pairs, depth 0.6 -> 0.6, 4 mechanism tasks:
  1. Discriminative-direction preservation:
       - Linear maps (M0, M0s, M1, M2): cos(G_{B->A}^T w_A, w_B^native)
       - Nonlinear maps (M3, M4, M5): exact analytical Jacobian-mapped direction
         J_g(h_B)^T w_A (mean Jacobian direction cosine, pointwise cosine, & curvature)
  2. Held-out test Signal-to-Noise Ratio (SNR) & variance distortion:
       - SNR = |mu_{s,1} - mu_{s,0}| / sqrt(0.5 * (var_{s,1} + var_{s,0}))
       - Between-class separation, within-class projection std, & SNR ratio vs M0
  3. Singular-value shrinkage spectrum of M2 (Ridge) vs M0 (Procrustes) vs M1 (Whitened):
       - Anchor SVD quartile (Q1-Q4) shrinkage factors, effective rank, anchor variance share
         vs. task discriminative direction (w_B^native) energy share across Q1-Q4.

Pre-registered criterion (locked in D:/Plato's Key/results/pre_registered_v8_rules.json):
  Mechanism SUPPORTED iff M0 preserves higher probe-direction cosine (or higher held-out
  test SNR) than M2/M3/M4/M5 on >= 3/4 mechanism tasks (pair-cluster 95% bootstrap CIs > 0)
  despite lower anchor R^2/cosine.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import concurrent.futures
import datetime
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parent.parent
ACT_DIR = REPO_ROOT / "activations"
EXT_DIR = REPO_ROOT / "activations_v6"
OUT_JSON = REPO_ROOT / "results" / "v8_map_mechanism.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
SEEDS_600 = [42, 1337, 2026]
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def cos_vec(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def test_snr_stats(y: np.ndarray, s: np.ndarray) -> dict:
    s1 = s[y == 1]
    s0 = s[y == 0]
    sep = float(abs(s1.mean() - s0.mean()))
    signed_sep = float(s1.mean() - s0.mean())
    w_std = float(math.sqrt(0.5 * (float(np.var(s1, ddof=1)) + float(np.var(s0, ddof=1))) + 1e-12))
    snr = float(sep / w_std)
    signed_snr = float(signed_sep / w_std)
    return {
        "auroc": safe_auroc(y, s),
        "snr": snr,
        "signed_snr": signed_snr,
        "between_sep": sep,
        "within_std": w_std,
    }


def recon_metrics(Y_true: np.ndarray, Y_pred: np.ndarray) -> dict:
    diff = Y_true - Y_pred
    mse = float(np.mean(diff ** 2))
    var = float(np.mean((Y_true - Y_true.mean(0, keepdims=True)) ** 2))
    r2 = float(1.0 - mse / (var + 1e-12))
    num = np.sum(Y_true * Y_pred, axis=1)
    den = np.linalg.norm(Y_true, axis=1) * np.linalg.norm(Y_pred, axis=1) + 1e-12
    cos = float(np.mean(num / den))
    return {"val_r2": r2, "val_cos": cos, "val_mse": mse}


def gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    # Exact derivative of torch.nn.functional.gelu(x, approximate='none')
    inv_sqrt2 = 0.7071067811865476
    inv_sqrt2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + torch.erf(x * inv_sqrt2))
    pdf = inv_sqrt2pi * torch.exp(-0.5 * x * x)
    return cdf + x * pdf


class OneHiddenMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int, zero_init_out: bool):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, d_out)
        if zero_init_out:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def train_mlp_t2s(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    width: int,
    zero_init_out: bool,
    seed: int,
    n_epochs: int,
    batch_size: int,
    lr: float = 1e-3,
    wd: float = 1e-2,
) -> OneHiddenMLP:
    torch.manual_seed(seed)
    model = OneHiddenMLP(X_tr.shape[1], Y_tr.shape[1], width=width, zero_init_out=zero_init_out)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X_tr)
    Yt = torch.from_numpy(Y_tr)
    Xv = torch.from_numpy(X_val)
    Yv = torch.from_numpy(Y_val)
    n = Xt.shape[0]
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    g = torch.Generator().manual_seed(seed)

    for ep in range(n_epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
        if (ep + 1) % max(1, n_epochs // 6) == 0 or ep == n_epochs - 1:
            model.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(model(Xv), Yv).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def mlp_jacobian_directions(
    model: OneHiddenMLP,
    X_te: np.ndarray,
    w_a: np.ndarray,
    R_base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical J_g(x)^T w_a for every test point x in X_te, plus scores."""
    with torch.no_grad():
        Xt = torch.from_numpy(X_te)
        W1 = model.fc1.weight  # (H, d_B)
        b1 = model.fc1.bias    # (H,)
        W2 = model.fc2.weight  # (d_A, H)
        wa_t = torch.from_numpy(w_a.astype(np.float32))
        z1 = Xt @ W1.T + b1    # (n_te, H)
        g_out = model.fc2(F.gelu(z1))
        if R_base is not None:
            Rb_t = torch.from_numpy(R_base.astype(np.float32))
            base_out = Xt @ Rb_t.T
            scores = ((base_out + g_out) @ wa_t).numpy()
            base_dir = (Rb_t.T @ wa_t).unsqueeze(0)  # (1, d_B)
        else:
            scores = (g_out @ wa_t).numpy()
            base_dir = None
        # d/dx [w_a^T (W2 gelu(W1 x + b1))] = ((W2^T w_a) * gelu'(z1)) @ W1
        u = W2.T @ wa_t                          # (H,)
        grad_h = gelu_deriv(z1) * u.unsqueeze(0) # (n_te, H)
        jac = grad_h @ W1                        # (n_te, d_B)
        if base_dir is not None:
            jac = jac + base_dir
        return scores.astype(np.float64), jac.numpy().astype(np.float64)


def fit_krr_rbf(
    B_fit: np.ndarray,
    A_fit: np.ndarray,
    B_val: np.ndarray,
    A_val: np.ndarray,
    m_landmarks: int,
    seed: int,
) -> dict:
    """Exact KRR for N<=m_landmarks or Nystrom KRR for N>m_landmarks, tuned on B_val/A_val."""
    n = B_fit.shape[0]
    rng = np.random.default_rng(seed)
    if n <= m_landmarks:
        L = B_fit
        use_exact = True
    else:
        idx = rng.choice(n, size=m_landmarks, replace=False)
        L = B_fit[idx]
        use_exact = False

    # Estimate median pairwise squared distance on subsample
    sub = B_fit[: min(n, 600)]
    sq_sub = np.sum(sub ** 2, axis=1, keepdims=True)
    d2_sub = np.maximum(0.0, sq_sub + sq_sub.T - 2.0 * (sub @ sub.T))
    med_d2 = float(np.median(d2_sub[np.triu_indices(sub.shape[0], 1)]))
    med_sigma = math.sqrt(max(med_d2, 1e-6))

    # Precompute squared distances
    sq_L = np.sum(L ** 2, axis=1, keepdims=True).T  # (1, m)
    sq_fit = np.sum(B_fit ** 2, axis=1, keepdims=True)
    d2_fit_L = np.maximum(0.0, sq_fit + sq_L - 2.0 * (B_fit @ L.T))
    sq_val = np.sum(B_val ** 2, axis=1, keepdims=True)
    d2_val_L = np.maximum(0.0, sq_val + sq_L - 2.0 * (B_val @ L.T))

    best = None
    for sm in (0.5, 1.0, 2.0):
        sig = med_sigma * sm
        inv2s2 = 1.0 / (2.0 * sig * sig)
        K_val_L = np.exp(-d2_val_L * inv2s2).astype(np.float64)
        if use_exact:
            K_fit_L = np.exp(-d2_fit_L * inv2s2).astype(np.float64)
            eigvals, eigvecs = np.linalg.eigh(K_fit_L)
            eigvals = np.maximum(eigvals, 0.0)
            UtA = eigvecs.T @ A_fit.astype(np.float64)
            for lam in (1e-3, 1e-2, 1e-1, 1.0):
                alpha = eigvecs @ (UtA / (eigvals[:, None] + lam))
                pred_v = (K_val_L @ alpha).astype(np.float32)
                mse = float(np.mean((A_val - pred_v) ** 2))
                if best is None or mse < best["mse"]:
                    best = {"mse": mse, "sigma": sig, "lam": lam, "alpha": alpha.astype(np.float32), "L": L}
        else:
            # Exact eval_nonlinear_maps.py Nystrom KRR: scale lambda by N/m and match lambda grid [1e-4..100]
            K_fit_32 = np.exp(-d2_fit_L * inv2s2).astype(np.float32)
            K_mm = np.exp(-np.maximum(0.0, sq_L.T + sq_L - 2.0 * (L @ L.T)) * inv2s2).astype(np.float64)
            KtK = (K_fit_32.T @ K_fit_32).astype(np.float64)
            KtA = (K_fit_32.T @ A_fit).astype(np.float64)
            del K_fit_32
            n_scale = float(n) / float(L.shape[0])
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                alpha = np.linalg.solve(KtK + (lam * n_scale) * (K_mm + 1e-6 * np.eye(L.shape[0])), KtA)
                pred_v = (K_val_L @ alpha).astype(np.float32)
                mse = float(np.mean((A_val - pred_v) ** 2))
                if best is None or mse < best["mse"]:
                    best = {"mse": mse, "sigma": sig, "lam": lam, "alpha": alpha.astype(np.float32), "L": L}
    return best


def krr_jacobian_directions(krr: dict, X_te: np.ndarray, w_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical gradient of w_a^T sum_i k(x, l_i) alpha_i w.r.t. x."""
    L = krr["L"].astype(np.float64)             # (m, d_B)
    alpha = krr["alpha"].astype(np.float64)     # (m, d_A)
    sig = float(krr["sigma"])
    inv_s2 = 1.0 / (sig * sig)
    Xt = X_te.astype(np.float64)                # (n_te, d_B)
    sq_x = np.sum(Xt ** 2, axis=1, keepdims=True)
    sq_L = np.sum(L ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, sq_x + sq_L - 2.0 * (Xt @ L.T))
    K = np.exp(-0.5 * d2 * inv_s2)              # (n_te, m)
    c = alpha @ w_a.astype(np.float64)          # (m,)
    scores = K @ c                              # (n_te,)
    # grad_x [sum_i c_i k(x, l_i)] = -inv_s2 * sum_i c_i k(x, l_i) (x - l_i)
    #                              = -inv_s2 * ( (K @ c)[:, None] * x - (K * c[None, :]) @ L )
    Kc = K * c[None, :]
    jac = -inv_s2 * (scores[:, None] * Xt - (Kc @ L))
    return scores, jac


def eval_nonlinear_dir_metrics(jac: np.ndarray, w_b_nat: np.ndarray) -> dict:
    mean_dir = jac.mean(axis=0)
    norms = np.linalg.norm(jac, axis=1)
    pt_cos = (jac @ w_b_nat) / (norms + 1e-12)
    consistency = float(np.linalg.norm(mean_dir) / (float(np.mean(norms)) + 1e-12))
    return {
        "probe_cos": cos_vec(mean_dir, w_b_nat),
        "jac_pointwise_cos_mean": float(np.mean(pt_cos)),
        "jac_directional_consistency": consistency,
    }


def fit_linear_maps_t2s(
    B_fit: np.ndarray,
    A_fit: np.ndarray,
    B_val: np.ndarray,
    A_val: np.ndarray,
    include_m1: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit M0, M0s, (optional M1), and M2 in target B -> source A direction, plus spectrum diagnostics."""
    N, d_B = B_fit.shape
    d_A = A_fit.shape[1]

    # M0 Orthogonal Procrustes B -> A (QR in fp64 for N < min(d), cross-cov SVD for N >= min(d))
    if N < min(d_A, d_B):
        B64 = B_fit.astype(np.float64)
        A64 = A_fit.astype(np.float64)
        QB, RB = np.linalg.qr(B64.T, mode="reduced")
        QA, RA = np.linalg.qr(A64.T, mode="reduced")
        U_s, S_s, Vt_s = np.linalg.svd(RA @ RB.T, full_matrices=False)
        r = int(np.sum(S_s > 1e-5 * S_s[0]))
        R_m0 = (QA @ U_s[:, :r]) @ (Vt_s[:r, :] @ QB.T)  # (d_A, d_B)
        pred_fit_m0 = B64 @ R_m0.T
        s_star = float(np.sum(A64 * pred_fit_m0) / (np.sum(pred_fit_m0 ** 2) + 1e-12))
        Ub, sb, Vtb = np.linalg.svd(B64, full_matrices=False)
        AtUb = A64.T @ Ub  # (d_A, N)
        del B64, A64, pred_fit_m0
    else:
        # Memory-light exact cross-covariance formulation for large N (e.g. N=20,000)
        AtB = (A_fit.T @ B_fit).astype(np.float64)  # (d_A, d_B)
        BtB = (B_fit.T @ B_fit).astype(np.float64)  # (d_B, d_B)
        U_m, S_m, Vt_m = np.linalg.svd(AtB, full_matrices=False)
        r = int(np.sum(S_m > 1e-5 * S_m[0]))
        R_m0 = U_m[:, :r] @ Vt_m[:r, :]
        # Exact s* = <A, B R^T> / ||B R^T||_F^2 = tr(A^T B R^T) / tr(R B^T B R^T)
        s_star = float(np.sum(AtB * R_m0) / (np.sum((R_m0 @ BtB) * R_m0) + 1e-12))
        ev, evec = np.linalg.eigh(BtB)
        order = np.argsort(ev)[::-1]
        ev = np.maximum(ev[order], 0.0)
        sb = np.sqrt(ev)
        Vtb = evec[:, order].T  # (d_B, d_B)
        AtV = AtB @ Vtb.T       # (d_A, d_B)
        del BtB, AtB

    G_m0s = s_star * R_m0

    # Tune M2 Ridge lambda strictly on validation anchors (B_val, A_val)
    Bval64 = B_val.astype(np.float64)
    Aval64 = A_val.astype(np.float64)
    Bv_rot = Bval64 @ Vtb.T  # (n_val, r_b)
    best_lam, best_mse, best_G_m2 = None, float("inf"), None
    for lam in (1e-2, 1e-1, 1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0):
        if N <= d_B:
            filt = sb / (sb ** 2 + lam)
            pred_v = (Bv_rot * filt[None, :]) @ AtUb.T
        else:
            filt = 1.0 / (sb ** 2 + lam)
            pred_v = (Bv_rot * filt[None, :]) @ AtV.T
        mse = float(np.mean((Aval64 - pred_v) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
    if N <= d_B:
        filt = sb / (sb ** 2 + best_lam)
        G_m2 = (AtUb * filt[None, :]) @ Vtb
    else:
        filt = 1.0 / (sb ** 2 + best_lam)
        G_m2 = (AtV * filt[None, :]) @ Vtb

    maps = {
        "M0_procrustes": R_m0.astype(np.float32),
        "M0s_scaled_procrustes": G_m0s.astype(np.float32),
        "M2_ridge": G_m2.astype(np.float32),
    }

    # Optional M1 Whitened Rotation (N=600, eps_rel=0.1 matching CV-selected optimum on 90/90 fits)
    if include_m1:
        eps_rel = 0.1
        # Sigma_B = B^T B / N, Sigma_A = A^T A / N
        Ua, sa, Vta = np.linalg.svd(A_fit.astype(np.float64), full_matrices=False)
        lam_b = (sb ** 2) / N
        lam_a = (sa ** 2) / N
        eb = eps_rel * float(np.sum(lam_b) / d_B)
        ea = eps_rel * float(np.sum(lam_a) / d_A)
        # Apply Sigma_B^{-1/2} on B64: in subspace Vtb, scale by (lam_b+eb)^(-1/2), orthogonal by eb^(-1/2)
        Bw_sub = (Ub * (sb / np.sqrt(lam_b + eb))[None, :])  # coords in Vtb
        Aw_sub = (Ua * (sa / np.sqrt(lam_a + ea))[None, :])  # coords in Vta
        # Whitened cross-cov SVD: Aw^T Bw = Vta^T (Aw_sub^T Bw_sub) Vtb
        Uw, Sw, Vtw = np.linalg.svd(Aw_sub.T @ Bw_sub, full_matrices=False)
        rw = int(np.sum(Sw > 1e-5 * Sw[0]))
        # Dense M1 matrix: Sigma_A^{1/2} R_w Sigma_B^{-1/2}
        # Since R_w lives strictly in Vta x Vtb span:
        left = Vta.T * np.sqrt(lam_a + ea)[None, :]
        right = Vtb * (1.0 / np.sqrt(lam_b + eb))[:, None]
        G_m1 = (left @ Uw[:, :rw]) @ (Vtw[:rw, :] @ right)
        maps["M1_whitened"] = G_m1.astype(np.float32)

    # Anchor SVD spectrum & Ridge shrinkage quartiles (non-zero modes s_i > 1e-6 * s_0)
    nz = sb > 1e-6 * sb[0]
    s_nz = sb[nz]
    V_nz = Vtb[nz]  # (r_nz, d_B)
    r_nz = len(s_nz)
    shrink_factors = (s_nz ** 2) / (s_nz ** 2 + best_lam)
    var_weights = (s_nz ** 2) / (float(np.sum(s_nz ** 2)) + 1e-12)
    q_edges = np.linspace(0, r_nz, 5, dtype=int)
    q_shrink = [float(np.mean(shrink_factors[q_edges[q] : q_edges[q + 1]])) for q in range(4)]
    q_anc_var = [float(np.sum(var_weights[q_edges[q] : q_edges[q + 1]])) for q in range(4)]

    # Effective rank (Roy & Vetterli entropy effective rank) of M2 vs M0
    sv_m2 = np.linalg.svd(G_m2, compute_uv=False)
    sv_m2 = sv_m2[sv_m2 > 1e-9]
    p_m2 = sv_m2 / np.sum(sv_m2)
    eff_rank_m2 = float(math.exp(-float(np.sum(p_m2 * np.log(p_m2 + 1e-15)))))
    eff_rank_m0 = float(r)

    spec_info = {
        "s_star": s_star,
        "ridge_lambda": best_lam,
        "r_m0": r,
        "r_b_nz": r_nz,
        "eff_rank_m0": eff_rank_m0,
        "eff_rank_m2": eff_rank_m2,
        "eff_rank_ratio_m2_over_m0": float(eff_rank_m2 / max(eff_rank_m0, 1.0)),
        "ridge_q_shrinkage": q_shrink,
        "anchor_q_var_share": q_anc_var,
        "V_nz": V_nz,
        "q_edges": q_edges,
    }
    return maps, spec_info


# Global shared read-only state per worker process (loaded once per worker)
_STATE: dict = {}


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    torch.set_num_threads(8)

    sp_svop = json.load(gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8"))
    sp_v6 = json.load(gzip.open(EXT_DIR / "splits_v6_extras.json.gz", "rt", encoding="utf-8"))

    svop_data = {}
    ext_data = {}
    for mk in MODELS:
        z1 = np.load(ACT_DIR / f"states_{mk}_fp16.npz", allow_pickle=True)
        sl1 = json.loads(str(z1["meta_json"]))["slices"]
        h06 = z1["H"][1].astype(np.float16, copy=True)  # keep fp16 in RAM (~2x smaller)
        svop_data[mk] = (h06, sl1)
        z1.close()

        z2 = np.load(EXT_DIR / f"extras_v6_{mk}_fp16.npz", allow_pickle=True)
        sl2 = json.loads(str(z2["meta_json"]))["slices"]
        e06 = z2["H"].astype(np.float16, copy=True)
        ext_data[mk] = (e06, sl2)
        z2.close()

    # Precompute unit-normalized native mean_shift probes w_M for every model & task
    native_w = {}
    task_y_te = {}
    for t in TASKS:
        y_tr = np.asarray(sp_svop["tasks"][t]["train_labels"], dtype=np.int64)
        y_te = np.asarray(sp_svop["tasks"][t]["test_labels"], dtype=np.int64)
        task_y_te[t] = y_te
        for mk in MODELS:
            h, sl = svop_data[mk]
            a0, a1 = sl[f"{t}_train"]
            Xtr = h[a0:a1].astype(np.float32)
            dm = Xtr[y_tr == 1].mean(axis=0) - Xtr[y_tr == 0].mean(axis=0)
            native_w[(mk, t)] = (dm / (np.linalg.norm(dm) + 1e-12)).astype(np.float64)

    _STATE["svop"] = svop_data
    _STATE["ext"] = ext_data
    _STATE["perm1200"] = np.asarray(sp_v6["existing_1200_perm42"], dtype=np.int64)
    _STATE["native_w"] = native_w
    _STATE["task_y_te"] = task_y_te


def _get_block(src_dict: dict, mk: str, key: str) -> np.ndarray:
    arr, sl = src_dict[mk]
    i0, i1 = sl[key]
    return arr[i0:i1].astype(np.float32)


def process_pair(pair: tuple[str, str]) -> dict:
    a, b = pair
    t0 = time.time()
    svop = _STATE["svop"]
    ext = _STATE["ext"]
    native_w = _STATE["native_w"]
    task_y_te = _STATE["task_y_te"]
    perm1200 = _STATE["perm1200"]

    anc1200_a = _get_block(svop, a, "anc_squad_1200")
    anc1200_b = _get_block(svop, b, "anc_squad_1200")
    val_a_raw = _get_block(ext, a, "val_1000")
    val_b_raw = _get_block(ext, b, "val_1000")
    extra_a = _get_block(ext, a, "anc_extra_18800")
    extra_b = _get_block(ext, b, "anc_extra_18800")

    pair_out = {"pair": f"{a}->{b}", "N600": {}, "N20000": {}}

    # ==================== REGIME A: N = 600 (3 seeds, M0..M5 + M1) ====================
    for seed in SEEDS_600:
        rng = np.random.default_rng(seed)
        idx600 = rng.permutation(1200)[:600]
        A_raw = anc1200_a[idx600]
        B_raw = anc1200_b[idx600]
        mu_a = A_raw.mean(axis=0, keepdims=True)
        mu_b = B_raw.mean(axis=0, keepdims=True)
        rms_a = float(np.sqrt(np.mean((A_raw - mu_a) ** 2)))
        rms_b = float(np.sqrt(np.mean((B_raw - mu_b) ** 2)))
        A_n = ((A_raw - mu_a) / rms_a).astype(np.float32)
        B_n = ((B_raw - mu_b) / rms_b).astype(np.float32)
        Av_n = ((val_a_raw - mu_a) / rms_a).astype(np.float32)
        Bv_n = ((val_b_raw - mu_b) / rms_b).astype(np.float32)

        lin_maps, spec = fit_linear_maps_t2s(B_n, A_n, Bv_n, Av_n, include_m1=True)
        R_m0 = lin_maps["M0_procrustes"]

        # Nonlinear maps at N=600 (width 256, exact KRR m=600)
        res_target_tr = A_n - (B_n @ R_m0.T)
        res_target_val = Av_n - (Bv_n @ R_m0.T)
        m3 = train_mlp_t2s(B_n, res_target_tr, Bv_n, res_target_val, width=256, zero_init_out=True, seed=seed, n_epochs=60, batch_size=64)
        m4 = train_mlp_t2s(B_n, A_n, Bv_n, Av_n, width=256, zero_init_out=False, seed=seed, n_epochs=60, batch_size=64)
        krr = fit_krr_rbf(B_n, A_n, Bv_n, Av_n, m_landmarks=600, seed=seed)

        # Validation reconstruction metrics
        rec = {}
        for mname, G in lin_maps.items():
            rec[mname] = recon_metrics(Av_n, Bv_n @ G.T)
        with torch.no_grad():
            rec["M3_res_mlp"] = recon_metrics(Av_n, (Bv_n @ R_m0.T) + m3(torch.from_numpy(Bv_n)).numpy())
            rec["M4_mlp_scratch"] = recon_metrics(Av_n, m4(torch.from_numpy(Bv_n)).numpy())
        # KRR val recon
        L_k = krr["L"].astype(np.float64)
        sq_v = np.sum(Bv_n.astype(np.float64) ** 2, axis=1, keepdims=True)
        sq_L = np.sum(L_k ** 2, axis=1, keepdims=True).T
        Kv = np.exp(-np.maximum(0.0, sq_v + sq_L - 2.0 * (Bv_n.astype(np.float64) @ L_k.T)) / (2.0 * krr["sigma"] ** 2))
        rec["M5_krr_rbf"] = recon_metrics(Av_n, (Kv @ krr["alpha"].astype(np.float64)).astype(np.float32))

        # Per-task probe-direction cosine, SNR, and task-direction energy in anchor Q1-Q4
        V_nz = spec["V_nz"]
        q_edges = spec["q_edges"]
        tasks_res = {}
        for t in TASKS:
            w_a = native_w[(a, t)]
            w_b = native_w[(b, t)]
            y_te = task_y_te[t]
            Xte_b = ((_get_block(svop, b, f"{t}_test") - mu_b) / rms_b).astype(np.float32)

            # Energy of target native discriminative direction w_b across anchor Q1-Q4 + outside anchor span
            proj_q = V_nz @ w_b  # (r_nz,)
            e_q = [float(np.sum(proj_q[q_edges[q] : q_edges[q + 1]] ** 2)) for q in range(4)]
            e_out = float(max(0.0, 1.0 - sum(e_q)))

            t_maps = {}
            for mname, G in lin_maps.items():
                G64 = G.astype(np.float64)
                w_eff = G64.T @ w_a
                s_te = Xte_b.astype(np.float64) @ w_eff
                st = test_snr_stats(y_te, s_te)
                st["probe_cos"] = cos_vec(w_eff, w_b)
                st["jac_directional_consistency"] = 1.0
                t_maps[mname] = st

            s_m3, jac_m3 = mlp_jacobian_directions(m3, Xte_b, w_a, R_base=R_m0)
            st3 = test_snr_stats(y_te, s_m3)
            st3.update(eval_nonlinear_dir_metrics(jac_m3, w_b))
            t_maps["M3_res_mlp"] = st3

            s_m4, jac_m4 = mlp_jacobian_directions(m4, Xte_b, w_a, R_base=None)
            st4 = test_snr_stats(y_te, s_m4)
            st4.update(eval_nonlinear_dir_metrics(jac_m4, w_b))
            t_maps["M4_mlp_scratch"] = st4

            s_m5, jac_m5 = krr_jacobian_directions(krr, Xte_b, w_a)
            st5 = test_snr_stats(y_te, s_m5)
            st5.update(eval_nonlinear_dir_metrics(jac_m5, w_b))
            t_maps["M5_krr_rbf"] = st5

            tasks_res[t] = {
                "maps": t_maps,
                "native_wb_anchor_q_energy": e_q,
                "native_wb_outside_anchor_span_energy": e_out,
            }

        pair_out["N600"][str(seed)] = {
            "recon": rec,
            "spectrum": {k: v for k, v in spec.items() if k not in ("V_nz", "q_edges")},
            "tasks": tasks_res,
        }

    # ==================== REGIME B: N = 20,000 (seed 42, M0, M0s, M2, M3, M4, M5) ====================
    A20_raw = np.concatenate([anc1200_a[perm1200], extra_a], axis=0)
    B20_raw = np.concatenate([anc1200_b[perm1200], extra_b], axis=0)
    mu_a20 = A20_raw.mean(axis=0, keepdims=True)
    mu_b20 = B20_raw.mean(axis=0, keepdims=True)
    rms_a20 = float(np.sqrt(np.mean((A20_raw - mu_a20) ** 2)))
    rms_b20 = float(np.sqrt(np.mean((B20_raw - mu_b20) ** 2)))
    A20_n = ((A20_raw - mu_a20) / rms_a20).astype(np.float32)
    B20_n = ((B20_raw - mu_b20) / rms_b20).astype(np.float32)
    del A20_raw, B20_raw
    Av20_n = ((val_a_raw - mu_a20) / rms_a20).astype(np.float32)
    Bv20_n = ((val_b_raw - mu_b20) / rms_b20).astype(np.float32)

    lin20, spec20 = fit_linear_maps_t2s(B20_n, A20_n, Bv20_n, Av20_n, include_m1=False)
    R20 = lin20["M0_procrustes"]

    res20_tr = A20_n - (B20_n @ R20.T)
    res20_val = Av20_n - (Bv20_n @ R20.T)
    m3_20 = train_mlp_t2s(B20_n, res20_tr, Bv20_n, res20_val, width=1024, zero_init_out=True, seed=42, n_epochs=18, batch_size=512)
    del res20_tr, res20_val
    m4_20 = train_mlp_t2s(B20_n, A20_n, Bv20_n, Av20_n, width=1024, zero_init_out=False, seed=42, n_epochs=18, batch_size=512)
    krr20 = fit_krr_rbf(B20_n, A20_n, Bv20_n, Av20_n, m_landmarks=2000, seed=42)
    del A20_n, B20_n

    rec20 = {}
    for mname, G in lin20.items():
        rec20[mname] = recon_metrics(Av20_n, Bv20_n @ G.T)
    with torch.no_grad():
        rec20["M3_res_mlp"] = recon_metrics(Av20_n, (Bv20_n @ R20.T) + m3_20(torch.from_numpy(Bv20_n)).numpy())
        rec20["M4_mlp_scratch"] = recon_metrics(Av20_n, m4_20(torch.from_numpy(Bv20_n)).numpy())
    L20 = krr20["L"].astype(np.float64)
    sq_v20 = np.sum(Bv20_n.astype(np.float64) ** 2, axis=1, keepdims=True)
    sq_L20 = np.sum(L20 ** 2, axis=1, keepdims=True).T
    Kv20 = np.exp(-np.maximum(0.0, sq_v20 + sq_L20 - 2.0 * (Bv20_n.astype(np.float64) @ L20.T)) / (2.0 * krr20["sigma"] ** 2))
    rec20["M5_krr_rbf"] = recon_metrics(Av20_n, (Kv20 @ krr20["alpha"].astype(np.float64)).astype(np.float32))

    V_nz20 = spec20["V_nz"]
    q_edges20 = spec20["q_edges"]
    tasks20 = {}
    for t in TASKS:
        w_a = native_w[(a, t)]
        w_b = native_w[(b, t)]
        y_te = task_y_te[t]
        Xte_b = ((_get_block(svop, b, f"{t}_test") - mu_b20) / rms_b20).astype(np.float32)

        proj_q = V_nz20 @ w_b
        e_q = [float(np.sum(proj_q[q_edges20[q] : q_edges20[q + 1]] ** 2)) for q in range(4)]
        e_out = float(max(0.0, 1.0 - sum(e_q)))

        t_maps = {}
        for mname, G in lin20.items():
            G64 = G.astype(np.float64)
            w_eff = G64.T @ w_a
            s_te = Xte_b.astype(np.float64) @ w_eff
            st = test_snr_stats(y_te, s_te)
            st["probe_cos"] = cos_vec(w_eff, w_b)
            st["jac_directional_consistency"] = 1.0
            t_maps[mname] = st

        s_m3, jac_m3 = mlp_jacobian_directions(m3_20, Xte_b, w_a, R_base=R20)
        st3 = test_snr_stats(y_te, s_m3)
        st3.update(eval_nonlinear_dir_metrics(jac_m3, w_b))
        t_maps["M3_res_mlp"] = st3

        s_m4, jac_m4 = mlp_jacobian_directions(m4_20, Xte_b, w_a, R_base=None)
        st4 = test_snr_stats(y_te, s_m4)
        st4.update(eval_nonlinear_dir_metrics(jac_m4, w_b))
        t_maps["M4_mlp_scratch"] = st4

        s_m5, jac_m5 = krr_jacobian_directions(krr20, Xte_b, w_a)
        st5 = test_snr_stats(y_te, s_m5)
        st5.update(eval_nonlinear_dir_metrics(jac_m5, w_b))
        t_maps["M5_krr_rbf"] = st5

        tasks20[t] = {
            "maps": t_maps,
            "native_wb_anchor_q_energy": e_q,
            "native_wb_outside_anchor_span_energy": e_out,
        }

    pair_out["N20000"]["42"] = {
        "recon": rec20,
        "spectrum": {k: v for k, v in spec20.items() if k not in ("V_nz", "q_edges")},
        "tasks": tasks20,
    }
    pair_out["elapsed_s"] = round(time.time() - t0, 2)
    return pair_out


def pair_cluster_boot_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, list[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.median(arr)), [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def aggregate_regime(pair_results: list[dict], regime_key: str, seeds: list[int], map_names: list[str]) -> dict:
    out = {"recon": {}, "spectrum": {}, "by_task": {}, "four_task_mean": {}, "deltas_m0_minus_alt": {}}

    # Recon summary
    for m in map_names:
        r2s, coss = [], []
        for pr in pair_results:
            r2s.append(float(np.mean([pr[regime_key][str(s)]["recon"][m]["val_r2"] for s in seeds])))
            coss.append(float(np.mean([pr[regime_key][str(s)]["recon"][m]["val_cos"] for s in seeds])))
        out["recon"][m] = {"val_r2_median": round(float(np.median(r2s)), 4), "val_cos_median": round(float(np.median(coss)), 4)}

    # Spectrum summary
    eff_ratios = [float(np.mean([pr[regime_key][str(s)]["spectrum"]["eff_rank_ratio_m2_over_m0"] for s in seeds])) for pr in pair_results]
    q_sh = np.median([[np.mean([pr[regime_key][str(s)]["spectrum"]["ridge_q_shrinkage"][q] for s in seeds]) for q in range(4)] for pr in pair_results], axis=0)
    q_av = np.median([[np.mean([pr[regime_key][str(s)]["spectrum"]["anchor_q_var_share"][q] for s in seeds]) for q in range(4)] for pr in pair_results], axis=0)
    lams = [float(np.median([pr[regime_key][str(s)]["spectrum"]["ridge_lambda"] for s in seeds])) for pr in pair_results]
    s_stars = [float(np.mean([pr[regime_key][str(s)]["spectrum"]["s_star"] for s in seeds])) for pr in pair_results]
    out["spectrum"] = {
        "median_s_star": round(float(np.median(s_stars)), 4),
        "median_ridge_lambda": round(float(np.median(lams)), 4),
        "eff_rank_ratio_m2_over_m0_median": round(float(np.median(eff_ratios)), 4),
        "ridge_q1_to_q4_shrinkage_median": [round(float(x), 4) for x in q_sh],
        "anchor_q1_to_q4_var_share_median": [round(float(x), 4) for x in q_av],
    }

    # Per-task metrics & M0 - alt deltas
    for t in TASKS:
        out["by_task"][t] = {"maps": {}, "native_wb_anchor_q_energy_median": [], "native_wb_outside_span_energy_median": 0.0}
        q_e = np.median([[np.mean([pr[regime_key][str(s)]["tasks"][t]["native_wb_anchor_q_energy"][q] for s in seeds]) for q in range(4)] for pr in pair_results], axis=0)
        e_out = float(np.median([np.mean([pr[regime_key][str(s)]["tasks"][t]["native_wb_outside_anchor_span_energy"] for s in seeds]) for pr in pair_results]))
        out["by_task"][t]["native_wb_anchor_q_energy_median"] = [round(float(x), 4) for x in q_e]
        out["by_task"][t]["native_wb_outside_span_energy_median"] = round(e_out, 4)

        for m in map_names:
            aucs = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["auroc"] for s in seeds])) for pr in pair_results]
            coss = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["probe_cos"] for s in seeds])) for pr in pair_results]
            snrs = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["snr"] for s in seeds])) for pr in pair_results]
            seps = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["between_sep"] for s in seeds])) for pr in pair_results]
            stds = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["within_std"] for s in seeds])) for pr in pair_results]
            cons = [float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][m]["jac_directional_consistency"] for s in seeds])) for pr in pair_results]
            out["by_task"][t]["maps"][m] = {
                "auroc_median": round(float(np.median(aucs)), 4),
                "probe_cos_median": round(float(np.median(coss)), 4),
                "snr_median": round(float(np.median(snrs)), 4),
                "between_sep_median": round(float(np.median(seps)), 4),
                "within_std_median": round(float(np.median(stds)), 4),
                "jac_consistency_median": round(float(np.median(cons)), 4),
            }

    # 4-task means per map
    for m in map_names:
        out["four_task_mean"][m] = {
            k: round(float(np.mean([out["by_task"][t]["maps"][m][k] for t in TASKS])), 4)
            for k in ("auroc_median", "probe_cos_median", "snr_median", "jac_consistency_median")
        }

    # Deltas M0 - alt with pair-cluster 95% CIs
    for alt in [m for m in map_names if m != "M0_procrustes"]:
        out["deltas_m0_minus_alt"][alt] = {"by_task": {}, "n_tasks_cos_ci_gt_0": 0, "n_tasks_snr_ci_gt_0": 0, "n_tasks_either_ci_gt_0": 0}
        for t in TASKS:
            d_auc, d_cos, d_snr = [], [], []
            for pr in pair_results:
                m0_a = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"]["M0_procrustes"]["auroc"] for s in seeds]))
                al_a = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][alt]["auroc"] for s in seeds]))
                m0_c = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"]["M0_procrustes"]["probe_cos"] for s in seeds]))
                al_c = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][alt]["probe_cos"] for s in seeds]))
                m0_s = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"]["M0_procrustes"]["snr"] for s in seeds]))
                al_s = float(np.mean([pr[regime_key][str(s)]["tasks"][t]["maps"][alt]["snr"] for s in seeds]))
                d_auc.append(m0_a - al_a)
                d_cos.append(m0_c - al_c)
                d_snr.append(m0_s - al_s)
            med_a, ci_a = pair_cluster_boot_ci(d_auc)
            med_c, ci_c = pair_cluster_boot_ci(d_cos)
            med_s, ci_s = pair_cluster_boot_ci(d_snr)
            cos_pos = ci_c[0] > 0.0
            snr_pos = ci_s[0] > 0.0
            if cos_pos:
                out["deltas_m0_minus_alt"][alt]["n_tasks_cos_ci_gt_0"] += 1
            if snr_pos:
                out["deltas_m0_minus_alt"][alt]["n_tasks_snr_ci_gt_0"] += 1
            if cos_pos or snr_pos:
                out["deltas_m0_minus_alt"][alt]["n_tasks_either_ci_gt_0"] += 1
            out["deltas_m0_minus_alt"][alt]["by_task"][t] = {
                "delta_auroc": round(med_a, 4), "delta_auroc_ci95": [round(x, 4) for x in ci_a],
                "delta_probe_cos": round(med_c, 4), "delta_probe_cos_ci95": [round(x, 4) for x in ci_c],
                "delta_snr": round(med_s, 4), "delta_snr_ci95": [round(x, 4) for x in ci_s],
            }
    return out


def main() -> None:
    t_start = time.time()
    n_workers = 4
    print(f"[exp1_map_mech] Starting All-30 Map-Side Dissociation Mechanism on {n_workers} workers (OMP=8, fp16 RAM)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futs = {ex.submit(process_pair, p): p for p in PAIRS}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if idx % 5 == 0 or idx == len(PAIRS):
                print(f"  completed {idx}/{len(PAIRS)} pairs ({r['pair']} in {r['elapsed_s']}s, wall={time.time()-t_start:.1f}s)", flush=True)

    results.sort(key=lambda x: x["pair"])
    maps_600 = ["M0_procrustes", "M0s_scaled_procrustes", "M1_whitened", "M2_ridge", "M3_res_mlp", "M4_mlp_scratch", "M5_krr_rbf"]
    maps_20k = ["M0_procrustes", "M0s_scaled_procrustes", "M2_ridge", "M3_res_mlp", "M4_mlp_scratch", "M5_krr_rbf"]

    agg600 = aggregate_regime(results, "N600", SEEDS_600, maps_600)
    agg20k = aggregate_regime(results, "N20000", [42], maps_20k)

    # Evaluate pre-registered criterion across M2, M3, M4, M5
    alts_req = ["M2_ridge", "M3_res_mlp", "M4_mlp_scratch", "M5_krr_rbf"]
    pass_600 = {a: (agg600["deltas_m0_minus_alt"][a]["n_tasks_cos_ci_gt_0"] >= 3 or agg600["deltas_m0_minus_alt"][a]["n_tasks_snr_ci_gt_0"] >= 3) for a in alts_req}
    pass_20k = {a: (agg20k["deltas_m0_minus_alt"][a]["n_tasks_cos_ci_gt_0"] >= 3 or agg20k["deltas_m0_minus_alt"][a]["n_tasks_snr_ci_gt_0"] >= 3) for a in alts_req}

    summary = {
        "experiment": "v8_exp1_map_side_dissociation_mechanism",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.time() - t_start, 2),
        "compute": f"local CPU ({n_workers} workers x 4 OMP threads, $0.00)",
        "depth": 0.6,
        "n_pairs": len(PAIRS),
        "tasks": TASKS,
        "pre_registered_criterion": (
            "Mechanism SUPPORTED iff M0 preserves higher probe-direction cosine (or higher held-out "
            "test SNR) than M2/M3/M4/M5 on >= 3/4 mechanism tasks (pair-cluster 95% bootstrap CIs > 0) "
            "despite lower anchor R^2/cosine."
        ),
        "verdict": {
            "N600_all4_alts_met": all(pass_600.values()),
            "N600_per_alt_met": pass_600,
            "N20000_all4_alts_met": all(pass_20k.values()),
            "N20000_per_alt_met": pass_20k,
        },
        "by_N": {
            "600": agg600,
            "20000": agg20k,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[exp1_map_mech] DONE in {summary['wall_seconds']}s -> {OUT_JSON}", flush=True)
    print("Verdict N=600:", summary["verdict"]["N600_per_alt_met"])
    print("Verdict N=20k:", summary["verdict"]["N20000_per_alt_met"])
    for reg_lbl, agg in [("N=600", agg600), ("N=20k", agg20k)]:
        print(f"\n--- {reg_lbl} 4-Task Means ---")
        for m, vals in agg["four_task_mean"].items():
            r2 = agg["recon"][m]["val_r2_median"]
            rc = agg["recon"][m]["val_cos_median"]
            print(f"  {m:22s}: ValR2={r2:.4f} ValCos={rc:.4f} | AUROC={vals['auroc_median']:.4f} ProbeCos={vals['probe_cos_median']:.4f} SNR={vals['snr_median']:.4f} JacCons={vals['jac_consistency_median']:.4f}")


if __name__ == "__main__":
    main()
