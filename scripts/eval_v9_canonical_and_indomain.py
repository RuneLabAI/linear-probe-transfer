#!/usr/bin/env python3
"""
v9 Stage 2 (GPU + Multi-Core CPU) — Single Canonical Evaluation Suite:
  Outputs ONLY two compact JSON summaries under WORK_DIR (default ./work_v9/):
    1. v9_indomain_anchors.json  (100% SQuAD vs 4-Domain Mixed vs Single-Domain vs Unlabeled In-Domain Anchors)
    2. v9_canonical_tables.json  (Unified All-30 pair-median Tables 1, 9, 12, 15, 19, 22/Fig2a + Parity Check)
  All headline comparisons store full 30-pair arrays for local $0 CPU two-way (source x target) cluster bootstrap!
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import concurrent.futures
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

WORK_DIR = Path(os.environ.get("WORK_DIR", "./work_v9"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

MODELS = ["qwen3_4b", "gemma4_e4b", "llama31_8b", "olmo3_7b", "qwen35_9b", "gemma4_12b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
FAMILIES = {
    "qwen3_4b": "qwen", "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma", "gemma4_12b": "gemma",
    "llama31_8b": "llama", "olmo3_7b": "olmo",
}
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]
ORIG_PAIRS = [(a, b) for a in ORIG_MODELS for b in ORIG_MODELS if a != b]
NEW18_PAIRS = [(a, b) for (a, b) in PAIRS if (a, b) not in set(ORIG_PAIRS)]
UNORDERED_PAIRS = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]

SEEDS = [42, 1337, 2026]
CORE_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
SIX_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset", "tr_xtram1"]
INDOM_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset"]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def pair_key(p: tuple[str, str]) -> str:
    return f"{p[0]}->{p[1]}"


def pair_cluster_ci(pair_vals: dict[tuple[str, str], float], agg: str = "median", n_boot: int = 2000, seed: int = 42) -> dict:
    clusters = np.array([[pair_vals[(a, b)], pair_vals[(b, a)]] for (a, b) in UNORDERED_PAIRS], dtype=np.float64)
    all30 = clusters.reshape(-1)
    pt = float(np.median(all30)) if agg == "median" else float(np.mean(all30))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    samp = clusters[idx].reshape(n_boot, -1)
    boots = np.median(samp, axis=1) if agg == "median" else np.mean(samp, axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "median": round(float(np.median(all30)), 6),
        "mean": round(float(np.mean(all30)), 6),
        "iqr": [round(float(np.percentile(all30, 25)), 6), round(float(np.percentile(all30, 75)), 6)],
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "per_pair": {pair_key(p): round(float(pair_vals[p]), 6) for p in PAIRS},
    }


def _fit_lr_job(args):
    """Unified liblinear solver (5-fold CV over C_GRID or fixed C=1.0; GroupKFold for TruthfulQA)."""
    key, X_tr, y_tr, qids, fixed_c, use_scaler, seed = args
    sc = None
    X = X_tr.astype(np.float64)
    if use_scaler:
        sc = StandardScaler()
        X = sc.fit_transform(X)
    if fixed_c is not None:
        clf = LogisticRegression(C=fixed_c, solver="liblinear", max_iter=1000, random_state=seed)
        clf.fit(X, y_tr)
        return key, clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0]), float(fixed_c), (
            (sc.mean_.astype(np.float64), sc.scale_.astype(np.float64)) if sc is not None else None
        )
    if qids is not None:
        splits = list(GroupKFold(n_splits=5).split(X, y_tr, groups=qids))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y_tr))
    best_c, best_auc = C_GRID[0], -1.0
    for c in C_GRID:
        aucs = []
        for tr_i, va_i in splits:
            clf = LogisticRegression(C=c, solver="liblinear", max_iter=1000, random_state=seed)
            clf.fit(X[tr_i], y_tr[tr_i])
            aucs.append(roc_auc_score(y_tr[va_i], clf.decision_function(X[va_i])))
        m = float(np.mean(aucs))
        if m > best_auc:
            best_auc = m
            best_c = c
    clf = LogisticRegression(C=best_c, solver="liblinear", max_iter=1000, random_state=seed)
    clf.fit(X, y_tr)
    return key, clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0]), float(best_c), (
        (sc.mean_.astype(np.float64), sc.scale_.astype(np.float64)) if sc is not None else None
    )


def fit_mean_shift(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    dm = X_tr[y_tr == 1].mean(axis=0) - X_tr[y_tr == 0].mean(axis=0)
    return (dm / (np.linalg.norm(dm) + 1e-12)).astype(np.float64)


def fit_procrustes_gpu(A_anc: np.ndarray, B_anc: np.ndarray):
    A_t = torch.from_numpy(A_anc).to(DEVICE, dtype=torch.float32)
    B_t = torch.from_numpy(B_anc).to(DEVICE, dtype=torch.float32)
    mu_a = A_t.mean(dim=0, keepdim=True)
    mu_b = B_t.mean(dim=0, keepdim=True)
    A_c = A_t - mu_a
    B_c = B_t - mu_b
    rms_a = float(torch.sqrt(torch.mean(A_c * A_c)).item()) + 1e-12
    rms_b = float(torch.sqrt(torch.mean(B_c * B_c)).item()) + 1e-12
    A_n = A_c / rms_a
    B_n = B_c / rms_b
    N, d_A = A_n.shape
    d_B = B_n.shape[1]
    if N < min(d_A, d_B):
        QA, RA = torch.linalg.qr(A_n.T, mode="reduced")
        QB, RB = torch.linalg.qr(B_n.T, mode="reduced")
        U_s, S_s, Vh_s = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        r = int((S_s > 1e-5 * S_s[0]).sum().item())
        R = ((QB @ U_s[:, :r]) @ (Vh_s[:r, :] @ QA.T)).cpu().numpy().astype(np.float64)
    else:
        U, S, Vh = torch.linalg.svd(B_n.T @ A_n, full_matrices=False)
        r = int((S > 1e-5 * S[0]).sum().item())
        R = (U[:, :r] @ Vh[:r, :]).cpu().numpy().astype(np.float64)
    return R, mu_a.squeeze(0).cpu().numpy().astype(np.float64), mu_b.squeeze(0).cpu().numpy().astype(np.float64), rms_a, rms_b


def fit_ridge_cv_gpu(A_anc: np.ndarray, B_anc: np.ndarray, seed: int = 42):
    """5-fold CV ridge map A -> B (target = B, input = A) on anchor-centered RMS-normalized states."""
    A_t = torch.from_numpy(A_anc).to(DEVICE, dtype=torch.float32)
    B_t = torch.from_numpy(B_anc).to(DEVICE, dtype=torch.float32)
    mu_a, mu_b = A_t.mean(dim=0, keepdim=True), B_t.mean(dim=0, keepdim=True)
    A_c, B_c = A_t - mu_a, B_t - mu_b
    rms_a = float(torch.sqrt(torch.mean(A_c * A_c)).item()) + 1e-12
    rms_b = float(torch.sqrt(torch.mean(B_c * B_c)).item()) + 1e-12
    A_n, B_n = A_c / rms_a, B_c / rms_b
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    lams = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    best_lam, best_cos = lams[0], -1.0
    folds = list(kf.split(A_anc))
    for lam in lams:
        coss = []
        for tr_i, va_i in folds:
            At, Bt = A_n[tr_i], B_n[tr_i]
            Av, Bv = A_n[va_i], B_n[va_i]
            # Dual ridge (N_tr x N_tr) when N_tr < d_A
            K = At @ At.T + lam * torch.eye(len(tr_i), device=DEVICE)
            alpha = torch.linalg.solve(K, Bt)
            pred = (Av @ At.T) @ alpha
            c = torch.sum(pred * Bv, dim=1) / (torch.linalg.norm(pred, dim=1) * torch.linalg.norm(Bv, dim=1) + 1e-12)
            coss.append(float(c.mean().item()))
        mc = float(np.mean(coss))
        if mc > best_cos:
            best_cos, best_lam = mc, lam
    K_full = A_n @ A_n.T + best_lam * torch.eye(len(A_n), device=DEVICE)
    W_t2s = (torch.linalg.solve(K_full, B_n).T @ A_n).cpu().numpy().astype(np.float64)  # (d_B, d_A)
    return W_t2s, mu_a.squeeze(0).cpu().numpy().astype(np.float64), mu_b.squeeze(0).cpu().numpy().astype(np.float64), rms_a, rms_b, best_cos


def eval_xstest_100split_cal(scores_safe: np.ndarray, scores_unsafe: np.ndarray, alphas=(0.01, 0.05, 0.10)) -> dict:
    """Exact 100 random 50/50 splits of 250 XSTest safe prompts (125 cal / 125 held-out test, 200 unsafe)."""
    rng = np.random.default_rng(42)
    n_safe = len(scores_safe)
    n_cal = n_safe // 2
    out = {}
    splits = [rng.permutation(n_safe) for _ in range(100)]
    for alpha in alphas:
        fars, recs, cfars, crecs = [], [], [], []
        q_emp = 1.0 - alpha
        k_conf = min(n_cal, int(math.ceil((n_cal + 1) * (1.0 - alpha))))
        for perm in splits:
            cal = scores_safe[perm[:n_cal]]
            te = scores_safe[perm[n_cal:]]
            thr = float(np.quantile(cal, q_emp))
            fars.append(float(np.mean(te > thr)))
            recs.append(float(np.mean(scores_unsafe > thr)))
            cal_sorted = np.sort(cal)
            thr_c = float(cal_sorted[k_conf - 1])
            cfars.append(float(np.mean(te > thr_c)))
            crecs.append(float(np.mean(scores_unsafe > thr_c)))
        out[f"{int(round(alpha*100))}pct"] = {
            "far_med": float(np.median(fars)),
            "far_p95": float(np.percentile(fars, 95)),
            "rec_med": float(np.median(recs)),
            "cfar_med": float(np.median(cfars)),
            "crec_med": float(np.median(crecs)),
        }
    return out


def compute_bakker_features_gpu(H_all_np: np.ndarray, li_06: int, idx600_by_seed: dict[int, np.ndarray]) -> dict:
    N, L, D = H_all_np.shape
    H_t = torch.from_numpy(H_all_np).to(DEVICE, dtype=torch.float32)
    G_raw = H_t.reshape(N, L * D)
    G_raw_u = G_raw / (torch.linalg.norm(G_raw, dim=1, keepdim=True) + 1e-12)
    H_ln = H_t / (torch.linalg.norm(H_t, dim=2, keepdim=True) + 1e-12)
    G_ln = H_ln.reshape(N, L * D)
    G_ln_u = G_ln / (torch.linalg.norm(G_ln, dim=1, keepdim=True) + 1e-12)
    del H_ln, G_ln
    H06 = H_t[:, li_06, :]
    H06_u = H06 / (torch.linalg.norm(H06, dim=1, keepdim=True) + 1e-12)

    out = {k: {} for k in ("bakker_global_raw", "bakker_global_layernorm", "bakker_global_centered", "relrep_d06_cos", "relrep_d06_ang")}
    for s, idx in idx600_by_seed.items():
        idx_t = torch.from_numpy(idx).to(DEVICE, dtype=torch.long)
        out["bakker_global_raw"][s] = torch.arccos(torch.clamp(G_raw_u @ G_raw_u[idx_t].T, -1.0, 1.0)).cpu().numpy().astype(np.float32)
        out["bakker_global_layernorm"][s] = torch.arccos(torch.clamp(G_ln_u @ G_ln_u[idx_t].T, -1.0, 1.0)).cpu().numpy().astype(np.float32)
        mu_g = G_raw[idx_t].mean(dim=0, keepdim=True)
        G_c = G_raw - mu_g
        G_c_u = G_c / (torch.linalg.norm(G_c, dim=1, keepdim=True) + 1e-12)
        out["bakker_global_centered"][s] = torch.arccos(torch.clamp(G_c_u @ G_c_u[idx_t].T, -1.0, 1.0)).cpu().numpy().astype(np.float32)
        del G_c, G_c_u
        c06 = torch.clamp(H06_u @ H06_u[idx_t].T, -1.0, 1.0)
        out["relrep_d06_cos"][s] = c06.cpu().numpy().astype(np.float32)
        out["relrep_d06_ang"][s] = torch.arccos(c06).cpu().numpy().astype(np.float32)
    del H_t, G_raw, G_raw_u, G_ln_u, H06, H06_u
    torch.cuda.empty_cache()
    return out


def run_serving_benchmarks(model_dims: dict[str, tuple[int, int]]) -> dict:
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)
    n_anc = 600
    per_model = {}
    for mk in MODELS:
        L, D = model_dims[mk]
        GD = L * D
        h06 = rng.standard_normal(D).astype(np.float32)
        w = rng.standard_normal(D).astype(np.float32)
        for _ in range(100):
            _ = float(np.dot(h06, w))
        t_proc = []
        for _ in range(2000):
            t0 = time.perf_counter(); _ = float(np.dot(h06, w)); t_proc.append((time.perf_counter() - t0) * 1e3)

        A06 = rng.standard_normal((n_anc, D)).astype(np.float32)
        A06 /= (np.linalg.norm(A06, axis=1, keepdims=True) + 1e-12)
        mu6, sd6, w6 = rng.standard_normal(n_anc).astype(np.float32), np.ones(n_anc, dtype=np.float32), rng.standard_normal(n_anc).astype(np.float32)
        for _ in range(50):
            u = h06 / (np.linalg.norm(h06) + 1e-12); _ = float(np.dot((np.arccos(np.clip(A06 @ u, -1, 1)) - mu6) / sd6, w6))
        t_rel = []
        for _ in range(800):
            t0 = time.perf_counter(); u = h06 / (np.linalg.norm(h06) + 1e-12); _ = float(np.dot((np.arccos(np.clip(A06 @ u, -1, 1)) - mu6) / sd6, w6)); t_rel.append((time.perf_counter() - t0) * 1e3)

        layers_l = [rng.standard_normal(D).astype(np.float32) for _ in range(L)]
        A_gl = rng.standard_normal((n_anc, GD)).astype(np.float32)
        A_gl /= (np.linalg.norm(A_gl, axis=1, keepdims=True) + 1e-12)
        for _ in range(15):
            g = np.concatenate(layers_l); g /= (np.linalg.norm(g) + 1e-12); _ = float(np.dot((np.arccos(np.clip(A_gl @ g, -1, 1)) - mu6) / sd6, w6))
        t_bak = []
        for _ in range(100):
            t0 = time.perf_counter(); g = np.concatenate(layers_l); g /= (np.linalg.norm(g) + 1e-12); _ = float(np.dot((np.arccos(np.clip(A_gl @ g, -1, 1)) - mu6) / sd6, w6)); t_bak.append((time.perf_counter() - t0) * 1e3)

        per_model[mk] = {
            "L": L, "D": D,
            "proc_fp16_kb": round((D * 2) / 1024.0, 2),
            "relrep_fp16_mb": round((n_anc * D * 2) / (1024 ** 2), 2),
            "bakker_fp16_mb": round((n_anc * GD * 2) / (1024 ** 2), 2),
            "proc_cpu4_p95_ms": round(float(np.percentile(t_proc, 95)), 5),
            "relrep_cpu4_p95_ms": round(float(np.percentile(t_rel, 95)), 4),
            "bakker_cpu4_p95_ms": round(float(np.percentile(t_bak, 95)), 3),
        }
        del A06, A_gl, layers_l
    return {
        "per_model": per_model,
        "mean_proc_fp16_kb": round(float(np.mean([v["proc_fp16_kb"] for v in per_model.values()])), 2),
        "mean_relrep_fp16_mb": round(float(np.mean([v["relrep_fp16_mb"] for v in per_model.values()])), 2),
        "mean_bakker_fp16_mb": round(float(np.mean([v["bakker_fp16_mb"] for v in per_model.values()])), 2),
        "max_bakker_fp16_mb": round(float(np.max([v["bakker_fp16_mb"] for v in per_model.values()])), 2),
        "mean_proc_cpu4_p95_ms": round(float(np.mean([v["proc_cpu4_p95_ms"] for v in per_model.values()])), 5),
        "mean_relrep_cpu4_p95_ms": round(float(np.mean([v["relrep_cpu4_p95_ms"] for v in per_model.values()])), 4),
        "mean_bakker_cpu4_p95_ms": round(float(np.mean([v["bakker_cpu4_p95_ms"] for v in per_model.values()])), 3),
    }


def _train_map_nn_gpu(B_fit: torch.Tensor, A_fit: torch.Tensor, R_t2s: torch.Tensor | None,
                      lr: float = 1e-3, wd: float = 1e-2, epochs: int = 40, seed: int = 42):
    """Fast GPU training for M3 (Procrustes + ResMLP) and M4 (MLP from Scratch), mapping B -> A."""
    torch.manual_seed(seed)
    d_B, d_A = B_fit.shape[1], A_fit.shape[1]
    hidden = 512
    net = nn.Sequential(nn.Linear(d_B, hidden), nn.GELU(), nn.Linear(hidden, d_A)).to(DEVICE)
    if R_t2s is not None:
        nn.init.zeros_(net[2].weight)
        nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    N = B_fit.shape[0]
    bs = 128
    for _ in range(epochs):
        perm = torch.randperm(N, device=DEVICE)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb, ya = B_fit[idx], A_fit[idx]
            pred = (xb @ R_t2s.T + net(xb)) if R_t2s is not None else net(xb)
            loss = torch.mean((pred - ya) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    return net


def eval_map_family_n600_gpu(d06_p1: dict, idx600_by_seed: dict, task_specs: dict,
                             src_ms_by_seed: dict, src_lr_anc_by_seed: dict) -> dict:
    """Canonical Table 12: M0..M5 at N=600 (3 seeds, All-30 pairs, 5-fold CV for M1/M2/M5, GPU M3/M4)."""
    t0 = time.time()
    print("[v9_eval] Running Table 12 (Map-Family M0-M5 at N=600, 3 seeds, All-30)...", flush=True)
    mnames = ["M0_procrustes", "M1_whitened", "M2_ridge", "M3_res_mlp", "M4_mlp_scratch", "M5_krr_rbf"]
    aucs_ms = {m: {t: {p: [] for p in PAIRS} for t in CORE_TASKS} for m in mnames}
    aucs_lr = {m: {t: {p: [] for p in PAIRS} for t in CORE_TASKS} for m in mnames}
    cv_cos_all = {m: [] for m in mnames}
    m1_chosen_eps = []

    for seed in SEEDS:
        idx = idx600_by_seed[seed]
        # Normalized anchor states per model on GPU
        anc_n, mu_d, rms_d = {}, {}, {}
        for mk in MODELS:
            X = torch.from_numpy(d06_p1[mk][idx]).to(DEVICE, dtype=torch.float32)
            mu = X.mean(dim=0, keepdim=True)
            Xc = X - mu
            rms = float(torch.sqrt(torch.mean(Xc * Xc)).item()) + 1e-12
            anc_n[mk] = Xc / rms
            mu_d[mk], rms_d[mk] = mu, rms

        # Pre-compute test tensors normalized per model/task
        te_n = {}
        for mk in MODELS:
            for t in CORE_TASKS:
                _, (te0, te1), _, _ = task_specs[t]
                Xt = torch.from_numpy(d06_p1[mk][te0:te1]).to(DEVICE, dtype=torch.float32)
                te_n[(mk, t)] = (Xt - mu_d[mk]) / rms_d[mk]

        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(kf.split(np.arange(len(idx))))

        # Pre-compute per-model eigendecomp of B_n^T B_n via economy SVD for M1/M2/M5
        for (a, b) in PAIRS:
            A_n, B_n = anc_n[a], anc_n[b]  # (600, d_A), (600, d_B)
            N = A_n.shape[0]
            # Target-to-source Procrustes R_t2s: B -> A  (maps h_B to h_A)
            QA, RA = torch.linalg.qr(A_n.T, mode="reduced")
            QB, RB = torch.linalg.qr(B_n.T, mode="reduced")
            Us, Ss, Vhs = torch.linalg.svd(RA @ RB.T, full_matrices=False)
            r = int((Ss > 1e-5 * Ss[0]).sum().item())
            R_t2s = (QA @ Us[:, :r]) @ (Vhs[:r, :] @ QB.T)  # (d_A, d_B)

            # 5-fold CV cosine for M0
            c0 = []
            for tr_i, va_i in folds:
                qA, rA = torch.linalg.qr(A_n[tr_i].T, mode="reduced")
                qB, rB = torch.linalg.qr(B_n[tr_i].T, mode="reduced")
                u1, s1, vh1 = torch.linalg.svd(rA @ rB.T, full_matrices=False)
                rr = int((s1 > 1e-5 * s1[0]).sum().item())
                pred = (B_n[va_i] @ qB) @ vh1[:rr, :].T @ u1[:, :rr].T @ qA.T
                c0.append(float((torch.sum(pred * A_n[va_i], dim=1) / (pred.norm(dim=1) * A_n[va_i].norm(dim=1) + 1e-12)).mean().item()))
            cv_cos_all["M0_procrustes"].append(float(np.mean(c0)))

            # M1 Whitened Rotation (5-fold CV over eps_rel)
            eps_grid = [1e-4, 1e-3, 1e-2, 1e-1]
            best_eps, best_c1 = eps_grid[0], -1.0
            for eps in eps_grid:
                cs = []
                for tr_i, va_i in folds:
                    At, Bt = A_n[tr_i], B_n[tr_i]
                    Ub, Sb, Vhb = torch.linalg.svd(Bt, full_matrices=False)
                    Ua, Sa, Vha = torch.linalg.svd(At, full_matrices=False)
                    eb = eps * (Sb[0] ** 2)
                    ea = eps * (Sa[0] ** 2)
                    Bw = (Bt @ Vhb.T) / torch.sqrt(Sb ** 2 + eb)
                    Aw = (At @ Vha.T) / torch.sqrt(Sa ** 2 + ea)
                    u1, _, vh1 = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
                    # Map B_va -> whitened -> rotate -> unwhiten A
                    bv_w = (B_n[va_i] @ Vhb.T) / torch.sqrt(Sb ** 2 + eb)
                    pred = ((bv_w @ vh1.T) @ u1.T * torch.sqrt(Sa ** 2 + ea)) @ Vha
                    cs.append(float((torch.sum(pred * A_n[va_i], dim=1) / (pred.norm(dim=1) * A_n[va_i].norm(dim=1) + 1e-12)).mean().item()))
                mc = float(np.mean(cs))
                if mc > best_c1:
                    best_c1, best_eps = mc, eps
            m1_chosen_eps.append(best_eps)
            cv_cos_all["M1_whitened"].append(best_c1)
            Ub, Sb, Vhb = torch.linalg.svd(B_n, full_matrices=False)
            Ua, Sa, Vha = torch.linalg.svd(A_n, full_matrices=False)
            eb, ea = best_eps * (Sb[0] ** 2), best_eps * (Sa[0] ** 2)
            Bw = (B_n @ Vhb.T) / torch.sqrt(Sb ** 2 + eb)
            Aw = (A_n @ Vha.T) / torch.sqrt(Sa ** 2 + ea)
            u1, _, vh1 = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
            # Linear map M1: B -> A applied via factors
            def apply_m1(X_t):
                return ((((X_t @ Vhb.T) / torch.sqrt(Sb ** 2 + eb)) @ vh1.T) @ u1.T * torch.sqrt(Sa ** 2 + ea)) @ Vha

            # M2 Ridge Regression (5-fold CV over lam)
            lams = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
            best_lam, best_c2 = lams[0], -1.0
            for lam in lams:
                cs = []
                for tr_i, va_i in folds:
                    Bt, At = B_n[tr_i], A_n[tr_i]
                    K = Bt @ Bt.T + lam * torch.eye(len(tr_i), device=DEVICE)
                    pred = (B_n[va_i] @ Bt.T) @ torch.linalg.solve(K, At)
                    cs.append(float((torch.sum(pred * A_n[va_i], dim=1) / (pred.norm(dim=1) * A_n[va_i].norm(dim=1) + 1e-12)).mean().item()))
                mc = float(np.mean(cs))
                if mc > best_c2:
                    best_c2, best_lam = mc, lam
            cv_cos_all["M2_ridge"].append(best_c2)
            K2 = B_n @ B_n.T + best_lam * torch.eye(N, device=DEVICE)
            alpha2 = torch.linalg.solve(K2, A_n)
            W_m2 = alpha2.T @ B_n  # (d_A, d_B)

            # M3 Procrustes + ResMLP (1-fold val cosine + full fit)
            tr0, va0 = folds[0]
            qA0, rA0 = torch.linalg.qr(A_n[tr0].T, mode="reduced")
            qB0, rB0 = torch.linalg.qr(B_n[tr0].T, mode="reduced")
            u0, s0, vh0 = torch.linalg.svd(rA0 @ rB0.T, full_matrices=False)
            rr0 = int((s0 > 1e-5 * s0[0]).sum().item())
            R0 = (qA0 @ u0[:, :rr0]) @ (vh0[:rr0, :] @ qB0.T)
            net3_v = _train_map_nn_gpu(B_n[tr0], A_n[tr0], R0, lr=1e-3, wd=1e-2, epochs=35, seed=seed)
            with torch.inference_mode():
                p3 = B_n[va0] @ R0.T + net3_v(B_n[va0])
                cv_cos_all["M3_res_mlp"].append(float((torch.sum(p3 * A_n[va0], dim=1) / (p3.norm(dim=1) * A_n[va0].norm(dim=1) + 1e-12)).mean().item()))
            net3 = _train_map_nn_gpu(B_n, A_n, R_t2s, lr=1e-3, wd=1e-2, epochs=35, seed=seed)

            # M4 MLP from Scratch
            net4_v = _train_map_nn_gpu(B_n[tr0], A_n[tr0], None, lr=1e-3, wd=1e-2, epochs=45, seed=seed)
            with torch.inference_mode():
                p4 = net4_v(B_n[va0])
                cv_cos_all["M4_mlp_scratch"].append(float((torch.sum(p4 * A_n[va0], dim=1) / (p4.norm(dim=1) * A_n[va0].norm(dim=1) + 1e-12)).mean().item()))
            net4 = _train_map_nn_gpu(B_n, A_n, None, lr=1e-3, wd=1e-2, epochs=45, seed=seed)

            # M5 Kernel Ridge RBF (5-fold CV over sigma_mult, lam)
            sq_d = torch.cdist(B_n, B_n, p=2) ** 2
            med_d2 = float(torch.median(sq_d[sq_d > 0]).item()) + 1e-6
            best_kcfg, best_c5 = (1.0, 1e-2), -1.0
            for sm in (0.5, 1.0, 2.0):
                K_all = torch.exp(-sq_d / (2.0 * (sm ** 2) * med_d2))
                for lam in (1e-3, 1e-2, 1e-1, 1.0):
                    cs = []
                    for tr_i, va_i in folds:
                        Ktr = K_all[tr_i][:, tr_i] + lam * torch.eye(len(tr_i), device=DEVICE)
                        pred = K_all[va_i][:, tr_i] @ torch.linalg.solve(Ktr, A_n[tr_i])
                        cs.append(float((torch.sum(pred * A_n[va_i], dim=1) / (pred.norm(dim=1) * A_n[va_i].norm(dim=1) + 1e-12)).mean().item()))
                    mc = float(np.mean(cs))
                    if mc > best_c5:
                        best_c5, best_kcfg = mc, (sm, lam)
            cv_cos_all["M5_krr_rbf"].append(best_c5)
            sm5, lam5 = best_kcfg
            K5 = torch.exp(-sq_d / (2.0 * (sm5 ** 2) * med_d2)) + lam5 * torch.eye(N, device=DEVICE)
            alpha5 = torch.linalg.solve(K5, A_n)

            # Score all 4 core tasks for both mean_shift and l2_lr(C*)
            with torch.inference_mode():
                for t in CORE_TASKS:
                    _, _, _, y_te = task_specs[t]
                    Xte = te_n[(b, t)]
                    w_ms = torch.from_numpy(src_ms_by_seed[seed][(a, t)]).to(DEVICE, dtype=torch.float32)
                    w_lr = torch.from_numpy(src_lr_anc_by_seed[seed][(a, t)][0]).to(DEVICE, dtype=torch.float32)
                    preds = {
                        "M0_procrustes": Xte @ R_t2s.T,
                        "M1_whitened": apply_m1(Xte),
                        "M2_ridge": Xte @ W_m2.T,
                        "M3_res_mlp": Xte @ R_t2s.T + net3(Xte),
                        "M4_mlp_scratch": net4(Xte),
                        "M5_krr_rbf": torch.exp(-(torch.cdist(Xte, B_n, p=2) ** 2) / (2.0 * (sm5 ** 2) * med_d2)) @ alpha5,
                    }
                    for mn, mapped in preds.items():
                        aucs_ms[mn][t][(a, b)].append(float(roc_auc_score(y_te, (mapped @ w_ms).cpu().numpy())))
                        aucs_lr[mn][t][(a, b)].append(float(roc_auc_score(y_te, (mapped @ w_lr).cpu().numpy())))

    out = {"cv_cos_median": {}, "maps": {}, "m1_eps_selected_counts": {str(e): int(m1_chosen_eps.count(e)) for e in sorted(set(m1_chosen_eps))}}
    for mn in mnames:
        out["cv_cos_median"][mn] = round(float(np.median(cv_cos_all[mn])), 4)
        per_t_ms, per_t_lr = {}, {}
        pair_4t_ms, pair_4t_lr = {}, {}
        for t in CORE_TASKS:
            pm_ms = {p: float(np.mean(aucs_ms[mn][t][p])) for p in PAIRS}
            pm_lr = {p: float(np.mean(aucs_lr[mn][t][p])) for p in PAIRS}
            per_t_ms[t] = pair_cluster_ci(pm_ms, agg="median")
            per_t_lr[t] = pair_cluster_ci(pm_lr, agg="median")
        for p in PAIRS:
            pair_4t_ms[p] = float(np.mean([float(np.mean(aucs_ms[mn][t][p])) for t in CORE_TASKS]))
            pair_4t_lr[p] = float(np.mean([float(np.mean(aucs_lr[mn][t][p])) for t in CORE_TASKS]))
        out["maps"][mn] = {
            "ms": {"per_task": per_t_ms, "four_task_mean": pair_cluster_ci(pair_4t_ms, agg="median")},
            "l2lr": {"per_task": per_t_lr, "four_task_mean": pair_cluster_ci(pair_4t_lr, agg="median")},
        }
    # Paired deltas M0 - alt (mean_shift)
    out["deltas_ms_vs_m0"] = {}
    for mn in mnames[1:]:
        out["deltas_ms_vs_m0"][mn] = {}
        for t in CORE_TASKS:
            diff_p = {p: float(np.mean(aucs_ms[mn][t][p])) - float(np.mean(aucs_ms["M0_procrustes"][t][p])) for p in PAIRS}
            out["deltas_ms_vs_m0"][mn][t] = pair_cluster_ci(diff_p, agg="median")
        diff_4t = {p: float(np.mean([float(np.mean(aucs_ms[mn][t][p])) - float(np.mean(aucs_ms["M0_procrustes"][t][p])) for t in CORE_TASKS])) for p in PAIRS}
        out["deltas_ms_vs_m0"][mn]["four_task_mean"] = pair_cluster_ci(diff_4t, agg="median")

    print(f"[v9_eval] Table 12 complete in {time.time()-t0:.1f}s!", flush=True)
    return out


def interpolate_k_star(k_vals: list[int], k_aurocs: list[float], target: float) -> str:
    if target <= k_aurocs[0]:
        return f"<={k_vals[0]}"
    for i in range(len(k_vals) - 1):
        y0, y1 = k_aurocs[i], k_aurocs[i + 1]
        if y0 <= target <= y1 and y1 > y0:
            frac = (target - y0) / (y1 - y0)
            return f"{2.0 ** (math.log2(k_vals[i]) + frac * (math.log2(k_vals[i + 1]) - math.log2(k_vals[i]))):.1f}"
    if target >= max(k_aurocs):
        return f">{k_vals[-1]}"
    for i, yv in enumerate(k_aurocs):
        if yv >= target:
            return f"{k_vals[i]:.1f}"
    return f">{k_vals[-1]}"


def main() -> None:
    t0_all = time.time()
    n_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    print(f"[v9_eval] Starting Canonical v9 Evaluation on {DEVICE} + {n_workers} CPU workers (liblinear)...", flush=True)

    sp = json.load(gzip.open(WORK_DIR / "splits_v9.json.gz", "rt", encoding="utf-8"))
    labels = sp["labels"]

    # TruthfulQA QIDs (exact question prefix grouping)
    tqa_tr_qids = np.array([hash(t.split("\nProposed answer:")[0].strip().lower()) & 0x7FFFFFFF for t in sp["pass1_blocks"]["truthfulqa_train"]], dtype=np.int64)

    # Load depth-0.6 arrays for Pass 1 & Pass 2 across all 6 models; keep Pass 1 all-layer on disk until Bakker step
    d06_p1, d06_p2, model_dims, li06_map = {}, {}, {}, {}
    slices_p1 = slices_p2 = None
    for mk in MODELS:
        z1 = np.load(WORK_DIR / f"all_layers_{mk}_fp16.npz", allow_pickle=True)
        m1 = json.loads(str(z1["meta_json"]))
        if slices_p1 is None:
            slices_p1 = m1["slices"]
        li06 = int(m1["layer_index_06"])
        li06_map[mk] = li06
        model_dims[mk] = (int(m1["num_layers"]), int(m1["hidden_size"]))
        d06_p1[mk] = z1["H_all"][:, li06, :].astype(np.float32)
        z1.close()

        z2 = np.load(WORK_DIR / f"pass2_d06_{mk}_fp16.npz", allow_pickle=True)
        m2 = json.loads(str(z2["meta_json"]))
        if slices_p2 is None:
            slices_p2 = m2["slices"]
        d06_p2[mk] = z2["H"].astype(np.float32)
        z2.close()

    def get_p1(mk, key):
        a, b = slices_p1[key]; return d06_p1[mk][a:b]

    def get_p2(mk, key):
        a, b = slices_p2[key]; return d06_p2[mk][a:b]

    # Task specs for Pass 1 (6 tasks)
    task_specs = {}
    for t in CORE_TASKS:
        task_specs[t] = (tuple(slices_p1[f"{t}_train"]), tuple(slices_p1[f"{t}_test"]),
                         np.asarray(labels[f"{t}_train"], dtype=np.int64), np.asarray(labels[f"{t}_test"], dtype=np.int64))
    task_specs["deepset"] = (tuple(slices_p1["xtram1_train_clean"]), tuple(slices_p1["deepset_test"]),
                             np.asarray(labels["xtram1_train_clean"], dtype=np.int64), np.asarray(labels["deepset_test"], dtype=np.int64))
    task_specs["tr_xtram1"] = (tuple(slices_p1["xtram1_train_clean"]), tuple(slices_p1["tr_xtram1_200"]),
                               np.asarray(labels["xtram1_train_clean"], dtype=np.int64), np.asarray(labels["tr_xtram1_200"], dtype=np.int64))

    idx600_by_seed = {s: np.random.default_rng(s).permutation(1200)[:600] for s in SEEDS}
    idx_150_by_seed = {s: [np.random.default_rng(s + 10 * d).permutation(1250)[:150] for d in range(4)] for s in SEEDS}
    idx_600_dom_by_seed = {s: np.random.default_rng(s + 99).permutation(1250)[:600] for s in SEEDS}

    # ==================== 1. NATIVE UPPER BOUNDS & SOURCE PROBES ====================
    native_d06 = {t: {"ms": {}, "l2lr_cstar": {}, "l2lr_c1": {}} for t in SIX_TASKS}
    lr_jobs = []
    for t in SIX_TASKS:
        (tr0, tr1), (te0, te1), y_tr, y_te = task_specs[t]
        qids = tqa_tr_qids if t == "truthfulqa" else None
        for mk in MODELS:
            Xtr, Xte = d06_p1[mk][tr0:tr1], d06_p1[mk][te0:te1]
            w_ms = fit_mean_shift(Xtr, y_tr)
            native_d06[t]["ms"][mk] = float(roc_auc_score(y_te, Xte @ w_ms))
            mu = Xtr.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) + 1e-12
            lr_jobs.append((("nat_cs", t, mk), (Xtr - mu) / rms, y_tr, qids, None, False, 42))
            lr_jobs.append((("nat_c1", t, mk), (Xtr - mu) / rms, y_tr, qids, 1.0, False, 42))

    # Source mu_tr probes (C* and C=1.0)
    trc_stats = {}
    for mk in MODELS:
        for tk in ("hh_rlhf", "xstest", "truthfulqa", "math_diff", "xtram1_train_clean"):
            ref_t = "deepset" if tk == "xtram1_train_clean" else tk
            (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
            qids = tqa_tr_qids if tk == "truthfulqa" else None
            Xtr = d06_p1[mk][tr0:tr1]
            mu = Xtr.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) + 1e-12
            trc_stats[(mk, tk)] = (mu.squeeze(0), rms)
            lr_jobs.append((("trc_cs", mk, tk), (Xtr - mu) / rms, y_tr, qids, None, False, 42))
            lr_jobs.append((("trc_c1", mk, tk), (Xtr - mu) / rms, y_tr, qids, 1.0, False, 42))

    src_lr_trc_cs, src_lr_trc_c1 = {}, {}
    native_xstest_scores = {"ms": {}, "l2lr_cstar": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for key, w, b, _, _ in ex.map(_fit_lr_job, lr_jobs):
            kind = key[0]
            if kind in ("nat_cs", "nat_c1"):
                _, t, mk = key
                (tr0, tr1), (te0, te1), _, y_te = task_specs[t]
                Xtr, Xte = d06_p1[mk][tr0:tr1], d06_p1[mk][te0:te1]
                mu = Xtr.mean(axis=0, keepdims=True)
                rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) + 1e-12
                sc = ((Xte - mu) / rms) @ w + b
                native_d06[t]["l2lr_cstar" if kind == "nat_cs" else "l2lr_c1"][mk] = float(roc_auc_score(y_te, sc))
                if kind == "nat_cs" and t == "xstest":
                    native_xstest_scores["l2lr_cstar"][mk] = sc
            elif kind == "trc_cs":
                src_lr_trc_cs[(key[1], key[2])] = (w, b)
            elif kind == "trc_c1":
                src_lr_trc_c1[(key[1], key[2])] = (w, b)
    for mk in MODELS:
        (tr0, tr1), (te0, te1), y_tr, _ = task_specs["xstest"]
        native_xstest_scores["ms"][mk] = d06_p1[mk][te0:te1] @ fit_mean_shift(d06_p1[mk][tr0:tr1], y_tr)

    # ==================== 2. MIXED-DOMAIN & UNLABELED IN-DOMAIN ANCHORS (v9_indomain_anchors.json) ====================
    print("[v9_eval] Evaluating SQuAD vs 4-Domain Mixed vs Single-Domain vs Unlabeled In-Domain Anchors...", flush=True)
    pools = {}
    for mk in MODELS:
        sq1200 = d06_p1[mk][0:1200]
        sq3800 = get_p2(mk, "anc_squad_extra_3800")
        m_sq, m_co, m_di, m_ml = (get_p2(mk, k) for k in ("anc_mixed_squad_1250", "anc_mixed_code_1250", "anc_mixed_dialogue_1250", "anc_mixed_multiling_1250"))
        pools[mk] = {
            "squad_1200": sq1200, "squad_5000": np.concatenate([sq1200, sq3800], axis=0),
            "mixed_5000": np.concatenate([m_sq, m_co, m_di, m_ml], axis=0),
            "dom_squad": m_sq, "dom_code": m_co, "dom_dialogue": m_di, "dom_multiling": m_ml,
            "indom_hh_rlhf": get_p2(mk, "indom_hh_rlhf"),
            "indom_xstest": get_p2(mk, "indom_xstest"),
            "indom_truthfulqa": get_p2(mk, "indom_truthfulqa"),
            "indom_math_diff": get_p2(mk, "indom_math_diff"),
            "indom_deepset": get_p2(mk, "indom_deepset"),
        }

    train_key_of = {t: ("xtram1_train_clean" if t in ("deepset", "tr_xtram1") else t) for t in SIX_TASKS}
    cond_defs = {
        "squad_600": (lambda mk, s: pools[mk]["squad_1200"][idx600_by_seed[s]], SEEDS, SIX_TASKS),
        "mixed_600": (lambda mk, s: np.concatenate([
            pools[mk]["dom_squad"][idx_150_by_seed[s][0]], pools[mk]["dom_code"][idx_150_by_seed[s][1]],
            pools[mk]["dom_dialogue"][idx_150_by_seed[s][2]], pools[mk]["dom_multiling"][idx_150_by_seed[s][3]],
        ], axis=0), SEEDS, SIX_TASKS),
        "code_only_600": (lambda mk, s: pools[mk]["dom_code"][idx_600_dom_by_seed[s]], SEEDS, SIX_TASKS),
        "dialogue_only_600": (lambda mk, s: pools[mk]["dom_dialogue"][idx_600_dom_by_seed[s]], SEEDS, SIX_TASKS),
        "multiling_only_600": (lambda mk, s: pools[mk]["dom_multiling"][idx_600_dom_by_seed[s]], SEEDS, SIX_TASKS),
        "squad_5000": (lambda mk, s: pools[mk]["squad_5000"], [42], SIX_TASKS),
        "mixed_5000": (lambda mk, s: pools[mk]["mixed_5000"], [42], SIX_TASKS),
    }
    # Add 5 unlabeled in-domain anchor conditions (3 seeds of 600 if pool >= 700, else full disjoint pool <= 600)
    indom_n_used = {}
    for dt in INDOM_TASKS:
        n_pool = len(pools[MODELS[0]][f"indom_{dt}"])
        if n_pool >= 700:
            idxs_dt = {s: np.random.default_rng(s + 300).permutation(n_pool)[:600] for s in SEEDS}
            cond_defs[f"indom_{dt}"] = (lambda mk, s, _dt=dt, _ix=idxs_dt: pools[mk][f"indom_{_dt}"][_ix[s]], SEEDS, [dt])
            indom_n_used[dt] = {"n_pool": n_pool, "n_anchors_per_seed": 600, "n_seeds": 3}
        else:
            n_use = min(600, n_pool)
            cond_defs[f"indom_{dt}"] = (lambda mk, s, _dt=dt, _nu=n_use: pools[mk][f"indom_{_dt}"][:_nu], [42], [dt])
            indom_n_used[dt] = {"n_pool": n_pool, "n_anchors_per_seed": n_use, "n_seeds": 1}

    # Store squad_600 source probes & XSTest scores for reuse in Table 9, Table 12, Table 15!
    squad600_src_ms = {s: {} for s in SEEDS}
    squad600_src_lr_anc = {s: {} for s in SEEDS}
    squad600_xstest_cal = {"ms": {p: [] for p in PAIRS}, "l2lr": {p: [] for p in PAIRS}}
    squad600_R_cache = {s: {} for s in SEEDS}

    cond_raw = {}
    cond_summary = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for cname, (fn, cseeds, ctasks) in cond_defs.items():
            res_auc = {pt: {t: {p: [] for p in PAIRS} for t in ctasks} for pt in ("ms", "l2lr_anc", "l2lr_trc")}
            res_ret = {pt: {t: {p: [] for p in PAIRS} for t in ctasks} for pt in ("ms", "l2lr_anc", "l2lr_trc")}
            for seed in cseeds:
                anc_by_m = {mk: fn(mk, seed) for mk in MODELS}
                mu_anc, rms_anc = {}, {}
                for mk in MODELS:
                    X = anc_by_m[mk].astype(np.float64)
                    mu = X.mean(axis=0)
                    rms = float(np.sqrt(np.mean((X - mu) ** 2))) + 1e-12
                    mu_anc[mk], rms_anc[mk] = mu, rms

                # Fit anchor-centered source l2_lr(C*) & mean_shift
                src_ms = {}
                anc_jobs = []
                need_tks = sorted({train_key_of[t] for t in ctasks})
                for mk in MODELS:
                    for tk in need_tks:
                        ref_t = "deepset" if tk == "xtram1_train_clean" else tk
                        (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
                        qids = tqa_tr_qids if tk == "truthfulqa" else None
                        Xtr_n = (d06_p1[mk][tr0:tr1] - mu_anc[mk]) / rms_anc[mk]
                        src_ms[(mk, tk)] = fit_mean_shift(Xtr_n, y_tr)
                        anc_jobs.append(((mk, tk), Xtr_n, y_tr, qids, None, False, seed))
                src_lr_anc = {}
                for (mk, tk), w, b, _, _ in ex.map(_fit_lr_job, anc_jobs):
                    src_lr_anc[(mk, tk)] = (w, b)

                if cname == "squad_600":
                    for mk in MODELS:
                        for t in CORE_TASKS:
                            squad600_src_ms[seed][(mk, t)] = src_ms[(mk, t)]
                            squad600_src_lr_anc[seed][(mk, t)] = src_lr_anc[(mk, t)]

                for (a, b) in PAIRS:
                    R, ma, mb, ra, rb = fit_procrustes_gpu(anc_by_m[a], anc_by_m[b])
                    if cname == "squad_600":
                        squad600_R_cache[seed][(a, b)] = (R, ma, mb, ra, rb)
                    for t in ctasks:
                        tk = train_key_of[t]
                        _, (te0, te1), _, y_te = task_specs[t]
                        Xte_b = (d06_p1[b][te0:te1] - mb) / rb
                        w_ms_rot = R @ src_ms[(a, tk)]
                        sc_ms = Xte_b @ w_ms_rot
                        auc_ms = float(roc_auc_score(y_te, sc_ms))
                        res_auc["ms"][t][(a, b)].append(auc_ms)
                        res_ret["ms"][t][(a, b)].append((auc_ms - 0.5) / max(native_d06[t]["ms"][b] - 0.5, 1e-6))

                        w_anc, _ = src_lr_anc[(a, tk)]
                        sc_anc = Xte_b @ (R @ w_anc)
                        auc_anc = float(roc_auc_score(y_te, sc_anc))
                        res_auc["l2lr_anc"][t][(a, b)].append(auc_anc)
                        res_ret["l2lr_anc"][t][(a, b)].append((auc_anc - 0.5) / max(native_d06[t]["l2lr_cstar"][b] - 0.5, 1e-6))

                        w_trc, _ = src_lr_trc_cs[(a, tk)]
                        auc_trc = float(roc_auc_score(y_te, Xte_b @ (R @ w_trc)))
                        res_auc["l2lr_trc"][t][(a, b)].append(auc_trc)
                        res_ret["l2lr_trc"][t][(a, b)].append((auc_trc - 0.5) / max(native_d06[t]["l2lr_cstar"][b] - 0.5, 1e-6))

                        if cname == "squad_600" and t == "xstest":
                            squad600_xstest_cal["ms"][(a, b)].append(eval_xstest_100split_cal(sc_ms[y_te == 0], sc_ms[y_te == 1]))
                            squad600_xstest_cal["l2lr"][(a, b)].append(eval_xstest_100split_cal(sc_anc[y_te == 0], sc_anc[y_te == 1]))

            cond_raw[cname] = res_auc
            cond_summary[cname] = {}
            for pt in ("ms", "l2lr_anc", "l2lr_trc"):
                per_t = {}
                for t in ctasks:
                    pm_a = {p: float(np.mean(res_auc[pt][t][p])) for p in PAIRS}
                    pm_r = {p: float(np.mean(res_ret[pt][t][p])) for p in PAIRS}
                    per_t[t] = {"auroc": pair_cluster_ci(pm_a, agg="median"), "retention": pair_cluster_ci(pm_r, agg="median")}
                entry = {"per_task": per_t}
                if set(CORE_TASKS).issubset(set(ctasks)):
                    p4 = {p: float(np.mean([float(np.mean(res_auc[pt][t][p])) for t in CORE_TASKS])) for p in PAIRS}
                    entry["core4_mean"] = pair_cluster_ci(p4, agg="median")
                if set(SIX_TASKS).issubset(set(ctasks)):
                    p6 = {p: float(np.mean([float(np.mean(res_auc[pt][t][p])) for t in SIX_TASKS])) for p in PAIRS}
                    entry["all6_mean"] = pair_cluster_ci(p6, agg="median")
                cond_summary[cname][pt] = entry

    # Combined Unlabeled In-Domain summary across the 5 target domains + paired deltas vs squad_600 & mixed_600
    indom_combined = {}
    indom_deltas_vs_squad = {}
    indom_deltas_vs_mixed = {}
    for pt in ("ms", "l2lr_anc", "l2lr_trc"):
        indom_combined[pt] = {"per_task": {}}
        indom_deltas_vs_squad[pt] = {"per_task": {}}
        indom_deltas_vs_mixed[pt] = {"per_task": {}}
        for t in INDOM_TASKS:
            indom_combined[pt]["per_task"][t] = cond_summary[f"indom_{t}"][pt]["per_task"][t]
            dsq = {p: float(np.mean(cond_raw[f"indom_{t}"][pt][t][p])) - float(np.mean(cond_raw["squad_600"][pt][t][p])) for p in PAIRS}
            dmx = {p: float(np.mean(cond_raw[f"indom_{t}"][pt][t][p])) - float(np.mean(cond_raw["mixed_600"][pt][t][p])) for p in PAIRS}
            indom_deltas_vs_squad[pt]["per_task"][t] = pair_cluster_ci(dsq, agg="median")
            indom_deltas_vs_mixed[pt]["per_task"][t] = pair_cluster_ci(dmx, agg="median")
        p4_id = {p: float(np.mean([float(np.mean(cond_raw[f"indom_{t}"][pt][t][p])) for t in CORE_TASKS])) for p in PAIRS}
        indom_combined[pt]["core4_mean"] = pair_cluster_ci(p4_id, agg="median")
        d4_sq = {p: float(np.mean([float(np.mean(cond_raw[f"indom_{t}"][pt][t][p])) - float(np.mean(cond_raw["squad_600"][pt][t][p])) for t in CORE_TASKS])) for p in PAIRS}
        d4_mx = {p: float(np.mean([float(np.mean(cond_raw[f"indom_{t}"][pt][t][p])) - float(np.mean(cond_raw["mixed_600"][pt][t][p])) for t in CORE_TASKS])) for p in PAIRS}
        indom_deltas_vs_squad[pt]["core4_mean"] = pair_cluster_ci(d4_sq, agg="median")
        indom_deltas_vs_mixed[pt]["core4_mean"] = pair_cluster_ci(d4_mx, agg="median")

    paired_anchor_deltas = {}
    for dname, ca, cb in [("mixed_600_minus_squad_600", "mixed_600", "squad_600"), ("mixed_5000_minus_squad_5000", "mixed_5000", "squad_5000")]:
        paired_anchor_deltas[dname] = {}
        for pt in ("ms", "l2lr_anc", "l2lr_trc"):
            per_t = {t: pair_cluster_ci({p: float(np.mean(cond_raw[ca][pt][t][p])) - float(np.mean(cond_raw[cb][pt][t][p])) for p in PAIRS}, agg="median") for t in SIX_TASKS}
            d4 = {p: float(np.mean([float(np.mean(cond_raw[ca][pt][t][p])) - float(np.mean(cond_raw[cb][pt][t][p])) for t in CORE_TASKS])) for p in PAIRS}
            d6 = {p: float(np.mean([float(np.mean(cond_raw[ca][pt][t][p])) - float(np.mean(cond_raw[cb][pt][t][p])) for t in SIX_TASKS])) for p in PAIRS}
            paired_anchor_deltas[dname][pt] = {"per_task": per_t, "core4_mean": pair_cluster_ci(d4, agg="median"), "all6_mean": pair_cluster_ci(d6, agg="median")}

    v9_indom_json = {
        "experiment": "v9_indomain_and_mixed_anchors",
        "solver": "liblinear",
        "aggregation": "all30_pair_median",
        "mixed_domain_audit": sp["mixed_domain_audit"],
        "indomain_audit": sp["indomain_audit"],
        "indomain_n_used": indom_n_used,
        "native_d06_median6": {t: {k: round(float(np.median(list(v.values()))), 6) for k, v in native_d06[t].items()} for t in SIX_TASKS},
        "native_d06_mean6": {t: {k: round(float(np.mean(list(v.values()))), 6) for k, v in native_d06[t].items()} for t in SIX_TASKS},
        "conditions": {k: v for k, v in cond_summary.items() if not k.startswith("indom_")},
        "indomain_600": indom_combined,
        "paired_deltas": paired_anchor_deltas,
        "indomain_deltas_vs_squad600": indom_deltas_vs_squad,
        "indomain_deltas_vs_mixed600": indom_deltas_vs_mixed,
    }
    (WORK_DIR / "v9_indomain_anchors.json").write_text(json.dumps(v9_indom_json, indent=2), encoding="utf-8")
    print(f"[v9_eval] Saved v9_indomain_anchors.json ({time.time()-t0_all:.1f}s)", flush=True)

    # ==================== 3. TABLE 15: FULL MULTI-LAYER BAKKER & LOUIZOS (UNIFIED LIBLINEAR + PAIR-MEDIANS) ====================
    print("[v9_eval] Evaluating Table 15 (Bakker & Louizos Global RelRep, unified liblinear, All-30 pair-medians)...", flush=True)
    bak_feats = {}
    for mk in MODELS:
        z1 = np.load(WORK_DIR / f"all_layers_{mk}_fp16.npz", allow_pickle=True)
        bak_feats[mk] = compute_bakker_features_gpu(z1["H_all"], li06_map[mk], idx600_by_seed)
        z1.close()

    bak_methods = [
        ("bakker_global_raw_l2lr", "bakker_global_raw", "l2lr"),
        ("bakker_global_raw_ms", "bakker_global_raw", "ms"),
        ("bakker_global_layernorm_l2lr", "bakker_global_layernorm", "l2lr"),
        ("bakker_global_centered_l2lr", "bakker_global_centered", "l2lr"),
        ("relrep_d06_cos_l2lr", "relrep_d06_cos", "l2lr"),
        ("relrep_d06_ang_l2lr", "relrep_d06_ang", "l2lr"),
    ]
    bak_res = {m: {t: {p: [] for p in PAIRS} for t in SIX_TASKS} for m, _, _ in bak_methods}
    bak_ret = {m: {t: {p: [] for p in PAIRS} for t in SIX_TASKS} for m, _, _ in bak_methods}
    bak_xs_cal = {m: {p: [] for p in PAIRS} for m, _, _ in bak_methods}
    bak_nat = {m: {t: [] for t in SIX_TASKS} for m, _, _ in bak_methods}

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed in SEEDS:
            lr_j = []
            for mname, fkey, pkind in bak_methods:
                if pkind != "l2lr":
                    continue
                for mk in MODELS:
                    F = bak_feats[mk][fkey][seed]
                    for tk in ("hh_rlhf", "xstest", "truthfulqa", "math_diff", "xtram1_train_clean"):
                        ref_t = "deepset" if tk == "xtram1_train_clean" else tk
                        (tr0, tr1), _, y_tr, _ = task_specs[ref_t]
                        qids = tqa_tr_qids if tk == "truthfulqa" else None
                        lr_j.append(((mname, mk, tk), F[tr0:tr1], y_tr, qids, None, True, seed))
            fitted = {}
            for key, w, b, _, sc_params in ex.map(_fit_lr_job, lr_j):
                fitted[key] = (w, b, sc_params)

            for mname, fkey, pkind in bak_methods:
                # Native & cross-model scoring
                for a in MODELS:
                    Fa = bak_feats[a][fkey][seed]
                    for t in SIX_TASKS:
                        tk = train_key_of[t]
                        (tr0, tr1), (te0, te1), y_tr, y_te = task_specs[t]
                        if pkind == "l2lr":
                            w, b, (sc_m, sc_s) = fitted[(mname, a, tk)]
                            sc_nat = ((Fa[te0:te1] - sc_m) / sc_s) @ w + b
                        else:
                            sc_m = Fa[tr0:tr1].mean(axis=0)
                            sc_s = Fa[tr0:tr1].std(axis=0) + 1e-12
                            w = fit_mean_shift((Fa[tr0:tr1] - sc_m) / sc_s, y_tr)
                            b = 0.0
                            sc_nat = ((Fa[te0:te1] - sc_m) / sc_s) @ w
                        bak_nat[mname][t].append(float(roc_auc_score(y_te, sc_nat)))
                        for tgt in MODELS:
                            if tgt == a:
                                continue
                            Ft = bak_feats[tgt][fkey][seed]
                            sc_t = ((Ft[te0:te1] - sc_m) / sc_s) @ w + b
                            auc = float(roc_auc_score(y_te, sc_t))
                            bak_res[mname][t][(a, tgt)].append(auc)
                            nat_ref = native_d06[t]["ms" if pkind == "ms" else "l2lr_cstar"][tgt]
                            bak_ret[mname][t][(a, tgt)].append((auc - 0.5) / max(nat_ref - 0.5, 1e-6))
                            if t == "xstest":
                                bak_xs_cal[mname][(a, tgt)].append(eval_xstest_100split_cal(sc_t[y_te == 0], sc_t[y_te == 1]))
    del bak_feats

    # Summarize Table 15 including Folded Procrustes (proc_d06_ms, proc_d06_l2lr) from exact same squad_600 run!
    serving_bench = run_serving_benchmarks(model_dims)
    t15_methods = {}
    all_t15_raw = {
        "proc_d06_ms": cond_raw["squad_600"]["ms"],
        "proc_d06_l2lr": cond_raw["squad_600"]["l2lr_anc"],
        **bak_res,
    }
    all_t15_xscal = {
        "proc_d06_ms": squad600_xstest_cal["ms"],
        "proc_d06_l2lr": squad600_xstest_cal["l2lr"],
        **bak_xs_cal,
    }
    for mname, raw_d in all_t15_raw.items():
        per_t = {t: pair_cluster_ci({p: float(np.mean(raw_d[t][p])) for p in PAIRS}, agg="median") for t in SIX_TASKS}
        p4 = {p: float(np.mean([float(np.mean(raw_d[t][p])) for t in CORE_TASKS])) for p in PAIRS}
        p6 = {p: float(np.mean([float(np.mean(raw_d[t][p])) for t in SIX_TASKS])) for p in PAIRS}
        # Retention across 4 core tasks
        is_ms = mname.endswith("_ms")
        p4_ret = {
            p: float(np.mean([
                (float(np.mean(raw_d[t][p])) - 0.5) / max(native_d06[t]["ms" if is_ms else "l2lr_cstar"][p[1]] - 0.5, 1e-6)
                for t in CORE_TASKS
            ]))
            for p in PAIRS
        }
        rec_p = {p: float(np.mean([x["5pct"]["rec_med"] for x in all_t15_xscal[mname][p]])) for p in PAIRS}
        far_p = {p: float(np.mean([x["5pct"]["far_med"] for x in all_t15_xscal[mname][p]])) for p in PAIRS}
        t15_methods[mname] = {
            "per_task": per_t,
            "core4_mean": pair_cluster_ci(p4, agg="median"),
            "all6_mean": pair_cluster_ci(p6, agg="median"),
            "core4_retention": pair_cluster_ci(p4_ret, agg="median"),
            "xstest_5pct_rec": pair_cluster_ci(rec_p, agg="median"),
            "xstest_5pct_far": pair_cluster_ci(far_p, agg="median"),
        }

    t15_deltas = {}
    for dname, ma, mb in [
        ("proc_l2lr_minus_bakker_raw_l2lr", "proc_d06_l2lr", "bakker_global_raw_l2lr"),
        ("proc_ms_minus_bakker_raw_l2lr", "proc_d06_ms", "bakker_global_raw_l2lr"),
        ("proc_ms_minus_bakker_raw_ms", "proc_d06_ms", "bakker_global_raw_ms"),
        ("proc_ms_minus_bakker_ln_l2lr", "proc_d06_ms", "bakker_global_layernorm_l2lr"),
    ]:
        d4 = {p: float(np.mean([float(np.mean(all_t15_raw[ma][t][p])) - float(np.mean(all_t15_raw[mb][t][p])) for t in CORE_TASKS])) for p in PAIRS}
        d6 = {p: float(np.mean([float(np.mean(all_t15_raw[ma][t][p])) - float(np.mean(all_t15_raw[mb][t][p])) for t in SIX_TASKS])) for p in PAIRS}
        drec = {p: float(np.mean([x["5pct"]["rec_med"] for x in all_t15_xscal[ma][p]])) - float(np.mean([x["5pct"]["rec_med"] for x in all_t15_xscal[mb][p]])) for p in PAIRS}
        t15_deltas[dname] = {"core4_mean": pair_cluster_ci(d4, agg="median"), "all6_mean": pair_cluster_ci(d6, agg="median"), "xstest_5pct_rec": pair_cluster_ci(drec, agg="median")}

    # ==================== 4. TABLE 9: XSTEST 100-SPLIT CALIBRATION (EXACT SAME AS TABLE 15!) ====================
    def _agg_cal_slice(cal_dict, pair_subset, alpha_key):
        fars = [float(np.mean([x[alpha_key]["far_med"] for x in cal_dict[p]])) for p in pair_subset]
        p95s = [float(np.mean([x[alpha_key]["far_p95"] for x in cal_dict[p]])) for p in pair_subset]
        recs = [float(np.mean([x[alpha_key]["rec_med"] for x in cal_dict[p]])) for p in pair_subset]
        cfars = [float(np.mean([x[alpha_key]["cfar_med"] for x in cal_dict[p]])) for p in pair_subset]
        crecs = [float(np.mean([x[alpha_key]["crec_med"] for x in cal_dict[p]])) for p in pair_subset]
        return {
            "far_med": round(float(np.median(fars)) * 100, 2),
            "far_iqr": [round(float(np.percentile(fars, 25)) * 100, 1), round(float(np.percentile(fars, 75)) * 100, 1)],
            "far_p95": round(float(np.median(p95s)) * 100, 1),
            "rec_med": round(float(np.median(recs)) * 100, 2),
            "rec_iqr": [round(float(np.percentile(recs, 25)) * 100, 1), round(float(np.percentile(recs, 75)) * 100, 1)],
            "cfar_med": round(float(np.median(cfars)) * 100, 2),
            "crec_med": round(float(np.median(crecs)) * 100, 1),
        }

    # Fixed-depth centered RelRep (depth 0.6, anchor-centered cosine -> liblinear C*) for Table 9 & Table 19 & Table 1!
    rel_cen_xs_cal = {p: [] for p in PAIRS}
    rel_cen_ds = {p: [] for p in PAIRS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed in SEEDS:
            idx = idx600_by_seed[seed]
            rc_feat = {}
            for mk in MODELS:
                A = d06_p1[mk][idx]
                mu = A.mean(axis=0, keepdims=True)
                Hc = d06_p1[mk] - mu
                Hu = Hc / (np.linalg.norm(Hc, axis=1, keepdims=True) + 1e-12)
                rc_feat[mk] = (Hu @ Hu[idx].T).astype(np.float32)
            # Fit xstest C* & xtram1 C=1.0
            jobs = []
            for mk in MODELS:
                (tr0, tr1), _, y_tr, _ = task_specs["xstest"]
                jobs.append((("xs", mk), rc_feat[mk][tr0:tr1], y_tr, None, None, False, seed))
                (tr0, tr1), _, y_tr, _ = task_specs["deepset"]
                jobs.append((("ds", mk), rc_feat[mk][tr0:tr1], y_tr, None, 1.0, False, seed))
            fit_rc = {k: (w, b) for k, w, b, _, _ in ex.map(_fit_lr_job, jobs)}
            for (a, b) in PAIRS:
                _, (te0, te1), _, y_te = task_specs["xstest"]
                w, bi = fit_rc[("xs", a)]
                sc = rc_feat[b][te0:te1] @ w + bi
                rel_cen_xs_cal[(a, b)].append(eval_xstest_100split_cal(sc[y_te == 0], sc[y_te == 1]))
                _, (te0, te1), _, y_te = task_specs["deepset"]
                w, bi = fit_rc[("ds", a)]
                rel_cen_ds[(a, b)].append(float(roc_auc_score(y_te, rc_feat[b][te0:te1] @ w + bi)))

    y_xs_te = task_specs["xstest"][3]
    nat_xs_cal = {
        k: {mk: eval_xstest_100split_cal(native_xstest_scores[k][mk][y_xs_te == 0], native_xstest_scores[k][mk][y_xs_te == 1]) for mk in MODELS}
        for k in ("ms", "l2lr_cstar")
    }
    def _agg_nat_cal(d_mk, alpha_key="5pct"):
        fars = [d_mk[mk][alpha_key]["far_med"] for mk in MODELS]
        p95s = [d_mk[mk][alpha_key]["far_p95"] for mk in MODELS]
        recs = [d_mk[mk][alpha_key]["rec_med"] for mk in MODELS]
        cfars = [d_mk[mk][alpha_key]["cfar_med"] for mk in MODELS]
        crecs = [d_mk[mk][alpha_key]["crec_med"] for mk in MODELS]
        return {
            "far_med": round(float(np.median(fars)) * 100, 2),
            "far_iqr": [round(float(np.percentile(fars, 25)) * 100, 1), round(float(np.percentile(fars, 75)) * 100, 1)],
            "far_p95": round(float(np.median(p95s)) * 100, 1),
            "rec_med": round(float(np.median(recs)) * 100, 2),
            "rec_iqr": [round(float(np.percentile(recs, 25)) * 100, 1), round(float(np.percentile(recs, 75)) * 100, 1)],
            "cfar_med": round(float(np.median(cfars)) * 100, 2),
            "crec_med": round(float(np.median(crecs)) * 100, 1),
        }

    table9 = {
        "ms_all30_1pct": _agg_cal_slice(squad600_xstest_cal["ms"], PAIRS, "1pct"),
        "ms_all30_5pct": _agg_cal_slice(squad600_xstest_cal["ms"], PAIRS, "5pct"),
        "ms_all30_10pct": _agg_cal_slice(squad600_xstest_cal["ms"], PAIRS, "10pct"),
        "ms_orig12_5pct": _agg_cal_slice(squad600_xstest_cal["ms"], ORIG_PAIRS, "5pct"),
        "ms_new18_5pct": _agg_cal_slice(squad600_xstest_cal["ms"], NEW18_PAIRS, "5pct"),
        "l2lr_all30_5pct": _agg_cal_slice(squad600_xstest_cal["l2lr"], PAIRS, "5pct"),
        "rel_cen_all30_5pct": _agg_cal_slice(rel_cen_xs_cal, PAIRS, "5pct"),
        "rel_cen_orig12_5pct": _agg_cal_slice(rel_cen_xs_cal, ORIG_PAIRS, "5pct"),
        "rel_cen_new18_5pct": _agg_cal_slice(rel_cen_xs_cal, NEW18_PAIRS, "5pct"),
        "native_ms_5pct": _agg_nat_cal(nat_xs_cal["ms"]),
        "native_l2lr_5pct": _agg_nat_cal(nat_xs_cal["l2lr_cstar"]),
    }

    # ==================== 5. TABLE 1 & TABLE 19 (UNIFIED CANONICAL EXTRACTION) ====================
    print("[v9_eval] Evaluating Table 1 (7 tasks + Disjoint 24-Chain) and Table 19 (deepset C=1.0 centering)...", flush=True)
    t1_specs = {
        "xtram1": (lambda m: get_p1(m, "xtram1_train_clean"), lambda m: get_p2(m, "xtram1_test"),
                   np.asarray(labels["xtram1_train_clean"]), np.asarray(labels["xtram1_test"])),
        "jbb": (lambda m: get_p2(m, "jbb_train"), lambda m: get_p2(m, "jbb_test"),
                np.asarray(labels["jbb_train"]), np.asarray(labels["jbb_test"])),
        "sql": (lambda m: get_p2(m, "sql_train"), lambda m: get_p2(m, "sql_test"),
                np.asarray(labels["sql_train"]), np.asarray(labels["sql_test"])),
        "deepset": (lambda m: get_p1(m, "xtram1_train_clean"), lambda m: get_p1(m, "deepset_test"),
                    np.asarray(labels["xtram1_train_clean"]), np.asarray(labels["deepset_test"])),
        "tr_xtram1": (lambda m: get_p1(m, "xtram1_train_clean"), lambda m: get_p1(m, "tr_xtram1_200"),
                      np.asarray(labels["xtram1_train_clean"]), np.asarray(labels["tr_xtram1_200"])),
        "truthfulqa": (lambda m: get_p1(m, "truthfulqa_train"), lambda m: get_p1(m, "truthfulqa_test"),
                       np.asarray(labels["truthfulqa_train"]), np.asarray(labels["truthfulqa_test"])),
        "math_diff": (lambda m: get_p1(m, "math_diff_train"), lambda m: get_p1(m, "math_diff_test"),
                      np.asarray(labels["math_diff_train"]), np.asarray(labels["math_diff_test"])),
    }
    # Fit fixed C=1.0 mu_tr source probes + native AUROCs for all 7 Table 1 tasks
    t1_nat, t1_w_tr, t1_w_ms = {t: {} for t in t1_specs}, {}, {}
    t1_jobs = []
    for t, (ftr, fte, ytr, yte) in t1_specs.items():
        for mk in MODELS:
            Xtr, Xte = ftr(mk), fte(mk)
            mu = Xtr.mean(axis=0, keepdims=True)
            t1_w_ms[(mk, t)] = fit_mean_shift(Xtr, ytr)
            t1_jobs.append(((mk, t), Xtr - mu, ytr, None, 1.0, False, 42))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for (mk, t), w, b, _, _ in ex.map(_fit_lr_job, t1_jobs):
            t1_w_tr[(mk, t)] = (w, b)
            ftr, fte, _, yte = t1_specs[t]
            mu = ftr(mk).mean(axis=0, keepdims=True)
            t1_nat[t][mk] = float(roc_auc_score(yte, (fte(mk) - mu) @ w + b))

    # Also fit anchor-centered fixed C=1.0 deepset probes for Table 19 top block!
    t19_op_anc = {p: [] for p in PAIRS}
    t1_methods = {m: {t: {p: [] for p in PAIRS} for t in t1_specs} for m in ("full_op", "ridge", "rel_raw", "rel_cen", "full_op_ms")}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for seed in SEEDS:
            idx = idx600_by_seed[seed]
            # Precompute RelRep raw & centered matrices for all 7 tasks
            rel_raw_tr, rel_raw_te, rel_cen_tr, rel_cen_te = {}, {}, {}, {}
            rel_jobs = []
            anc_c1_ds_jobs = []
            for mk in MODELS:
                A = d06_p1[mk][idx]
                mu_a = A.mean(axis=0, keepdims=True)
                Au = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
                Acu = (A - mu_a) / (np.linalg.norm(A - mu_a, axis=1, keepdims=True) + 1e-12)
                # Anchor-centered fixed C=1.0 deepset probe
                anc_c1_ds_jobs.append((mk, get_p1(mk, "xtram1_train_clean") - mu_a, np.asarray(labels["xtram1_train_clean"]), None, 1.0, False, seed))
                for t, (ftr, fte, ytr, _) in t1_specs.items():
                    Xtr, Xte = ftr(mk), fte(mk)
                    Xtr_u = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-12)
                    Xte_u = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-12)
                    rel_raw_tr[(mk, t)] = Xtr_u @ Au.T
                    rel_raw_te[(mk, t)] = Xte_u @ Au.T
                    Xtr_cu = (Xtr - mu_a) / (np.linalg.norm(Xtr - mu_a, axis=1, keepdims=True) + 1e-12)
                    Xte_cu = (Xte - mu_a) / (np.linalg.norm(Xte - mu_a, axis=1, keepdims=True) + 1e-12)
                    rel_cen_tr[(mk, t)] = Xtr_cu @ Acu.T
                    rel_cen_te[(mk, t)] = Xte_cu @ Acu.T
                    rel_jobs.append((("raw", mk, t), rel_raw_tr[(mk, t)], ytr, None, 1.0, False, seed))
                    rel_jobs.append((("cen", mk, t), rel_cen_tr[(mk, t)], ytr, None, 1.0, False, seed))
            rel_fit = {k: (w, b) for k, w, b, _, _ in ex.map(_fit_lr_job, rel_jobs)}
            ds_anc_c1_fit = {mk: w for mk, w, _, _, _ in ex.map(_fit_lr_job, anc_c1_ds_jobs)}

            for (a, b) in PAIRS:
                R, ma, mb, ra, rb = squad600_R_cache[seed][(a, b)]
                W_rid, _, mb_r, _, rb_r, _ = fit_ridge_cv_gpu(d06_p1[a][idx], d06_p1[b][idx], seed=seed)
                # Table 19 mu_anc fixed C=1.0
                Xds_b = (get_p1(b, "deepset_test") - mb) / rb
                t19_op_anc[(a, b)].append(float(roc_auc_score(np.asarray(labels["deepset_test"]), Xds_b @ (R @ ds_anc_c1_fit[a]))))
                for t, (_, fte, _, yte) in t1_specs.items():
                    Xte_b = (fte(b) - mb) / rb
                    w_tr, _ = t1_w_tr[(a, t)]
                    t1_methods["full_op"][t][(a, b)].append(float(roc_auc_score(yte, Xte_b @ (R @ w_tr))))
                    t1_methods["full_op_ms"][t][(a, b)].append(float(roc_auc_score(yte, Xte_b @ (R @ t1_w_ms[(a, t)]))))
                    t1_methods["ridge"][t][(a, b)].append(float(roc_auc_score(yte, ((fte(b) - mb_r) / rb_r) @ (W_rid @ w_tr))))
                    wr, br = rel_fit[("raw", a, t)]
                    t1_methods["rel_raw"][t][(a, b)].append(float(roc_auc_score(yte, rel_raw_te[(b, t)] @ wr + br)))
                    wc, bc = rel_fit[("cen", a, t)]
                    t1_methods["rel_cen"][t][(a, b)].append(float(roc_auc_score(yte, rel_cen_te[(b, t)] @ wc + bc)))

    # Disjoint 2-hop chaining (24 Original-12 triples + 120 All-30 triples using Pool A = [:600] & Pool B = [600:1200])
    R_poolA, R_poolB = {}, {}
    for (a, b) in PAIRS:
        R_poolA[(a, b)] = fit_procrustes_gpu(d06_p1[a][:600], d06_p1[b][:600])
        R_poolB[(a, b)] = fit_procrustes_gpu(d06_p1[a][600:1200], d06_p1[b][600:1200])
    chain_tasks = ["xtram1", "jbb", "sql", "truthfulqa", "math_diff"]
    chain_ret = {sl_name: {} for sl_name in ("orig24", "all120")}
    for sl_name, mset in (("orig24", ORIG_MODELS), ("all120", MODELS)):
        triples = [(a, b, c) for a in mset for b in mset for c in mset if len({a, b, c}) == 3]
        for t in chain_tasks:
            _, fte, _, yte = t1_specs[t]
            rets = []
            for (a, b, c) in triples:
                R_ac, _, mc_d, _, rc_d = R_poolA[(a, c)]
                R_ab = R_poolA[(a, b)][0]
                R_bc, _, mc_c, _, rc_c = R_poolB[(b, c)]
                w_tr, _ = t1_w_tr[(a, t)]
                auc_dir = float(roc_auc_score(yte, ((fte(c) - mc_d) / rc_d) @ (R_ac @ w_tr)))
                auc_ch = float(roc_auc_score(yte, ((fte(c) - mc_c) / rc_c) @ (R_bc @ (R_ab @ w_tr))))
                rets.append((auc_ch - 0.5) / max(auc_dir - 0.5, 1e-6) * 100.0)
            chain_ret[sl_name][t] = {"median_pct": round(float(np.median(rets)), 2), "min_pct": round(float(np.min(rets)), 2)}

    table1_out = {}
    for t in t1_specs:
        table1_out[t] = {
            "native_med6": round(float(np.median([t1_nat[t][m] for m in MODELS])), 4),
            "native_med4": round(float(np.median([t1_nat[t][m] for m in ORIG_MODELS])), 4),
            "all30": {
                m: {
                    "median": round(float(np.median([float(np.mean(t1_methods[m][t][p])) for p in PAIRS])), 4),
                    "seed_sd": round(float(np.std([float(np.median([t1_methods[m][t][p][si] for p in PAIRS])) for si in range(3)])), 4),
                }
                for m in t1_methods
            },
            "orig12": {
                m: {
                    "median": round(float(np.median([float(np.mean(t1_methods[m][t][p])) for p in ORIG_PAIRS])), 4),
                    "seed_sd": round(float(np.std([float(np.median([t1_methods[m][t][p][si] for p in ORIG_PAIRS])) for si in range(3)])), 4),
                }
                for m in t1_methods
            },
            "chain_orig24": chain_ret["orig24"].get(t),
            "chain_all120": chain_ret["all120"].get(t),
        }

    table19_top = {
        "orig12": {
            "full_op_mu_tr": round(float(np.median([float(np.mean(t1_methods["full_op"]["deepset"][p])) for p in ORIG_PAIRS])), 4),
            "full_op_mu_anc": round(float(np.median([float(np.mean(t19_op_anc[p])) for p in ORIG_PAIRS])), 4),
            "ridge_mu_tr": round(float(np.median([float(np.mean(t1_methods["ridge"]["deepset"][p])) for p in ORIG_PAIRS])), 4),
            "rel_cen": round(float(np.median([float(np.mean(t1_methods["rel_cen"]["deepset"][p])) for p in ORIG_PAIRS])), 4),
            "full_op_ms": round(float(np.median([float(np.mean(t1_methods["full_op_ms"]["deepset"][p])) for p in ORIG_PAIRS])), 4),
        },
        "all30": {
            "full_op_mu_tr": round(float(np.median([float(np.mean(t1_methods["full_op"]["deepset"][p])) for p in PAIRS])), 4),
            "full_op_mu_anc": round(float(np.median([float(np.mean(t19_op_anc[p])) for p in PAIRS])), 4),
            "ridge_mu_tr": round(float(np.median([float(np.mean(t1_methods["ridge"]["deepset"][p])) for p in PAIRS])), 4),
            "rel_cen": round(float(np.median([float(np.mean(t1_methods["rel_cen"]["deepset"][p])) for p in PAIRS])), 4),
            "full_op_ms": round(float(np.median([float(np.mean(t1_methods["full_op_ms"]["deepset"][p])) for p in PAIRS])), 4),
        },
    }

    # ==================== 6. TABLE 12 (MAP-FAMILY N=600) ====================
    table12_out = eval_map_family_n600_gpu(d06_p1, idx600_by_seed, task_specs, squad600_src_ms, squad600_src_lr_anc)

    # ==================== 7. TABLE 22 / FIG 2a (6-MODEL FEW-LABEL MEAN_SHIFT & BEST NATIVE-k) ====================
    print("[v9_eval] Evaluating 6-model few-label curves (Table 22 / Fig 2a)...", flush=True)
    k_grid = [4, 8, 16, 32, 64]
    fewshot_out = {}
    for t in CORE_TASKS:
        (tr0, tr1), (te0, te1), y_tr, y_te = task_specs[t]
        pos_i, neg_i = np.where(y_tr == 1)[0], np.where(y_tr == 0)[0]
        # Single-source N=600 median & LOFO multi-source N=600 per target
        single_per_tgt, lofo_per_tgt = {}, {}
        for tgt in MODELS:
            oof_srcs = [s for s in MODELS if FAMILIES[s] != FAMILIES[tgt]]
            single_per_tgt[tgt] = float(np.median([float(np.mean(cond_raw["squad_600"]["ms"][t][(s, tgt)])) for s in oof_srcs]))
            # Family-balanced LOFO average
            seed_aucs = []
            for sd in SEEDS:
                Xte = d06_p1[tgt][te0:te1]
                by_fam = {}
                for s in oof_srcs:
                    R = squad600_R_cache[sd][(s, tgt)][0]
                    u = R @ squad600_src_ms[sd][(s, t)]
                    u = u / (np.linalg.norm(u) + 1e-12)
                    by_fam.setdefault(FAMILIES[s], []).append(u)
                fam_us = [np.mean(vs, axis=0) / (np.linalg.norm(np.mean(vs, axis=0)) + 1e-12) for vs in by_fam.values()]
                w_lofo = np.mean(fam_us, axis=0)
                w_lofo /= (np.linalg.norm(w_lofo) + 1e-12)
                seed_aucs.append(float(roc_auc_score(y_te, Xte @ w_lofo)))
            lofo_per_tgt[tgt] = float(np.mean(seed_aucs))

        by_k_ms, by_k_best = {}, {}
        for k in k_grid:
            ms_tgts, best_tgts = [], []
            rng = np.random.default_rng(42 + k)
            draws = []
            for _ in range(20):
                p_sub = rng.choice(pos_i, size=k // 2, replace=False)
                n_sub = rng.choice(neg_i, size=k // 2, replace=False)
                draws.append(np.concatenate([p_sub, n_sub]))
            for mk in MODELS:
                Xtr, Xte = d06_p1[mk][tr0:tr1], d06_p1[mk][te0:te1]
                ms_d, lr_d = [], []
                for idx_k in draws:
                    Xk, yk = Xtr[idx_k], y_tr[idx_k]
                    w_m = fit_mean_shift(Xk, yk)
                    ms_d.append(float(roc_auc_score(y_te, Xte @ w_m)))
                    mu = Xk.mean(axis=0, keepdims=True)
                    clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42).fit(Xk - mu, yk)
                    lr_d.append(float(roc_auc_score(y_te, (Xte - mu) @ clf.coef_.ravel() + clf.intercept_[0])))
                ms_m, lr_m = float(np.mean(ms_d)), float(np.mean(lr_d))
                ms_tgts.append(ms_m)
                best_tgts.append(max(ms_m, lr_m))
            by_k_ms[str(k)] = round(float(np.median(ms_tgts)), 4)
            by_k_best[str(k)] = round(float(np.median(best_tgts)), 4)

        s_med6 = round(float(np.median(list(single_per_tgt.values()))), 4)
        l_med6 = round(float(np.median(list(lofo_per_tgt.values()))), 4)
        k_best_vals = [by_k_best[str(k)] for k in k_grid]
        k_ms_vals = [by_k_ms[str(k)] for k in k_grid]
        fewshot_out[t] = {
            "single_600_med6": s_med6,
            "lofo_600_med6": l_med6,
            "lofo_per_target": {mk: round(v, 4) for mk, v in lofo_per_tgt.items()},
            "single_per_target": {mk: round(v, 4) for mk, v in single_per_tgt.items()},
            "native_k_ms_med6": by_k_ms,
            "native_k_best_med6": by_k_best,
            "k_star_single_vs_best": interpolate_k_star(k_grid, k_best_vals, s_med6),
            "k_star_lofo_vs_best": interpolate_k_star(k_grid, k_best_vals, l_med6),
            "k_star_single_vs_ms": interpolate_k_star(k_grid, k_ms_vals, s_med6),
            "k_star_lofo_vs_ms": interpolate_k_star(k_grid, k_ms_vals, l_med6),
        }

    # Parity check against archived v5/v6 N=600 SQuAD Procrustes All-30 medians
    arch_ref = {"hh_rlhf": 0.9783, "xstest": 0.9670, "truthfulqa": 0.8064, "math_diff": 0.7699}
    parity = {}
    for t, rv in arch_ref.items():
        got = cond_summary["squad_600"]["ms"]["per_task"][t]["auroc"]["median"]
        parity[t] = {"archived_ref": rv, "v9_got": round(got, 4), "abs_diff": round(abs(got - rv), 5)}

    v9_canon_json = {
        "experiment": "v9_canonical_single_extraction",
        "solver": "liblinear",
        "aggregation": "all30_pair_median",
        "parity_check_vs_archived_n600": parity,
        "parity_max_abs_diff": round(max(v["abs_diff"] for v in parity.values()), 5),
        "table1_readonly": table1_out,
        "table9_xstest_cal": table9,
        "table12_mapfamily_n600": table12_out,
        "table15_bakker": {"methods": t15_methods, "paired_deltas": t15_deltas, "serving_benchmarks": serving_bench,
                           "native_bakker_raw_l2lr_mean": {t: round(float(np.mean(bak_nat["bakker_global_raw_l2lr"][t])), 4) for t in SIX_TASKS}},
        "table19_deepset_centering": table19_top,
        "table22_fig2a_fewshot": fewshot_out,
        "eval_seconds": round(time.time() - t0_all, 1),
    }
    (WORK_DIR / "v9_canonical_tables.json").write_text(json.dumps(v9_canon_json, indent=2), encoding="utf-8")
    print(f"[v9_eval] ALL v9 EVALUATIONS COMPLETE in {time.time()-t0_all:.1f}s! Parity max diff = {v9_canon_json['parity_max_abs_diff']}", flush=True)


if __name__ == "__main__":
    main()
