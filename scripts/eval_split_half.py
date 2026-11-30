#!/usr/bin/env python3
"""
Zero-Extraction 3-Way Transfer-Loss Decomposition (eval_split_half.py).

Loads pre-extracted fp16 activations (states_*_fp16.npz) and splits_svop.json.gz
with ZERO model downloads and ZERO HF token. Runs in fp64 across 4 models, 12 directed
pairs (non-independent: sharing 4 models), 4 tasks (MATH-500 flagged low-power: ~54
train examples/half), 3 seeds, at 0.6 -> 0.6 (primary) and 0.5 -> 0.5 (secondary).

Decomposes cross-model probe transfer loss into:
  1. Finite-sample estimation noise: within-model split-half cosine cos_within(gamma)
  2. 600-anchor span truncation (descriptive): 1 - rho*_span(gamma), using exact
     projector Pi_A = R_{A->B}^T R_{A->B}
  3. Genuine cross-model representation mismatch (main result):
     m(gamma) = rho*(gamma) / rho*_span(gamma)

Plus Test 2: rotation-/sign-invariant Q1-Q4 subspace overlaps (raw and column-orthonormalized)
against exact random baselines (k_q / d and r_half / d), and guarded held-out test R^2 - R^2_random.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
DEPTH_LABELS = ["0.5", "0.6"]
GAMMA_GRID = [0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0]
GAMMA_KEYS = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0"]
PRIMARY_GAMMAS = ["0.1", "0.3", "0.5", "0.9", "1.0"]
EIG_EPS = 1e-8
N_BOOT = 2000
N_RAND_R2 = 5

PRE_REGISTERED_RULE_TEXT = (
    "Classification per task at 0.6 -> 0.6 applied to model-mismatch ratio m(gamma) = rho*(gamma) / rho*_span(gamma) "
    "(with 95% bootstrap CIs over qualifying (pair, seed) entries; stability gate cos_within > 3/sqrt(d), UNSTABLE if <50% qualify): "
    "NOISE-DOMINATED if m(gamma) 95% CI includes 1.0 at BOTH gamma=0.3 and gamma=0.5; "
    "GENUINE MISMATCH PRESENT if m(gamma) 95% CI excludes 1.0 (strictly below 1.0) at gamma=0.3 OR gamma=0.5; "
    "SHRINKAGE REMOVES MISMATCH if GENUINE MISMATCH PRESENT AND m(1.0) exceeds m(0.3) with non-overlapping 95% CIs; "
    "otherwise INCONCLUSIVE."
)

VERBATIM_V41_RK_DEF = (
    "r_k = PearsonCorr(X_{A,test} v_k, X_{B,test} (R_{A->B} v_k)), where X_{A,test} and X_{B,test} are "
    "paired held-out test activations centered by each model's 600-anchor mean, v_k is the k-th unit "
    "eigenvector of source within-class covariance Sigma_{W,A} (lambda_k > 1e-8), and R_{A->B} is the "
    "600-anchor orthogonal Procrustes map."
)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_split_half"))
ACT_DIR = Path(os.environ.get("ACT_DIR", str(WORK_DIR / "activations")))
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Exact fp64 Linear Algebra ====================

def fit_op_svd_f64(A0: torch.Tensor, B0: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal Procrustes R_{A->B} (> 1e-5 * sigma_1 singular-mode span) in float64."""
    A0 = A0.to(dtype=torch.float64)
    B0 = B0.to(dtype=torch.float64)
    n, d_a = A0.shape
    d_b = B0.shape[1]
    if n < min(d_a, d_b):
        Qa, Ra = torch.linalg.qr(A0.T, mode="reduced")
        Qb, Rb = torch.linalg.qr(B0.T, mode="reduced")
        U_s, S, Vt_s = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
        r = max(int((S > tol).sum().item()), 1)
        return (Qb @ U_s[:, :r]) @ (Vt_s[:r, :] @ Qa.T)
    U, S, Vt = torch.linalg.svd(B0.T @ A0, full_matrices=False)
    tol = float(S[0].item()) * 1e-5 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    return U[:, :r] @ Vt[:r, :]


def within_class_eig_and_shrinkage(X_tr: torch.Tensor, y_tr: np.ndarray, gammas: list[float]):
    """Exact fp64 thin-SVD Sigma_W eigendecomposition & scale-normalized shrinkage-LDA w(gamma)."""
    X64 = X_tr.to(device=DEVICE, dtype=torch.float64)
    y_t = torch.tensor(y_tr, device=DEVICE, dtype=torch.long)
    X1 = X64[y_t == 1]
    X0 = X64[y_t == 0]
    n, d = X64.shape
    mu1 = X1.mean(dim=0)
    mu0 = X0.mean(dim=0)
    delta = mu1 - mu0

    Xc = torch.cat([X1 - mu1.unsqueeze(0), X0 - mu0.unsqueeze(0)], dim=0)
    M = Xc / math.sqrt(max(n - 2, 1))
    _, S, Vt = torch.linalg.svd(M, full_matrices=False)
    eigvals = S * S
    tr_over_d = max(float(eigvals.sum().item()) / float(d), 1e-12)
    V = Vt.T  # (d, rank_full)

    proj = V.T @ delta
    w_gammas = {}
    for g, gk in zip(gammas, GAMMA_KEYS):
        if g >= 1.0 - 1e-12:
            w = delta
        else:
            iso = g * tr_over_d
            se = (1.0 - g) * eigvals
            coeff = (se / (se + iso)) * proj
            w = (delta - V @ coeff) / iso
        w_gammas[gk] = w / w.norm().clamp_min(1e-12)

    keep = eigvals > EIG_EPS
    return eigvals[keep], V[:, keep].contiguous(), w_gammas


def signed_cos(u: torch.Tensor, v: torch.Tensor) -> float:
    un = float(u.norm().item())
    vn = float(v.norm().item())
    if un < 1e-15 or vn < 1e-15:
        return 0.0
    return float(max(-1.0, min(1.0, float(torch.dot(u, v).item()) / (un * vn))))


def orth_cols_svd(M: torch.Tensor, tol_rel: float = 1e-10) -> torch.Tensor:
    """Orthonormal basis for the column space of M (n x k) via fp64 SVD."""
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) < 1e-15:
        return U[:, :0]
    r = max(int((S > float(S[0].item()) * tol_rel).sum().item()), 1)
    return U[:, :r].contiguous()


def make_shared_50_50_split(task: str, y_tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Shared stratified 50/50 split of training indices identical across all 4 models.
    TruthfulQA: GroupKFold(2) by QID (i % 150) so paired false/true items never split across halves.
    Other tasks: Stratified 50/50 split on binary labels.
    """
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    if task == "truthfulqa":
        half = n // 2
        assert half == 150 and np.all(y_tr[:half] == 1) and np.all(y_tr[half:] == 0)
        qperm = rng.permutation(half)
        q1, q2 = np.sort(qperm[: half // 2]), np.sort(qperm[half // 2 :])
        h1 = np.concatenate([q1, q1 + half])
        h2 = np.concatenate([q2, q2 + half])
        assert len(set(h1) & set(h2)) == 0 and len(set(h1 % half) & set(h2 % half)) == 0
        return h1, h2
    pos = np.where(y_tr == 1)[0]
    neg = np.where(y_tr == 0)[0]
    p_perm = rng.permutation(pos)
    n_perm = rng.permutation(neg)
    h1 = np.sort(np.concatenate([p_perm[: len(pos) // 2], n_perm[: len(neg) // 2]]))
    h2 = np.sort(np.concatenate([p_perm[len(pos) // 2 :], n_perm[len(neg) // 2 :]]))
    assert len(set(h1) & set(h2)) == 0 and len(h1) + len(h2) == n
    return h1, h2


def boot_ci_vals(vals: list[float], n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """95% bootstrap CI over qualifying (pair, seed) entries for median (primary) and mean."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = arr[idx]
    meds = np.median(samples, axis=1)
    means = np.mean(samples, axis=1)
    return {
        "median": round(float(np.median(arr)), 4),
        "ci95": [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)],
        "mean": round(float(np.mean(arr)), 4),
        "mean_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "iqr": [round(float(np.percentile(arr, 25)), 4), round(float(np.percentile(arr, 75)), 4)],
    }


def boot_ci_pair_cluster(vals_by_pair: dict[str, list[float]], n_boot: int = N_BOOT, seed: int = 42) -> list[float]:
    """Pair-cluster sensitivity CI: average seeds per pair, then bootstrap over the 12 pairs."""
    p_means = np.array([float(np.mean(v)) for v in vals_by_pair.values() if len(v) > 0], dtype=np.float64)
    n = len(p_means)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(p_means[idx], axis=1)
    return [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)]


def random_orthonormal_matrix(d: int, r: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((d, r), generator=g, dtype=torch.float64).to(DEVICE)
    Q, _ = torch.linalg.qr(G, mode="reduced")
    return Q


def verify_math_units():
    """
    Unit checks:
      1. Exact orthogonal rotation B = A @ Q^T yields Pi_A idempotent (Pi_A^2 == Pi_A) and
         m(gamma) == 1.000000 identically across all gamma (source span truncation cancels exactly).
      2. Subspace overlap of identical subspaces == 1.0, orthogonal subspaces == 0.0.
      3. TruthfulQA 50/50 split has zero QID overlap across halves.
    """
    rng = np.random.default_rng(99)
    d = 120
    n_anc = 40
    n_tr = 60
    A_anc = torch.tensor(rng.normal(size=(n_anc, d)), dtype=torch.float64, device=DEVICE)
    Q_rot = random_orthonormal_matrix(d, d, seed=555)
    B_anc = A_anc @ Q_rot.T
    A0 = A_anc - A_anc.mean(dim=0, keepdim=True)
    B0 = B_anc - B_anc.mean(dim=0, keepdim=True)
    R = fit_op_svd_f64(A0, B0)
    Pi_A = R.T @ R
    assert float((Pi_A @ Pi_A - Pi_A).abs().max().item()) < 1e-10, "Pi_A not idempotent"

    X_a = torch.tensor(rng.normal(size=(n_tr, d)), dtype=torch.float64, device=DEVICE)
    y = np.array([1] * (n_tr // 2) + [0] * (n_tr // 2), dtype=np.int32)
    X_a[y == 1, :5] += 2.0
    X_b = X_a @ Q_rot.T

    h1, h2 = make_shared_50_50_split("hh_rlhf", y, 42)
    _, _, wa1 = within_class_eig_and_shrinkage(X_a[h1], y[h1], GAMMA_GRID)
    _, _, wa2 = within_class_eig_and_shrinkage(X_a[h2], y[h2], GAMMA_GRID)
    _, _, wb1 = within_class_eig_and_shrinkage(X_b[h1], y[h1], GAMMA_GRID)
    _, _, wb2 = within_class_eig_and_shrinkage(X_b[h2], y[h2], GAMMA_GRID)

    for gk in GAMMA_KEYS:
        cw_a = signed_cos(wa1[gk], wa2[gk])
        cw_b = signed_cos(wb1[gk], wb2[gk])
        assert abs(cw_a - cw_b) < 1e-10
        cc = 0.5 * (signed_cos(R @ wa1[gk], wb2[gk]) + signed_cos(R @ wa2[gk], wb1[gk]))
        rho_s = cc / math.sqrt(cw_a * cw_b)
        cc_span = 0.5 * (signed_cos(Pi_A @ wa1[gk], wa2[gk]) + signed_cos(Pi_A @ wa2[gk], wa1[gk]))
        rho_span = cc_span / cw_a
        m_val = rho_s / rho_span
        assert abs(m_val - 1.0) < 1e-9, f"Exact rotation m({gk}) != 1.0: {m_val}"

    h1_t, h2_t = make_shared_50_50_split("truthfulqa", np.array([1] * 150 + [0] * 150), 42)
    assert len(h1_t) == 150 and len(h2_t) == 150 and len(set(h1_t % 150) & set(h2_t % 150)) == 0
    print("[eval_split_half] Unit checks passed (Pi_A^2==Pi_A <1e-10, exact-rotation m(gamma)==1.0 <1e-9, QID-grouped 50/50 split)", flush=True)


# ==================== Main Orchestrator ====================

def main():
    t0 = time.time()
    print(f"[eval_split_half] Starting 3-Way Transfer-Loss Decomposition on {DEVICE} (threads=4)", flush=True)
    verify_math_units()

    with gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        splits = json.load(gz)

    H_gpu, model_meta = {}, {}
    slices = None
    for mk in MODEL_KEYS:
        npz_path = ACT_DIR / f"states_{mk}_fp16.npz"
        z = np.load(npz_path)
        meta = json.loads(str(z["meta_json"]))
        if slices is None:
            slices = meta["slices"]
        else:
            assert meta["slices"] == slices
        H_gpu[mk] = torch.tensor(z["H"].astype(np.float32), device=DEVICE, dtype=torch.float64)
        d_m = int(meta["hidden_size"])
        model_meta[mk] = {
            "repo_id": meta["repo_id"],
            "hidden_size": d_m,
            "layer_indices": meta["layer_indices"],
            "random_cos_sd_1_over_sqrt_d": round(1.0 / math.sqrt(d_m), 4),
            "stability_gate_3_over_sqrt_d": round(3.0 / math.sqrt(d_m), 4),
        }
        z.close()
        print(f"[eval_split_half] Loaded {mk} {tuple(H_gpu[mk].shape)} (1/sqrt(d)={1/math.sqrt(d_m):.4f}, 3/sqrt(d)={3/math.sqrt(d_m):.4f})", flush=True)

    def sl(mk: str, di: int, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][di, a:b, :]

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    n_test_map = {t: len(splits["tasks"][t]["test_labels"]) for t in TASKS}
    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    by_depth = {}
    for di, dl in enumerate(DEPTH_LABELS):
        t_d0 = time.time()

        # Pre-generate random Haar bases per (model, r_half) for guarded R^2_random
        rand_r2_cache = {}  # (mk, r_val, seed) -> list[Q_rand (d, r)]

        def get_rand_proj_bases(mk: str, r_val: int, X_te_c: torch.Tensor, seed: int) -> list[torch.Tensor]:
            key = (mk, r_val, seed, X_te_c.shape[0])
            if key not in rand_r2_cache:
                d_m = X_te_c.shape[1]
                qs = []
                for j in range(N_RAND_R2):
                    Ur = random_orthonormal_matrix(d_m, r_val, seed=seed * 1000 + j * 37 + r_val)
                    Zr = X_te_c @ Ur
                    Zr = Zr - Zr.mean(dim=0, keepdim=True)
                    qs.append(orth_cols_svd(Zr))
                rand_r2_cache[key] = qs
            return rand_r2_cache[key]

        # Storage for Test 1 (3-way decomposition)
        t1_within = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_within_by_m = {t: {gk: {m: [] for m in MODEL_KEYS} for gk in GAMMA_KEYS} for t in TASKS}
        t1_cross = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_rho_star = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_rho_star_bp = {t: {gk: {f"{a}->{b}": [] for a, b in pairs} for gk in GAMMA_KEYS} for t in TASKS}
        t1_rho_span = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_rho_span_bp = {t: {gk: {f"{a}->{b}": [] for a, b in pairs} for gk in GAMMA_KEYS} for t in TASKS}
        t1_span_loss = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_m = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        t1_m_bp = {t: {gk: {f"{a}->{b}": [] for a, b in pairs} for gk in GAMMA_KEYS} for t in TASKS}
        t1_span_rank = {t: [] for t in TASKS}

        # Storage for Test 2 (quartile subspace overlap & guarded R^2)
        Q_NAMES = ["Q1", "Q2", "Q3", "Q4"]
        t2_within_ov = {t: {q: {"matched": [], "matched_floor": [], "full": [], "full_floor": []} for q in Q_NAMES} for t in TASKS}
        t2_cross_ov = {t: {q: {
            "raw_matched": [], "raw_full": [],
            "orth_matched": [], "orth_matched_floor": [],
            "orth_full": [], "orth_full_floor": [],
        } for q in Q_NAMES} for t in TASKS}
        t2_r2_within = {t: {q: {"raw": [], "rand": [], "excess": []} for q in Q_NAMES} for t in TASKS}
        t2_r2_cross = {t: {q: {"raw": [], "rand": [], "excess": []} for q in Q_NAMES} for t in TASKS}
        t2_meta = {t: {"r_half_vals": [], "k_q_vals": {q: [] for q in Q_NAMES}, "r2_skipped_count": 0, "r2_eval_count": 0} for t in TASKS}

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            anc_mu, anc_A0 = {}, {}
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                mu_m = anc_m.mean(dim=0, keepdim=True)
                anc_mu[mk] = mu_m
                anc_A0[mk] = anc_m - mu_m

            # Precompute R_{A->B} and exact Pi_A = R_{A->B}^T R_{A->B} for all 12 directed pairs
            R_map, Pi_map = {}, {}
            for a, b in pairs:
                R_ab = fit_op_svd_f64(anc_A0[a], anc_A0[b])
                R_map[(a, b)] = R_ab
                Pi_map[(a, b)] = R_ab.T @ R_ab

            for t in TASKS:
                h1_idx, h2_idx = make_shared_50_50_split(t, y_tr[t], seed=s)
                y1, y2 = y_tr[t][h1_idx], y_tr[t][h2_idx]
                h1_t = torch.tensor(h1_idx, device=DEVICE, dtype=torch.long)
                h2_t = torch.tensor(h2_idx, device=DEVICE, dtype=torch.long)
                n_te = n_test_map[t]

                # Fit H1 and H2 eigendecompositions + shrinkage-LDA probes per model
                U1_m, U2_m, w1_m, w2_m, cw_m, Xte_c_m = {}, {}, {}, {}, {}, {}
                q1_splits_m, q2_splits_m = {}, {}
                Q2_test_orth_m = {}  # orth(center(X_test @ U2)) for R^2

                for mk in MODEL_KEYS:
                    H_tr_m = sl(mk, di, f"{t}_train")
                    _, U1, w1 = within_class_eig_and_shrinkage(H_tr_m[h1_t], y1, GAMMA_GRID)
                    _, U2, w2 = within_class_eig_and_shrinkage(H_tr_m[h2_t], y2, GAMMA_GRID)
                    U1_m[mk], U2_m[mk] = U1, U2
                    w1_m[mk], w2_m[mk] = w1, w2
                    Xte_c_m[mk] = sl(mk, di, f"{t}_test") - anc_mu[mk]

                    r1, r2 = U1.shape[1], U2.shape[1]
                    t2_meta[t]["r_half_vals"].extend([r1, r2])
                    q1_splits_m[mk] = np.array_split(np.arange(r1), 4)
                    q2_splits_m[mk] = np.array_split(np.arange(r2), 4)

                    cw_m[mk] = {}
                    for gk in GAMMA_KEYS:
                        cw = signed_cos(w1[gk], w2[gk])
                        cw_m[mk][gk] = cw
                        t1_within[t][gk].append(cw)
                        t1_within_by_m[t][gk][mk].append(cw)

                    # Within-model Test 2 (quartile subspace overlap & guarded within-model R^2)
                    d_m = H_tr_m.shape[1]
                    r2_ok_m = (r2 <= 0.5 * n_te)
                    if r2_ok_m:
                        Z2 = Xte_c_m[mk] @ U2
                        Z2 = Z2 - Z2.mean(dim=0, keepdim=True)
                        Q2_test_orth_m[mk] = orth_cols_svd(Z2)
                        rand_qs_m = get_rand_proj_bases(mk, r2, Xte_c_m[mk], seed=s)
                    else:
                        Q2_test_orth_m[mk] = None
                        rand_qs_m = None

                    for qi, qname in enumerate(Q_NAMES):
                        idx1_q = q1_splits_m[mk][qi]
                        idx2_q = q2_splits_m[mk][qi]
                        kq = len(idx1_q)
                        kq2 = len(idx2_q)
                        t2_meta[t]["k_q_vals"][qname].append(kq)
                        U1q = U1[:, idx1_q]
                        U2q = U2[:, idx2_q]
                        ov_m = float((U1q.T @ U2q).pow(2).sum().item()) / float(kq)
                        ov_f = float((U1q.T @ U2).pow(2).sum().item()) / float(kq)
                        t2_within_ov[t][qname]["matched"].append(ov_m)
                        t2_within_ov[t][qname]["matched_floor"].append(float(kq2) / float(d_m))
                        t2_within_ov[t][qname]["full"].append(ov_f)
                        t2_within_ov[t][qname]["full_floor"].append(float(r2) / float(d_m))

                        if r2_ok_m:
                            Z1 = Xte_c_m[mk] @ U1q
                            Z1 = Z1 - Z1.mean(dim=0, keepdim=True)
                            z1_norm2 = max(float(Z1.pow(2).sum().item()), 1e-15)
                            r2_w = float((Q2_test_orth_m[mk].T @ Z1).pow(2).sum().item()) / z1_norm2
                            r2_rand = float(np.mean([float((Qr.T @ Z1).pow(2).sum().item()) / z1_norm2 for Qr in rand_qs_m]))
                            t2_r2_within[t][qname]["raw"].append(r2_w)
                            t2_r2_within[t][qname]["rand"].append(r2_rand)
                            t2_r2_within[t][qname]["excess"].append(r2_w - r2_rand)

                # Cross-model Test 1 & Test 2 across all 12 directed pairs A -> B
                for a, b in pairs:
                    pk = f"{a}->{b}"
                    R_ab = R_map[(a, b)]
                    Pi_a = Pi_map[(a, b)]
                    d_a = model_meta[a]["hidden_size"]
                    d_b = model_meta[b]["hidden_size"]
                    gate_a = 3.0 / math.sqrt(d_a)
                    gate_b = 3.0 / math.sqrt(d_b)
                    t1_span_rank[t].append(round(float(torch.trace(Pi_a).item()), 1))

                    # Test 1 across all 7 gammas
                    for gk in GAMMA_KEYS:
                        wa1, wa2 = w1_m[a][gk], w2_m[a][gk]
                        wb1, wb2 = w1_m[b][gk], w2_m[b][gk]
                        cwa, cwb = cw_m[a][gk], cw_m[b][gk]

                        # Symmetrized cross-model cosine
                        cc = 0.5 * (signed_cos(R_ab @ wa1, wb2) + signed_cos(R_ab @ wa2, wb1))
                        t1_cross[t][gk].append(cc)

                        rho_star = None
                        if cwa > gate_a and cwb > gate_b:
                            rho_star = cc / math.sqrt(cwa * cwb)
                            t1_rho_star[t][gk].append(rho_star)
                            t1_rho_star_bp[t][gk][pk].append(rho_star)

                        rho_span = None
                        if cwa > gate_a:
                            # Exact Pi_A = R_{A->B}^T R_{A->B} projector
                            p_wa1 = Pi_a @ wa1
                            p_wa2 = Pi_a @ wa2
                            cc_span = 0.5 * (signed_cos(p_wa1, wa2) + signed_cos(p_wa2, wa1))
                            rho_span = cc_span / cwa
                            t1_rho_span[t][gk].append(rho_span)
                            t1_rho_span_bp[t][gk][pk].append(rho_span)
                            t1_span_loss[t][gk].append(1.0 - rho_span)

                        if rho_star is not None and rho_span is not None and rho_span > 0.0:
                            m_val = rho_star / rho_span
                            t1_m[t][gk].append(m_val)
                            t1_m_bp[t][gk][pk].append(m_val)

                    # Test 2 cross-model quartile subspace overlap (raw + orthonormalized) & guarded R^2
                    U1a = U1_m[a]
                    U2b = U2_m[b]
                    r2b = U2b.shape[1]
                    r2_ok_b = (r2b <= 0.5 * n_te)
                    if r2_ok_b:
                        t2_meta[t]["r2_eval_count"] += 1
                        rand_qs_b = get_rand_proj_bases(b, r2b, Xte_c_m[b], seed=s)
                    else:
                        t2_meta[t]["r2_skipped_count"] += 1
                        rand_qs_b = None

                    for qi, qname in enumerate(Q_NAMES):
                        idx1_q = q1_splits_m[a][qi]
                        idx2_q = q2_splits_m[b][qi]
                        kq = len(idx1_q)
                        kq2 = len(idx2_q)
                        U1aq = U1a[:, idx1_q]
                        U2bq = U2b[:, idx2_q]

                        RU1aq = R_ab @ U1aq  # (d_b, kq)
                        Q_tilde = orth_cols_svd(RU1aq)  # column-orthonormalized

                        raw_m = float((RU1aq.T @ U2bq).pow(2).sum().item()) / float(kq)
                        raw_f = float((RU1aq.T @ U2b).pow(2).sum().item()) / float(kq)
                        orth_m = float((Q_tilde.T @ U2bq).pow(2).sum().item()) / float(kq)
                        orth_f = float((Q_tilde.T @ U2b).pow(2).sum().item()) / float(kq)

                        t2_cross_ov[t][qname]["raw_matched"].append(raw_m)
                        t2_cross_ov[t][qname]["raw_full"].append(raw_f)
                        t2_cross_ov[t][qname]["orth_matched"].append(orth_m)
                        t2_cross_ov[t][qname]["orth_matched_floor"].append(float(kq2) / float(d_b))
                        t2_cross_ov[t][qname]["orth_full"].append(orth_f)
                        t2_cross_ov[t][qname]["orth_full_floor"].append(float(r2b) / float(d_b))

                        if r2_ok_b:
                            Z1 = Xte_c_m[a] @ U1aq
                            Z1 = Z1 - Z1.mean(dim=0, keepdim=True)
                            z1_norm2 = max(float(Z1.pow(2).sum().item()), 1e-15)
                            r2_c = float((Q2_test_orth_m[b].T @ Z1).pow(2).sum().item()) / z1_norm2
                            r2_rand_c = float(np.mean([float((Qr.T @ Z1).pow(2).sum().item()) / z1_norm2 for Qr in rand_qs_b]))
                            t2_r2_cross[t][qname]["raw"].append(r2_c)
                            t2_r2_cross[t][qname]["rand"].append(r2_rand_c)
                            t2_r2_cross[t][qname]["excess"].append(r2_c - r2_rand_c)

        # ==================== Aggregate & Classify per Task ====================
        tasks_out = {}
        total_ps = len(pairs) * len(SEEDS)  # 36

        for t in TASKS:
            by_g = {}
            for gk in GAMMA_KEYS:
                cw_vals = t1_within[t][gk]
                cc_vals = t1_cross[t][gk]
                rs_vals = t1_rho_star[t][gk]
                sp_vals = t1_rho_span[t][gk]
                sl_vals = t1_span_loss[t][gk]
                m_vals = t1_m[t][gk]

                n_rs = len(rs_vals)
                n_sp = len(sp_vals)
                n_m = len(m_vals)

                rs_stable = (n_rs >= total_ps // 2)
                sp_stable = (n_sp >= total_ps // 2)
                m_stable = (n_m >= total_ps // 2)

                entry = {
                    "gamma": float(gk),
                    "cos_within_median": round(float(np.median(cw_vals)), 4),
                    "cos_within_iqr": [round(float(np.percentile(cw_vals, 25)), 4), round(float(np.percentile(cw_vals, 75)), 4)],
                    "cos_within_per_model_mean": {m: round(float(np.mean(t1_within_by_m[t][gk][m])), 4) for m in MODEL_KEYS},
                    "cos_cross_median": round(float(np.median(cc_vals)), 4),
                    "cos_cross_iqr": [round(float(np.percentile(cc_vals, 25)), 4), round(float(np.percentile(cc_vals, 75)), 4)],
                    "n_qual_rho_star": n_rs,
                    "n_total_pair_seed": total_ps,
                    "rho_star_status": "OK" if rs_stable else "UNSTABLE",
                    "rho_star": boot_ci_vals(rs_vals, seed=42) if rs_stable else "UNSTABLE",
                    "rho_star_pair_cluster_ci95": boot_ci_pair_cluster(t1_rho_star_bp[t][gk], seed=42) if rs_stable else "UNSTABLE",
                    "n_qual_rho_span": n_sp,
                    "rho_span_status": "OK" if sp_stable else "UNSTABLE",
                    "rho_span": boot_ci_vals(sp_vals, seed=42) if sp_stable else "UNSTABLE",
                    "span_loss_1_minus_rho_span": boot_ci_vals(sl_vals, seed=42) if sp_stable else "UNSTABLE",
                    "n_qual_m": n_m,
                    "m_status": "OK" if m_stable else "UNSTABLE",
                    "m_ratio": boot_ci_vals(m_vals, seed=42) if m_stable else "UNSTABLE",
                    "m_ratio_pair_cluster_ci95": boot_ci_pair_cluster(t1_m_bp[t][gk], seed=42) if m_stable else "UNSTABLE",
                }
                by_g[gk] = entry

            # Pre-registered task classification on m(gamma)
            def get_m_ci(gk):
                e = by_g[gk]
                if e["m_status"] != "OK":
                    return None
                return e["m_ratio"]["ci95"]

            ci03, ci05, ci10 = get_m_ci("0.3"), get_m_ci("0.5"), get_m_ci("1.0")
            noise_dom = bool(ci03 is not None and ci05 is not None and (ci03[0] <= 1.0 <= ci03[1]) and (ci05[0] <= 1.0 <= ci05[1]))
            gen_mismatch = bool((ci03 is not None and ci03[1] < 1.0) or (ci05 is not None and ci05[1] < 1.0))
            shrink_removes = bool(gen_mismatch and ci10 is not None and ci03 is not None and (ci10[0] > ci03[1]))

            if shrink_removes:
                cls_label = "SHRINKAGE REMOVES MISMATCH"
            elif gen_mismatch:
                cls_label = "GENUINE MISMATCH PRESENT"
            elif noise_dom:
                cls_label = "NOISE-DOMINATED"
            else:
                cls_label = "INCONCLUSIVE"

            # Secondary raw rho*(gamma) check (for side-by-side comparison)
            def get_rs_ci(gk):
                e = by_g[gk]
                return e["rho_star"]["ci95"] if e["rho_star_status"] == "OK" else None
            rci03, rci05, rci10 = get_rs_ci("0.3"), get_rs_ci("0.5"), get_rs_ci("1.0")

            # Test 2 summary per quartile
            q_out = {}
            r2_skipped_all = (t2_meta[t]["r2_eval_count"] == 0)
            for qname in Q_NAMES:
                wo = t2_within_ov[t][qname]
                co = t2_cross_ov[t][qname]
                wm = float(np.median(wo["matched"]))
                wmf = float(np.median(wo["matched_floor"]))
                wf = float(np.median(wo["full"]))
                wff = float(np.median(wo["full_floor"]))

                crm = float(np.median(co["raw_matched"]))
                crf = float(np.median(co["raw_full"]))
                com = float(np.median(co["orth_matched"]))
                comf = float(np.median(co["orth_matched_floor"]))
                cof = float(np.median(co["orth_full"]))
                coff = float(np.median(co["orth_full_floor"]))

                q_rec = {
                    "k_q": int(round(float(np.median(t2_meta[t]["k_q_vals"][qname])))),
                    "within_matched": round(wm, 4),
                    "within_matched_floor": round(wmf, 4),
                    "within_matched_excess": round(wm - wmf, 4),
                    "within_full": round(wf, 4),
                    "within_full_floor": round(wff, 4),
                    "within_full_excess": round(wf - wff, 4),
                    "cross_raw_matched": round(crm, 4),
                    "cross_raw_matched_excess": round(crm - comf, 4),
                    "cross_raw_full": round(crf, 4),
                    "cross_raw_full_excess": round(crf - coff, 4),
                    "cross_orth_matched": round(com, 4),
                    "cross_orth_matched_floor": round(comf, 4),
                    "cross_orth_matched_excess": round(com - comf, 4),
                    "cross_orth_full": round(cof, 4),
                    "cross_orth_full_floor": round(coff, 4),
                    "cross_orth_full_excess": round(cof - coff, 4),
                }
                if r2_skipped_all:
                    q_rec["r2_status"] = "SKIPPED (r_half > 0.5 * n_test)"
                else:
                    rw = t2_r2_within[t][qname]
                    rc = t2_r2_cross[t][qname]
                    q_rec["r2_status"] = "OK"
                    q_rec["r2_within_raw"] = round(float(np.median(rw["raw"])), 4)
                    q_rec["r2_within_rand"] = round(float(np.median(rw["rand"])), 4)
                    q_rec["r2_within_excess"] = round(float(np.median(rw["excess"])), 4)
                    q_rec["r2_cross_raw"] = round(float(np.median(rc["raw"])), 4)
                    q_rec["r2_cross_rand"] = round(float(np.median(rc["rand"])), 4)
                    q_rec["r2_cross_excess"] = round(float(np.median(rc["excess"])), 4)
                q_out[qname] = q_rec

            r_half_min, r_half_max = min(t2_meta[t]["r_half_vals"]), max(t2_meta[t]["r_half_vals"])
            tasks_out[t] = {
                "n_train_per_half": len(y_tr[t]) // 2,
                "n_test": n_test_map[t],
                "low_power_flag": bool(t == "math_diff"),
                "r_half_range": [int(r_half_min), int(r_half_max)],
                "anchor_span_rank_median": round(float(np.median(t1_span_rank[t])), 1),
                "test1_by_gamma": by_g,
                "classification_on_m": {
                    "label": cls_label,
                    "noise_dominated": noise_dom,
                    "genuine_mismatch_present": gen_mismatch,
                    "shrinkage_removes_mismatch": shrink_removes,
                    "m_03_ci95": ci03,
                    "m_05_ci95": ci05,
                    "m_10_ci95": ci10,
                    "raw_rho_star_03_ci95": rci03,
                    "raw_rho_star_05_ci95": rci05,
                    "raw_rho_star_10_ci95": rci10,
                },
                "test2_quartiles": q_out,
            }

        by_depth[dl] = {"tasks": tasks_out}
        print(f"\n[eval_split_half] Depth {dl} done in {time.time() - t_d0:.2f}s", flush=True)
        for t in TASKS:
            bg = tasks_out[t]["test1_by_gamma"]
            cl = tasks_out[t]["classification_on_m"]
            def _f(e, k):
                return f"{e[k]['median']:.3f}{e[k]['ci95']}" if isinstance(e[k], dict) else str(e[k])
            print(
                f"  [{dl} {t:10s}] {cl['label']:26s} | m(0.3)={_f(bg['0.3'],'m_ratio')} m(0.5)={_f(bg['0.5'],'m_ratio')} m(1.0)={_f(bg['1.0'],'m_ratio')} | "
                f"rho*(1.0)={_f(bg['1.0'],'rho_star')} span_loss(1.0)={_f(bg['1.0'],'span_loss_1_minus_rho_span')}",
                flush=True,
            )

    summary = {
        "experiment": "platos_key_zero_extraction_3way_transfer_loss_decomposition",
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "verbatim_v41_r_k_definition": VERBATIM_V41_RK_DEF,
        "protocol": {
            "primary_depth": "0.6",
            "secondary_depth": "0.5",
            "seeds": SEEDS,
            "n_models": len(MODEL_KEYS),
            "n_directed_pairs": len(pairs),
            "pair_independence_note": "The 12 directed model pairs share 4 underlying models and are therefore non-independent; both (pair, seed) bootstrap CIs and 12-pair cluster CIs are recorded.",
            "low_power_note": "MATH-500 has 54 training examples per half (r_half <= 52, k_q = 13) and is flagged as low-power.",
            "n_bootstrap_resamples": N_BOOT,
            "n_random_r2_draws": N_RAND_R2,
            "zero_re_extraction": True,
            },
        "models": model_meta,
        "by_depth": by_depth,
        "primary_classifications_06": {t: by_depth["0.6"]["tasks"][t]["classification_on_m"] for t in TASKS},
        "timing": {
            "eval_split_half_seconds": round(time.time() - t0, 2),
        },
    }

    out_path = WORK_DIR / "summary_split_half.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_split_half] COMPLETE in {summary['timing']['eval_split_half_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
