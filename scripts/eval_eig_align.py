#!/usr/bin/env python3
"""
Zero-Extraction Eigenvector Cross-Model Alignment Mechanism Test (eval_eig_align.py).

Loads pre-extracted fp16 activations (states_*_fp16.npz) and splits_svop.json.gz
without loading or running any LLM. Evaluates in fp64/fp32 across all 12 directed
pairs, 4 tasks, 3 seeds, at 0.6 -> 0.6 (primary) and 0.5 -> 0.5 (secondary).

Pre-Registered Verdict Rule (0.6 -> 0.6; unit of aggregation = 12 directed pairs):
  Mechanism SUPPORTED iff on >= 3/4 tasks:
    1. Median Spearman rho(log lambda_k, signed r_k) > +0.30 across the 12 directed
       pairs, with >= 10/12 directed pairs positive (rho > 0); AND
    2. Top-quartile source variance eigenvectors (Q1, highest lambda_k) achieve
       strictly higher mean cross-model signed correlation r_k than bottom-quartile
       non-zero eigenvectors (Q4, lowest lambda_k > 1e-8) by >= +0.15 on >= 10/12
       directed pairs; AND
    3. Median cross-model probe cosine cos(R_{A->B} w_A(gamma), w_B(gamma)) increases
       monotonically as gamma -> 1.0 (allowing at most 1 adjacent inversion within
       1-SD seed noise).
  Otherwise INCONCLUSIVE (if partial gates/tasks pass) or KILL.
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
from scipy.stats import pearsonr, spearmanr

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
DEPTH_LABELS = ["0.5", "0.6"]
GAMMA_GRID = [0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0]
GAMMA_KEYS = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0"]
EIG_EPS = 1e-8

PRE_REGISTERED_RULE_TEXT = (
    "Mechanism SUPPORTED iff on >= 3/4 tasks at 0.6 -> 0.6 (unit of aggregation = 12 directed pairs): "
    "(1) Median Spearman rho(log lambda_k, signed r_k) > +0.30 across the 12 directed pairs with >= 10/12 pairs positive (rho > 0); AND "
    "(2) Top-quartile source variance eigenvectors (Q1, highest lambda_k) exceed bottom-quartile non-zero eigenvectors "
    "(Q4, lowest lambda_k > 1e-8) in mean cross-model signed correlation r_k by >= +0.15 on >= 10/12 directed pairs; AND "
    "(3) Median cross-model probe cosine cos(R_{A->B} w_A(gamma), w_B(gamma)) increases monotonically as gamma -> 1.0 "
    "(gamma in {0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0}, allowing at most 1 adjacent inversion within 1-SD seed noise). "
    "Otherwise INCONCLUSIVE or KILL."
)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_eig_align"))
ACT_DIR = Path(os.environ.get("ACT_DIR", str(WORK_DIR / "activations")))
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Exact fp64 Linear Algebra ====================

def fit_op_svd_f64(A0: torch.Tensor, B0: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal Procrustes R_{A->B} matching eval_cov_sweep.py, computed in float64."""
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
    """
    Exact fp64 thin-SVD eigendecomposition of within-class covariance Sigma_W:
      Sigma_W = (1 / (n - 2)) * (sum_{y=1}(x - mu_1)(x - mu_1)^T + sum_{y=0}(x - mu_0)(x - mu_0)^T)
    Returns:
      - lambdas_nz: (r,) float64 eigenvalues > EIG_EPS, descending
      - V_nz:       (d, r) float64 orthonormal eigenvectors corresponding to lambdas_nz
      - w_gammas:   dict[gamma_key -> (d,) float64 unit-normalized shrinkage-LDA probe]
    """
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
    eigvals = S * S  # descending
    tr_over_d = max(float(eigvals.sum().item()) / float(d), 1e-12)
    V = Vt.T  # (d, rank_full)

    # Shrinkage-LDA family via exact Woodbury identity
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

    # Strictly non-zero eigenvalues > EIG_EPS (theoretical max rank <= n - 2)
    keep = eigvals > EIG_EPS
    lambdas_nz = eigvals[keep]
    V_nz = V[:, keep].contiguous()
    return lambdas_nz, V_nz, w_gammas


def vectorized_pearson_cols(P_a: np.ndarray, P_b: np.ndarray) -> np.ndarray:
    """Signed Pearson correlation per column between P_a (N, r) and P_b (N, r) in fp64."""
    da = P_a - P_a.mean(axis=0, keepdims=True)
    db = P_b - P_b.mean(axis=0, keepdims=True)
    na = np.sqrt(np.sum(da * da, axis=0))
    nb = np.sqrt(np.sum(db * db, axis=0))
    denom = na * nb
    r = np.zeros(P_a.shape[1], dtype=np.float64)
    valid = denom > 1e-15
    r[valid] = np.sum(da[:, valid] * db[:, valid], axis=0) / denom[valid]
    return np.clip(r, -1.0, 1.0)


def check_monotonic_increasing(labels: list[str], means: list[float], stds: list[float]) -> dict:
    """Same operationalization as eval_cov_sweep.py: net increase, <= 1 adjacent inversion within 1-SD seed noise."""
    steps, inversions = [], []
    for i in range(len(means) - 1):
        diff = means[i + 1] - means[i]
        noise = math.sqrt(stds[i] ** 2 + stds[i + 1] ** 2)
        is_inv = diff < -1e-9
        within_noise = (abs(diff) <= noise + 1e-6) if is_inv else True
        rec = {
            "from": labels[i],
            "to": labels[i + 1],
            "delta": round(diff, 4),
            "combined_seed_sd": round(noise, 4),
            "is_inversion": bool(is_inv),
            "within_seed_noise": bool(within_noise),
        }
        steps.append(rec)
        if is_inv:
            inversions.append(rec)
    net_inc = bool(means[-1] > means[0])
    passes = bool(net_inc and len(inversions) <= 1 and all(inv["within_seed_noise"] for inv in inversions))
    return {
        "pass": passes,
        "net_increase": net_inc,
        "start_val": round(means[0], 4),
        "end_val": round(means[-1], 4),
        "net_delta": round(means[-1] - means[0], 4),
        "n_inversions": len(inversions),
        "n_inversions_exceeding_seed_noise": sum(1 for inv in inversions if not inv["within_seed_noise"]),
        "steps": steps,
    }


def verify_math_units():
    """Verify thin-SVD eigendecomposition, Woodbury shrinkage-LDA, and vectorized Pearson against reference routines."""
    rng = np.random.default_rng(77)
    X = torch.tensor(rng.normal(size=(36, 96)), dtype=torch.float64, device=DEVICE)
    y = np.array([1] * 18 + [0] * 18, dtype=np.int32)
    lam, V, wg = within_class_eig_and_shrinkage(X, y, GAMMA_GRID)

    X1, X0 = X[:18], X[18:]
    Xc = torch.cat([X1 - X1.mean(dim=0), X0 - X0.mean(dim=0)], dim=0)
    Sw = (Xc.T @ Xc) / 34.0
    evals_ref, evecs_ref = torch.linalg.eigh(Sw)
    order = torch.argsort(evals_ref, descending=True)
    evals_ref = evals_ref[order]
    keep_ref = evals_ref > EIG_EPS
    assert lam.shape[0] == int(keep_ref.sum().item()) == 34
    assert float((lam - evals_ref[keep_ref]).abs().max().item()) < 1e-10

    # Verify Sigma_W v_k = lambda_k v_k
    resid = float((Sw @ V - V * lam.unsqueeze(0)).abs().max().item())
    assert resid < 1e-10, f"Eigenvector residual too large: {resid}"

    # Verify Woodbury shrinkage-LDA vs dense solve
    lam_iso = torch.trace(Sw) / 96.0
    delta = X1.mean(dim=0) - X0.mean(dim=0)
    I = torch.eye(96, dtype=torch.float64, device=DEVICE)
    for g, gk in zip(GAMMA_GRID, GAMMA_KEYS):
        w_ref = torch.linalg.solve((1.0 - g) * Sw + g * lam_iso * I, delta)
        w_ref = w_ref / w_ref.norm()
        assert float((wg[gk] - w_ref).abs().max().item()) < 1e-10

    # Verify vectorized Pearson vs scipy.stats.pearsonr
    A_np = rng.normal(size=(50, 10))
    B_np = 0.6 * A_np + rng.normal(size=(50, 10))
    r_vec = vectorized_pearson_cols(A_np, B_np)
    for j in range(10):
        r_ref = pearsonr(A_np[:, j], B_np[:, j])[0]
        assert abs(r_vec[j] - r_ref) < 1e-12
    print("[eval_eig_align] Unit checks passed (eigh <1e-10, Woodbury <1e-10, Pearson <1e-12)", flush=True)


# ==================== Main Orchestrator ====================

def main():
    t0 = time.time()
    print(f"[eval_eig_align] Starting Zero-Extraction Eigenvector Alignment Test on {DEVICE} (threads=4)", flush=True)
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
        model_meta[mk] = {
            "repo_id": meta["repo_id"],
            "num_layers": meta["num_layers"],
            "hidden_size": meta["hidden_size"],
            "layer_indices": meta["layer_indices"],
            "activation_file": npz_path.name,
        }
        z.close()
        print(f"[eval_eig_align] Loaded {mk} {tuple(H_gpu[mk].shape)} (fp64 on {DEVICE})", flush=True)

    def sl(mk: str, di: int, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][di, a:b, :]

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    by_depth = {}
    for di, dl in enumerate(DEPTH_LABELS):
        t_d0 = time.time()

        # Precompute exact fp64 Sigma_W eigendecomposition & shrinkage-LDA probes per (model, task)
        eig_data = {}   # (mk, t) -> (lambdas_nz_np, V_nz_gpu, w_gammas_gpu)
        for mk in MODEL_KEYS:
            for t in TASKS:
                lam_t, V_t, wg_t = within_class_eig_and_shrinkage(sl(mk, di, f"{t}_train"), y_tr[t], GAMMA_GRID)
                eig_data[(mk, t)] = (lam_t.cpu().numpy(), V_t, wg_t)

        # Storage per task -> per pair -> across 3 seeds
        pair_seed_stats = {t: {f"{a}->{b}": [] for a, b in pairs} for t in TASKS}
        probe_cos_by_seed = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        probe_dot_by_seed = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        probe_cos_by_pair = {t: {f"{a}->{b}": {gk: [] for gk in GAMMA_KEYS} for a, b in pairs} for t in TASKS}

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            anc_mu, anc_A0, anc_tr = {}, {}, {}
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                mu_m = anc_m.mean(dim=0, keepdim=True)
                A0_m = anc_m - mu_m
                anc_mu[mk] = mu_m
                anc_A0[mk] = A0_m
                anc_tr[mk] = float((A0_m * A0_m).sum().item())  # proportional to tr(Sigma_anchor)

            for a, b in pairs:
                pk = f"{a}->{b}"
                R_ab = fit_op_svd_f64(anc_A0[a], anc_A0[b])  # (d_b, d_a)
                scale_ba = anc_tr[b] / max(anc_tr[a], 1e-12)

                for t in TASKS:
                    lam_a_np, V_a, wg_a = eig_data[(a, t)]
                    _, _, wg_b = eig_data[(b, t)]

                    # Map all r non-zero source eigenvectors via R_{A->B}
                    V_tilde = R_ab @ V_a  # (d_b, r)
                    mapped_norms = torch.linalg.norm(V_tilde, dim=0).cpu().numpy()

                    # Paired held-out test activations centered by each model's 600-anchor mean
                    X_a_te = sl(a, di, f"{t}_test") - anc_mu[a]
                    X_b_te = sl(b, di, f"{t}_test") - anc_mu[b]

                    P_a = (X_a_te @ V_a).cpu().numpy()       # (n_test, r)
                    P_b = (X_b_te @ V_tilde).cpu().numpy()   # (n_test, r)

                    r_signed = vectorized_pearson_cols(P_a, P_b)
                    r_abs = np.abs(r_signed)

                    var_a = np.var(P_a, axis=0)
                    var_b = np.var(P_b, axis=0)
                    vpr = (var_b / np.maximum(var_a, 1e-15)) / scale_ba

                    log_lam = np.log(lam_a_np)
                    rho_signed = float(spearmanr(log_lam, r_signed)[0])
                    rho_abs = float(spearmanr(log_lam, r_abs)[0])
                    rho_vpr = float(spearmanr(log_lam, vpr)[0])

                    # Eigenvalue quartiles Q1 (highest) .. Q4 (lowest non-zero > 1e-8)
                    r_cnt = len(lam_a_np)
                    q_splits = np.array_split(np.arange(r_cnt), 4)
                    q_r = [float(np.mean(r_signed[qi])) for qi in q_splits]
                    q_abs = [float(np.mean(r_abs[qi])) for qi in q_splits]
                    q_vpr = [float(np.median(vpr[qi])) for qi in q_splits]
                    q_norm = [float(np.mean(mapped_norms[qi])) for qi in q_splits]

                    pair_seed_stats[t][pk].append({
                        "r_nonzero": r_cnt,
                        "rho_signed": rho_signed,
                        "rho_abs": rho_abs,
                        "rho_vpr": rho_vpr,
                        "Q1_r": q_r[0],
                        "Q2_r": q_r[1],
                        "Q3_r": q_r[2],
                        "Q4_r": q_r[3],
                        "delta_Q1_Q4": q_r[0] - q_r[3],
                        "Q1_abs_r": q_abs[0],
                        "Q4_abs_r": q_abs[3],
                        "Q1_vpr_med": q_vpr[0],
                        "Q2_vpr_med": q_vpr[1],
                        "Q3_vpr_med": q_vpr[2],
                        "Q4_vpr_med": q_vpr[3],
                        "Q1_Rnorm": q_norm[0],
                        "Q4_Rnorm": q_norm[3],
                    })

                    # Probe direction alignment cos(R_{A->B} w_A(gamma), w_B(gamma)) across gamma
                    for gk in GAMMA_KEYS:
                        w_rot = R_ab @ wg_a[gk]
                        dot_val = float(torch.dot(w_rot, wg_b[gk]).item())
                        cos_val = dot_val / max(float(w_rot.norm().item()) * float(wg_b[gk].norm().item()), 1e-12)
                        probe_cos_by_seed[t][gk][s].append(cos_val)
                        probe_dot_by_seed[t][gk][s].append(dot_val)
                        probe_cos_by_pair[t][pk][gk].append(cos_val)

        # Aggregate strictly with directed model pairs (n = 12) as the unit of aggregation
        tasks_out = {}
        for t in TASKS:
            pair_table = {}
            rhos, rhos_abs, gaps = [], [], []
            q1s, q2s, q3s, q4s = [], [], [], []
            vpr1s, vpr4s, rn1s, rn4s = [], [], [], []
            r_nonzero_counts = []

            for a, b in pairs:
                pk = f"{a}->{b}"
                recs = pair_seed_stats[t][pk]
                p_avg = {
                    "r_nonzero": int(recs[0]["r_nonzero"]),
                    "rho_signed": round(float(np.mean([x["rho_signed"] for x in recs])), 4),
                    "rho_signed_seed_sd": round(float(np.std([x["rho_signed"] for x in recs])), 4),
                    "rho_abs": round(float(np.mean([x["rho_abs"] for x in recs])), 4),
                    "rho_vpr": round(float(np.mean([x["rho_vpr"] for x in recs])), 4),
                    "Q1_r": round(float(np.mean([x["Q1_r"] for x in recs])), 4),
                    "Q2_r": round(float(np.mean([x["Q2_r"] for x in recs])), 4),
                    "Q3_r": round(float(np.mean([x["Q3_r"] for x in recs])), 4),
                    "Q4_r": round(float(np.mean([x["Q4_r"] for x in recs])), 4),
                    "delta_Q1_Q4": round(float(np.mean([x["delta_Q1_Q4"] for x in recs])), 4),
                    "Q1_abs_r": round(float(np.mean([x["Q1_abs_r"] for x in recs])), 4),
                    "Q4_abs_r": round(float(np.mean([x["Q4_abs_r"] for x in recs])), 4),
                    "Q1_vpr_med": round(float(np.mean([x["Q1_vpr_med"] for x in recs])), 4),
                    "Q4_vpr_med": round(float(np.mean([x["Q4_vpr_med"] for x in recs])), 4),
                    "Q1_Rnorm": round(float(np.mean([x["Q1_Rnorm"] for x in recs])), 4),
                    "Q4_Rnorm": round(float(np.mean([x["Q4_Rnorm"] for x in recs])), 4),
                    "probe_cos_by_gamma": {gk: round(float(np.mean(probe_cos_by_pair[t][pk][gk])), 4) for gk in GAMMA_KEYS},
                }
                pair_table[pk] = p_avg
                rhos.append(p_avg["rho_signed"])
                rhos_abs.append(p_avg["rho_abs"])
                gaps.append(p_avg["delta_Q1_Q4"])
                q1s.append(p_avg["Q1_r"])
                q2s.append(p_avg["Q2_r"])
                q3s.append(p_avg["Q3_r"])
                q4s.append(p_avg["Q4_r"])
                vpr1s.append(p_avg["Q1_vpr_med"])
                vpr4s.append(p_avg["Q4_vpr_med"])
                rn1s.append(p_avg["Q1_Rnorm"])
                rn4s.append(p_avg["Q4_Rnorm"])
                r_nonzero_counts.append(p_avg["r_nonzero"])

            # Probe cosine curve across gamma (3-seed mean & std of 12-pair medians)
            probe_curve = {}
            cos_means, cos_stds = [], []
            for gk in GAMMA_KEYS:
                meds_cos = [float(np.median(probe_cos_by_seed[t][gk][s])) for s in SEEDS]
                meds_dot = [float(np.median(probe_dot_by_seed[t][gk][s])) for s in SEEDS]
                pair_means_g = [pair_table[f"{a}->{b}"]["probe_cos_by_gamma"][gk] for a, b in pairs]
                cm = float(np.mean(meds_cos))
                cs = float(np.std(meds_cos))
                cos_means.append(cm)
                cos_stds.append(cs)
                probe_curve[gk] = {
                    "gamma": float(gk),
                    "median_cos": round(cm, 4),
                    "seed_sd_cos": round(cs, 4),
                    "iqr_pairs_cos": [round(float(np.percentile(pair_means_g, 25)), 4), round(float(np.percentile(pair_means_g, 75)), 4)],
                    "min_max_pairs_cos": [round(float(np.min(pair_means_g)), 4), round(float(np.max(pair_means_g)), 4)],
                    "median_dot_unnorm": round(float(np.mean(meds_dot)), 4),
                }
            cos_mono = check_monotonic_increasing(GAMMA_KEYS, cos_means, cos_stds)

            med_rho = float(np.median(rhos))
            n_rho_pos = int(sum(1 for x in rhos if x > 0.0))
            med_gap = float(np.median(gaps))
            n_gap_ge_015 = int(sum(1 for x in gaps if x >= 0.15))

            gate1 = bool(med_rho > 0.30 and n_rho_pos >= 10)
            gate2 = bool(n_gap_ge_015 >= 10)
            gate3 = bool(cos_mono["pass"])

            tasks_out[t] = {
                "r_nonzero_range": [int(min(r_nonzero_counts)), int(max(r_nonzero_counts))],
                "eig_alignment_summary": {
                    "median_spearman_rho_signed": round(med_rho, 4),
                    "iqr_spearman_rho_signed": [round(float(np.percentile(rhos, 25)), 4), round(float(np.percentile(rhos, 75)), 4)],
                    "min_max_spearman_rho_signed": [round(float(np.min(rhos)), 4), round(float(np.max(rhos)), 4)],
                    "n_pairs_rho_positive": n_rho_pos,
                    "median_spearman_rho_abs": round(float(np.median(rhos_abs)), 4),
                    "Q1_r_median": round(float(np.median(q1s)), 4),
                    "Q2_r_median": round(float(np.median(q2s)), 4),
                    "Q3_r_median": round(float(np.median(q3s)), 4),
                    "Q4_r_median": round(float(np.median(q4s)), 4),
                    "delta_Q1_Q4_median": round(med_gap, 4),
                    "delta_Q1_Q4_iqr": [round(float(np.percentile(gaps, 25)), 4), round(float(np.percentile(gaps, 75)), 4)],
                    "n_pairs_delta_Q1_Q4_ge_015": n_gap_ge_015,
                    "Q1_vpr_median": round(float(np.median(vpr1s)), 4),
                    "Q4_vpr_median": round(float(np.median(vpr4s)), 4),
                    "Q1_Rnorm_median": round(float(np.median(rn1s)), 4),
                    "Q4_Rnorm_median": round(float(np.median(rn4s)), 4),
                },
                "probe_alignment_by_gamma": probe_curve,
                "probe_cos_monotonicity": cos_mono,
                "gates": {
                    "gate1_rho_gt_030_and_10of12_pos": gate1,
                    "gate2_Q1_minus_Q4_ge_015_on_10of12": gate2,
                    "gate3_probe_cos_monotone_gamma_to_1": gate3,
                    "task_all_3_pass": bool(gate1 and gate2 and gate3),
                },
                "per_pair": pair_table,
            }

        by_depth[dl] = {"tasks": tasks_out}
        print(f"\n[eval_eig_align] Depth {dl} done in {time.time() - t_d0:.2f}s", flush=True)
        for t in TASKS:
            es = tasks_out[t]["eig_alignment_summary"]
            pc = tasks_out[t]["probe_alignment_by_gamma"]
            gt = tasks_out[t]["gates"]
            print(
                f"  [{dl} {t:10s}] rho={es['median_spearman_rho_signed']:+.4f} ({es['n_pairs_rho_positive']}/12 pos) | "
                f"Q1={es['Q1_r_median']:.4f} Q4={es['Q4_r_median']:.4f} dQ={es['delta_Q1_Q4_median']:+.4f} ({es['n_pairs_delta_Q1_Q4_ge_015']}/12 >=0.15) | "
                f"cos(0.001->1.0)={pc['0.001']['median_cos']:.4f}->{pc['1.0']['median_cos']:.4f} (mono={gt['gate3_probe_cos_monotone_gamma_to_1']}) | "
                f"ALL3={gt['task_all_3_pass']}",
                flush=True,
            )

    # Strict Pre-Registered Verdict Evaluation at 0.6 -> 0.6
    d6_tasks = by_depth["0.6"]["tasks"]
    per_task_v = {t: d6_tasks[t]["gates"] for t in TASKS}
    n_pass_all3 = sum(1 for t in TASKS if per_task_v[t]["task_all_3_pass"])
    n_g1 = sum(1 for t in TASKS if per_task_v[t]["gate1_rho_gt_030_and_10of12_pos"])
    n_g2 = sum(1 for t in TASKS if per_task_v[t]["gate2_Q1_minus_Q4_ge_015_on_10of12"])
    n_g3 = sum(1 for t in TASKS if per_task_v[t]["gate3_probe_cos_monotone_gamma_to_1"])
    n_partial = sum(
        1 for t in TASKS
        if (int(per_task_v[t]["gate1_rho_gt_030_and_10of12_pos"])
            + int(per_task_v[t]["gate2_Q1_minus_Q4_ge_015_on_10of12"])
            + int(per_task_v[t]["gate3_probe_cos_monotone_gamma_to_1"])) >= 2
    )

    if n_pass_all3 >= 3:
        verdict_str = "SUPPORTED"
    elif n_pass_all3 >= 1 or n_partial >= 2:
        verdict_str = "INCONCLUSIVE"
    else:
        verdict_str = "KILL"

    verdict = {
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "verdict": verdict_str,
        "n_tasks_pass_all_3_gates": n_pass_all3,
        "n_tasks_gate1_rho": n_g1,
        "n_tasks_gate2_quartile_gap": n_g2,
        "n_tasks_gate3_probe_cos_monotone": n_g3,
        "per_task": per_task_v,
    }

    print("\n[eval_eig_align] === PRE-REGISTERED VERDICT (0.6 -> 0.6) ===")
    print(json.dumps(verdict, indent=2), flush=True)

    git_audit = None
    audit_path = WORK_DIR / "git_verdict_audit.json"
    if audit_path.exists():
        git_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    summary = {
        "experiment": "platos_key_eigenvector_cross_model_alignment_mechanism",
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "protocol": {
            "primary_depth": "0.6",
            "secondary_depth": "0.5",
            "seeds": SEEDS,
            "n_directed_pairs": len(pairs),
            "unit_of_aggregation": "12 directed model pairs (3-seed averages per pair; no pooling of pairs/seeds as independent n for p-values)",
            "eigenvalue_threshold": EIG_EPS,
            "zero_re_extraction": True,
        },
        "models": model_meta,
        "by_depth": by_depth,
        "verdict": verdict,
        "git_verdict_audit": git_audit,
        "timing": {
            "eval_eig_align_seconds": round(time.time() - t0, 2),
        },
    }

    out_path = WORK_DIR / "summary_eig_align.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_eig_align] COMPLETE in {summary['timing']['eval_eig_align_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
