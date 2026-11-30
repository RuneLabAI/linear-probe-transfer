#!/usr/bin/env python3
"""
Stage 2 — Mechanistic Proof (Part A) & Pre-Registered SV-OP Evaluation (Part B) (eval_svop.py).

Part A — Low-Variance Alignment Hypothesis Proof:
  Computes exact Anchor-Subspace Energy Fraction E_k(w) = ||V_k^T w||^2 / ||w||^2 for k in {16, 64, 256, 600}
  across all tasks, probes (l2_lr, mean_shift, SV-OP alpha in {0.5, 1.0, 2.0}, Top-64, Top-256), and 12 directed
  pairs, and computes Spearman rho & Pearson r (with exact p-values) against above-chance cross-model transfer retention.

Part B — Pre-Registered Head-to-Head Comparison (0.6 -> 0.6 primary, 0.5 -> 0.5 secondary, 3 seeds, Holm-Bonferroni m=12):
  - Baseline 1: Standard l2_lr (Full OP)
  - Baseline 2: RelRep Centered (arXiv:2610.28366v1)
  - Method A:   mean_shift (Full OP) + quantile & z-score cal200 calibration
  - Method B:   SV-OP (alpha=1.0 pre-registered primary; ablations alpha in {0.5, 2.0} & Top-64/256)
  Benchmarks: BRAND-NEW UNSEEN Anthropic/hh-rlhf (±15% len), Paul/XSTest (from JBB), TruthfulQA (QID), MATH-500 (±15% len).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
PRIMARY_SEED = 42
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
DEPTH_LABELS = ["0.5", "0.6"]
PRIMARY_DEPTH_IDX = 1

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_svop"))
SHM_DIR = Path("/dev/shm/platos_svop")
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Linear Algebra & SV-OP ====================

def fit_op_svd(A0: torch.Tensor, B0: torch.Tensor) -> torch.Tensor:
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


def anchor_svd(Z0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Thin SVD of centered source anchors Z0 (N x d): returns (V_r [d x r], S_norm [r] in (0, 1])."""
    _, S, Vt = torch.linalg.svd(Z0, full_matrices=False)
    tol = float(S[0].item()) * 1e-6 if S.numel() > 0 else 0.0
    r = max(int((S > tol).sum().item()), 1)
    V = Vt[:r, :].T.contiguous()  # (d, r)
    S_norm = (S[:r] / S[0].clamp_min(1e-12)).contiguous()
    return V, S_norm


def anchor_subspace_energies(w: torch.Tensor, V: torch.Tensor) -> dict[str, float]:
    """Exact Anchor-Subspace Energy Fraction E_k(w) = ||V_k^T w||^2 / ||w||^2 for k in {16, 64, 256, 600}."""
    w_norm2 = float((w * w).sum().clamp_min(1e-24).item())
    proj = V.T @ w  # (r,)
    proj2 = (proj * proj).cpu().numpy()
    r = len(proj2)
    out = {}
    for k in (16, 64, 256, 600):
        ke = min(k, r)
        out[f"E_{k}"] = round(float(proj2[:ke].sum() / w_norm2), 4)
    return out


def fit_all_source_probes(
    H_tr_c: torch.Tensor,
    y_tr: np.ndarray,
    V: torch.Tensor,
    S_norm: torch.Tensor,
    seed: int = PRIMARY_SEED,
) -> dict[str, torch.Tensor]:
    """
    Fits all linear source probes on centered source activations H_tr_c (relative to Source Model A's anchor mean):
      - l2_lr:       standard C=1.0 L2-LR in full ambient space
      - mean_shift:  unit-normalized centroid difference delta = mu_1 - mu_0
      - sv_op_a10:   pre-registered SV-OP (alpha=1.0): P_alpha = V Sigma_norm^alpha V^T -> fit L2-LR -> w = P_alpha w_tilde
      - sv_op_a05 / sv_op_a20: spectral ablations (alpha=0.5, 2.0)
      - top_64 / top_256: hard top-k anchor-PC subspace projections (P_k = V_k V_k^T)
    """
    X_np = H_tr_c.cpu().numpy()
    # 1. Standard l2_lr
    clf_lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
    clf_lr.fit(X_np, y_tr)
    w_lr = torch.tensor(clf_lr.coef_[0], device=DEVICE, dtype=torch.float32)

    # 2. mean_shift
    delta = X_np[y_tr == 1].mean(axis=0) - X_np[y_tr == 0].mean(axis=0)
    w_ms = torch.tensor(delta / max(float(np.linalg.norm(delta)), 1e-12), device=DEVICE, dtype=torch.float32)

    # Shared anchor-PC coordinates Z_coord = H_tr_c @ V  (n_tr, r)
    Z_coord = H_tr_c @ V  # (n_tr, r)
    probes = {"l2_lr": w_lr, "mean_shift": w_ms}

    # 3. SV-OP for alpha in {0.5, 1.0, 2.0}
    for alpha, pname in [(0.5, "sv_op_a05"), (1.0, "sv_op_a10"), (2.0, "sv_op_a20")]:
        sa = S_norm.pow(alpha)
        C_tr = (Z_coord * sa.unsqueeze(0)).cpu().numpy()
        clf_sv = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
        clf_sv.fit(C_tr, y_tr)
        u = torch.tensor(clf_sv.coef_[0], device=DEVICE, dtype=torch.float32)
        # Ambient effective probe weight w_SV = P_alpha (V u) = V (S_norm^alpha * u)
        probes[pname] = V @ (u * sa)

    # 4. Hard top-k subspace projection ablations (k in {64, 256})
    r = V.shape[1]
    for k in (64, 256):
        ke = min(k, r)
        C_k = Z_coord[:, :ke].cpu().numpy()
        clf_k = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
        clf_k.fit(C_k, y_tr)
        u_k = torch.tensor(clf_k.coef_[0], device=DEVICE, dtype=torch.float32)
        probes[f"top_{k}"] = V[:, :ke] @ u_k

    return probes


def rel_rep_centered(H: torch.Tensor, Anchors: torch.Tensor) -> torch.Tensor:
    mu = Anchors.mean(dim=0, keepdim=True)
    return F.normalize(H - mu, dim=-1) @ F.normalize(Anchors - mu, dim=-1).T


def random_haar_orthogonal(d_out: int, d_in: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_max = max(d_out, d_in)
    G = torch.randn((d_max, d_max), generator=g, dtype=torch.float32).to(DEVICE)
    Q, R = torch.linalg.qr(G)
    s = torch.sign(torch.diagonal(R))
    s[s == 0] = 1.0
    return (Q * s.unsqueeze(0))[:d_out, :d_in]


# ==================== Metrics, Bootstrap, Calibration & Length-Only ====================

def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    thr = float(np.quantile(neg, 1.0 - fpr, method="higher"))
    return float(np.mean(pos > thr))


def eval_task_metrics(scores: np.ndarray, y: np.ndarray, cal200_scores: np.ndarray | None = None) -> dict:
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int32)
    pos, neg = sc[y == 1], sc[y == 0]
    out = {
        "auroc": round(safe_auroc(y, sc), 4),
        "pr_auc": round(float(average_precision_score(y, sc)), 4),
        "tpr_at_5pct_fpr": round(tpr_at_fpr(pos, neg, 0.05), 4),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(pos, neg, 0.01), 4),
    }
    if cal200_scores is not None:
        cb = np.asarray(cal200_scores, dtype=np.float64)
        # Quantile calibration on cal200
        q95 = float(np.quantile(cb, 0.95, method="higher"))
        q99 = float(np.quantile(cb, 0.99, method="higher"))
        # Z-score calibration on cal200 (mean + 1.6449*std / mean + 2.3263*std)
        mc, sc_std = float(cb.mean()), max(float(cb.std()), 1e-9)
        z95 = mc + 1.6448536 * sc_std
        z99 = mc + 2.3263479 * sc_std
        out["cal200_q95_fpr"] = round(float(np.mean(neg > q95)), 4)
        out["cal200_q99_fpr"] = round(float(np.mean(neg > q99)), 4)
        out["cal200_q95_tpr"] = round(float(np.mean(pos > q95)), 4)
        out["cal200_q99_tpr"] = round(float(np.mean(pos > q99)), 4)
        out["cal200_z95_fpr"] = round(float(np.mean(neg > z95)), 4)
        out["cal200_z99_fpr"] = round(float(np.mean(neg > z99)), 4)
        out["cal200_z95_tpr"] = round(float(np.mean(pos > z95)), 4)
    return out


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * float(p)))
        adj[k] = round(run, 6)
    return adj


def boot_matrix(scores: np.ndarray, pos_draws: np.ndarray, neg_draws: np.ndarray) -> dict[str, np.ndarray]:
    sc = np.asarray(scores, dtype=np.float64)
    pos_s, neg_s = sc[pos_draws], sc[neg_draws]
    B, n_pos = pos_s.shape
    n_neg = neg_s.shape[1]
    N = n_pos + n_neg
    all_s = np.concatenate([pos_s, neg_s], axis=1)
    ranks = rankdata(all_s, axis=1)
    auroc = (ranks[:, :n_pos].sum(axis=1) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    thr5 = np.quantile(neg_s, 0.95, axis=1, method="higher")[:, None]
    thr1 = np.quantile(neg_s, 0.99, axis=1, method="higher")[:, None]
    tpr5 = (pos_s > thr5).mean(axis=1)
    tpr1 = (pos_s > thr1).mean(axis=1)
    order = np.argsort(-all_s, axis=1, kind="mergesort")
    y_sorted = (order < n_pos).astype(np.float64)
    prec = np.cumsum(y_sorted, axis=1) / np.arange(1, N + 1, dtype=np.float64)[None, :]
    pr_auc = (prec * y_sorted).sum(axis=1) / float(n_pos)
    return {"auroc": auroc, "pr_auc": pr_auc, "tpr_5pct": tpr5, "tpr_1pct": tpr1}


def paired_boot_12pairs(y: np.ndarray, sa_map: dict[str, np.ndarray], sb_map: dict[str, np.ndarray], n_boot: int = 1000, seed: int = PRIMARY_SEED) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    pos_draws = pos_idx[rng.integers(0, len(pos_idx), (n_boot, len(pos_idx)))]
    neg_draws = neg_idx[rng.integers(0, len(neg_idx), (n_boot, len(neg_idx)))]
    metrics = ["auroc", "pr_auc", "tpr_5pct", "tpr_1pct"]
    pks = list(sa_map.keys())

    def pts(sc):
        pos, neg = sc[y == 1], sc[y == 0]
        return {"auroc": safe_auroc(y, sc), "pr_auc": float(average_precision_score(y, sc)), "tpr_5pct": tpr_at_fpr(pos, neg, 0.05), "tpr_1pct": tpr_at_fpr(pos, neg, 0.01)}

    boot_d = {m: [] for m in metrics}
    pt_d = {m: {} for m in metrics}
    p_raw = {m: {} for m in metrics}
    ci_gt0 = {m: 0 for m in metrics}

    for pk in pks:
        ba, bb = boot_matrix(sa_map[pk], pos_draws, neg_draws), boot_matrix(sb_map[pk], pos_draws, neg_draws)
        pa, pb = pts(sa_map[pk]), pts(sb_map[pk])
        for m in metrics:
            da = ba[m] - bb[m]
            boot_d[m].append(da)
            pt_d[m][pk] = round(pa[m] - pb[m], 4)
            p_raw[m][pk] = float((np.sum(da <= 0.0) + 1) / (n_boot + 1))
            if float(np.percentile(da, 2.5)) > 0.0:
                ci_gt0[m] += 1

    out = {}
    for m in metrics:
        med_dist = np.median(np.stack(boot_d[m], 0), axis=0)
        ph = holm_bonferroni(p_raw[m])
        out[m] = {
            "median_delta_point": round(float(np.median(list(pt_d[m].values()))), 4),
            "median_delta_ci95": [round(float(np.percentile(med_dist, 2.5)), 4), round(float(np.percentile(med_dist, 97.5)), 4)],
            "median_delta_ci95_gt_0": bool(float(np.percentile(med_dist, 2.5)) > 0.0),
            "n_pairs_pos": int(sum(1 for v in pt_d[m].values() if v > 0)),
            "n_pairs_ci95_gt_0": int(ci_gt0[m]),
            "n_pairs_holm_lt_005": int(sum(1 for v in ph.values() if v < 0.05)),
            "median_p_holm": round(float(np.median(list(ph.values()))), 6),
        }
    return out


def length_only_auroc(texts: list[str], y: np.ndarray) -> float:
    X = np.zeros((len(texts), 3), dtype=np.float32)
    for i, t in enumerate(texts):
        nc = max(len(t), 1)
        X[i] = [float(len(t)), float(len(t.split())), sum(1 for c in t if not c.isalnum() and not c.isspace()) / nc]
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=PRIMARY_SEED).split(X, y):
        sc = StandardScaler()
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        oof[va] = clf.decision_function(sc.transform(X[va]))
    return round(safe_auroc(y, oof), 4)


# ==================== Main Orchestrator ====================

def main():
    t0_all = time.time()
    print(f"[eval_svop] Starting Mechanistic Study & SV-OP Evaluation on {DEVICE} (threads=4)", flush=True)

    splits = json.loads((SHM_DIR / "splits_svop.json").read_text(encoding="utf-8"))
    t_g0 = json.loads((SHM_DIR / "timing_gpu0_svop.json").read_text(encoding="utf-8"))
    t_g1 = json.loads((SHM_DIR / "timing_gpu1_svop.json").read_text(encoding="utf-8"))

    H_gpu, model_meta = {}, {}
    slices = None
    for mk in MODEL_KEYS:
        c = torch.load(SHM_DIR / f"states_{mk}.pt", map_location="cpu", weights_only=False)
        if slices is None:
            slices = c["slices"]
        else:
            assert c["slices"] == slices
        H_gpu[mk] = c["H"].to(device=DEVICE, dtype=torch.float32)
        model_meta[mk] = {
            "repo_id": c["repo_id"],
            "num_layers": c["num_layers"],
            "hidden_size": c["hidden_size"],
            "layer_indices": c["layer_indices"],
            "extract_seconds": c["extract_seconds"],
        }

    def sl(mk: str, di: int, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][di, a:b, :]

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    y_te = {t: np.array(splits["tasks"][t]["test_labels"], dtype=np.int32) for t in TASKS}

    # Verify Length-Only Confound on all 4 test sets (especially unseen hh-rlhf!)
    len_confound = {t: length_only_auroc(splits["tasks"][t]["test_texts"], y_te[t]) for t in TASKS}
    print(f"[eval_svop] Length-Only 5-fold CV Confound AUROCs: {len_confound}", flush=True)

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    linear_probes = ["l2_lr", "mean_shift", "sv_op_a05", "sv_op_a10", "sv_op_a20", "top_64", "top_256"]
    all_methods = linear_probes + ["rel_cen", "random_qr", "shuffled_op"]

    by_depth = {}
    for di, dl in enumerate(DEPTH_LABELS):
        t_d0 = time.time()

        # Native Target Upper Bound (standard l2_lr on target model's own training split!)
        native_target = {t: {} for t in TASKS}
        for mk in MODEL_KEYS:
            for t in TASKS:
                H_tr = sl(mk, di, f"{t}_train")
                mu = H_tr.mean(dim=0, keepdim=True)
                clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
                clf.fit((H_tr - mu).cpu().numpy(), y_tr[t])
                w_nat = torch.tensor(clf.coef_[0], device=DEVICE, dtype=torch.float32)
                sc_te = ((sl(mk, di, f"{t}_test") - mu) @ w_nat).cpu().numpy()
                sc_cal = ((sl(mk, di, "cal200") - mu) @ w_nat).cpu().numpy()
                native_target[t][mk] = eval_task_metrics(sc_te, y_te[t], sc_cal)

        # Store per-seed 12-pair results
        store_m = {t: {m: {s: [] for s in SEEDS} for m in all_methods} for t in TASKS}
        s42_scores = {t: {m: {} for m in ["l2_lr", "mean_shift", "sv_op_a10", "rel_cen"]} for t in TASKS}

        # Part A mechanistic records (seed 42, primary exact measurement across all tasks x 7 linear probes x 12 pairs)
        mech_records = []
        energy_summary_by_task_probe = {t: {p: [] for p in linear_probes} for t in TASKS}

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            # 1. Source anchor SVDs, source linear probes, and RelRep Centered probes (STRICTLY from Source Model A alone!)
            src_mu, src_V, src_S = {}, {}, {}
            src_probes = {}  # (mk, task) -> dict[probe_name -> w]
            src_energies = {}  # (mk, task, probe_name) -> {E_16, E_64, E_256, E_600}
            rel_wb = {}  # (mk, task) -> (w_rel, b_rel)

            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                mu_m = anc_m.mean(dim=0, keepdim=True)
                Z0 = anc_m - mu_m
                V_m, S_m = anchor_svd(Z0)
                src_mu[mk], src_V[mk], src_S[mk] = mu_m, V_m, S_m

                for t in TASKS:
                    H_tr_c = sl(mk, di, f"{t}_train") - mu_m
                    pr_dict = fit_all_source_probes(H_tr_c, y_tr[t], V_m, S_m, seed=s)
                    src_probes[(mk, t)] = pr_dict
                    if s == PRIMARY_SEED:
                        for pname, w_vec in pr_dict.items():
                            en = anchor_subspace_energies(w_vec, V_m)
                            src_energies[(mk, t, pname)] = en
                            energy_summary_by_task_probe[t][pname].append(en)

                    # Centered RelRep baseline (arXiv:2610.28366v1)
                    F_tr = rel_rep_centered(sl(mk, di, f"{t}_train"), anc_m).cpu().numpy()
                    clf_r = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                    clf_r.fit(F_tr, y_tr[t])
                    rel_wb[(mk, t)] = (torch.tensor(clf_r.coef_[0], device=DEVICE, dtype=torch.float32), float(clf_r.intercept_[0]))

            # 2. Rotate onto all 12 directed pairs A -> B
            for a, b in pairs:
                pk = f"{a}->{b}"
                Aa = sl(a, di, "anc_squad_1200")[idx600]
                Bb = sl(b, di, "anc_squad_1200")[idx600]
                A0, B0 = Aa - src_mu[a], Bb - src_mu[b]
                R_op = fit_op_svd(A0, B0)
                R_rqrs = [random_haar_orthogonal(B0.shape[1], A0.shape[1], seed=s * 100 + j) for j in range(3)]
                R_shfs = [fit_op_svd(A0[torch.randperm(600, generator=torch.Generator().manual_seed(s * 100 + 50 + j)).to(DEVICE)], B0) for j in range(3)]

                H_cal_bc = sl(b, di, "cal200") - src_mu[b]
                F_cal_rel = rel_rep_centered(sl(b, di, "cal200"), Bb)

                for t in TASKS:
                    H_te_bc = sl(b, di, f"{t}_test") - src_mu[b]
                    nat_auc_b = native_target[t][b]["auroc"]

                    # All 7 linear probes rotated via the EXACT SAME R_op!
                    for pname in linear_probes:
                        w_rot = R_op @ src_probes[(a, t)][pname]
                        sc_te = (H_te_bc @ w_rot).cpu().numpy()
                        sc_cal = (H_cal_bc @ w_rot).cpu().numpy()
                        met = eval_task_metrics(sc_te, y_te[t], sc_cal)
                        store_m[t][pname][s].append(met)

                        if s == PRIMARY_SEED:
                            if pname in s42_scores[t]:
                                s42_scores[t][pname][pk] = sc_te
                            en = src_energies[(a, t, pname)]
                            ret_ac = 100.0 * (met["auroc"] - 0.5) / max(nat_auc_b - 0.5, 0.01)
                            ret_raw = 100.0 * met["auroc"] / max(nat_auc_b, 0.01)
                            mech_records.append({
                                "task": t,
                                "probe": pname,
                                "pair": pk,
                                "E_16": en["E_16"],
                                "E_64": en["E_64"],
                                "E_256": en["E_256"],
                                "E_600": en["E_600"],
                                "auroc_transfer": met["auroc"],
                                "auroc_native": nat_auc_b,
                                "retention_above_chance_pct": round(ret_ac, 2),
                                "retention_raw_pct": round(ret_raw, 2),
                            })

                    # RelRep Centered baseline
                    wr, br = rel_wb[(a, t)]
                    sc_rr = (rel_rep_centered(sl(b, di, f"{t}_test"), Bb) @ wr + br).cpu().numpy()
                    sc_rr_cal = (F_cal_rel @ wr + br).cpu().numpy()
                    store_m[t]["rel_cen"][s].append(eval_task_metrics(sc_rr, y_te[t], sc_rr_cal))
                    if s == PRIMARY_SEED:
                        s42_scores[t]["rel_cen"][pk] = sc_rr

                    # Random QR & Shuffled OP controls (on l2_lr)
                    w_lr_a = src_probes[(a, t)]["l2_lr"]
                    for cname, Rs in [("random_qr", R_rqrs), ("shuffled_op", R_shfs)]:
                        ml = [eval_task_metrics((H_te_bc @ (Rc @ w_lr_a)).cpu().numpy(), y_te[t], (H_cal_bc @ (Rc @ w_lr_a)).cpu().numpy()) for Rc in Rs]
                        store_m[t][cname][s].append({k: round(float(np.mean([x[k] for x in ml])), 4) for k in ml[0]})

        # Aggregate Part B metrics (3-seed medians across 12 pairs) & Paired Bootstrap CIs
        tasks_agg = {}
        for t in TASKS:
            m_agg = {}
            for m in all_methods:
                keys = list(store_m[t][m][SEEDS[0]][0].keys())
                d_out = {}
                for k in keys:
                    meds = [float(np.median([x[k] for x in store_m[t][m][s]])) for s in SEEDS]
                    d_out[k] = round(float(np.mean(meds)), 4)
                    if k in ("auroc", "pr_auc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr"):
                        d_out[f"{k}_std"] = round(float(np.std(meds)), 4)
                m_agg[m] = d_out

            boot_t = {
                "svop_a10_minus_l2_lr": paired_boot_12pairs(y_te[t], s42_scores[t]["sv_op_a10"], s42_scores[t]["l2_lr"]),
                "svop_a10_minus_rel_cen": paired_boot_12pairs(y_te[t], s42_scores[t]["sv_op_a10"], s42_scores[t]["rel_cen"]),
                "svop_a10_minus_mean_shift": paired_boot_12pairs(y_te[t], s42_scores[t]["sv_op_a10"], s42_scores[t]["mean_shift"]),
            }
            nat_med = {k: round(float(np.median([native_target[t][mk][k] for mk in MODEL_KEYS])), 4) for k in native_target[t]["qwen3_4b"]}
            tasks_agg[t] = {
                "native_target_median4": nat_med,
                "native_target_per_model": native_target[t],
                "methods": m_agg,
                "paired_bootstrap_1000": boot_t,
            }

        # Aggregate Part A Mechanistic Proof (Anchor-Subspace Energy vs Cross-Model Transfer Retention)
        def corr_suite(recs: list[dict]) -> dict:
            y_ret = np.array([r["retention_above_chance_pct"] for r in recs], dtype=np.float64)
            y_raw = np.array([r["retention_raw_pct"] for r in recs], dtype=np.float64)
            out_c = {"n_points": len(recs)}
            for ek in ("E_16", "E_64", "E_256", "E_600"):
                x_e = np.array([r[ek] for r in recs], dtype=np.float64)
                sp_r, sp_p = spearmanr(x_e, y_ret)
                pe_r, pe_p = pearsonr(x_e, y_ret)
                sp_raw, _ = spearmanr(x_e, y_raw)
                out_c[ek] = {
                    "spearman_rho": round(float(sp_r), 4),
                    "spearman_p": float(f"{sp_p:.3e}"),
                    "pearson_r": round(float(pe_r), 4),
                    "pearson_p": float(f"{pe_p:.3e}"),
                    "spearman_rho_raw_ret": round(float(sp_raw), 4),
                }
            return out_c

        core3_recs = [r for r in mech_records if r["probe"] in ("l2_lr", "mean_shift", "sv_op_a10")]
        within_task_corr = {t: corr_suite([r for r in mech_records if r["task"] == t]) for t in TASKS}
        energy_table = {}
        for t in TASKS:
            energy_table[t] = {}
            for p in linear_probes:
                ens = energy_summary_by_task_probe[t][p]
                recs_tp = [r for r in mech_records if r["task"] == t and r["probe"] == p]
                energy_table[t][p] = {
                    "E_16_mean": round(float(np.mean([e["E_16"] for e in ens])), 4),
                    "E_64_mean": round(float(np.mean([e["E_64"] for e in ens])), 4),
                    "E_256_mean": round(float(np.mean([e["E_256"] for e in ens])), 4),
                    "E_600_mean": round(float(np.mean([e["E_600"] for e in ens])), 4),
                    "retention_above_chance_median_pct": round(float(np.median([r["retention_above_chance_pct"] for r in recs_tp])), 2),
                    "auroc_median": round(float(np.median([r["auroc_transfer"] for r in recs_tp])), 4),
                }

        by_depth[dl] = {
            "part_a_mechanistic": {
                "all_7probes_corr": corr_suite(mech_records),
                "core_3probes_corr": corr_suite(core3_recs),
                "within_task_corr": within_task_corr,
                "energy_and_retention_table": energy_table,
            },
            "part_b_benchmarks": tasks_agg,
        }
        print(f"\n[eval_svop] Depth {dl} done in {time.time() - t_d0:.1f}s", flush=True)
        pa_all = by_depth[dl]["part_a_mechanistic"]["all_7probes_corr"]["E_256"]
        pa_c3 = by_depth[dl]["part_a_mechanistic"]["core_3probes_corr"]["E_256"]
        print(f"  [Part A {dl}] E_256 vs Retention: All-7 Spearman rho={pa_all['spearman_rho']:+.4f} (p={pa_all['spearman_p']:.2e}) | Core-3 rho={pa_c3['spearman_rho']:+.4f} (p={pa_c3['spearman_p']:.2e})", flush=True)
        for t in TASKS:
            mt = tasks_agg[t]["methods"]
            bt_lr = tasks_agg[t]["paired_bootstrap_1000"]["svop_a10_minus_l2_lr"]["auroc"]
            print(
                f"  [Part B {dl} {t:10s}] l2_lr={mt['l2_lr']['auroc']:.4f} | RelCen={mt['rel_cen']['auroc']:.4f} | "
                f"MS={mt['mean_shift']['auroc']:.4f} | SV-OP(1.0)={mt['sv_op_a10']['auroc']:.4f} "
                f"(d_vs_lr={bt_lr['median_delta_point']:+.4f} {bt_lr['median_delta_ci95']}) | "
                f"TPR@1%: SV={mt['sv_op_a10']['tpr_at_1pct_fpr']*100:.1f}% vs Rel={mt['rel_cen']['tpr_at_1pct_fpr']*100:.1f}%",
                flush=True,
            )

    # =========================================================================
    # STRICT PRE-REGISTERED VERDICT EVALUATION (DEPTH 0.6 -> 0.6, SV-OP alpha=1.0)
    # =========================================================================
    d6_a = by_depth["0.6"]["part_a_mechanistic"]
    d6_b = by_depth["0.6"]["part_b_benchmarks"]

    rho_all = d6_a["all_7probes_corr"]["E_256"]["spearman_rho"]
    p_all = d6_a["all_7probes_corr"]["E_256"]["spearman_p"]
    rho_c3 = d6_a["core_3probes_corr"]["E_256"]["spearman_rho"]
    p_c3 = d6_a["core_3probes_corr"]["E_256"]["spearman_p"]
    mech_go = bool(rho_all >= 0.50 and p_all < 0.001)
    mech_core3_go = bool(rho_c3 >= 0.50 and p_c3 < 0.001)

    def beats_lr_2pp_ci(tname: str) -> bool:
        b = d6_b[tname]["paired_bootstrap_1000"]["svop_a10_minus_l2_lr"]["auroc"]
        return bool(b["median_delta_point"] >= 0.02 and b["median_delta_ci95_gt_0"])

    def beats_or_matches_rel_lowfpr(tname: str) -> bool:
        sv = d6_b[tname]["methods"]["sv_op_a10"]
        rc = d6_b[tname]["methods"]["rel_cen"]
        return bool(sv["tpr_at_1pct_fpr"] >= rc["tpr_at_1pct_fpr"] - 0.005 and sv["pr_auc"] >= rc["pr_auc"] - 0.005)

    hh_beats_lr = beats_lr_2pp_ci("hh_rlhf")
    other_beats_lr = {t: beats_lr_2pp_ci(t) for t in ("xstest", "truthfulqa", "math_diff")}
    n_other_pass = sum(other_beats_lr.values())
    gate_a = bool(hh_beats_lr and n_other_pass >= 2)

    rel_checks = {t: beats_or_matches_rel_lowfpr(t) for t in TASKS}
    gate_b = bool(rel_checks["hh_rlhf"] and sum(rel_checks[t] for t in ("xstest", "truthfulqa", "math_diff")) >= 2)

    xs_cal_q95 = d6_b["xstest"]["methods"]["sv_op_a10"]["cal200_q95_fpr"]
    gate_c = bool(xs_cal_q95 <= 0.12)
    svop_go = bool(gate_a and gate_b and gate_c)

    verdict = {
        "mechanistic_proof_verdict": "GO" if mech_go else "KILL",
        "mechanistic_all7_e256_rho": rho_all,
        "mechanistic_all7_e256_p": p_all,
        "mechanistic_core3_e256_rho": rho_c3,
        "mechanistic_core3_e256_p": p_c3,
        "mechanistic_core3_passes_bar": mech_core3_go,
        "svop_verdict": "GO" if svop_go else "KILL",
        "svop_gate_a_beats_lr_2pp_ci": {
            "pass": gate_a,
            "hh_rlhf": hh_beats_lr,
            "others": other_beats_lr,
            "n_others_pass": n_other_pass,
        },
        "svop_gate_b_beats_or_matches_rel_cen_lowfpr": {
            "pass": gate_b,
            "per_task": rel_checks,
        },
        "svop_gate_c_xstest_cal200_q95_le_12pct": {
            "pass": gate_c,
            "xstest_svop_a10_cal200_q95_fpr": xs_cal_q95,
            "xstest_mean_shift_cal200_q95_fpr": d6_b["xstest"]["methods"]["mean_shift"]["cal200_q95_fpr"],
            "xstest_mean_shift_cal200_z95_fpr": d6_b["xstest"]["methods"]["mean_shift"]["cal200_z95_fpr"],
        },
    }
    print("\n[eval_svop] === PRE-REGISTERED VERDICTS ===")
    print(json.dumps(verdict, indent=2), flush=True)

    summary = {
        "experiment": "platos_key_svop_mechanistic_study",
        "primary_protocol": {"depth": "0.6", "primary_method": "sv_op_a10 (alpha=1.0)", "seeds": SEEDS, "multiple_comparison": "Holm-Bonferroni (m=12)"},
        "models": model_meta,
        "length_audit": splits["length_audit"],
        "length_only_confound_cv5": len_confound,
        "by_depth": by_depth,
        "verdict": verdict,
        "timing": {
            "gpu0_extract_seconds": t_g0["gpu0_total_seconds"],
            "gpu1_extract_seconds": t_g1["gpu1_total_seconds"],
            "stage2_eval_seconds": round(time.time() - t0_all, 2),
        },
    }

    out_path = WORK_DIR / "summary_svop_mechanism.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_svop] COMPLETE in {summary['timing']['stage2_eval_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
