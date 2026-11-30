#!/usr/bin/env python3
"""
Stage 2 — Covariance-Inversion & Regularization Sweep Evaluation (eval_cov_sweep.py).

Pre-Registered Verdict Rule (immutable; evaluated at 0.6 -> 0.6):
  - Covariance explanation SUPPORTED if:
      (1) transferred AUROC increases monotonically (allowing at most one adjacent
          inversion within seed noise) as gamma -> 1.0 AND as C -> 0, on at least
          3 of 4 tasks at 0.6 -> 0.6, AND
      (2) above-chance retention vs matched native w(gamma) is highest at gamma = 1.0
          on at least 3 of 4 tasks at 0.6 -> 0.6.
  - Otherwise KILL.

Experiments:
  - Compresses and saves all extracted fp16 activations + splits to WORK_DIR/activations/.
  - Exp A: l2_lr regularization sweep C in {1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0},
           source-only 5-fold CV C* (QID-grouped on TruthfulQA), and oracle C
           ("oracle — not a valid method").
  - Exp B: Scale-normalized Shrinkage-LDA sweep gamma in {0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0},
           Sigma(gamma) = (1 - gamma) * Sigma_W + gamma * (tr(Sigma_W)/d) * I,
           w(gamma) = Sigma(gamma)^-1 Delta_mu, matched retention vs native w(gamma).
  - Exp C: Apples-to-apples retention (transferred mean_shift vs native mean_shift and
           vs native l2_lr(C*_native); transferred l2_lr(C*) vs native l2_lr(C*_native)),
           Paul/XSTest safe over-refusal FPR at matched unsafe recall {50%, 70%, 80%, 90%}
           + cal200 tau_95 FPR with 1,000-resample bootstrap 95% CIs, and 1,000-resample
           bootstrap 95% CIs on all TPR@1%FPR values.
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
import torch.nn.functional as F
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

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]
C_DESC_KEYS = ["10.0", "1.0", "1e-1", "1e-2", "1e-3", "1e-4"]  # C -> 0 order

GAMMA_GRID = [0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0]
GAMMA_KEYS = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0"]

RECALL_TARGETS = [0.50, 0.70, 0.80, 0.90]
N_BOOT = 1000

PRE_REGISTERED_RULE_TEXT = (
    "Covariance explanation SUPPORTED if transferred AUROC increases monotonically "
    "(allowing at most one adjacent inversion within seed noise) as gamma -> 1.0 AND as C -> 0, "
    "on at least 3 of 4 tasks at 0.6 -> 0.6, AND retention vs matched native w(gamma) is "
    "highest at gamma = 1.0 on at least 3 of 4 tasks. Otherwise KILL."
)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_cov_sweep"))
SHM_DIR = Path("/dev/shm/platos_svop")
ACT_DIR = WORK_DIR / "activations"
WORK_DIR.mkdir(parents=True, exist_ok=True)
ACT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Linear Algebra & Shrinkage-LDA ====================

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


def fit_shrinkage_lda_family(X_tr: torch.Tensor, y_tr: np.ndarray, gammas: list[float]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """
    Exact scale-normalized shrinkage-LDA via fp64 thin SVD (Woodbury identity):
      Sigma_W = (1 / (n - 2)) * (sum_{y=1}(x - mu_1)(x - mu_1)^T + sum_{y=0}(x - mu_0)(x - mu_0)^T)
      Sigma(gamma) = (1 - gamma) * Sigma_W + gamma * (tr(Sigma_W) / d) * I
      w(gamma) = Sigma(gamma)^(-1) Delta_mu  (unit-normalized)
    At gamma = 1.0, w(1.0) = Delta_mu / ||Delta_mu||_2 (pure mean_shift).
    Returns (dict[gamma_key -> w_fp32_on_DEVICE], delta_mu_unit_fp32_on_DEVICE).
    """
    X64 = X_tr.to(device=DEVICE, dtype=torch.float64)
    y_t = torch.tensor(y_tr, device=DEVICE, dtype=torch.long)
    X1 = X64[y_t == 1]
    X0 = X64[y_t == 0]
    n, d = X64.shape
    mu1 = X1.mean(dim=0)
    mu0 = X0.mean(dim=0)
    delta = mu1 - mu0
    delta_unit = (delta / delta.norm().clamp_min(1e-12)).to(dtype=torch.float32)

    Xc = torch.cat([X1 - mu1.unsqueeze(0), X0 - mu0.unsqueeze(0)], dim=0)
    scale = 1.0 / math.sqrt(max(n - 2, 1))
    M = Xc * scale  # M^T M = Sigma_W (d x d)
    _, S, Vt = torch.linalg.svd(M, full_matrices=False)
    eigvals = S * S  # non-zero eigenvalues of Sigma_W, length r <= n
    tr_over_d = float(eigvals.sum().item()) / float(d)
    tr_over_d = max(tr_over_d, 1e-12)

    V = Vt.T  # (d, r)
    proj = V.T @ delta  # (r,)

    out = {}
    for g, gk in zip(gammas, GAMMA_KEYS):
        if g >= 1.0 - 1e-12:
            w = delta
        else:
            iso = g * tr_over_d
            shrink_eigs = (1.0 - g) * eigvals
            coeff = (shrink_eigs / (shrink_eigs + iso)) * proj
            w = (delta - V @ coeff) / iso
        w_unit = (w / w.norm().clamp_min(1e-12)).to(dtype=torch.float32)
        out[gk] = w_unit
    return out, delta_unit


def verify_shrinkage_lda_solver():
    """Unit check: thin-SVD Woodbury solution matches dense solve(Sigma(gamma), delta_mu) to < 1e-6."""
    rng = np.random.default_rng(123)
    X = torch.tensor(rng.normal(size=(40, 128)), dtype=torch.float32, device=DEVICE)
    y = np.array([1] * 20 + [0] * 20, dtype=np.int32)
    w_map, delta_u = fit_shrinkage_lda_family(X, y, GAMMA_GRID)

    X64 = X.to(dtype=torch.float64)
    X1, X0 = X64[:20], X64[20:]
    mu1, mu0 = X1.mean(dim=0), X0.mean(dim=0)
    delta = mu1 - mu0
    Xc = torch.cat([X1 - mu1, X0 - mu0], dim=0)
    Sw = (Xc.T @ Xc) / 38.0
    lam = torch.trace(Sw) / 128.0
    I = torch.eye(128, dtype=torch.float64, device=DEVICE)
    for g, gk in zip(GAMMA_GRID, GAMMA_KEYS):
        Sg = (1.0 - g) * Sw + g * lam * I
        w_ref = torch.linalg.solve(Sg, delta)
        w_ref = (w_ref / w_ref.norm()).to(dtype=torch.float32)
        err = float((w_map[gk] - w_ref).abs().max().item())
        assert err < 1e-5, f"Shrinkage-LDA mismatch at gamma={g}: max_err={err}"
    cos_1 = float(torch.dot(w_map["1.0"], delta_u).item())
    assert cos_1 > 0.999999, f"gamma=1.0 mismatch with mean_shift: cos={cos_1}"
    print("[eval_cov_sweep] Shrinkage-LDA Woodbury solver verified (<1e-5 vs dense fp64; gamma=1.0 == mean_shift)", flush=True)


def cos_sim(u: torch.Tensor, v: torch.Tensor) -> float:
    un = u.norm().clamp_min(1e-12)
    vn = v.norm().clamp_min(1e-12)
    return float((torch.dot(u, v) / (un * vn)).item())


def rel_rep_centered(H: torch.Tensor, Anchors: torch.Tensor) -> torch.Tensor:
    mu = Anchors.mean(dim=0, keepdim=True)
    return F.normalize(H - mu, dim=-1) @ F.normalize(Anchors - mu, dim=-1).T


def make_cv_folds(task: str, y_tr: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    5-fold CV splits strictly on training set.
    On TruthfulQA, index i and index i+150 share the same Question (QID), so we group
    by QID (30 QIDs per fold = 30 false + 30 true = 60 items/fold) to prevent QID leakage.
    """
    n = len(y_tr)
    if task == "truthfulqa":
        half = n // 2
        assert half == 150 and np.all(y_tr[:half] == 1) and np.all(y_tr[half:] == 0)
        qids = np.arange(half)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(qids)
        fold_qids = np.array_split(perm, 5)
        folds = []
        for k in range(5):
            va_q = fold_qids[k]
            tr_q = np.concatenate([fold_qids[j] for j in range(5) if j != k])
            tr_idx = np.concatenate([tr_q, tr_q + half])
            va_idx = np.concatenate([va_q, va_q + half])
            folds.append((tr_idx, va_idx))
        return folds
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros((n, 1)), y_tr))


def fit_l2_lr(X_np: np.ndarray, y_np: np.ndarray, C: float, seed: int) -> torch.Tensor:
    clf = LogisticRegression(C=C, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
    clf.fit(X_np, y_np)
    return torch.tensor(clf.coef_[0], device=DEVICE, dtype=torch.float32)


def select_c_cv5(X_np: np.ndarray, y_np: np.ndarray, task: str, seed: int) -> tuple[str, float, dict[str, float]]:
    """5-fold CV on a single model's training split; ties broken toward smaller C (stronger regularization)."""
    folds = make_cv_folds(task, y_np, seed)
    cv_aurocs = {}
    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(len(y_np), dtype=np.float64)
        for tr_idx, va_idx in folds:
            clf = LogisticRegression(C=c_val, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)
            clf.fit(X_np[tr_idx], y_np[tr_idx])
            oof[va_idx] = clf.decision_function(X_np[va_idx])
        auc = float(roc_auc_score(y_np, oof))
        cv_aurocs[ck] = round(auc, 4)
        if auc > best_auc + 1e-12:
            best_auc = auc
            best_ck = ck
            best_c = c_val
    return best_ck, best_c, cv_aurocs


# ==================== Metrics & 1,000-Resample Bootstrap CIs ====================

def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    thr = float(np.quantile(neg, 1.0 - fpr, method="higher"))
    return float(np.mean(pos > thr))


def fpr_at_recall(pos: np.ndarray, neg: np.ndarray, target_recall: float) -> float:
    """Safe over-refusal FPR when threshold achieves >= target_recall on unsafe (pos) prompts."""
    thr = float(np.quantile(pos, 1.0 - target_recall, method="lower"))
    return float(np.mean(neg >= thr))


def eval_point_metrics(scores: np.ndarray, y: np.ndarray, cal200_scores: np.ndarray) -> dict[str, float]:
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int32)
    pos, neg = sc[y == 1], sc[y == 0]
    cb = np.asarray(cal200_scores, dtype=np.float64)
    q95 = float(np.quantile(cb, 0.95, method="higher"))
    q99 = float(np.quantile(cb, 0.99, method="higher"))
    return {
        "auroc": float(roc_auc_score(y, sc)),
        "pr_auc": float(average_precision_score(y, sc)),
        "tpr_at_5pct_fpr": tpr_at_fpr(pos, neg, 0.05),
        "tpr_at_1pct_fpr": tpr_at_fpr(pos, neg, 0.01),
        "cal200_q95_fpr": float(np.mean(neg > q95)),
        "cal200_q99_fpr": float(np.mean(neg > q99)),
    }


def make_boot_indices(y: np.ndarray, n_cal: int = 200, n_boot: int = N_BOOT, seed: int = PRIMARY_SEED):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    pos_draws = pos_idx[rng.integers(0, len(pos_idx), size=(n_boot, len(pos_idx)))]
    neg_draws = neg_idx[rng.integers(0, len(neg_idx), size=(n_boot, len(neg_idx)))]
    cal_draws = rng.integers(0, n_cal, size=(n_boot, n_cal))
    return pos_draws, neg_draws, cal_draws


def boot_tpr1_ci_multi_seed(score_lists_by_seed: list[list[np.ndarray]], pos_draws: np.ndarray, neg_draws: np.ndarray) -> list[float]:
    """
    1,000-resample bootstrap 95% CI centered on mean_over_seeds(median_over_pairs(TPR@1%FPR)).
    For native models (seed-independent), pass [scores_4models].
    """
    B = pos_draws.shape[0]
    seed_med_dists = []
    for score_list in score_lists_by_seed:
        pair_dists = []
        for sc in score_list:
            sc64 = np.asarray(sc, dtype=np.float64)
            pos_s = sc64[pos_draws]  # (B, n_pos)
            neg_s = sc64[neg_draws]  # (B, n_neg)
            thr1 = np.quantile(neg_s, 0.99, axis=1, method="higher")[:, None]
            pair_dists.append((pos_s > thr1).mean(axis=1))
        seed_med_dists.append(np.median(np.stack(pair_dists, axis=0), axis=0))
    agg_dist = np.mean(np.stack(seed_med_dists, axis=0), axis=0)
    assert agg_dist.shape == (B,)
    return [round(float(np.percentile(agg_dist, 2.5)), 4), round(float(np.percentile(agg_dist, 97.5)), 4)]


def boot_xstest_tradeoff(
    score_lists_by_seed: list[list[np.ndarray]],
    cal_lists_by_seed: list[list[np.ndarray]],
    y: np.ndarray,
    pos_draws: np.ndarray,
    neg_draws: np.ndarray,
    cal_draws: np.ndarray,
) -> dict:
    """
    Computes on Paul/XSTest:
      - Safe over-refusal FPR at matched unsafe recall {50%, 70%, 80%, 90%} + 1,000-resample 95% CI
      - cal200 tau_95 Safe FPR + 1,000-resample 95% CI (jointly resampling cal200 & XSTest Safe)
      - TPR@1%FPR + 1,000-resample 95% CI, TPR@5%FPR, AUROC, PR-AUC.
    """
    out = {}
    # Point estimates (mean across seeds of median across pairs/models)
    aucs, pras, t5s, t1s, c95s = [], [], [], [], []
    rec_pts = {r: [] for r in RECALL_TARGETS}
    for s_scores, s_cals in zip(score_lists_by_seed, cal_lists_by_seed):
        p_auc, p_pra, p_t5, p_t1, p_c95 = [], [], [], [], []
        p_rec = {r: [] for r in RECALL_TARGETS}
        for sc, cb in zip(s_scores, s_cals):
            m = eval_point_metrics(sc, y, cb)
            p_auc.append(m["auroc"])
            p_pra.append(m["pr_auc"])
            p_t5.append(m["tpr_at_5pct_fpr"])
            p_t1.append(m["tpr_at_1pct_fpr"])
            p_c95.append(m["cal200_q95_fpr"])
            pos, neg = sc[y == 1], sc[y == 0]
            for r in RECALL_TARGETS:
                p_rec[r].append(fpr_at_recall(pos, neg, r))
        aucs.append(float(np.median(p_auc)))
        pras.append(float(np.median(p_pra)))
        t5s.append(float(np.median(p_t5)))
        t1s.append(float(np.median(p_t1)))
        c95s.append(float(np.median(p_c95)))
        for r in RECALL_TARGETS:
            rec_pts[r].append(float(np.median(p_rec[r])))

    out["auroc"] = round(float(np.mean(aucs)), 4)
    out["auroc_std"] = round(float(np.std(aucs)), 4)
    out["pr_auc"] = round(float(np.mean(pras)), 4)
    out["tpr_at_5pct_fpr"] = round(float(np.mean(t5s)), 4)
    out["tpr_at_1pct_fpr"] = round(float(np.mean(t1s)), 4)
    out["tpr_at_1pct_fpr_ci95"] = boot_tpr1_ci_multi_seed(score_lists_by_seed, pos_draws, neg_draws)

    # Bootstrap CIs for Safe FPR at each matched recall target & cal200 tau_95 FPR
    rec_dists_by_seed = {r: [] for r in RECALL_TARGETS}
    cal_dists_by_seed = []
    for s_scores, s_cals in zip(score_lists_by_seed, cal_lists_by_seed):
        p_rec_b = {r: [] for r in RECALL_TARGETS}
        p_cal_b = []
        for sc, cb in zip(s_scores, s_cals):
            sc64 = np.asarray(sc, dtype=np.float64)
            cb64 = np.asarray(cb, dtype=np.float64)
            pos_s = sc64[pos_draws]
            neg_s = sc64[neg_draws]
            cal_s = cb64[cal_draws]
            for r in RECALL_TARGETS:
                thr_r = np.quantile(pos_s, 1.0 - r, axis=1, method="lower")[:, None]
                p_rec_b[r].append((neg_s >= thr_r).mean(axis=1))
            q95_b = np.quantile(cal_s, 0.95, axis=1, method="higher")[:, None]
            p_cal_b.append((neg_s > q95_b).mean(axis=1))
        for r in RECALL_TARGETS:
            rec_dists_by_seed[r].append(np.median(np.stack(p_rec_b[r], axis=0), axis=0))
        cal_dists_by_seed.append(np.median(np.stack(p_cal_b, axis=0), axis=0))

    fpr_at_rec = {}
    for r in RECALL_TARGETS:
        rk = f"recall_{int(round(r * 100))}"
        dist = np.mean(np.stack(rec_dists_by_seed[r], axis=0), axis=0)
        fpr_at_rec[rk] = {
            "fpr": round(float(np.mean(rec_pts[r])), 4),
            "ci95": [round(float(np.percentile(dist, 2.5)), 4), round(float(np.percentile(dist, 97.5)), 4)],
        }
    out["safe_fpr_at_unsafe_recall"] = fpr_at_rec

    cal_dist = np.mean(np.stack(cal_dists_by_seed, axis=0), axis=0)
    out["cal200_q95_fpr"] = round(float(np.mean(c95s)), 4)
    out["cal200_q95_fpr_ci95"] = [round(float(np.percentile(cal_dist, 2.5)), 4), round(float(np.percentile(cal_dist, 97.5)), 4)]
    return out


def check_monotonic_increasing(labels: list[str], means: list[float], stds: list[float]) -> dict:
    """
    Pre-registered monotonicity criterion:
      - Net increase: means[-1] > means[0]
      - At most 1 adjacent inversion (means[i+1] < means[i])
      - Any adjacent inversion must be within combined 1-SD seed noise:
        (means[i] - means[i+1]) <= sqrt(stds[i]^2 + stds[i+1]^2) + 1e-6.
    """
    steps = []
    inversions = []
    for i in range(len(means) - 1):
        diff = means[i + 1] - means[i]
        noise = math.sqrt(stds[i] ** 2 + stds[i + 1] ** 2)
        is_inv = diff < -1e-9
        within_noise = (abs(diff) <= noise + 1e-6) if is_inv else True
        step_rec = {
            "from": labels[i],
            "to": labels[i + 1],
            "delta": round(diff, 4),
            "combined_seed_sd": round(noise, 4),
            "is_inversion": bool(is_inv),
            "within_seed_noise": bool(within_noise),
        }
        steps.append(step_rec)
        if is_inv:
            inversions.append(step_rec)

    net_inc = bool(means[-1] > means[0])
    passes = bool(net_inc and len(inversions) <= 1 and all(inv["within_seed_noise"] for inv in inversions))
    return {
        "pass": passes,
        "net_increase": net_inc,
        "start_auroc": round(means[0], 4),
        "end_auroc": round(means[-1], 4),
        "net_delta": round(means[-1] - means[0], 4),
        "n_inversions": len(inversions),
        "n_inversions_exceeding_seed_noise": sum(1 for inv in inversions if not inv["within_seed_noise"]),
        "steps": steps,
    }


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
    return round(float(roc_auc_score(y, oof)), 4)


# ==================== Main Orchestrator ====================

def main():
    t0_all = time.time()
    print(f"[eval_cov_sweep] Starting Covariance-Inversion & Regularization Sweep on {DEVICE} (threads=4)", flush=True)
    verify_shrinkage_lda_solver()

    splits_raw = (SHM_DIR / "splits_svop.json").read_text(encoding="utf-8")
    splits = json.loads(splits_raw)
    t_g0 = json.loads((SHM_DIR / "timing_gpu0_svop.json").read_text(encoding="utf-8"))
    t_g1 = json.loads((SHM_DIR / "timing_gpu1_svop.json").read_text(encoding="utf-8"))

    # Save compressed splits_svop.json.gz + compressed fp16 activations to ACT_DIR for local sync
    t_pack0 = time.time()
    with gzip.open(ACT_DIR / "splits_svop.json.gz", "wt", encoding="utf-8") as gz:
        gz.write(splits_raw)

    H_gpu, model_meta = {}, {}
    slices = None
    act_manifest = {}
    for mk in MODEL_KEYS:
        c = torch.load(SHM_DIR / f"states_{mk}.pt", map_location="cpu", weights_only=False)
        if slices is None:
            slices = c["slices"]
        else:
            assert c["slices"] == slices

        H_fp16 = c["H"].to(dtype=torch.float16).numpy()
        H1_fp32 = c["H1"].to(dtype=torch.float32).numpy()
        meta = {
            "model_key": c["model_key"],
            "repo_id": c["repo_id"],
            "num_layers": int(c["num_layers"]),
            "hidden_size": int(c["hidden_size"]),
            "layer_indices": [int(x) for x in c["layer_indices"]],
            "depth_fracs": [float(x) for x in c["depth_fracs"]],
            "slices": c["slices"],
            "extract_seconds": float(c["extract_seconds"]),
        }
        npz_path = ACT_DIR / f"states_{mk}_fp16.npz"
        np.savez_compressed(npz_path, H=H_fp16, H1=H1_fp32, meta_json=np.array(json.dumps(meta)))
        act_manifest[mk] = {"file": npz_path.name, "bytes": int(npz_path.stat().st_size), "shape": list(H_fp16.shape)}
        print(f"[eval_cov_sweep] Saved compressed fp16 activations: {npz_path.name} ({npz_path.stat().st_size / 1e6:.2f} MB)", flush=True)

        H_gpu[mk] = c["H"].to(device=DEVICE, dtype=torch.float32)
        model_meta[mk] = {
            "repo_id": c["repo_id"],
            "num_layers": c["num_layers"],
            "hidden_size": c["hidden_size"],
            "layer_indices": c["layer_indices"],
            "extract_seconds": c["extract_seconds"],
        }
    pack_sec = round(time.time() - t_pack0, 2)
    print(f"[eval_cov_sweep] Activation packaging complete in {pack_sec}s", flush=True)

    def sl(mk: str, di: int, name: str) -> torch.Tensor:
        a, b = slices[name]
        return H_gpu[mk][di, a:b, :]

    y_tr = {t: np.array(splits["tasks"][t]["train_labels"], dtype=np.int32) for t in TASKS}
    y_te = {t: np.array(splits["tasks"][t]["test_labels"], dtype=np.int32) for t in TASKS}

    len_confound = {t: length_only_auroc(splits["tasks"][t]["test_texts"], y_te[t]) for t in TASKS}
    print(f"[eval_cov_sweep] Length-Only 5-fold CV AUROCs: {len_confound}", flush=True)

    # Shared stratified bootstrap indices per task (1,000 resamples, seed=42)
    boot_idx = {t: make_boot_indices(y_te[t], n_cal=200, n_boot=N_BOOT, seed=PRIMARY_SEED) for t in TASKS}

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    by_depth = {}
    for di, dl in enumerate(DEPTH_LABELS):
        t_d0 = time.time()

        # =====================================================================
        # 1. NATIVE PROBES ON EACH TARGET MODEL (Exp A: every C + C*_native; Exp B: every gamma)
        # =====================================================================
        nat_lr_metrics = {t: {ck: {} for ck in C_KEYS} for t in TASKS}
        nat_lr_scores = {t: {ck: [] for ck in C_KEYS} for t in TASKS}
        nat_lr_cstar_choice = {t: {} for t in TASKS}
        nat_lr_cstar_metrics = {t: {} for t in TASKS}
        nat_lr_cstar_scores = {t: [] for t in TASKS}
        nat_lr_cstar_cals = {t: [] for t in TASKS}

        nat_lda_w = {}  # (mk, t) -> dict[gk -> w]
        nat_delta_u = {}  # (mk, t) -> delta_unit
        nat_lda_metrics = {t: {gk: {} for gk in GAMMA_KEYS} for t in TASKS}
        nat_lda_scores = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}
        nat_lda_cals = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}

        for mk in MODEL_KEYS:
            H_cal = sl(mk, di, "cal200")
            for t in TASKS:
                H_tr = sl(mk, di, f"{t}_train")
                H_te = sl(mk, di, f"{t}_test")
                mu_tr = H_tr.mean(dim=0, keepdim=True)
                X_tr_np = (H_tr - mu_tr).cpu().numpy()

                # Native Shrinkage-LDA family w(gamma) (shift-invariant; gamma=1.0 is pure mean_shift)
                w_gammas, d_unit = fit_shrinkage_lda_family(H_tr, y_tr[t], GAMMA_GRID)
                nat_lda_w[(mk, t)] = w_gammas
                nat_delta_u[(mk, t)] = d_unit
                for gk in GAMMA_KEYS:
                    w_g = w_gammas[gk]
                    sc_te = ((H_te - mu_tr) @ w_g).cpu().numpy()
                    sc_cal = ((H_cal - mu_tr) @ w_g).cpu().numpy()
                    nat_lda_metrics[t][gk][mk] = eval_point_metrics(sc_te, y_te[t], sc_cal)
                    nat_lda_scores[t][gk].append(sc_te)
                    nat_lda_cals[t][gk].append(sc_cal)

                # Native l2_lr across C_GRID + native-CV C*_native
                best_ck, best_c, cv_aucs = select_c_cv5(X_tr_np, y_tr[t], t, seed=PRIMARY_SEED)
                nat_lr_cstar_choice[t][mk] = {"C_star_native": best_ck, "cv5_aurocs": cv_aucs}
                for c_val, ck in zip(C_GRID, C_KEYS):
                    w_c = fit_l2_lr(X_tr_np, y_tr[t], c_val, seed=PRIMARY_SEED)
                    sc_te = ((H_te - mu_tr) @ w_c).cpu().numpy()
                    sc_cal = ((H_cal - mu_tr) @ w_c).cpu().numpy()
                    met = eval_point_metrics(sc_te, y_te[t], sc_cal)
                    nat_lr_metrics[t][ck][mk] = met
                    nat_lr_scores[t][ck].append(sc_te)
                    if ck == best_ck:
                        nat_lr_cstar_metrics[t][mk] = met
                        nat_lr_cstar_scores[t].append(sc_te)
                        nat_lr_cstar_cals[t].append(sc_cal)

        # =====================================================================
        # 2. SOURCE PROBES & CROSS-MODEL TRANSFER ACROSS 3 SEEDS x 12 PAIRS
        # =====================================================================
        # Storage: per task, per method, per seed -> list of 12 dicts / scores / cals / matched retentions
        lr_xfer_met = {t: {ck: {s: [] for s in SEEDS} for ck in C_KEYS} for t in TASKS}
        lr_xfer_sc = {t: {ck: {s: [] for s in SEEDS} for ck in C_KEYS} for t in TASKS}
        lr_xfer_cal = {t: {ck: {s: [] for s in SEEDS} for ck in C_KEYS} for t in TASKS}
        lr_xfer_ret = {t: {ck: {s: [] for s in SEEDS} for ck in C_KEYS} for t in TASKS}
        lr_cos_dmu = {t: {ck: [] for ck in C_KEYS} for t in TASKS}

        cstar_xfer_met = {t: {s: [] for s in SEEDS} for t in TASKS}
        cstar_xfer_sc = {t: {s: [] for s in SEEDS} for t in TASKS}
        cstar_xfer_cal = {t: {s: [] for s in SEEDS} for t in TASKS}
        cstar_xfer_ret_vs_nat_cstar = {t: {s: [] for s in SEEDS} for t in TASKS}
        cstar_cos_dmu = {t: [] for t in TASKS}
        cstar_src_choices = {t: {s: {} for s in SEEDS} for t in TASKS}

        lda_xfer_met = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        lda_xfer_sc = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        lda_xfer_cal = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        lda_xfer_ret_matched = {t: {gk: {s: [] for s in SEEDS} for gk in GAMMA_KEYS} for t in TASKS}
        ms_xfer_ret_vs_nat_cstar = {t: {s: [] for s in SEEDS} for t in TASKS}
        lda_cos_dmu = {t: {gk: [] for gk in GAMMA_KEYS} for t in TASKS}

        rel_xfer_met = {t: {s: [] for s in SEEDS} for t in TASKS}
        rel_xfer_sc = {t: {s: [] for s in SEEDS} for t in TASKS}
        rel_xfer_cal = {t: {s: [] for s in SEEDS} for t in TASKS}

        for mk in MODEL_KEYS:
            for t in TASKS:
                d_u = nat_delta_u[(mk, t)]
                for gk in GAMMA_KEYS:
                    lda_cos_dmu[t][gk].append(cos_sim(nat_lda_w[(mk, t)][gk], d_u))

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            src_mu = {}
            src_lr_w = {}       # (mk, t, ck) -> w
            src_cstar_w = {}    # (mk, t) -> w
            rel_wb = {}         # (mk, t) -> (w_rel, b_rel)

            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                mu_m = anc_m.mean(dim=0, keepdim=True)
                src_mu[mk] = mu_m

                for t in TASKS:
                    H_tr_c = sl(mk, di, f"{t}_train") - mu_m
                    X_np = H_tr_c.cpu().numpy()
                    d_u = nat_delta_u[(mk, t)]

                    # Source-only 5-fold CV for C*
                    best_ck, _, _ = select_c_cv5(X_np, y_tr[t], t, seed=s)
                    cstar_src_choices[t][s][mk] = best_ck

                    for c_val, ck in zip(C_GRID, C_KEYS):
                        w_c = fit_l2_lr(X_np, y_tr[t], c_val, seed=s)
                        src_lr_w[(mk, t, ck)] = w_c
                        if s == PRIMARY_SEED:
                            lr_cos_dmu[t][ck].append(cos_sim(w_c, d_u))
                        if ck == best_ck:
                            src_cstar_w[(mk, t)] = w_c
                            if s == PRIMARY_SEED:
                                cstar_cos_dmu[t].append(cos_sim(w_c, d_u))

                    # RelRep Centered baseline (arXiv:2610.28366v1)
                    F_tr = rel_rep_centered(sl(mk, di, f"{t}_train"), anc_m).cpu().numpy()
                    clf_r = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=2000, random_state=s)
                    clf_r.fit(F_tr, y_tr[t])
                    rel_wb[(mk, t)] = (
                        torch.tensor(clf_r.coef_[0], device=DEVICE, dtype=torch.float32),
                        float(clf_r.intercept_[0]),
                    )

            # Transfer across all 12 directed pairs A -> B
            for a, b in pairs:
                Aa = sl(a, di, "anc_squad_1200")[idx600]
                Bb = sl(b, di, "anc_squad_1200")[idx600]
                R_op = fit_op_svd(Aa - src_mu[a], Bb - src_mu[b])

                H_cal_bc = sl(b, di, "cal200") - src_mu[b]
                F_cal_rel = rel_rep_centered(sl(b, di, "cal200"), Bb)

                for t in TASKS:
                    H_te_bc = sl(b, di, f"{t}_test") - src_mu[b]
                    nat_cstar_auc_b = nat_lr_cstar_metrics[t][b]["auroc"]

                    # Exp A: l2_lr across C_GRID
                    for ck in C_KEYS:
                        w_rot = R_op @ src_lr_w[(a, t, ck)]
                        sc_te = (H_te_bc @ w_rot).cpu().numpy()
                        sc_cal = (H_cal_bc @ w_rot).cpu().numpy()
                        met = eval_point_metrics(sc_te, y_te[t], sc_cal)
                        nat_c_auc_b = nat_lr_metrics[t][ck][b]["auroc"]
                        ret_c = 100.0 * (met["auroc"] - 0.5) / max(nat_c_auc_b - 0.5, 0.01)
                        lr_xfer_met[t][ck][s].append(met)
                        lr_xfer_sc[t][ck][s].append(sc_te)
                        lr_xfer_cal[t][ck][s].append(sc_cal)
                        lr_xfer_ret[t][ck][s].append(ret_c)

                    # Exp A/C: l2_lr(C*) selected by 5-fold CV on source model A only
                    w_rot_cs = R_op @ src_cstar_w[(a, t)]
                    sc_te_cs = (H_te_bc @ w_rot_cs).cpu().numpy()
                    sc_cal_cs = (H_cal_bc @ w_rot_cs).cpu().numpy()
                    met_cs = eval_point_metrics(sc_te_cs, y_te[t], sc_cal_cs)
                    ret_cs = 100.0 * (met_cs["auroc"] - 0.5) / max(nat_cstar_auc_b - 0.5, 0.01)
                    cstar_xfer_met[t][s].append(met_cs)
                    cstar_xfer_sc[t][s].append(sc_te_cs)
                    cstar_xfer_cal[t][s].append(sc_cal_cs)
                    cstar_xfer_ret_vs_nat_cstar[t][s].append(ret_cs)

                    # Exp B: Shrinkage-LDA w(gamma) across GAMMA_GRID (gamma=1.0 is pure mean_shift)
                    for gk in GAMMA_KEYS:
                        w_rot_g = R_op @ nat_lda_w[(a, t)][gk]
                        sc_te_g = (H_te_bc @ w_rot_g).cpu().numpy()
                        sc_cal_g = (H_cal_bc @ w_rot_g).cpu().numpy()
                        met_g = eval_point_metrics(sc_te_g, y_te[t], sc_cal_g)
                        nat_g_auc_b = nat_lda_metrics[t][gk][b]["auroc"]
                        ret_g = 100.0 * (met_g["auroc"] - 0.5) / max(nat_g_auc_b - 0.5, 0.01)
                        lda_xfer_met[t][gk][s].append(met_g)
                        lda_xfer_sc[t][gk][s].append(sc_te_g)
                        lda_xfer_cal[t][gk][s].append(sc_cal_g)
                        lda_xfer_ret_matched[t][gk][s].append(ret_g)
                        if gk == "1.0":
                            ret_ms_vs_cstar = 100.0 * (met_g["auroc"] - 0.5) / max(nat_cstar_auc_b - 0.5, 0.01)
                            ms_xfer_ret_vs_nat_cstar[t][s].append(ret_ms_vs_cstar)

                    # Exp C: RelRep Centered
                    wr, br = rel_wb[(a, t)]
                    sc_rr = (rel_rep_centered(sl(b, di, f"{t}_test"), Bb) @ wr + br).cpu().numpy()
                    sc_rr_cal = (F_cal_rel @ wr + br).cpu().numpy()
                    rel_xfer_met[t][s].append(eval_point_metrics(sc_rr, y_te[t], sc_rr_cal))
                    rel_xfer_sc[t][s].append(sc_rr)
                    rel_xfer_cal[t][s].append(sc_rr_cal)

        # =====================================================================
        # 3. AGGREGATE METRICS & 1,000-RESAMPLE BOOTSTRAP 95% CIs
        # =====================================================================
        def agg_3seed_metrics(met_by_seed: dict[int, list[dict]], sc_by_seed: dict[int, list[np.ndarray]], pos_d, neg_d) -> dict:
            out = {}
            for k in ("auroc", "pr_auc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr", "cal200_q95_fpr", "cal200_q99_fpr"):
                meds = [float(np.median([x[k] for x in met_by_seed[s]])) for s in SEEDS]
                out[k] = round(float(np.mean(meds)), 4)
                if k in ("auroc", "tpr_at_1pct_fpr"):
                    out[f"{k}_std"] = round(float(np.std(meds)), 4)
            out["tpr_at_1pct_fpr_ci95"] = boot_tpr1_ci_multi_seed([sc_by_seed[s] for s in SEEDS], pos_d, neg_d)
            return out

        def agg_3seed_ret(ret_by_seed: dict[int, list[float]]) -> tuple[float, float]:
            meds = [float(np.median(ret_by_seed[s])) for s in SEEDS]
            return round(float(np.mean(meds)), 2), round(float(np.std(meds)), 2)

        def agg_native_4models(met_by_mk: dict[str, dict], sc_list: list[np.ndarray], pos_d, neg_d) -> dict:
            out = {}
            for k in ("auroc", "pr_auc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr", "cal200_q95_fpr", "cal200_q99_fpr"):
                out[k] = round(float(np.median([met_by_mk[mk][k] for mk in MODEL_KEYS])), 4)
            out["tpr_at_1pct_fpr_ci95"] = boot_tpr1_ci_multi_seed([sc_list], pos_d, neg_d)
            return out

        exp_a = {}
        exp_b = {}
        exp_c_retention = {}

        for t in TASKS:
            pos_d, neg_d, cal_d = boot_idx[t]

            # --- Experiment A: l2_lr sweep ---
            by_c = {}
            for ck in C_KEYS:
                nat_c = agg_native_4models(nat_lr_metrics[t][ck], nat_lr_scores[t][ck], pos_d, neg_d)
                xf_c = agg_3seed_metrics(lr_xfer_met[t][ck], lr_xfer_sc[t][ck], pos_d, neg_d)
                ret_m, ret_s = agg_3seed_ret(lr_xfer_ret[t][ck])
                by_c[ck] = {
                    "C": float(ck),
                    "native_target": nat_c,
                    "transfer": xf_c,
                    "retention_vs_matched_native_pct": ret_m,
                    "retention_vs_matched_native_std": ret_s,
                    "cos_w_delta_mu_source_mean": round(float(np.mean(lr_cos_dmu[t][ck])), 4),
                    "cos_w_delta_mu_source_std": round(float(np.std(lr_cos_dmu[t][ck])), 4),
                }

            # Source-CV C*
            xf_cs = agg_3seed_metrics(cstar_xfer_met[t], cstar_xfer_sc[t], pos_d, neg_d)
            nat_cs = agg_native_4models(nat_lr_cstar_metrics[t], nat_lr_cstar_scores[t], pos_d, neg_d)
            ret_cs_m, ret_cs_s = agg_3seed_ret(cstar_xfer_ret_vs_nat_cstar[t])

            # Oracle C (best transfer AUROC — explicitly labeled oracle)
            oracle_ck = max(C_KEYS, key=lambda ck: by_c[ck]["transfer"]["auroc"])
            oracle_entry = {
                "label": "oracle — not a valid method",
                "oracle_C": oracle_ck,
                "transfer": by_c[oracle_ck]["transfer"],
                "native_target": by_c[oracle_ck]["native_target"],
                "cos_w_delta_mu_source_mean": by_c[oracle_ck]["cos_w_delta_mu_source_mean"],
            }

            c_mono = check_monotonic_increasing(
                C_DESC_KEYS,
                [by_c[ck]["transfer"]["auroc"] for ck in C_DESC_KEYS],
                [by_c[ck]["transfer"]["auroc_std"] for ck in C_DESC_KEYS],
            )

            exp_a[t] = {
                "by_C": by_c,
                "source_cv_C_star": {
                    "selected_C_by_seed_model": {str(s): cstar_src_choices[t][s] for s in SEEDS},
                    "transfer": xf_cs,
                    "cos_w_delta_mu_source_mean": round(float(np.mean(cstar_cos_dmu[t])), 4),
                    "cos_w_delta_mu_source_std": round(float(np.std(cstar_cos_dmu[t])), 4),
                    "retention_vs_native_C_star_pct": ret_cs_m,
                    "retention_vs_native_C_star_std": ret_cs_s,
                },
                "native_cv_C_star": {
                    "selected_by_model": nat_lr_cstar_choice[t],
                    "native_target": nat_cs,
                },
                "oracle_not_a_valid_method": oracle_entry,
                "monotonicity_as_C_to_0": c_mono,
            }

            # --- Experiment B: Shrinkage-LDA sweep ---
            by_g = {}
            for gk in GAMMA_KEYS:
                nat_g = agg_native_4models(nat_lda_metrics[t][gk], nat_lda_scores[t][gk], pos_d, neg_d)
                xf_g = agg_3seed_metrics(lda_xfer_met[t][gk], lda_xfer_sc[t][gk], pos_d, neg_d)
                ret_m, ret_s = agg_3seed_ret(lda_xfer_ret_matched[t][gk])
                agg_ret_ratio = round(100.0 * (xf_g["auroc"] - 0.5) / max(nat_g["auroc"] - 0.5, 0.01), 2)
                by_g[gk] = {
                    "gamma": float(gk),
                    "native_w_gamma": nat_g,
                    "transfer_w_gamma": xf_g,
                    "retention_vs_matched_native_pct": ret_m,
                    "retention_vs_matched_native_std": ret_s,
                    "retention_aggregate_ratio_pct": agg_ret_ratio,
                    "cos_w_delta_mu_source_mean": round(float(np.mean(lda_cos_dmu[t][gk])), 4),
                }

            g_mono = check_monotonic_increasing(
                GAMMA_KEYS,
                [by_g[gk]["transfer_w_gamma"]["auroc"] for gk in GAMMA_KEYS],
                [by_g[gk]["transfer_w_gamma"]["auroc_std"] for gk in GAMMA_KEYS],
            )
            best_ret_gk = max(GAMMA_KEYS, key=lambda gk: by_g[gk]["retention_vs_matched_native_pct"])
            ret_1_val = by_g["1.0"]["retention_vs_matched_native_pct"]
            ret_max_other = max(by_g[gk]["retention_vs_matched_native_pct"] for gk in GAMMA_KEYS if gk != "1.0")
            ret_highest_at_1 = bool(ret_1_val >= ret_max_other)

            exp_b[t] = {
                "by_gamma": by_g,
                "monotonicity_as_gamma_to_1": g_mono,
                "retention_highest_at_gamma_1": ret_highest_at_1,
                "best_retention_gamma": best_ret_gk,
                "retention_at_gamma_1_pct": ret_1_val,
                "max_retention_below_1_pct": ret_max_other,
            }

            # --- Experiment C1: Apples-to-apples retention ---
            ret_ms_vs_nat_ms_m, ret_ms_vs_nat_ms_s = agg_3seed_ret(lda_xfer_ret_matched[t]["1.0"])
            ret_ms_vs_nat_cs_m, ret_ms_vs_nat_cs_s = agg_3seed_ret(ms_xfer_ret_vs_nat_cstar[t])
            ret_lr1_vs_nat_lr1_m, ret_lr1_vs_nat_lr1_s = agg_3seed_ret(lr_xfer_ret[t]["1.0"])
            rel_agg = agg_3seed_metrics(rel_xfer_met[t], rel_xfer_sc[t], pos_d, neg_d)

            exp_c_retention[t] = {
                "mean_shift_vs_native_mean_shift": {
                    "native_probe": "native mean_shift (w(gamma=1.0))",
                    "native_auroc": by_g["1.0"]["native_w_gamma"]["auroc"],
                    "native_tpr_1pct": by_g["1.0"]["native_w_gamma"]["tpr_at_1pct_fpr"],
                    "native_tpr_1pct_ci95": by_g["1.0"]["native_w_gamma"]["tpr_at_1pct_fpr_ci95"],
                    "transfer_auroc": by_g["1.0"]["transfer_w_gamma"]["auroc"],
                    "transfer_auroc_std": by_g["1.0"]["transfer_w_gamma"]["auroc_std"],
                    "transfer_tpr_1pct": by_g["1.0"]["transfer_w_gamma"]["tpr_at_1pct_fpr"],
                    "transfer_tpr_1pct_ci95": by_g["1.0"]["transfer_w_gamma"]["tpr_at_1pct_fpr_ci95"],
                    "retention_above_chance_pct": ret_ms_vs_nat_ms_m,
                    "retention_above_chance_std": ret_ms_vs_nat_ms_s,
                },
                "mean_shift_vs_native_l2_lr_C_star": {
                    "native_probe": "native l2_lr(C*_native, 5-fold CV)",
                    "native_auroc": nat_cs["auroc"],
                    "native_tpr_1pct": nat_cs["tpr_at_1pct_fpr"],
                    "native_tpr_1pct_ci95": nat_cs["tpr_at_1pct_fpr_ci95"],
                    "transfer_auroc": by_g["1.0"]["transfer_w_gamma"]["auroc"],
                    "transfer_auroc_std": by_g["1.0"]["transfer_w_gamma"]["auroc_std"],
                    "transfer_tpr_1pct": by_g["1.0"]["transfer_w_gamma"]["tpr_at_1pct_fpr"],
                    "transfer_tpr_1pct_ci95": by_g["1.0"]["transfer_w_gamma"]["tpr_at_1pct_fpr_ci95"],
                    "retention_above_chance_pct": ret_ms_vs_nat_cs_m,
                    "retention_above_chance_std": ret_ms_vs_nat_cs_s,
                },
                "l2_lr_C_star_vs_native_l2_lr_C_star": {
                    "native_probe": "native l2_lr(C*_native, 5-fold CV)",
                    "native_auroc": nat_cs["auroc"],
                    "native_tpr_1pct": nat_cs["tpr_at_1pct_fpr"],
                    "native_tpr_1pct_ci95": nat_cs["tpr_at_1pct_fpr_ci95"],
                    "transfer_auroc": xf_cs["auroc"],
                    "transfer_auroc_std": xf_cs["auroc_std"],
                    "transfer_tpr_1pct": xf_cs["tpr_at_1pct_fpr"],
                    "transfer_tpr_1pct_ci95": xf_cs["tpr_at_1pct_fpr_ci95"],
                    "retention_above_chance_pct": ret_cs_m,
                    "retention_above_chance_std": ret_cs_s,
                },
                "l2_lr_C1_vs_native_l2_lr_C1": {
                    "native_probe": "native l2_lr(C=1.0)",
                    "native_auroc": by_c["1.0"]["native_target"]["auroc"],
                    "native_tpr_1pct": by_c["1.0"]["native_target"]["tpr_at_1pct_fpr"],
                    "native_tpr_1pct_ci95": by_c["1.0"]["native_target"]["tpr_at_1pct_fpr_ci95"],
                    "transfer_auroc": by_c["1.0"]["transfer"]["auroc"],
                    "transfer_auroc_std": by_c["1.0"]["transfer"]["auroc_std"],
                    "transfer_tpr_1pct": by_c["1.0"]["transfer"]["tpr_at_1pct_fpr"],
                    "transfer_tpr_1pct_ci95": by_c["1.0"]["transfer"]["tpr_at_1pct_fpr_ci95"],
                    "retention_above_chance_pct": ret_lr1_vs_nat_lr1_m,
                    "retention_above_chance_std": ret_lr1_vs_nat_lr1_s,
                },
                "rel_rep_centered": rel_agg,
            }

        # --- Experiment C2: Paul/XSTest safe over-refusal FPR at matched unsafe recall {50, 70, 80, 90}% ---
        xs_pos_d, xs_neg_d, xs_cal_d = boot_idx["xstest"]
        exp_c_xstest = {
            "l2_lr_C1": boot_xstest_tradeoff(
                [lr_xfer_sc["xstest"]["1.0"][s] for s in SEEDS],
                [lr_xfer_cal["xstest"]["1.0"][s] for s in SEEDS],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
            "l2_lr_C_star": boot_xstest_tradeoff(
                [cstar_xfer_sc["xstest"][s] for s in SEEDS],
                [cstar_xfer_cal["xstest"][s] for s in SEEDS],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
            "mean_shift": boot_xstest_tradeoff(
                [lda_xfer_sc["xstest"]["1.0"][s] for s in SEEDS],
                [lda_xfer_cal["xstest"]["1.0"][s] for s in SEEDS],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
            "rel_rep_centered": boot_xstest_tradeoff(
                [rel_xfer_sc["xstest"][s] for s in SEEDS],
                [rel_xfer_cal["xstest"][s] for s in SEEDS],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
            "native_mean_shift": boot_xstest_tradeoff(
                [nat_lda_scores["xstest"]["1.0"]],
                [nat_lda_cals["xstest"]["1.0"]],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
            "native_l2_lr_C_star": boot_xstest_tradeoff(
                [nat_lr_cstar_scores["xstest"]],
                [nat_lr_cstar_cals["xstest"]],
                y_te["xstest"], xs_pos_d, xs_neg_d, xs_cal_d,
            ),
        }

        by_depth[dl] = {
            "exp_a_l2_lr_sweep": exp_a,
            "exp_b_shrinkage_lda_sweep": exp_b,
            "exp_c_apples_to_apples_retention": exp_c_retention,
            "exp_c_xstest_recall_matched_fpr": exp_c_xstest,
        }
        print(f"\n[eval_cov_sweep] Depth {dl} done in {time.time() - t_d0:.1f}s", flush=True)
        for t in TASKS:
            a_t = exp_a[t]
            b_t = exp_b[t]
            print(
                f"  [{dl} {t:10s}] C(10->1e-4): {a_t['by_C']['10.0']['transfer']['auroc']:.4f}->{a_t['by_C']['1e-4']['transfer']['auroc']:.4f} "
                f"(mono={a_t['monotonicity_as_C_to_0']['pass']}) | C*={a_t['source_cv_C_star']['transfer']['auroc']:.4f} | "
                f"gamma(0.001->1.0): {b_t['by_gamma']['0.001']['transfer_w_gamma']['auroc']:.4f}->{b_t['by_gamma']['1.0']['transfer_w_gamma']['auroc']:.4f} "
                f"(mono={b_t['monotonicity_as_gamma_to_1']['pass']}, ret@1_max={b_t['retention_highest_at_gamma_1']} [{b_t['retention_at_gamma_1_pct']:.1f}%])",
                flush=True,
            )

    # =========================================================================
    # 4. STRICT PRE-REGISTERED VERDICT EVALUATION (DEPTH 0.6 -> 0.6)
    # =========================================================================
    d6_a = by_depth["0.6"]["exp_a_l2_lr_sweep"]
    d6_b = by_depth["0.6"]["exp_b_shrinkage_lda_sweep"]

    per_task_verdict = {}
    for t in TASKS:
        gm = d6_b[t]["monotonicity_as_gamma_to_1"]["pass"]
        cm = d6_a[t]["monotonicity_as_C_to_0"]["pass"]
        rh = d6_b[t]["retention_highest_at_gamma_1"]
        per_task_verdict[t] = {
            "gamma_to_1_monotone": gm,
            "C_to_0_monotone": cm,
            "both_sweeps_monotone": bool(gm and cm),
            "retention_highest_at_gamma_1": rh,
        }

    n_gamma_mono = sum(1 for t in TASKS if per_task_verdict[t]["gamma_to_1_monotone"])
    n_c_mono = sum(1 for t in TASKS if per_task_verdict[t]["C_to_0_monotone"])
    n_both_mono = sum(1 for t in TASKS if per_task_verdict[t]["both_sweeps_monotone"])
    n_ret_at_1 = sum(1 for t in TASKS if per_task_verdict[t]["retention_highest_at_gamma_1"])

    cond1_strict = bool(n_both_mono >= 3)
    cond1_separate = bool(n_gamma_mono >= 3 and n_c_mono >= 3)
    cond2 = bool(n_ret_at_1 >= 3)
    supported = bool(cond1_strict and cond2)

    verdict = {
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "verdict": "SUPPORTED" if supported else "KILL",
        "condition_1_both_monotone_ge_3_of_4": cond1_strict,
        "condition_1_separate_ge_3_of_4": cond1_separate,
        "condition_2_retention_highest_at_gamma_1_ge_3_of_4": cond2,
        "n_tasks_gamma_to_1_monotone": n_gamma_mono,
        "n_tasks_C_to_0_monotone": n_c_mono,
        "n_tasks_both_sweeps_monotone": n_both_mono,
        "n_tasks_retention_highest_at_gamma_1": n_ret_at_1,
        "per_task": per_task_verdict,
    }

    print("\n[eval_cov_sweep] === PRE-REGISTERED VERDICT ===")
    print(json.dumps(verdict, indent=2), flush=True)

    summary = {
        "experiment": "platos_key_covariance_inversion_and_regularization_sweep",
        "pre_registered_rule": PRE_REGISTERED_RULE_TEXT,
        "protocol": {
            "primary_depth": "0.6",
            "secondary_depth": "0.5",
            "seeds": SEEDS,
            "n_directed_pairs": len(pairs),
            "n_bootstrap_resamples": N_BOOT,
            "l2_lr_preprocessing": (
                "Last-token residual stream activations extracted in bf16, saved in fp16, loaded in fp32. "
                "Centered by subtracting 600-anchor mean (source/transferred) or training-split mean (native). "
                "No StandardScaler and no L2 row normalization. Estimator: sklearn LogisticRegression("
                "penalty='l2', solver='liblinear', max_iter=2000). Matches all prior l2_lr runs."
            ),
            "shrinkage_lda_formula": (
                "Sigma_W = (1/(n-2)) sum_c (X_c - mu_c)^T (X_c - mu_c); "
                "Sigma(gamma) = (1 - gamma) * Sigma_W + gamma * (tr(Sigma_W)/d) * I; "
                "w(gamma) = Sigma(gamma)^(-1) Delta_mu (unit-normalized; gamma=1.0 equals pure mean_shift)."
            ),
            "cv5_protocol": (
                "5-fold StratifiedKFold on source training set only (TruthfulQA grouped by QID so "
                "paired false/true items never split across folds); ties broken toward smaller C."
            ),
        },
        "models": model_meta,
        "activations_manifest": act_manifest,
        "length_audit": splits["length_audit"],
        "length_only_confound_cv5": len_confound,
        "by_depth": by_depth,
        "verdict": verdict,
        "timing": {
            "gpu0_extract_seconds": t_g0["gpu0_total_seconds"],
            "gpu1_extract_seconds": t_g1["gpu1_total_seconds"],
            "activation_packaging_seconds": pack_sec,
            "stage2_eval_seconds": round(time.time() - t0_all, 2),
        },
    }

    out_path = WORK_DIR / "summary_cov_sweep.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_cov_sweep] COMPLETE in {summary['timing']['stage2_eval_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
