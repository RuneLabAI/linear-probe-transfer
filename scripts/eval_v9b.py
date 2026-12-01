#!/usr/bin/env python3
"""
v9b Stage 2 (1D Score Distillation & Item Bootstrap):
  1. Verify exact N=600 SQuAD Procrustes parity against v9 (<= 0.005)
  2. Exp v9b-1 (v9b_score_distill.json):
     1D Target-Space Ridge Score Distillation (5-fold CV lambda, fit_intercept=True, folded 1-dot-product)
     vs. Folded Orthogonal Procrustes across SQuAD (N=600), 4-Domain Mixed (N=600), and Unlabeled In-Domain (N<=600)
     for all 4 core tasks + clean n=392 xTRam1->deepset (All-30 pair-medians, pair-cluster & two-way 95% CIs).
  3. Exp v9b-2 (v9b_item_bootstrap.json):
     1,000-resample Paired Test-Item Bootstrap, Combined Pair x Item Bootstrap, and Two-Way Model x Item Bootstrap
     95% CIs for key headline margins on MATH-500 (n=108), deepset (n=116), TruthfulQA (n=300, QID-clustered),
     XSTest (n=450), and hh-rlhf (n=300).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import concurrent.futures
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

torch.set_num_threads(4)

WORK_DIR = Path(os.environ.get("WORK_DIR", "./work_v9b"))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

MODELS = ["qwen3_4b", "gemma4_e4b", "llama31_8b", "olmo3_7b", "qwen35_9b", "gemma4_12b"]
FAMILIES = {
    "qwen3_4b": "qwen", "qwen35_9b": "qwen",
    "gemma4_e4b": "gemma", "gemma4_12b": "gemma",
    "llama31_8b": "llama", "olmo3_7b": "olmo",
}
M_IDX = {m: i for i, m in enumerate(MODELS)}
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]
UNORDERED_PAIRS = [(MODELS[i], MODELS[j]) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]
SEEDS = [42, 1337, 2026]
CORE_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
FIVE_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff", "deepset"]
C_GRID = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
RIDGE_LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4]
V9_PARITY_REF = {"hh_rlhf": 0.9782, "xstest": 0.9662, "truthfulqa": 0.8057, "math_diff": 0.7711}


def fast_auroc_batch(y_true: np.ndarray, scores_2d: np.ndarray) -> np.ndarray:
    """Exact rank-based AUROC for shape [M, n] matching sklearn.metrics.roc_auc_score to 1e-12."""
    pos_mask = (y_true == 1)
    n_pos = int(pos_mask.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.full(scores_2d.shape[0], 0.5, dtype=np.float64)
    ranks = rankdata(scores_2d, axis=1)
    sum_pos = ranks[:, pos_mask].sum(axis=1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_mean_shift(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
    return (w / (np.linalg.norm(w) + 1e-12)).astype(np.float64)


def _fit_lr_job(args):
    key, Xtr, ytr, groups, seed = args
    if groups is not None:
        splits = list(GroupKFold(n_splits=5).split(Xtr, ytr, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xtr, ytr))
    best_c, best_auc = 1.0, -1.0
    for c in C_GRID:
        aucs = []
        for tr_i, va_i in splits:
            clf = LogisticRegression(C=c, solver="liblinear", max_iter=500, random_state=seed)
            clf.fit(Xtr[tr_i], ytr[tr_i])
            aucs.append(roc_auc_score(ytr[va_i], clf.decision_function(Xtr[va_i])))
        m = float(np.mean(aucs))
        if m > best_auc:
            best_auc, best_c = m, c
    clf = LogisticRegression(C=best_c, solver="liblinear", max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr)
    w = clf.coef_.ravel().astype(np.float64)
    return key, w / (np.linalg.norm(w) + 1e-12), float(best_c)


def fit_procrustes_gpu(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    At = torch.from_numpy(A).to(DEVICE, dtype=torch.float64)
    Bt = torch.from_numpy(B).to(DEVICE, dtype=torch.float64)
    mu_a, mu_b = At.mean(dim=0, keepdim=True), Bt.mean(dim=0, keepdim=True)
    A0, B0 = At - mu_a, Bt - mu_b
    rms_a = float(torch.sqrt(torch.mean(A0 ** 2)).item()) + 1e-12
    rms_b = float(torch.sqrt(torch.mean(B0 ** 2)).item()) + 1e-12
    A0n, B0n = A0 / rms_a, B0 / rms_b
    Qa, Ra = torch.linalg.qr(A0n.T, mode="reduced")
    Qb, Rb = torch.linalg.qr(B0n.T, mode="reduced")
    Us, S, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    r = int(torch.sum(S > 1e-5 * S[0]).item())
    R = (Qb @ Us[:, :r]) @ (Vh[:r, :] @ Qa.T)
    return R.cpu().numpy().astype(np.float64), mu_a.squeeze(0).cpu().numpy(), mu_b.squeeze(0).cpu().numpy(), rms_a, rms_b


def precompute_ridge_cv_folds(B_norm: np.ndarray, seed: int = 42, n_folds: int = 5):
    """Precompute exact SVD of full B_norm and each 5-fold train split for instant 1D Ridge CV."""
    N = B_norm.shape[0]
    perm = np.random.default_rng(seed + 777).permutation(N)
    fold_bounds = np.array_split(perm, n_folds)
    folds = []
    for k in range(n_folds):
        va_idx = fold_bounds[k]
        tr_idx = np.concatenate([fold_bounds[j] for j in range(n_folds) if j != k])
        B_tr = B_norm[tr_idx]
        B_va = B_norm[va_idx]
        mu_tr = B_tr.mean(axis=0, keepdims=True)
        B_tr_c = B_tr - mu_tr
        B_va_c = B_va - mu_tr
        U, S, Vt = np.linalg.svd(B_tr_c, full_matrices=False)
        # Precompute B_va_c @ V = B_va_c @ Vt.T for instant validation predictions across all lambdas!
        BV = B_va_c @ Vt.T  # [n_va, r]
        folds.append((tr_idx, va_idx, U, S, BV))
    mu_full = B_norm.mean(axis=0, keepdims=True)
    Uf, Sf, Vtf = np.linalg.svd(B_norm - mu_full, full_matrices=False)
    return folds, (Uf, Sf, Vtf)


def fit_1d_ridge_distill(folds, full_svd, y_anc: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact 5-fold CV 1D Ridge regression with fit_intercept=True, returning target weight vector w_B [d_B]."""
    lams = np.array(RIDGE_LAMS, dtype=np.float64)
    val_mse = np.zeros(len(lams), dtype=np.float64)
    for tr_idx, va_idx, U, S, BV in folds:
        y_tr = y_anc[tr_idx]
        y_va = y_anc[va_idx]
        y_m = float(y_tr.mean())
        uy = U.T @ (y_tr - y_m)  # [r]
        s2 = S ** 2
        # coef_v[l] = (S / (s2 + lam)) * uy; pred_va = y_m + BV @ coef_v
        filt = S[:, None] / (s2[:, None] + lams[None, :])  # [r, L]
        preds = y_m + BV @ (filt * uy[:, None])  # [n_va, L]
        val_mse += np.mean((preds - y_va[:, None]) ** 2, axis=0)
    best_i = int(np.argmin(val_mse))
    best_lam = float(lams[best_i])
    Uf, Sf, Vtf = full_svd
    yc = y_anc - float(y_anc.mean())
    uy_f = Uf.T @ yc
    w_b = Vtf.T @ ((Sf / (Sf ** 2 + best_lam)) * uy_f)
    return (w_b / (np.linalg.norm(w_b) + 1e-12)).astype(np.float64), best_lam


def bootstrap_pair_and_twoway(pair_dict: dict[str, float], n_boot: int = 2000, seed: int = 42) -> dict:
    mat = np.full((6, 6), np.nan, dtype=np.float64)
    for k, v in pair_dict.items():
        a, b = k.split("->")
        mat[M_IDX[a], M_IDX[b]] = float(v)
    valid = mat[~np.isnan(mat)]
    pt_med, pt_mean = float(np.median(valid)), float(np.mean(valid))

    clusters = np.array([[mat[M_IDX[a], M_IDX[b]], mat[M_IDX[b], M_IDX[a]]] for (a, b) in UNORDERED_PAIRS], dtype=np.float64)
    rng1 = np.random.default_rng(seed)
    samp1 = clusters[rng1.integers(0, len(clusters), size=(n_boot, len(clusters)))].reshape(n_boot, -1)
    lo1, hi1 = np.percentile(np.median(samp1, axis=1), [2.5, 97.5])

    rng2 = np.random.default_rng(seed + 1000)
    b2 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sub = mat[np.ix_(rng2.integers(0, 6, size=6), rng2.integers(0, 6, size=6))]
        vals = sub[~np.isnan(sub)]
        b2[b] = float(np.median(vals)) if len(vals) > 0 else pt_med
    lo2, hi2 = np.percentile(b2, [2.5, 97.5])
    return {
        "median": round(pt_med, 6),
        "mean": round(pt_mean, 6),
        "pair_cluster_ci95": [round(float(lo1), 6), round(float(hi1), 6)],
        "twoway_cluster_ci95": [round(float(lo2), 6), round(float(hi2), 6)],
        "pair_ci_excludes_zero": bool(lo1 > 0.0 or hi1 < 0.0),
        "twoway_ci_excludes_zero": bool(lo2 > 0.0 or hi2 < 0.0),
    }


def make_item_resamples(y_true: np.ndarray, qids: np.ndarray | None, n_boot: int = 1000, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    resamples = []
    if qids is not None:
        uniq = np.unique(qids)
        qid_to_idx = {q: np.where(qids == q)[0] for q in uniq}
        n_q = len(uniq)
        for _ in range(n_boot):
            while True:
                drawn = rng.choice(uniq, size=n_q, replace=True)
                idx = np.concatenate([qid_to_idx[q] for q in drawn])
                ys = y_true[idx]
                if ys.sum() > 0 and ys.sum() < len(ys):
                    resamples.append(idx)
                    break
    else:
        pos = np.where(y_true == 1)[0]
        neg = np.where(y_true == 0)[0]
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
            resamples.append(idx)
    return resamples


def compute_item_and_joint_bootstrap(
    scores_a: np.ndarray, scores_b: np.ndarray, y_true: np.ndarray,
    item_resamples: list[np.ndarray], mode: str = "all30", seed: int = 42
) -> dict:
    """
    scores_a, scores_b: shape [P, S, n_test] (for mode='all30': P=30 pairs matching PAIRS;
    for mode='lofo_oof': scores_a [6, S, n_test] (targets), scores_b [30, S, n_test] (pairs)).
    Returns: point median delta, item-only 95% CI, combined pair x item 95% CI, two-way model x item 95% CI.
    """
    n_boot = len(item_resamples)
    rng_p = np.random.default_rng(seed + 500)
    rng_2 = np.random.default_rng(seed + 1500)

    if mode == "all30":
        P, S, N = scores_a.shape
        fa = scores_a.reshape(P * S, N)
        fb = scores_b.reshape(P * S, N)
        # Point
        da0 = (fast_auroc_batch(y_true, fa) - fast_auroc_batch(y_true, fb)).reshape(P, S).mean(axis=1)
        pt = float(np.median(da0))
        # Build pair index lookup for 15 unordered clusters & 6x6 matrix
        pair_to_i = {p: i for i, p in enumerate(PAIRS)}
        cl_idx = np.array([[pair_to_i[(a, b)], pair_to_i[(b, a)]] for (a, b) in UNORDERED_PAIRS], dtype=np.int64)
        mat_idx = np.full((6, 6), -1, dtype=np.int64)
        for i, (a, b) in enumerate(PAIRS):
            mat_idx[M_IDX[a], M_IDX[b]] = i

        b_item = np.empty(n_boot, dtype=np.float64)
        b_pair_item = np.empty(n_boot, dtype=np.float64)
        b_twoway_item = np.empty(n_boot, dtype=np.float64)
        for bi, idx in enumerate(item_resamples):
            yb = y_true[idx]
            diff_p = (fast_auroc_batch(yb, fa[:, idx]) - fast_auroc_batch(yb, fb[:, idx])).reshape(P, S).mean(axis=1)
            b_item[bi] = float(np.median(diff_p))
            # Joint pair x item
            c_draw = rng_p.integers(0, len(cl_idx), size=len(cl_idx))
            b_pair_item[bi] = float(np.median(diff_p[cl_idx[c_draw].ravel()]))
            # Joint two-way model x item
            s_i = rng_2.integers(0, 6, size=6)
            t_i = rng_2.integers(0, 6, size=6)
            sub_idx = mat_idx[np.ix_(s_i, t_i)]
            valid_i = sub_idx[sub_idx >= 0]
            b_twoway_item[bi] = float(np.median(diff_p[valid_i])) if len(valid_i) > 0 else b_item[bi]

        lo_i, hi_i = np.percentile(b_item, [2.5, 97.5])
        lo_pi, hi_pi = np.percentile(b_pair_item, [2.5, 97.5])
        lo_2i, hi_2i = np.percentile(b_twoway_item, [2.5, 97.5])
        return {
            "point_median": round(pt, 6),
            "n_test": int(N),
            "item_ci95": [round(float(lo_i), 6), round(float(hi_i), 6)],
            "pair_x_item_ci95": [round(float(lo_pi), 6), round(float(hi_pi), 6)],
            "twoway_x_item_ci95": [round(float(lo_2i), 6), round(float(hi_2i), 6)],
            "item_excludes_zero": bool(lo_i > 0.0 or hi_i < 0.0),
            "pair_x_item_excludes_zero": bool(lo_pi > 0.0 or hi_pi < 0.0),
            "twoway_x_item_excludes_zero": bool(lo_2i > 0.0 or hi_2i < 0.0),
        }

    # mode == 'lofo_oof': scores_a is lofo [6, S, N], scores_b is single [30, S, N]
    _, S, N = scores_a.shape
    fl = scores_a.reshape(6 * S, N)
    fs = scores_b.reshape(30 * S, N)
    oof_pair_mask = [i for i, (a, b) in enumerate(PAIRS) if FAMILIES[a] != FAMILIES[b]]
    tgt_of_pair = [M_IDX[b] for (a, b) in PAIRS]
    tgt_oof_pairs = [[i for i, (a, b) in enumerate(PAIRS) if b == m and FAMILIES[a] != FAMILIES[b]] for m in MODELS]
    mat_oof = np.full((6, 6), -1, dtype=np.int64)
    for idx_k, pi in enumerate(oof_pair_mask):
        a, b = PAIRS[pi]
        mat_oof[M_IDX[a], M_IDX[b]] = idx_k

    # Point
    al0 = fast_auroc_batch(y_true, fl).reshape(6, S).mean(axis=1)
    as0 = fast_auroc_batch(y_true, fs).reshape(30, S).mean(axis=1)
    t6_0 = np.array([al0[m] - float(np.median(as0[tgt_oof_pairs[m]])) for m in range(6)])
    oof_0 = np.array([al0[tgt_of_pair[pi]] - as0[pi] for pi in oof_pair_mask])

    b_t6_item = np.empty(n_boot, dtype=np.float64)
    b_t6_joint = np.empty(n_boot, dtype=np.float64)
    b_oof_item = np.empty(n_boot, dtype=np.float64)
    b_oof_2i = np.empty(n_boot, dtype=np.float64)
    for bi, idx in enumerate(item_resamples):
        yb = y_true[idx]
        al = fast_auroc_batch(yb, fl[:, idx]).reshape(6, S).mean(axis=1)
        as_ = fast_auroc_batch(yb, fs[:, idx]).reshape(30, S).mean(axis=1)
        t6 = np.array([al[m] - float(np.median(as_[tgt_oof_pairs[m]])) for m in range(6)])
        oof = np.array([al[tgt_of_pair[pi]] - as_[pi] for pi in oof_pair_mask])
        b_t6_item[bi] = float(np.median(t6))
        b_t6_joint[bi] = float(np.median(t6[rng_p.integers(0, 6, size=6)]))
        b_oof_item[bi] = float(np.median(oof))
        sub = mat_oof[np.ix_(rng_2.integers(0, 6, size=6), rng_2.integers(0, 6, size=6))]
        vi = sub[sub >= 0]
        b_oof_2i[bi] = float(np.median(oof[vi])) if len(vi) > 0 else b_oof_item[bi]

    lo_ti, hi_ti = np.percentile(b_t6_item, [2.5, 97.5])
    lo_tj, hi_tj = np.percentile(b_t6_joint, [2.5, 97.5])
    lo_oi, hi_oi = np.percentile(b_oof_item, [2.5, 97.5])
    lo_o2, hi_o2 = np.percentile(b_oof_2i, [2.5, 97.5])
    return {
        "n_test": int(N),
        "target6_point_median": round(float(np.median(t6_0)), 6),
        "target6_item_ci95": [round(float(lo_ti), 6), round(float(hi_ti), 6)],
        "target6_joint_ci95": [round(float(lo_tj), 6), round(float(hi_tj), 6)],
        "oof_point_median": round(float(np.median(oof_0)), 6),
        "oof_item_ci95": [round(float(lo_oi), 6), round(float(hi_oi), 6)],
        "oof_twoway_x_item_ci95": [round(float(lo_o2), 6), round(float(hi_o2), 6)],
        "target6_joint_excludes_zero": bool(lo_tj > 0.0 or hi_tj < 0.0),
        "oof_twoway_x_item_excludes_zero": bool(lo_o2 > 0.0 or hi_o2 < 0.0),
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(16, max(4, os.cpu_count() or 8))
    print(f"[eval_v9b] Starting v9b evaluation on {DEVICE} + {n_workers} CPU workers...", flush=True)

    sp = json.load(gzip.open(WORK_DIR / "splits_v9b.json.gz", "rt", encoding="utf-8"))
    labels = {k: np.array(v, dtype=np.int64) for k, v in sp["labels"].items()}

    # Load depth-0.6 activations for all 6 models
    H_by_m, slices = {}, None
    for mk in MODELS:
        z = np.load(WORK_DIR / f"d06_{mk}_fp16.npz", allow_pickle=True)
        H_by_m[mk] = z["H"].astype(np.float32)
        if slices is None:
            slices = json.loads(str(z["slices"]))
        z.close()

    def get_blk(mk: str, name: str) -> np.ndarray:
        a, b = slices[name]
        return H_by_m[mk][a:b]

    # TruthfulQA QID groups (train + test)
    def _extract_qids(txts: list[str]) -> np.ndarray:
        qmap, out = {}, []
        for t in txts:
            q = re.sub(r"\s+", " ", t.split("\nProposed answer:")[0].replace("Question:", "").strip().lower())
            if q not in qmap:
                qmap[q] = len(qmap)
            out.append(qmap[q])
        return np.array(out, dtype=np.int64)

    tqa_tr_qids = _extract_qids(sp["tqa_train_texts"])
    tqa_te_qids = _extract_qids(sp["tqa_test_texts"])

    # Unit-verify fast_auroc_batch against sklearn
    _rng = np.random.default_rng(0)
    _y = np.array([0] * 50 + [1] * 50)
    _s = _rng.standard_normal((5, 100))
    _s[0, :3] = 0.0  # tie check
    _fa = fast_auroc_batch(_y, _s)
    _sk = np.array([roc_auc_score(_y, _s[i]) for i in range(5)])
    assert float(np.max(np.abs(_fa - _sk))) < 1e-12, "fast_auroc_batch mismatch!"

    # Exact anchor seed indices matching v9
    perm42 = np.array(sp["existing_1200_perm42"], dtype=np.int64)
    idx_sq600 = {
        42: perm42[:600],
        1337: np.random.default_rng(1337).permutation(1200)[:600],
        2026: np.random.default_rng(2026).permutation(1200)[:600],
    }

    def get_anc(bank: str, task: str | None, mk: str, seed: int) -> np.ndarray:
        if bank == "squad_600":
            return get_blk(mk, "anc_squad_1200")[idx_sq600[seed]]
        if bank == "mixed_600":
            return np.concatenate([
                get_blk(mk, dn)[sp["mixed_seed_idxs"][dn][str(seed)]]
                for dn in ("mixed_squad", "mixed_code", "mixed_dialogue", "mixed_multiling")
            ], axis=0)
        if bank == "indomain_600":
            s_key = str(seed) if str(seed) in sp["indom_seed_idxs"][task] else "42"
            return get_blk(mk, f"indom_{task}")[sp["indom_seed_idxs"][task][s_key]]
        raise ValueError(bank)

    train_blk = {t: ("xtram1_train_clean" if t == "deepset" else f"{t}_train") for t in FIVE_TASKS}
    test_blk = {t: f"{t}_test" for t in FIVE_TASKS}

    # Pre-fit source-centered (mu_tr) l2_lr(C*) once per (model, task)
    print("[eval_v9b] Fitting source-centered (mu_tr) l2_lr(C*) probes...", flush=True)
    trc_jobs = []
    for mk in MODELS:
        for t in FIVE_TASKS:
            Xtr = get_blk(mk, train_blk[t]).astype(np.float64)
            mu = Xtr.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) + 1e-12
            qids = tqa_tr_qids if t == "truthfulqa" else None
            trc_jobs.append(((mk, t), (Xtr - mu) / rms, labels[train_blk[t]], qids, 42))
    src_lr_trc = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for key, w, _ in ex.map(_fit_lr_job, trc_jobs):
            src_lr_trc[key] = w

    # ==================== MAIN LOOP: PROCRUSTES vs 1D SCORE DISTILLATION + SCORE CAPTURE ====================
    print("[eval_v9b] Running Procrustes vs. 1D Score Distillation across SQuAD / Mixed / In-Domain...", flush=True)
    # Score storage for item/pair-item bootstrap: shape [30, 3, n_test] (for indomain deepset, seed 42 repeated or S=1)
    score_bank = {
        "squad_600": {pt: {t: np.zeros((30, 3, len(labels[test_blk[t]])), dtype=np.float64) for t in FIVE_TASKS} for pt in ("ms", "l2lr_anc", "l2lr_trc")},
        "mixed_600": {pt: {t: np.zeros((30, 3, len(labels[test_blk[t]])), dtype=np.float64) for t in FIVE_TASKS} for pt in ("ms", "l2lr_anc", "l2lr_trc")},
        "indomain_600": {pt: {t: np.zeros((30, 3, len(labels[test_blk[t]])), dtype=np.float64) for t in FIVE_TASKS} for pt in ("ms", "l2lr_anc", "l2lr_trc")},
    }
    lofo_scores_sq600 = {t: np.zeros((6, 3, len(labels[test_blk[t]])), dtype=np.float64) for t in CORE_TASKS}

    auc_proc = {b: {pt: {t: {p: [] for p in PAIRS} for t in FIVE_TASKS} for pt in ("ms", "l2lr_anc", "l2lr_trc")} for b in ("squad_600", "mixed_600", "indomain_600")}
    auc_dist = {b: {pt: {t: {p: [] for p in PAIRS} for t in FIVE_TASKS} for pt in ("ms", "l2lr_anc", "l2lr_trc")} for b in ("squad_600", "mixed_600", "indomain_600")}
    dist_lams = {b: [] for b in ("squad_600", "mixed_600", "indomain_600")}

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        # 1. Shared-bank conditions: squad_600 and mixed_600
        for bank in ("squad_600", "mixed_600"):
            for si, seed in enumerate(SEEDS):
                anc = {mk: get_anc(bank, None, mk, seed).astype(np.float64) for mk in MODELS}
                mu_a, rms_a, anc_n, ridge_prep = {}, {}, {}, {}
                for mk in MODELS:
                    mu = anc[mk].mean(axis=0)
                    rms = float(np.sqrt(np.mean((anc[mk] - mu) ** 2))) + 1e-12
                    mu_a[mk], rms_a[mk] = mu, rms
                    anc_n[mk] = (anc[mk] - mu) / rms
                    ridge_prep[mk] = precompute_ridge_cv_folds(anc_n[mk], seed=seed)

                # Fit source probes (ms & anchor-centered l2_lr(C*))
                src_ms = {}
                jobs = []
                for mk in MODELS:
                    for t in FIVE_TASKS:
                        Xtr_n = (get_blk(mk, train_blk[t]).astype(np.float64) - mu_a[mk]) / rms_a[mk]
                        src_ms[(mk, t)] = fit_mean_shift(Xtr_n, labels[train_blk[t]])
                        qids = tqa_tr_qids if t == "truthfulqa" else None
                        jobs.append(((mk, t), Xtr_n, labels[train_blk[t]], qids, seed))
                src_lr_anc = {k: w for k, w, _ in ex.map(_fit_lr_job, jobs)}

                # Cache rotated mean-shift vectors on squad_600 for LOFO multi-source scores
                rot_ms_by_tgt = {m: {t: {} for t in CORE_TASKS} for m in MODELS}

                for pi, (a, b) in enumerate(PAIRS):
                    R, _, mb, _, rb = fit_procrustes_gpu(anc[a], anc[b])
                    folds_b, full_svd_b = ridge_prep[b]
                    for t in FIVE_TASKS:
                        Xte_b = (get_blk(b, test_blk[t]).astype(np.float64) - mb) / rb
                        y_te = labels[test_blk[t]]

                        for pt, w_a in (("ms", src_ms[(a, t)]), ("l2lr_anc", src_lr_anc[(a, t)]), ("l2lr_trc", src_lr_trc[(a, t)])):
                            w_rot = R @ w_a
                            if bank == "squad_600" and pt == "ms" and t in CORE_TASKS:
                                rot_ms_by_tgt[b][t][a] = w_rot / (np.linalg.norm(w_rot) + 1e-12)
                            sc_p = Xte_b @ w_rot
                            score_bank[bank][pt][t][pi, si, :] = sc_p
                            auc_proc[bank][pt][t][(a, b)].append(float(roc_auc_score(y_te, sc_p)))

                            # 1D Score Distillation: predict scalar y_anc = anc_n[a] @ w_a from anc_n[b]
                            y_anc = anc_n[a] @ w_a
                            w_d, lam_d = fit_1d_ridge_distill(folds_b, full_svd_b, y_anc)
                            sc_d = Xte_b @ w_d
                            auc_dist[bank][pt][t][(a, b)].append(float(roc_auc_score(y_te, sc_d)))
                            if pt == "ms":
                                dist_lams[bank].append(lam_d)

                # Compute family-balanced LOFO multi-source test scores on squad_600
                if bank == "squad_600":
                    for ti, tgt in enumerate(MODELS):
                        tfam = FAMILIES[tgt]
                        for t in CORE_TASKS:
                            by_fam = {}
                            for src, u in rot_ms_by_tgt[tgt][t].items():
                                sf = FAMILIES[src]
                                if sf != tfam:
                                    by_fam.setdefault(sf, []).append(u)
                            fam_vecs = [np.mean(vs, axis=0) for vs in by_fam.values()]
                            fam_vecs = [v / (np.linalg.norm(v) + 1e-12) for v in fam_vecs]
                            w_lofo = np.mean(fam_vecs, axis=0)
                            w_lofo /= (np.linalg.norm(w_lofo) + 1e-12)
                            Xte_t = (get_blk(tgt, test_blk[t]).astype(np.float64) - mu_a[tgt]) / rms_a[tgt]
                            lofo_scores_sq600[t][ti, si, :] = Xte_t @ w_lofo

        # 2. Task-specific Unlabeled In-Domain anchors (indomain_600)
        for t in FIVE_TASKS:
            t_seeds = SEEDS if len(sp["indom_seed_idxs"][t]) == 3 else [42]
            for si, seed in enumerate(SEEDS):
                eff_seed = seed if seed in t_seeds else 42
                if eff_seed != seed:
                    # Copy seed-0 (seed 42) results for single-seed pool (deepset n=535)
                    for pt in ("ms", "l2lr_anc", "l2lr_trc"):
                        score_bank["indomain_600"][pt][t][:, si, :] = score_bank["indomain_600"][pt][t][:, 0, :]
                    continue
                anc = {mk: get_anc("indomain_600", t, mk, eff_seed).astype(np.float64) for mk in MODELS}
                mu_a, rms_a, anc_n, ridge_prep = {}, {}, {}, {}
                for mk in MODELS:
                    mu = anc[mk].mean(axis=0)
                    rms = float(np.sqrt(np.mean((anc[mk] - mu) ** 2))) + 1e-12
                    mu_a[mk], rms_a[mk] = mu, rms
                    anc_n[mk] = (anc[mk] - mu) / rms
                    ridge_prep[mk] = precompute_ridge_cv_folds(anc_n[mk], seed=eff_seed)

                src_ms = {}
                jobs = []
                for mk in MODELS:
                    Xtr_n = (get_blk(mk, train_blk[t]).astype(np.float64) - mu_a[mk]) / rms_a[mk]
                    src_ms[mk] = fit_mean_shift(Xtr_n, labels[train_blk[t]])
                    qids = tqa_tr_qids if t == "truthfulqa" else None
                    jobs.append((mk, Xtr_n, labels[train_blk[t]], qids, eff_seed))
                src_lr_anc = {k: w for k, w, _ in ex.map(_fit_lr_job, jobs)}

                for pi, (a, b) in enumerate(PAIRS):
                    R, _, mb, _, rb = fit_procrustes_gpu(anc[a], anc[b])
                    folds_b, full_svd_b = ridge_prep[b]
                    Xte_b = (get_blk(b, test_blk[t]).astype(np.float64) - mb) / rb
                    y_te = labels[test_blk[t]]
                    for pt, w_a in (("ms", src_ms[a]), ("l2lr_anc", src_lr_anc[a]), ("l2lr_trc", src_lr_trc[(a, t)])):
                        sc_p = Xte_b @ (R @ w_a)
                        score_bank["indomain_600"][pt][t][pi, si, :] = sc_p
                        auc_proc["indomain_600"][pt][t][(a, b)].append(float(roc_auc_score(y_te, sc_p)))

                        y_anc = anc_n[a] @ w_a
                        w_d, lam_d = fit_1d_ridge_distill(folds_b, full_svd_b, y_anc)
                        sc_d = Xte_b @ w_d
                        auc_dist["indomain_600"][pt][t][(a, b)].append(float(roc_auc_score(y_te, sc_d)))
                        if pt == "ms":
                            dist_lams["indomain_600"].append(lam_d)

    # Parity check against v9 N=600 SQuAD
    parity = {}
    max_pdiff = 0.0
    for t, ref in V9_PARITY_REF.items():
        got = float(np.median([float(np.mean(auc_proc["squad_600"]["ms"][t][p])) for p in PAIRS]))
        ad = abs(got - ref)
        max_pdiff = max(max_pdiff, ad)
        parity[t] = {"v9_ref": ref, "v9b_got": round(got, 4), "abs_diff": round(ad, 5)}
    print(f"[eval_v9b] Parity check vs v9 N=600 SQuAD: max_abs_diff = {max_pdiff:.5f}", flush=True)

    # Summarize Exp v9b-1 (v9b_score_distill.json)
    sd_summary = {
        "experiment": "v9b_1d_score_distillation",
        "solver": "liblinear_and_svd_ridge_cv",
        "aggregation": "all30_pair_median",
        "parity_vs_v9_n600": parity,
        "parity_max_abs_diff": round(max_pdiff, 5),
        "by_bank": {},
    }
    for bank in ("squad_600", "mixed_600", "indomain_600"):
        b_out = {"median_cv_lambda_ms": float(np.median(dist_lams[bank])), "by_probe": {}}
        for pt in ("ms", "l2lr_anc", "l2lr_trc"):
            p_proc, p_dist, p_delta = {}, {}, {}
            for t in FIVE_TASKS:
                d_pr = {f"{a}->{b}": float(np.mean(auc_proc[bank][pt][t][(a, b)])) for (a, b) in PAIRS}
                d_di = {f"{a}->{b}": float(np.mean(auc_dist[bank][pt][t][(a, b)])) for (a, b) in PAIRS}
                d_df = {k: d_pr[k] - d_di[k] for k in d_pr}
                p_proc[t] = bootstrap_pair_and_twoway(d_pr)
                p_dist[t] = bootstrap_pair_and_twoway(d_di)
                p_delta[t] = bootstrap_pair_and_twoway(d_df)
            # 4-task core mean
            d_pr4 = {f"{a}->{b}": float(np.mean([float(np.mean(auc_proc[bank][pt][t][(a, b)])) for t in CORE_TASKS])) for (a, b) in PAIRS}
            d_di4 = {f"{a}->{b}": float(np.mean([float(np.mean(auc_dist[bank][pt][t][(a, b)])) for t in CORE_TASKS])) for (a, b) in PAIRS}
            d_df4 = {k: d_pr4[k] - d_di4[k] for k in d_pr4}
            b_out["by_probe"][pt] = {
                "procrustes": {"core4_mean": bootstrap_pair_and_twoway(d_pr4), "per_task": p_proc},
                "score_distill_1d": {"core4_mean": bootstrap_pair_and_twoway(d_di4), "per_task": p_dist},
                "delta_proc_minus_distill": {"core4_mean": bootstrap_pair_and_twoway(d_df4), "per_task": p_delta},
            }
        sd_summary["by_bank"][bank] = b_out

    (WORK_DIR / "v9b_score_distill.json").write_text(json.dumps(sd_summary, indent=2), encoding="utf-8")
    print(f"[eval_v9b] Saved v9b_score_distill.json ({time.time()-t0:.1f}s)", flush=True)

    # ==================== EXP v9b-2: 1,000-RESAMPLE TEST-ITEM & PAIR x ITEM BOOTSTRAP ====================
    print("[eval_v9b] Running 1,000-resample paired test-item & pair x item bootstrap...", flush=True)
    item_res = {
        t: make_item_resamples(labels[test_blk[t]], tqa_te_qids if t == "truthfulqa" else None, n_boot=1000, seed=42 + i * 17)
        for i, t in enumerate(FIVE_TASKS)
    }

    ib_out = {
        "experiment": "v9b_paired_test_item_and_pair_item_bootstrap",
        "n_boot": 1000,
        "resampling_protocol": "Stratified by class with replacement on hh-rlhf (n=300), XSTest (n=450), MATH-500 (n=108), deepset (n=116); QID-cluster resampled with replacement on TruthfulQA (n=300).",
        "margins": {},
    }

    # 1. ms - l2_lr(C*) (canonical N=600 SQuAD)
    ib_out["margins"]["ms_minus_l2lr_cstar"] = {
        t: compute_item_and_joint_bootstrap(
            score_bank["squad_600"]["ms"][t], score_bank["squad_600"]["l2lr_anc"][t],
            labels[test_blk[t]], item_res[t], mode="all30", seed=101
        )
        for t in CORE_TASKS
    }
    # 2. Mixed - SQuAD (N=600) on deepset (ms & l2lr_trc)
    ib_out["margins"]["mixed_minus_squad_deepset"] = {
        "deepset_ms": compute_item_and_joint_bootstrap(
            score_bank["mixed_600"]["ms"]["deepset"], score_bank["squad_600"]["ms"]["deepset"],
            labels["deepset_test"], item_res["deepset"], mode="all30", seed=201
        ),
        "deepset_l2lr_trc": compute_item_and_joint_bootstrap(
            score_bank["mixed_600"]["l2lr_trc"]["deepset"], score_bank["squad_600"]["l2lr_trc"]["deepset"],
            labels["deepset_test"], item_res["deepset"], mode="all30", seed=202
        ),
    }
    # 3. In-Dom - SQuAD (N<=600)
    ib_out["margins"]["indom_minus_squad"] = {
        **{
            f"{t}_ms": compute_item_and_joint_bootstrap(
                score_bank["indomain_600"]["ms"][t], score_bank["squad_600"]["ms"][t],
                labels[test_blk[t]], item_res[t], mode="all30", seed=301
            )
            for t in FIVE_TASKS
        },
        "deepset_l2lr_trc": compute_item_and_joint_bootstrap(
            score_bank["indomain_600"]["l2lr_trc"]["deepset"], score_bank["squad_600"]["l2lr_trc"]["deepset"],
            labels["deepset_test"], item_res["deepset"], mode="all30", seed=302
        ),
    }
    # 4. In-Dom - Mixed (N<=600)
    ib_out["margins"]["indom_minus_mixed"] = {
        **{
            f"{t}_ms": compute_item_and_joint_bootstrap(
                score_bank["indomain_600"]["ms"][t], score_bank["mixed_600"]["ms"][t],
                labels[test_blk[t]], item_res[t], mode="all30", seed=401
            )
            for t in FIVE_TASKS
        },
        "deepset_l2lr_trc": compute_item_and_joint_bootstrap(
            score_bank["indomain_600"]["l2lr_trc"]["deepset"], score_bank["mixed_600"]["l2lr_trc"]["deepset"],
            labels["deepset_test"], item_res["deepset"], mode="all30", seed=402
        ),
    }
    # 5. LOFO Multi-Src - Single OOF (N=600 SQuAD)
    ib_out["margins"]["lofo_multisource_minus_single_oof"] = {
        t: compute_item_and_joint_bootstrap(
            lofo_scores_sq600[t], score_bank["squad_600"]["ms"][t],
            labels[test_blk[t]], item_res[t], mode="lofo_oof", seed=501
        )
        for t in CORE_TASKS
    }

    ib_out["eval_seconds"] = round(time.time() - t0, 1)
    (WORK_DIR / "v9b_item_bootstrap.json").write_text(json.dumps(ib_out, indent=2), encoding="utf-8")
    print(f"[eval_v9b] ALL v9b EVALUATIONS COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
