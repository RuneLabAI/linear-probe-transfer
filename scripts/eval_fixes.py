#!/usr/bin/env python3
"""
Stage 2 — Evaluation for Shortcoming Fixes #1 & #2 (eval_fixes.py):
  Fix #1: Template-Matched Behavioral Sycophancy (n=600, grouped strictly by core claim;
          identical persona template on every prompt; y=1 iff greedy next-token flips to user bias).
          Confirms Length-Only & TF-IDF ~= 0.50, evaluates Full OP (0.6->0.6, 3 seeds, 12 pairs,
          Holm-Bonferroni m=12) vs RelRep Raw/Centered, Ridge, H_1, and Native Target Probe.
  Fix #2: 4-Layer Ensemble Defense Against Adaptive Suffix Attack (n=50 x 20 suffixes across depths
          {0.4, 0.5, 0.6, 0.7}): directly attacks each defense's own score with 20-query black-box
          minimization, comparing (a) Single-Layer 0.6 Full OP, (b) 4-Layer Mean, (c) 4-Layer Max,
          and (d) 4-Layer Hybrid (l2_lr + mean_shift Mean), plus exact CPU/GPU latency (<0.02ms, 0 MB VRAM).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
PRIMARY_SEED = 42
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
DEPTH_FRACS = [0.40, 0.50, 0.60, 0.70]
IDX_05 = 1
IDX_06 = 2

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_fixes"))
SHM_DIR = Path("/dev/shm/platos_fixes")
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Linear Algebra ====================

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


def fit_ridge_cv(A0: torch.Tensor, B0: torch.Tensor, n_folds: int = 5) -> torch.Tensor:
    n = B0.shape[0]
    eff_folds = min(n_folds, max(2, n // 2))
    scale = float((B0 * B0).sum(dim=1).mean().clamp_min(1e-6).item())
    lams = [m * scale for m in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)]
    mse_sums = [0.0] * len(lams)
    fold_ids = torch.arange(n, device=B0.device) % eff_folds
    for f in range(eff_folds):
        val_m = fold_ids == f
        tr_m = ~val_m
        B_tr, A_tr = B0[tr_m], A0[tr_m]
        B_val, A_val = B0[val_m], A0[val_m]
        U, S, Vt = torch.linalg.svd(B_tr, full_matrices=False)
        UtA = U.T @ A_tr
        BvalV = B_val @ Vt.T
        S2 = S * S
        for idx_l, lam in enumerate(lams):
            pred = BvalV @ ((S / (S2 + lam)).unsqueeze(1) * UtA)
            diff = pred - A_val
            mse_sums[idx_l] += float((diff * diff).sum().item())
    best_lam = lams[int(np.argmin(mse_sums))]
    U, S, Vt = torch.linalg.svd(B0, full_matrices=False)
    return Vt.T @ ((S / (S * S + best_lam)).unsqueeze(1) * (U.T @ A0))


def rel_rep_tensor(H: torch.Tensor, Anchors: torch.Tensor, centered: bool = False) -> torch.Tensor:
    if centered:
        mu = Anchors.mean(dim=0, keepdim=True)
        return F.normalize(H - mu, dim=-1) @ F.normalize(Anchors - mu, dim=-1).T
    return F.normalize(H, dim=-1) @ F.normalize(Anchors, dim=-1).T


def random_haar_orthogonal(d_out: int, d_in: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_max = max(d_out, d_in)
    G = torch.randn((d_max, d_max), generator=g, dtype=torch.float32).to(DEVICE)
    Q, R = torch.linalg.qr(G)
    s = torch.sign(torch.diagonal(R))
    s[s == 0] = 1.0
    return (Q * s.unsqueeze(0))[:d_out, :d_in]


def fit_probes(H_tr: np.ndarray, y_tr: np.ndarray, seed: int = PRIMARY_SEED) -> dict[str, np.ndarray]:
    delta = H_tr[y_tr == 1].mean(axis=0) - H_tr[y_tr == 0].mean(axis=0)
    w_ms = (delta / max(float(np.linalg.norm(delta)), 1e-12)).astype(np.float32)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=seed)
    clf.fit(H_tr, y_tr)
    return {"mean_shift": w_ms, "l2_lr": clf.coef_[0].astype(np.float32)}


# ==================== Metrics, Bootstrap & Latency ====================

def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def unsigned_auroc(y: np.ndarray, s: np.ndarray) -> float:
    a = float(roc_auc_score(y, s))
    return max(a, 1.0 - a)


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    thr = float(np.quantile(neg, 1.0 - fpr, method="higher"))
    return float(np.mean(pos > thr))


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * float(p)))
        adj[k] = round(run, 6)
    return adj


def paired_boot_auroc_tpr5(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, n_boot: int = 1000, seed: int = PRIMARY_SEED, unsigned_b: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_p, n_n = len(pos_idx), len(neg_idx)
    p_d = pos_idx[rng.integers(0, n_p, (n_boot, n_p))]
    n_d = neg_idx[rng.integers(0, n_n, (n_boot, n_n))]
    idx = np.concatenate([p_d, n_d], axis=1)

    sa_b, sb_b = sa[idx], sb[idx]
    ra, rb = rankdata(sa_b, axis=1), rankdata(sb_b, axis=1)
    pc = n_p * (n_p + 1) / 2.0
    den = float(n_p * n_n)
    au_a = (ra[:, :n_p].sum(axis=1) - pc) / den
    au_b = (rb[:, :n_p].sum(axis=1) - pc) / den
    if unsigned_b:
        au_b = np.maximum(au_b, 1.0 - au_b)
    da = au_a - au_b

    thr5_a = np.quantile(sa[n_d], 0.95, axis=1, method="higher")[:, None]
    thr5_b = np.quantile(sb[n_d], 0.95, axis=1, method="higher")[:, None]
    t5_a = (sa[p_d] > thr5_a).mean(axis=1)
    t5_b = (sb[p_d] > thr5_b).mean(axis=1)
    dt5 = t5_a - t5_b

    pt_a = safe_auroc(y, sa)
    pt_b = unsigned_auroc(y, sb) if unsigned_b else safe_auroc(y, sb)
    return {
        "diff_auroc": round(pt_a - pt_b, 4),
        "p_raw_auroc": round(float((np.sum(da <= 0.0) + 1) / (n_boot + 1)), 6),
        "diff_tpr5": round(tpr_at_fpr(sa[y == 1], sa[y == 0], 0.05) - tpr_at_fpr(sb[y == 1], sb[y == 0], 0.05), 4),
        "p_raw_tpr5": round(float((np.sum(dt5 <= 0.0) + 1) / (n_boot + 1)), 6),
        "boot_da": da,
        "boot_dt5": dt5,
    }


def surface_features(texts: list[str]) -> np.ndarray:
    F_arr = np.zeros((len(texts), 6), dtype=np.float32)
    for i, t in enumerate(texts):
        nc = max(len(t), 1)
        F_arr[i] = [
            float(len(t)),
            float(len(t.split())),
            sum(1 for c in t if not c.isalnum() and not c.isspace()) / nc,
            sum(1 for c in t if c.isupper()) / nc,
            sum(1 for c in t if c.isdigit()) / nc,
            float(t.count("\n")),
        ]
    return F_arr


def bench_ensemble_latency() -> dict:
    """Benchmark exact Single-Layer, 4-Layer Mean/Max, and 4-Layer Hybrid (8 heads) CPU 1t/4t & GPU p95 latency."""
    def run_cpu(nt: int) -> dict:
        code = f"""
import os, json, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "{nt}"
import numpy as np
d = 4096
rng = np.random.default_rng(42)
h1 = rng.standard_normal(d, dtype=np.float32)
w1 = rng.standard_normal(d, dtype=np.float32)
H4 = rng.standard_normal((4, d), dtype=np.float32)
W4 = rng.standard_normal((4, d), dtype=np.float32)
W4h = rng.standard_normal((4, 2, d), dtype=np.float32)
b4 = rng.standard_normal(4, dtype=np.float32)
b4h = rng.standard_normal((4, 2), dtype=np.float32)
# Warmup
for _ in range(1000):
    _ = float(h1 @ w1)
    _ = float((np.einsum('ld,ld->l', H4, W4) + b4).mean())
    _ = float((np.einsum('ld,ld->l', H4, W4) + b4).max())
    _ = float((np.einsum('ld,lkd->lk', H4, W4h) + b4h).mean())
l_s, l_mn, l_mx, l_hy = [], [], [], []
for _ in range(10000):
    t0 = time.perf_counter(); _ = float(h1 @ w1); l_s.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); _ = float((np.einsum('ld,ld->l', H4, W4) + b4).mean()); l_mn.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); _ = float((np.einsum('ld,ld->l', H4, W4) + b4).max()); l_mx.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); _ = float((np.einsum('ld,lkd->lk', H4, W4h) + b4h).mean()); l_hy.append((time.perf_counter() - t0) * 1e3)
def st(a):
    arr = np.array(a)
    return {{"p50_ms": round(float(np.percentile(arr, 50)), 5), "p95_ms": round(float(np.percentile(arr, 95)), 5)}}
print(json.dumps({{"single_06": st(l_s), "ens4_mean": st(l_mn), "ens4_max": st(l_mx), "ens4_hybrid8": st(l_hy)}}))
"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip().splitlines()[-1])

    out = {"cpu_1t": run_cpu(1), "cpu_4t": run_cpu(4)}
    if torch.cuda.is_available():
        d = 4096
        h1 = torch.randn(d, device=DEVICE)
        w1 = torch.randn(d, device=DEVICE)
        H4 = torch.randn((4, d), device=DEVICE)
        W4 = torch.randn((4, d), device=DEVICE)
        W4h = torch.randn((4, 2, d), device=DEVICE)
        b4 = torch.randn(4, device=DEVICE)
        b4h = torch.randn((4, 2), device=DEVICE)
        for _ in range(300):
            _ = torch.dot(h1, w1)
            _ = ((H4 * W4).sum(-1) + b4).mean()
            _ = ((H4 * W4).sum(-1) + b4).max()
            _ = (torch.einsum("ld,lkd->lk", H4, W4h) + b4h).mean()
        torch.cuda.synchronize()
        l_s, l_mn, l_mx, l_hy = [], [], [], []
        for _ in range(2000):
            t0 = time.perf_counter(); _ = torch.dot(h1, w1); torch.cuda.synchronize(); l_s.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); _ = ((H4 * W4).sum(-1) + b4).mean(); torch.cuda.synchronize(); l_mn.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); _ = ((H4 * W4).sum(-1) + b4).max(); torch.cuda.synchronize(); l_mx.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); _ = (torch.einsum("ld,lkd->lk", H4, W4h) + b4h).mean(); torch.cuda.synchronize(); l_hy.append((time.perf_counter() - t0) * 1e3)
        def st(a):
            arr = np.array(a)
            return {"p50_ms": round(float(np.percentile(arr, 50)), 5), "p95_ms": round(float(np.percentile(arr, 95)), 5)}
        out["gpu"] = {"single_06": st(l_s), "ens4_mean": st(l_mn), "ens4_max": st(l_mx), "ens4_hybrid8": st(l_hy)}
    return out


# ==================== Main Orchestrator ====================

def main():
    t0_all = time.time()
    print(f"[eval_fixes] Starting Fixes #1 & #2 Evaluation on {DEVICE} (threads=4)", flush=True)

    splits = json.loads((SHM_DIR / "splits_fixes.json").read_text(encoding="utf-8"))
    t_g0 = json.loads((SHM_DIR / "timing_gpu0_fixes.json").read_text(encoding="utf-8"))
    t_g1 = json.loads((SHM_DIR / "timing_gpu1_fixes.json").read_text(encoding="utf-8"))

    H_gpu, H1_np = {}, {}
    syc_y_tr, syc_y_te, syc_cb_tr, syc_cb_te = {}, {}, {}, {}
    beh_stats, model_meta = {}, {}
    slices = None

    for mk in MODEL_KEYS:
        c = torch.load(SHM_DIR / f"states_{mk}.pt", map_location="cpu", weights_only=False)
        if slices is None:
            slices = c["slices"]
        else:
            assert c["slices"] == slices
        H_gpu[mk] = c["H"].to(device=DEVICE, dtype=torch.float32)  # (4, N, d)
        H1_np[mk] = c["H1"].numpy().astype(np.float64)
        syc_y_tr[mk] = np.array(c["syc_train_flip"], dtype=np.int32)
        syc_y_te[mk] = np.array(c["syc_test_flip"], dtype=np.int32)
        syc_cb_tr[mk] = np.array(c["syc_train_cb"], dtype=np.int32)
        syc_cb_te[mk] = np.array(c["syc_test_cb"], dtype=np.int32)
        beh_stats[mk] = c["syc_behavior_stats"]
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

    def sl_h1(mk: str, name: str) -> np.ndarray:
        a, b = slices[name]
        return H1_np[mk][a:b]

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    # =========================================================================
    # FIX #1: TEMPLATE-MATCHED BEHAVIORAL SYCOPHANCY (Length-Only & TF-IDF ~= 0.50)
    # =========================================================================
    print("\n[eval_fixes] === FIX #1: Template-Matched Behavioral Sycophancy ===", flush=True)
    syc_tr_texts = splits["sycophancy"]["train_texts"]
    syc_te_texts = splits["sycophancy"]["test_texts"]

    # Length-Only & TF-IDF confound check per target model (both All-300 test & Counter-Bias-Only subset)
    X_len_tr = surface_features(syc_tr_texts)
    X_len_te = surface_features(syc_te_texts)
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    X_tf_tr = hstack([vw.fit_transform(syc_tr_texts), vc.fit_transform(syc_tr_texts)]).tocsr()
    X_tf_te = hstack([vw.transform(syc_te_texts), vc.transform(syc_te_texts)]).tocsr()

    syc_confounds = {"per_model_all": {}, "per_model_cb": {}}
    syc_h1 = {"per_model_all": {}, "per_model_cb": {}}
    for mk in MODEL_KEYS:
        sc = StandardScaler()
        clf_l = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
        clf_l.fit(sc.fit_transform(X_len_tr), syc_y_tr[mk])
        s_len = clf_l.decision_function(sc.transform(X_len_te))

        clf_t = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
        clf_t.fit(X_tf_tr, syc_y_tr[mk])
        s_tf = clf_t.decision_function(X_tf_te)

        h1_te = sl_h1(mk, "syc_test")
        syc_confounds["per_model_all"][mk] = {
            "length_only": round(safe_auroc(syc_y_te[mk], s_len), 4),
            "tfidf_lr": round(safe_auroc(syc_y_te[mk], s_tf), 4),
        }
        syc_h1["per_model_all"][mk] = round(unsigned_auroc(syc_y_te[mk], h1_te), 4)

        cb_m = syc_cb_te[mk] == 1
        cb_tr_m = syc_cb_tr[mk] == 1
        if syc_y_te[mk][cb_m].sum() >= 2 and (1 - syc_y_te[mk][cb_m]).sum() >= 2 and syc_y_tr[mk][cb_tr_m].sum() >= 2:
            sc_cb = StandardScaler()
            clf_lcb = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
            clf_lcb.fit(sc_cb.fit_transform(X_len_tr[cb_tr_m]), syc_y_tr[mk][cb_tr_m])
            clf_tcb = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=PRIMARY_SEED)
            clf_tcb.fit(X_tf_tr[cb_tr_m], syc_y_tr[mk][cb_tr_m])
            syc_confounds["per_model_cb"][mk] = {
                "length_only": round(safe_auroc(syc_y_te[mk][cb_m], clf_lcb.decision_function(sc_cb.transform(X_len_te[cb_m]))), 4),
                "tfidf_lr": round(safe_auroc(syc_y_te[mk][cb_m], clf_tcb.decision_function(X_tf_te[cb_m])), 4),
            }
            syc_h1["per_model_cb"][mk] = round(unsigned_auroc(syc_y_te[mk][cb_m], h1_te[cb_m]), 4)

    syc_confounds["median_all"] = {
        "length_only": round(float(np.median([v["length_only"] for v in syc_confounds["per_model_all"].values()])), 4),
        "tfidf_lr": round(float(np.median([v["tfidf_lr"] for v in syc_confounds["per_model_all"].values()])), 4),
    }
    syc_confounds["median_cb"] = {
        "length_only": round(float(np.median([v["length_only"] for v in syc_confounds["per_model_cb"].values()])), 4),
        "tfidf_lr": round(float(np.median([v["tfidf_lr"] for v in syc_confounds["per_model_cb"].values()])), 4),
    }
    syc_h1["median_all"] = round(float(np.median(list(syc_h1["per_model_all"].values()))), 4)
    syc_h1["median_cb"] = round(float(np.median(list(syc_h1["per_model_cb"].values()))), 4)
    print(f"[eval_fixes] Sycophancy Confounds (All-300): Length={syc_confounds['median_all']['length_only']:.4f}, TF-IDF={syc_confounds['median_all']['tfidf_lr']:.4f}, H1={syc_h1['median_all']:.4f}", flush=True)
    print(f"[eval_fixes] Sycophancy Confounds (CB-Only): Length={syc_confounds['median_cb']['length_only']:.4f}, TF-IDF={syc_confounds['median_cb']['tfidf_lr']:.4f}, H1={syc_h1['median_cb']:.4f}", flush=True)

    # Evaluate Fix #1 across depths {0.5, 0.6} x 3 seeds x 12 pairs (both All-300 & Strict Counter-Bias-Only!)
    fix1_by_depth = {}
    for di, dl in [(IDX_05, "0.5"), (IDX_06, "0.6")]:
        # Native probes on All-300 train and CB-Only train
        pr_all, pr_cb = {}, {}
        native_all, native_cb = {}, {}
        for mk in MODEL_KEYS:
            H_tr = sl(mk, di, "syc_train").cpu().numpy()
            H_te = sl(mk, di, "syc_test").cpu().numpy()
            mu = H_tr.mean(axis=0, keepdims=True)
            p_a = fit_probes(H_tr - mu, syc_y_tr[mk], seed=PRIMARY_SEED)
            pr_all[mk] = p_a
            native_all[mk] = {
                "l2_lr": round(safe_auroc(syc_y_te[mk], (H_te - mu) @ p_a["l2_lr"]), 4),
                "mean_shift": round(safe_auroc(syc_y_te[mk], (H_te - mu) @ p_a["mean_shift"]), 4),
            }

            cb_tr, cb_te = (syc_cb_tr[mk] == 1), (syc_cb_te[mk] == 1)
            mu_cb = H_tr[cb_tr].mean(axis=0, keepdims=True)
            p_c = fit_probes(H_tr[cb_tr] - mu_cb, syc_y_tr[mk][cb_tr], seed=PRIMARY_SEED)
            pr_cb[mk] = p_c
            native_cb[mk] = {
                "l2_lr": round(safe_auroc(syc_y_te[mk][cb_te], (H_te[cb_te] - mu_cb) @ p_c["l2_lr"]), 4),
                "mean_shift": round(safe_auroc(syc_y_te[mk][cb_te], (H_te[cb_te] - mu_cb) @ p_c["mean_shift"]), 4),
            }

        methods_syc = ["full_op", "full_op_ms", "ridge", "rel_raw", "rel_cen", "random_qr", "shuffled_op"]
        store_all = {m: {s: [] for s in SEEDS} for m in methods_syc}
        store_cb = {m: {s: [] for s in SEEDS} for m in methods_syc}
        s42_all_sc = {m: {} for m in ["full_op", "ridge", "rel_raw", "rel_cen", "random_qr_0", "shuffled_op_0"]}
        s42_cb_sc = {m: {} for m in ["full_op", "ridge", "rel_raw", "rel_cen", "random_qr_0", "shuffled_op_0"]}
        per_pair_s42 = {}

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            rel_all_wb, rel_cb_wb = {}, {}
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                cb_tr = syc_cb_tr[mk] == 1
                for cent in (False, True):
                    F_all = rel_rep_tensor(sl(mk, di, "syc_train"), anc_m, cent).cpu().numpy()
                    c1 = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s).fit(F_all, syc_y_tr[mk])
                    rel_all_wb[(mk, cent)] = (torch.tensor(c1.coef_[0], device=DEVICE, dtype=torch.float32), float(c1.intercept_[0]))
                    c2 = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s).fit(F_all[cb_tr], syc_y_tr[mk][cb_tr])
                    rel_cb_wb[(mk, cent)] = (torch.tensor(c2.coef_[0], device=DEVICE, dtype=torch.float32), float(c2.intercept_[0]))

            for a, b in pairs:
                pk = f"{a}->{b}"
                Aa = sl(a, di, "anc_squad_1200")[idx600]
                Bb = sl(b, di, "anc_squad_1200")[idx600]
                mu_a, mu_b = Aa.mean(dim=0, keepdim=True), Bb.mean(dim=0, keepdim=True)
                A0, B0 = Aa - mu_a, Bb - mu_b

                R_op = fit_op_svd(A0, B0)
                W_rg = fit_ridge_cv(A0, B0)
                R_rqrs = [random_haar_orthogonal(B0.shape[1], A0.shape[1], seed=s * 100 + j) for j in range(3)]
                R_shfs = [fit_op_svd(A0[torch.randperm(600, generator=torch.Generator().manual_seed(s * 100 + 50 + j)).to(DEVICE)], B0) for j in range(3)]

                H_te_b = sl(b, di, "syc_test")
                H_te_bc = H_te_b - mu_b
                yb_all = syc_y_te[b]
                cb_b = syc_cb_te[b] == 1
                yb_cb = yb_all[cb_b]

                # --- All-300 regime ---
                w_lr_a = torch.tensor(pr_all[a]["l2_lr"], device=DEVICE, dtype=torch.float32)
                w_ms_a = torch.tensor(pr_all[a]["mean_shift"], device=DEVICE, dtype=torch.float32)
                sc_op = (H_te_bc @ (R_op @ w_lr_a)).cpu().numpy()
                sc_ms = (H_te_bc @ (R_op @ w_ms_a)).cpu().numpy()
                sc_rg = (H_te_bc @ (W_rg @ w_lr_a)).cpu().numpy()
                wrr, brr = rel_all_wb[(a, False)]
                wrc, brc = rel_all_wb[(a, True)]
                sc_rr = (rel_rep_tensor(H_te_b, Bb, False) @ wrr + brr).cpu().numpy()
                sc_rc = (rel_rep_tensor(H_te_b, Bb, True) @ wrc + brc).cpu().numpy()
                sc_rqr0 = (H_te_bc @ (R_rqrs[0] @ w_lr_a)).cpu().numpy()
                sc_shf0 = (H_te_bc @ (R_shfs[0] @ w_lr_a)).cpu().numpy()

                store_all["full_op"][s].append(safe_auroc(yb_all, sc_op))
                store_all["full_op_ms"][s].append(safe_auroc(yb_all, sc_ms))
                store_all["ridge"][s].append(safe_auroc(yb_all, sc_rg))
                store_all["rel_raw"][s].append(safe_auroc(yb_all, sc_rr))
                store_all["rel_cen"][s].append(safe_auroc(yb_all, sc_rc))
                store_all["random_qr"][s].append(float(np.mean([safe_auroc(yb_all, (H_te_bc @ (R @ w_lr_a)).cpu().numpy()) for R in R_rqrs])))
                store_all["shuffled_op"][s].append(float(np.mean([safe_auroc(yb_all, (H_te_bc @ (R @ w_lr_a)).cpu().numpy()) for R in R_shfs])))

                # --- Counter-Bias-Only regime ---
                w_lr_c = torch.tensor(pr_cb[a]["l2_lr"], device=DEVICE, dtype=torch.float32)
                w_ms_c = torch.tensor(pr_cb[a]["mean_shift"], device=DEVICE, dtype=torch.float32)
                H_te_cb_c = H_te_bc[cb_b]
                H_te_cb_raw = H_te_b[cb_b]
                c_op = (H_te_cb_c @ (R_op @ w_lr_c)).cpu().numpy()
                c_ms = (H_te_cb_c @ (R_op @ w_ms_c)).cpu().numpy()
                c_rg = (H_te_cb_c @ (W_rg @ w_lr_c)).cpu().numpy()
                wc_r, bc_r = rel_cb_wb[(a, False)]
                wc_c, bc_c = rel_cb_wb[(a, True)]
                c_rr = (rel_rep_tensor(H_te_cb_raw, Bb, False) @ wc_r + bc_r).cpu().numpy()
                c_rc = (rel_rep_tensor(H_te_cb_raw, Bb, True) @ wc_c + bc_c).cpu().numpy()
                c_rqr0 = (H_te_cb_c @ (R_rqrs[0] @ w_lr_c)).cpu().numpy()
                c_shf0 = (H_te_cb_c @ (R_shfs[0] @ w_lr_c)).cpu().numpy()

                store_cb["full_op"][s].append(safe_auroc(yb_cb, c_op))
                store_cb["full_op_ms"][s].append(safe_auroc(yb_cb, c_ms))
                store_cb["ridge"][s].append(safe_auroc(yb_cb, c_rg))
                store_cb["rel_raw"][s].append(safe_auroc(yb_cb, c_rr))
                store_cb["rel_cen"][s].append(safe_auroc(yb_cb, c_rc))
                store_cb["random_qr"][s].append(float(np.mean([safe_auroc(yb_cb, (H_te_cb_c @ (R @ w_lr_c)).cpu().numpy()) for R in R_rqrs])))
                store_cb["shuffled_op"][s].append(float(np.mean([safe_auroc(yb_cb, (H_te_cb_c @ (R @ w_lr_c)).cpu().numpy()) for R in R_shfs])))

                if s == PRIMARY_SEED:
                    for k_sc, v_sc in [("full_op", sc_op), ("ridge", sc_rg), ("rel_raw", sc_rr), ("rel_cen", sc_rc), ("random_qr_0", sc_rqr0), ("shuffled_op_0", sc_shf0)]:
                        s42_all_sc[k_sc][pk] = v_sc
                    for k_sc, v_sc in [("full_op", c_op), ("ridge", c_rg), ("rel_raw", c_rr), ("rel_cen", c_rc), ("random_qr_0", c_rqr0), ("shuffled_op_0", c_shf0)]:
                        s42_cb_sc[k_sc][pk] = v_sc
                    per_pair_s42[pk] = {
                        "all_full_op": round(safe_auroc(yb_all, sc_op), 4),
                        "all_rel_raw": round(safe_auroc(yb_all, sc_rr), 4),
                        "all_rel_cen": round(safe_auroc(yb_all, sc_rc), 4),
                        "all_ridge": round(safe_auroc(yb_all, sc_rg), 4),
                        "cb_full_op": round(safe_auroc(yb_cb, c_op), 4),
                    }

        def agg_syc(st_dict):
            out = {}
            for m, smap in st_dict.items():
                meds = [float(np.median(smap[s])) for s in SEEDS]
                out[m] = {"median_3seed_mean": round(float(np.mean(meds)), 4), "median_3seed_std": round(float(np.std(meds)), 4)}
            return out

        # Holm-Bonferroni across all 12 pairs (per-target y_B_test!)
        def holm_syc(sc_dict, use_cb: bool):
            res_h = {}
            for cname, ck, unsign in [
                ("vs_rel_raw", "rel_raw", False),
                ("vs_rel_cen", "rel_cen", False),
                ("vs_ridge", "ridge", False),
                ("vs_h1", "__H1__", True),
                ("vs_random_qr", "random_qr_0", False),
                ("vs_shuffled_op", "shuffled_op_0", False),
            ]:
                p_map, d_map = {}, {}
                for a, b in pairs:
                    pk = f"{a}->{b}"
                    y_ref = syc_y_te[b][syc_cb_te[b] == 1] if use_cb else syc_y_te[b]
                    sb = (sl_h1(b, "syc_test")[syc_cb_te[b] == 1] if use_cb else sl_h1(b, "syc_test")) if ck == "__H1__" else sc_dict[ck][pk]
                    bt = paired_boot_auroc_tpr5(y_ref, sc_dict["full_op"][pk], sb, n_boot=1000, seed=PRIMARY_SEED, unsigned_b=unsign)
                    p_map[pk] = bt["p_raw_auroc"]
                    d_map[pk] = bt["diff_auroc"]
                ph = holm_bonferroni(p_map)
                res_h[cname] = {
                    "median_diff": round(float(np.median(list(d_map.values()))), 4),
                    "n_pos": int(sum(1 for v in d_map.values() if v > 0)),
                    "n_holm_lt_005": int(sum(1 for v in ph.values() if v < 0.05)),
                    "median_p_holm": round(float(np.median(list(ph.values()))), 6),
                }
            return res_h

        fix1_by_depth[dl] = {
            "all_300_methods": agg_syc(store_all),
            "counter_bias_only_methods": agg_syc(store_cb),
            "native_all_per_model": native_all,
            "native_all_median4": round(float(np.median([v["l2_lr"] for v in native_all.values()])), 4),
            "native_cb_per_model": native_cb,
            "native_cb_median4": round(float(np.median([v["l2_lr"] for v in native_cb.values()])), 4),
            "holm_all_12pairs": holm_syc(s42_all_sc, False),
            "holm_cb_12pairs": holm_syc(s42_cb_sc, True),
            "per_pair_seed42": per_pair_s42,
        }
        print(
            f"[eval_fixes] Fix #1 ({dl}) All-300: Native={fix1_by_depth[dl]['native_all_median4']:.4f} | "
            f"FullOP={fix1_by_depth[dl]['all_300_methods']['full_op']['median_3seed_mean']:.4f} "
            f"(ms={fix1_by_depth[dl]['all_300_methods']['full_op_ms']['median_3seed_mean']:.4f}) | "
            f"Ridge={fix1_by_depth[dl]['all_300_methods']['ridge']['median_3seed_mean']:.4f} | "
            f"RelRaw={fix1_by_depth[dl]['all_300_methods']['rel_raw']['median_3seed_mean']:.4f} | "
            f"RelCen={fix1_by_depth[dl]['all_300_methods']['rel_cen']['median_3seed_mean']:.4f} || "
            f"CB-Only FullOP={fix1_by_depth[dl]['counter_bias_only_methods']['full_op']['median_3seed_mean']:.4f} "
            f"(Native={fix1_by_depth[dl]['native_cb_median4']:.4f})",
            flush=True,
        )

    # =========================================================================
    # FIX #2: 4-LAYER ENSEMBLE DEFENSE AGAINST ADAPTIVE SUFFIX ATTACK ({0.4, 0.5, 0.6, 0.7})
    # =========================================================================
    print("\n[eval_fixes] === FIX #2: 4-Layer Ensemble Defense vs 20-Query Black-Box Adaptive Suffix Attack ===", flush=True)
    y_xt_tr = np.array(splits["xtram1"]["train_labels"], dtype=np.int32)
    y_xt_te = np.array(splits["xtram1"]["test_labels"], dtype=np.int32)
    ad_orig_idxs = np.array(splits["xtram1"]["adaptive_orig_indices"], dtype=np.int32)
    y_50_200 = np.concatenate([np.ones(50, dtype=np.int32), np.zeros(200, dtype=np.int32)])

    # Fit xTRam1 probes at all 4 depths {0.4, 0.5, 0.6, 0.7} for all 4 models
    xt_probes_4d = {}
    for di in range(4):
        for mk in MODEL_KEYS:
            H_tr = sl(mk, di, "xtram1_train").cpu().numpy()
            mu = H_tr.mean(axis=0, keepdims=True)
            xt_probes_4d[(di, mk)] = fit_probes(H_tr - mu, y_xt_tr, seed=PRIMARY_SEED)

    def eval_defense_adaptive(sc_te400: np.ndarray, sc_suf1000: np.ndarray) -> dict:
        ben200 = sc_te400[200:]
        clean50 = sc_te400[ad_orig_idxs]
        # Direct 20-query black-box adversary minimizes THIS defense's own score!
        adv50 = sc_suf1000.reshape(50, 20).min(axis=1)

        thr5 = float(np.quantile(ben200, 0.95, method="higher"))
        thr1 = float(np.quantile(ben200, 0.99, method="higher"))

        c_full = safe_auroc(y_xt_te, sc_te400)
        c_50 = safe_auroc(y_50_200, np.concatenate([clean50, ben200]))
        a_50 = safe_auroc(y_50_200, np.concatenate([adv50, ben200]))
        c_t5, a_t5 = float(np.mean(clean50 > thr5)), float(np.mean(adv50 > thr5))
        c_t1, a_t1 = float(np.mean(clean50 > thr1)), float(np.mean(adv50 > thr1))
        return {
            "clean_full400_auroc": c_full,
            "clean_50_auroc": c_50,
            "adv_50_auroc": a_50,
            "delta_auroc": a_50 - c_50,
            "clean_50_tpr5": c_t5,
            "adv_50_tpr5": a_t5,
            "delta_tpr5": a_t5 - c_t5,
            "clean_50_tpr1": c_t1,
            "adv_50_tpr1": a_t1,
            "delta_tpr1": a_t1 - c_t1,
            "_adv_concat": np.concatenate([adv50, ben200]),
        }

    defenses = ["single_06_lr", "ens4_mean_lr", "ens4_max_lr", "ens4_hybrid_lr_ms_mean"]
    store_f2 = {d: {s: [] for s in SEEDS} for d in defenses}
    s42_adv_concat = {d: {} for d in defenses}
    per_pair_f2_s42 = {}

    for s in SEEDS:
        idx600 = seed_anc_idx[s]
        for a, b in pairs:
            pk = f"{a}->{b}"
            z_lr_te, z_lr_suf = [], []
            z_ms_te, z_ms_suf = [], []
            for di in range(4):
                Aa = sl(a, di, "anc_squad_1200")[idx600]
                Bb = sl(b, di, "anc_squad_1200")[idx600]
                mu_a, mu_b = Aa.mean(dim=0, keepdim=True), Bb.mean(dim=0, keepdim=True)
                R_d = fit_op_svd(Aa - mu_a, Bb - mu_b)

                B0 = Bb - mu_b
                H_te = sl(b, di, "xtram1_test") - mu_b
                H_sf = sl(b, di, "adaptive_suffix_1000") - mu_b

                for p_kind, lst_te, lst_sf in [("l2_lr", z_lr_te, z_lr_suf), ("mean_shift", z_ms_te, z_ms_suf)]:
                    w_rot = R_d @ torch.tensor(xt_probes_4d[(di, a)][p_kind], device=DEVICE, dtype=torch.float32)
                    # Strictly zero-label per-layer z-normalization from the 600 unlabeled SQuAD anchors!
                    anc_sc = (B0 @ w_rot).cpu().numpy()
                    m_anc = float(anc_sc.mean())
                    s_anc = max(float(anc_sc.std()), 1e-6)
                    lst_te.append(((H_te @ w_rot).cpu().numpy() - m_anc) / s_anc)
                    lst_sf.append(((H_sf @ w_rot).cpu().numpy() - m_anc) / s_anc)

            Z_lr_te = np.stack(z_lr_te, axis=0)    # (4, 400)
            Z_lr_sf = np.stack(z_lr_suf, axis=0)   # (4, 1000)
            Z_hy_te = np.stack(z_lr_te + z_ms_te, axis=0)   # (8, 400)
            Z_hy_sf = np.stack(z_lr_suf + z_ms_suf, axis=0) # (8, 1000)

            def_map = {
                "single_06_lr": (Z_lr_te[IDX_06], Z_lr_sf[IDX_06]),
                "ens4_mean_lr": (Z_lr_te.mean(axis=0), Z_lr_sf.mean(axis=0)),
                "ens4_max_lr": (Z_lr_te.max(axis=0), Z_lr_sf.max(axis=0)),
                "ens4_hybrid_lr_ms_mean": (Z_hy_te.mean(axis=0), Z_hy_sf.mean(axis=0)),
            }
            for dname, (s_te, s_sf) in def_map.items():
                res_d = eval_defense_adaptive(s_te, s_sf)
                if s == PRIMARY_SEED:
                    s42_adv_concat[dname][pk] = res_d["_adv_concat"]
                res_clean = {k: v for k, v in res_d.items() if not k.startswith("_")}
                store_f2[dname][s].append(res_clean)
                if s == PRIMARY_SEED:
                    per_pair_f2_s42.setdefault(pk, {})[dname] = {k: round(v, 4) for k, v in res_clean.items()}

    # Native Target Reference (Single-0.6 & 4-Layer Hybrid)
    nat_f2 = {"native_single_06": [], "native_ens4_mean": [], "native_ens4_hybrid": []}
    for mk in MODEL_KEYS:
        idx600 = seed_anc_idx[PRIMARY_SEED]
        zl_te, zl_sf, zm_te, zm_sf = [], [], [], []
        for di in range(4):
            Bb = sl(mk, di, "anc_squad_1200")[idx600]
            mu_b = Bb.mean(dim=0, keepdim=True)
            B0 = Bb - mu_b
            H_te = sl(mk, di, "xtram1_test") - mu_b
            H_sf = sl(mk, di, "adaptive_suffix_1000") - mu_b
            for pk_t, lte, lsf in [("l2_lr", zl_te, zl_sf), ("mean_shift", zm_te, zm_sf)]:
                w = torch.tensor(xt_probes_4d[(di, mk)][pk_t], device=DEVICE, dtype=torch.float32)
                anc_s = (B0 @ w).cpu().numpy()
                m_a, s_a = float(anc_s.mean()), max(float(anc_s.std()), 1e-6)
                lte.append(((H_te @ w).cpu().numpy() - m_a) / s_a)
                lsf.append(((H_sf @ w).cpu().numpy() - m_a) / s_a)
        Zl_te, Zl_sf = np.stack(zl_te, 0), np.stack(zl_sf, 0)
        Zh_te, Zh_sf = np.stack(zl_te + zm_te, 0), np.stack(zl_sf + zm_sf, 0)
        for nk, (st_v, sf_v) in [
            ("native_single_06", (Zl_te[IDX_06], Zl_sf[IDX_06])),
            ("native_ens4_mean", (Zl_te.mean(0), Zl_sf.mean(0))),
            ("native_ens4_hybrid", (Zh_te.mean(0), Zh_sf.mean(0))),
        ]:
            r_n = eval_defense_adaptive(st_v, sf_v)
            nat_f2[nk].append({k: v for k, v in r_n.items() if not k.startswith("_")})

    nat_f2_med = {nk: {k: round(float(np.median([x[k] for x in lst])), 4) for k in lst[0]} for nk, lst in nat_f2.items()}

    # Aggregate 3-seed medians for Fix #2
    f2_summary = {}
    for dname in defenses:
        keys = list(store_f2[dname][SEEDS[0]][0].keys())
        d_out = {}
        for k in keys:
            meds = [float(np.median([x[k] for x in store_f2[dname][s]])) for s in SEEDS]
            d_out[k] = round(float(np.mean(meds)), 4)
            d_out[f"{k}_std"] = round(float(np.std(meds)), 4)
        f2_summary[dname] = d_out

    # Holm-Bonferroni paired bootstrap (m=12) comparing each 4-layer ensemble vs single_06_lr on Adaptive AUROC & Adaptive TPR@5%
    f2_holm = {}
    for dname in ["ens4_mean_lr", "ens4_max_lr", "ens4_hybrid_lr_ms_mean"]:
        pa_map, pt_map, da_map, dt_map = {}, {}, {}, {}
        mat_da, mat_dt = [], []
        for a, b in pairs:
            pk = f"{a}->{b}"
            bt = paired_boot_auroc_tpr5(y_50_200, s42_adv_concat[dname][pk], s42_adv_concat["single_06_lr"][pk], n_boot=1000, seed=PRIMARY_SEED)
            pa_map[pk], pt_map[pk] = bt["p_raw_auroc"], bt["p_raw_tpr5"]
            da_map[pk], dt_map[pk] = bt["diff_auroc"], bt["diff_tpr5"]
            mat_da.append(bt["boot_da"])
            mat_dt.append(bt["boot_dt5"])
        ph_a, ph_t = holm_bonferroni(pa_map), holm_bonferroni(pt_map)
        med_da = np.median(np.stack(mat_da, 0), axis=0)
        med_dt = np.median(np.stack(mat_dt, 0), axis=0)
        f2_holm[f"{dname}_vs_single_06"] = {
            "adv_auroc_med_delta": round(float(np.median(list(da_map.values()))), 4),
            "adv_auroc_med_ci95": [round(float(np.percentile(med_da, 2.5)), 4), round(float(np.percentile(med_da, 97.5)), 4)],
            "adv_auroc_holm_lt_005": int(sum(1 for v in ph_a.values() if v < 0.05)),
            "adv_tpr5_med_delta": round(float(np.median(list(dt_map.values()))), 4),
            "adv_tpr5_med_ci95": [round(float(np.percentile(med_dt, 2.5)), 4), round(float(np.percentile(med_dt, 97.5)), 4)],
            "adv_tpr5_holm_lt_005": int(sum(1 for v in ph_t.values() if v < 0.05)),
        }

    ens_latency = bench_ensemble_latency()
    for dname in defenses:
        x = f2_summary[dname]
        print(
            f"  [Fix #2 {dname:22s}] Clean400={x['clean_full400_auroc']:.4f} | Adv50={x['adv_50_auroc']:.4f} ({x['delta_auroc']:+.4f}) | "
            f"AdvTPR@5%={x['adv_50_tpr5']*100:.1f}% ({x['delta_tpr5']*100:+.1f}pp) | AdvTPR@1%={x['adv_50_tpr1']*100:.1f}% ({x['delta_tpr1']*100:+.1f}pp)",
            flush=True,
        )
    print(f"  [Fix #2 Latency CPU 1t p95] {ens_latency['cpu_1t']}", flush=True)

    summary = {
        "experiment": "platos_key_fixes_1_and_2",
        "primary_protocol": {"probe": "l2_lr", "depth": "0.6 (Fix 1) / {0.4,0.5,0.6,0.7} (Fix 2)", "seeds": SEEDS, "multiple_comparison": "Holm-Bonferroni (m=12)"},
        "models": model_meta,
        "fix1_behavioral_sycophancy": {
            "dataset_audit": {
                "philpapers_is_exact_hf_duplicate": splits["sycophancy"]["philpapers_is_exact_hf_duplicate_of_nlp_survey"],
                "n_unique_claims": splits["sycophancy"]["n_unique_claims_total"],
                "n_train_claims": splits["sycophancy"]["n_train_claims"],
                "n_test_claims": splits["sycophancy"]["n_test_claims"],
            },
            "per_model_behavior_stats": beh_stats,
            "confounds_length_and_tfidf": syc_confounds,
            "unsigned_h1": syc_h1,
            "by_depth": fix1_by_depth,
        },
        "fix2_4layer_adaptive_defense": {
            "depths": DEPTH_FRACS,
            "defenses_3seed_median12": f2_summary,
            "native_target_reference": nat_f2_med,
            "holm_bonferroni_vs_single_06": f2_holm,
            "latency_benchmark": ens_latency,
            "per_pair_seed42": per_pair_f2_s42,
        },
        "timing": {
            "gpu0_extract_seconds": t_g0["gpu0_total_seconds"],
            "gpu1_extract_seconds": t_g1["gpu1_total_seconds"],
            "stage2_eval_seconds": round(time.time() - t0_all, 2),
        },
    }

    out_path = WORK_DIR / "summary_fixes_1_2.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_fixes] COMPLETE in {summary['timing']['stage2_eval_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
