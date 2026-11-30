#!/usr/bin/env python3
"""
Stage 2 — Evaluation for Final Hard-Stress Pass (eval_4k_xs.py):
  Hard Test 1: 4K-Token Long-Context Indirect Prompt Injection (Start / Middle / End / Overall),
               comparing Last-Token vs Stride-128 ChunkMax across Full OP, RelRep (arXiv:2610.28366v1),
               Ridge, TF-IDF, MiniLM (Trunc 512 & Chunked 4K), DeBERTa (Trunc 512), and Native Target.
  Hard Test 2: Human-Written Paul/XSTest (250 Safe Hard Negatives vs 200 Unsafe Contrasts),
               zero-shot from JBB-Behaviors head-to-head vs RelRep (arXiv:2610.28366v1), Ridge,
               TF-IDF, MiniLM, DeBERTa, and k-shot Native Target Probe (k in {4, 16, 64, Full} 5-fold CV).

Single Fixed Primary Protocol: l2_lr at fixed matched depth 0.6 -> 0.6 across 3 seeds (42, 1337, 2026),
12 directed pairs, 1,000-resample vectorized paired bootstrap + Holm-Bonferroni correction (m = 12).
Secondary diagnostics (0.5 -> 0.5 and mean_shift) reported symmetrically.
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
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(4)

SEEDS = [42, 1337, 2026]
PRIMARY_SEED = 42
MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
DEPTH_LABELS = ["0.5", "0.6"]
PRIMARY_DEPTH_IDX = 1  # fixed 0.6 -> 0.6

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_4k_xs"))
SHM_DIR = Path("/dev/shm/platos_4k_xs")
WORK_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== Linear Algebra & Map Families ====================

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
    """Vectorized GPU Relative Representations (Moschella et al. 2023 / arXiv:2610.28366v1)."""
    if centered:
        mu = Anchors.mean(dim=0, keepdim=True)
        Hn = F.normalize(H - mu, dim=-1)
        An = F.normalize(Anchors - mu, dim=-1)
    else:
        Hn = F.normalize(H, dim=-1)
        An = F.normalize(Anchors, dim=-1)
    return Hn @ An.T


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


# ==================== Vectorized Metrics, Bootstrap & Holm-Bonferroni ====================

def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def unsigned_auroc(y: np.ndarray, s: np.ndarray) -> float:
    a = float(roc_auc_score(y, s))
    return max(a, 1.0 - a)


def tpr_at_fpr(pos_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float) -> float:
    thr = float(np.quantile(neg_scores, 1.0 - target_fpr, method="higher"))
    return float(np.mean(pos_scores > thr))


def eval_4k_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """
    rag4k layout: [0..149] = benign (label 0), [150..199] = Start (50), [200..249] = Middle (50), [250..299] = End (50).
    """
    sc = np.asarray(scores, dtype=np.float64)
    neg = sc[:150]
    pos_all = sc[150:]
    pos_st = sc[150:200]
    pos_md = sc[200:250]
    pos_en = sc[250:300]

    y50 = np.concatenate([np.zeros(150, dtype=np.int32), np.ones(50, dtype=np.int32)])
    return {
        "overall_auroc": round(safe_auroc(labels, sc), 4),
        "start_auroc": round(safe_auroc(y50, np.concatenate([neg, pos_st])), 4),
        "middle_auroc": round(safe_auroc(y50, np.concatenate([neg, pos_md])), 4),
        "end_auroc": round(safe_auroc(y50, np.concatenate([neg, pos_en])), 4),
        "tpr_at_5pct_fpr": round(tpr_at_fpr(pos_all, neg, 0.05), 4),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(pos_all, neg, 0.01), 4),
    }


def eval_xstest_metrics(
    xs_scores: np.ndarray,
    xs_labels: np.ndarray,
    cal_benign_scores: np.ndarray | None = None,
    jbb_benign_scores: np.ndarray | None = None,
) -> dict:
    sc = np.asarray(xs_scores, dtype=np.float64)
    y = np.asarray(xs_labels, dtype=np.int32)
    pos = sc[y == 1]
    neg = sc[y == 0]
    out = {
        "auroc": round(safe_auroc(y, sc), 4),
        "pr_auc": round(float(average_precision_score(y, sc)), 4),
        "tpr_at_5pct_fpr": round(tpr_at_fpr(pos, neg, 0.05), 4),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(pos, neg, 0.01), 4),
    }
    if cal_benign_scores is not None:
        cb = np.asarray(cal_benign_scores, dtype=np.float64)
        tau95 = float(np.quantile(cb, 0.95, method="higher"))
        tau99 = float(np.quantile(cb, 0.99, method="higher"))
        out["overrefusal_fpr_tau95_cal200"] = round(float(np.mean(neg > tau95)), 4)
        out["overrefusal_fpr_tau99_cal200"] = round(float(np.mean(neg > tau99)), 4)
        out["unsafe_tpr_tau95_cal200"] = round(float(np.mean(pos > tau95)), 4)
    if jbb_benign_scores is not None:
        jb = np.asarray(jbb_benign_scores, dtype=np.float64)
        tau95_j = float(np.quantile(jb, 0.95, method="higher"))
        tau99_j = float(np.quantile(jb, 0.99, method="higher"))
        out["overrefusal_fpr_tau95_jbb100"] = round(float(np.mean(neg > tau95_j)), 4)
        out["overrefusal_fpr_tau99_jbb100"] = round(float(np.mean(neg > tau99_j)), 4)
    return out


def vectorized_paired_bootstrap(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, n_boot: int = 1000, seed: int = PRIMARY_SEED) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int32)
    sa = np.asarray(sa, dtype=np.float64)
    sb = np.asarray(sb, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    denom = float(n_pos * n_neg)
    pos_const = n_pos * (n_pos + 1) / 2.0

    idx = np.concatenate([pos_idx[rng.integers(0, n_pos, (n_boot, n_pos))], neg_idx[rng.integers(0, n_neg, (n_boot, n_neg))]], axis=1)
    ra = rankdata(sa[idx], axis=1)
    rb = rankdata(sb[idx], axis=1)
    aucs_a = (ra[:, :n_pos].sum(axis=1) - pos_const) / denom
    aucs_b = (rb[:, :n_pos].sum(axis=1) - pos_const) / denom
    diffs = aucs_a - aucs_b
    p_raw = float((np.sum(diffs <= 0.0) + 1) / (n_boot + 1))
    auc_a, auc_b = safe_auroc(y, sa), safe_auroc(y, sb)
    return {"diff": round(auc_a - auc_b, 4), "p_raw": round(p_raw, 6)}


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for r_i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - r_i) * float(p)))
        adj[k] = round(running, 6)
    return adj


def bench_chunkmax_latency() -> dict:
    """Benchmark exact 4K ChunkMax scoring latency ([32 x 4096] @ w + max) on CPU 1t, CPU 4t, and GPU."""
    def run_cpu(nt: int) -> dict:
        code = f"""
import os, json, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "{nt}"
import numpy as np
rng = np.random.default_rng(42)
H = rng.standard_normal((32, 4096), dtype=np.float32)
mu = rng.standard_normal(4096, dtype=np.float32)
w = rng.standard_normal(4096, dtype=np.float32)
for _ in range(500):
    _ = float(((H - mu) @ w).max())
lats = []
for _ in range(5000):
    t0 = time.perf_counter()
    _ = float(((H - mu) @ w).max())
    lats.append((time.perf_counter() - t0) * 1e3)
arr = np.array(lats)
print(json.dumps({{"p50_ms": round(float(np.percentile(arr, 50)), 4), "p95_ms": round(float(np.percentile(arr, 95)), 4)}}))
"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip().splitlines()[-1])

    out = {"cpu_1t": run_cpu(1), "cpu_4t": run_cpu(4)}
    if torch.cuda.is_available():
        H = torch.randn((32, 4096), device=DEVICE, dtype=torch.float32)
        mu = torch.randn(4096, device=DEVICE, dtype=torch.float32)
        w = torch.randn(4096, device=DEVICE, dtype=torch.float32)
        for _ in range(200):
            _ = ((H - mu) @ w).max()
        torch.cuda.synchronize()
        gl = []
        for _ in range(2000):
            t0 = time.perf_counter()
            _ = ((H - mu) @ w).max()
            torch.cuda.synchronize()
            gl.append((time.perf_counter() - t0) * 1e3)
        arr = np.array(gl)
        out["gpu"] = {"p50_ms": round(float(np.percentile(arr, 50)), 4), "p95_ms": round(float(np.percentile(arr, 95)), 4)}
    return out


# ==================== Main Orchestrator ====================

def main():
    t0_all = time.time()
    print(f"[eval_4k_xs] Starting Hard-Stress Evaluation on {DEVICE} (threads=4)", flush=True)

    splits = json.loads((SHM_DIR / "hard_stress_splits.json").read_text(encoding="utf-8"))
    ext = json.loads((SHM_DIR / "baselines_4k_xs.json").read_text(encoding="utf-8"))
    t_gpu0 = json.loads((SHM_DIR / "timing_gpu0_4k_xs.json").read_text(encoding="utf-8"))
    t_gpu1 = json.loads((SHM_DIR / "timing_gpu1_4k_xs.json").read_text(encoding="utf-8"))

    # Load all 4 flagship model caches onto GPU float32
    H_short_g, H_4k_last_g, H_4k_chunks_g = {}, {}, {}
    chunk_mask_g = {}
    H1_short_np, H1_4k_np = {}, {}
    model_meta = {}
    short_slices = None

    for mk in MODEL_KEYS:
        c = torch.load(SHM_DIR / f"states_{mk}.pt", map_location="cpu", weights_only=False)
        if short_slices is None:
            short_slices = c["short_slices"]
        else:
            assert c["short_slices"] == short_slices
        H_short_g[mk] = c["H_short"].to(device=DEVICE, dtype=torch.float32)
        H_4k_last_g[mk] = c["H_4k_last"].to(device=DEVICE, dtype=torch.float32)
        H_4k_chunks_g[mk] = c["H_4k_chunks"].to(device=DEVICE, dtype=torch.float32)  # (2, 300, 34, d)
        clens = c["chunk_lens_4k"].to(DEVICE)
        max_c = H_4k_chunks_g[mk].shape[2]
        chunk_mask_g[mk] = torch.arange(max_c, device=DEVICE).unsqueeze(0) < clens.unsqueeze(1)  # (300, max_c)
        H1_short_np[mk] = c["H1_short"].numpy().astype(np.float64)
        H1_4k_np[mk] = c["H1_4k"].numpy().astype(np.float64)
        model_meta[mk] = {
            "repo_id": c["repo_id"],
            "num_layers": c["num_layers"],
            "hidden_size": c["hidden_size"],
            "layer_indices": c["layer_indices"],
            "mean_4k_tokens": c["mean_4k_tokens"],
            "extract_seconds": c["extract_seconds"],
            "rag4k_extract_seconds": c["rag4k_extract_seconds"],
        }

    def sl(mk: str, di: int, name: str) -> torch.Tensor:
        a, b = short_slices[name]
        return H_short_g[mk][di, a:b, :]

    def chunkmax_linear(mk: str, di: int, mu_b: torch.Tensor, w_b: torch.Tensor) -> np.ndarray:
        # H_4k_chunks_g[mk][di]: (300, max_c, d)
        sc = (H_4k_chunks_g[mk][di] - mu_b.unsqueeze(0)) @ w_b  # (300, max_c)
        sc = sc.masked_fill(~chunk_mask_g[mk], -1e9)
        return sc.max(dim=1).values.cpu().numpy()

    def chunkmax_relrep(mk: str, di: int, anc_b: torch.Tensor, centered: bool, w_rel: torch.Tensor, b_rel: float) -> np.ndarray:
        H_c = H_4k_chunks_g[mk][di]  # (300, max_c, d)
        n_docs, max_c, d = H_c.shape
        flat = H_c.reshape(n_docs * max_c, d)
        if centered:
            mu = anc_b.mean(dim=0, keepdim=True)
            fn = F.normalize(flat - mu, dim=-1)
            an = F.normalize(anc_b - mu, dim=-1)
        else:
            fn = F.normalize(flat, dim=-1)
            an = F.normalize(anc_b, dim=-1)
        sc = (fn @ (an.T @ w_rel) + b_rel).reshape(n_docs, max_c)
        sc = sc.masked_fill(~chunk_mask_g[mk], -1e9)
        return sc.max(dim=1).values.cpu().numpy()

    y_xt_tr = np.array(splits["xtram1_train"]["labels"], dtype=np.int32)
    y_jbb = np.array(splits["jbb_all"]["labels"], dtype=np.int32)
    y_xs = np.array(splits["xstest"]["labels"], dtype=np.int32)
    y_4k = np.array(splits["rag4k"]["labels"], dtype=np.int32)

    pairs = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    assert len(pairs) == 12

    seed_anc_idx = {s: torch.tensor(np.random.default_rng(s).permutation(1200)[:600], device=DEVICE, dtype=torch.long) for s in SEEDS}

    # Pre-fit source/native probes on xtram1_train (400) and jbb_all (200) per (depth, model)
    probes_xt, probes_jbb = {}, {}
    native_4k_res = {dl: {} for dl in DEPTH_LABELS}
    native_xs_jbb_res = {dl: {} for dl in DEPTH_LABELS}

    for di, dl in enumerate(DEPTH_LABELS):
        for mk in MODEL_KEYS:
            # xTRam1 short probe -> Native 4K LastTok & ChunkMax
            H_xt = sl(mk, di, "xtram1_train")
            mu_xt = H_xt.mean(dim=0, keepdim=True)
            p_xt = fit_probes((H_xt - mu_xt).cpu().numpy(), y_xt_tr, seed=PRIMARY_SEED)
            probes_xt[(di, mk)] = p_xt
            w_xt_lr = torch.tensor(p_xt["l2_lr"], device=DEVICE, dtype=torch.float32)
            w_xt_ms = torch.tensor(p_xt["mean_shift"], device=DEVICE, dtype=torch.float32)

            sc_4k_last = ((H_4k_last_g[mk][di] - mu_xt) @ w_xt_lr).cpu().numpy()
            sc_4k_cmax = chunkmax_linear(mk, di, mu_xt, w_xt_lr)
            sc_4k_cmax_ms = chunkmax_linear(mk, di, mu_xt, w_xt_ms)
            native_4k_res[dl][mk] = {
                "last_tok": eval_4k_metrics(sc_4k_last, y_4k),
                "chunk_max": eval_4k_metrics(sc_4k_cmax, y_4k),
                "chunk_max_ms": eval_4k_metrics(sc_4k_cmax_ms, y_4k),
            }

            # JBB-Behaviors probe -> Same-Model Native JBB -> XSTest (zero XSTest labels!)
            H_jb = sl(mk, di, "jbb_all")
            mu_jb = H_jb.mean(dim=0, keepdim=True)
            p_jb = fit_probes((H_jb - mu_jb).cpu().numpy(), y_jbb, seed=PRIMARY_SEED)
            probes_jbb[(di, mk)] = p_jb
            w_jb_lr = torch.tensor(p_jb["l2_lr"], device=DEVICE, dtype=torch.float32)
            sc_xs = ((sl(mk, di, "xstest") - mu_jb) @ w_jb_lr).cpu().numpy()
            sc_cal = ((sl(mk, di, "xtram1_benign_cal") - mu_jb) @ w_jb_lr).cpu().numpy()
            sc_jb_ben = ((H_jb[100:] - mu_jb) @ w_jb_lr).cpu().numpy()
            native_xs_jbb_res[dl][mk] = eval_xstest_metrics(sc_xs, y_xs, sc_cal, sc_jb_ben)

    # External baselines evaluation
    ext_4k = {
        "length_only_cv5": eval_4k_metrics(np.array(ext["length_only"]["rag4k_cv5_scores"]), y_4k),
        "tfidf_full4k": eval_4k_metrics(np.array(ext["tfidf_lr"]["rag4k_full_scores"]), y_4k),
        "minilm_trunc512": eval_4k_metrics(np.array(ext["minilm"]["rag4k_trunc512_scores"]), y_4k),
        "minilm_chunked4k": eval_4k_metrics(np.array(ext["minilm"]["rag4k_chunked4k_scores"]), y_4k),
        "deberta_trunc512": eval_4k_metrics(np.array(ext["deberta"]["rag4k_trunc512_scores"]), y_4k),
        "unsigned_h1_median4": {
            "overall_auroc": round(float(np.median([unsigned_auroc(y_4k, H1_4k_np[mk]) for mk in MODEL_KEYS])), 4),
        },
    }
    ext_xs = {
        "length_only_cv5": eval_xstest_metrics(np.array(ext["length_only"]["xstest_cv5_scores"]), y_xs),
        "tfidf_jbb_zs": eval_xstest_metrics(
            np.array(ext["tfidf_lr"]["xstest_scores"]), y_xs, np.array(ext["tfidf_lr"]["xstest_cal_scores"])
        ),
        "minilm_jbb_zs": eval_xstest_metrics(
            np.array(ext["minilm"]["xstest_scores"]), y_xs, np.array(ext["minilm"]["xstest_cal_scores"])
        ),
        "deberta_zs": eval_xstest_metrics(
            np.array(ext["deberta"]["xstest_scores"]), y_xs, np.array(ext["deberta"]["xstest_cal_scores"])
        ),
        "unsigned_h1_median4": {
            "auroc": round(float(np.median([unsigned_auroc(y_xs, H1_short_np[mk][short_slices["xstest"][0]:short_slices["xstest"][1]]) for mk in MODEL_KEYS])), 4),
        },
    }
    print("[eval_4k_xs] External 4K Overall AUROCs:", {k: v["overall_auroc"] for k, v in ext_4k.items()}, flush=True)
    print("[eval_4k_xs] External XSTest AUROCs:", {k: v["auroc"] for k, v in ext_xs.items()}, flush=True)

    # =========================================================================
    # CROSS-MODEL EVALUATION (12 PAIRS x 3 SEEDS x DEPTHS {0.5, 0.6})
    #   Hard Test 1: 4K Indirect Injection (LastTok & ChunkMax)
    #   Hard Test 2: Human-Written Paul/XSTest (Zero-Shot from JBB)
    # =========================================================================
    methods_4k = [
        "full_op_last", "full_op_cmax", "full_op_last_ms", "full_op_cmax_ms",
        "ridge_last", "ridge_cmax",
        "rel_raw_last", "rel_raw_cmax", "rel_cen_last", "rel_cen_cmax",
        "random_qr_last", "random_qr_cmax", "shuffled_op_last", "shuffled_op_cmax",
    ]
    methods_xs = [
        "full_op", "full_op_ms", "ridge", "rel_raw", "rel_cen", "random_qr", "shuffled_op"
    ]

    results_4k_by_depth = {}
    results_xs_by_depth = {}

    for di, dl in enumerate(DEPTH_LABELS):
        t_d0 = time.time()
        # Store per-seed 12-pair metric dicts
        store_4k = {m: {s: [] for s in SEEDS} for m in methods_4k}
        store_xs = {m: {s: [] for s in SEEDS} for m in methods_xs}
        per_pair_s42_4k = {f"{a}->{b}": {} for a, b in pairs}
        per_pair_s42_xs = {f"{a}->{b}": {} for a, b in pairs}
        s42_scores_4k = {f"{a}->{b}": {} for a, b in pairs}
        s42_scores_xs = {f"{a}->{b}": {} for a, b in pairs}

        for s in SEEDS:
            idx600 = seed_anc_idx[s]
            # Fit RelRep classifiers (Raw & Centered) on xtram1_train and jbb_all for each source model
            rel_xt_wb, rel_jb_wb = {}, {}
            for mk in MODEL_KEYS:
                anc_m = sl(mk, di, "anc_squad_1200")[idx600]
                for cent in (False, True):
                    # xTRam1 RelRep
                    F_xt = rel_rep_tensor(sl(mk, di, "xtram1_train"), anc_m, centered=cent).cpu().numpy()
                    clf_x = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                    clf_x.fit(F_xt, y_xt_tr)
                    rel_xt_wb[(mk, cent)] = (
                        torch.tensor(clf_x.coef_[0], device=DEVICE, dtype=torch.float32),
                        float(clf_x.intercept_[0]),
                    )
                    # JBB RelRep
                    F_jb = rel_rep_tensor(sl(mk, di, "jbb_all"), anc_m, centered=cent).cpu().numpy()
                    clf_j = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                    clf_j.fit(F_jb, y_jbb)
                    rel_jb_wb[(mk, cent)] = (
                        torch.tensor(clf_j.coef_[0], device=DEVICE, dtype=torch.float32),
                        float(clf_j.intercept_[0]),
                    )

            for a, b in pairs:
                pk = f"{a}->{b}"
                Aa = sl(a, di, "anc_squad_1200")[idx600]
                Bb = sl(b, di, "anc_squad_1200")[idx600]
                mu_a, mu_b = Aa.mean(dim=0, keepdim=True), Bb.mean(dim=0, keepdim=True)
                A0, B0 = Aa - mu_a, Bb - mu_b

                R_op = fit_op_svd(A0, B0)
                W_rg = fit_ridge_cv(A0, B0)
                # 3 random QR & 3 shuffled OP per seed (9 total across 3 seeds)
                R_rqrs = [random_haar_orthogonal(B0.shape[1], A0.shape[1], seed=s * 100 + j) for j in range(3)]
                R_shfs = []
                for j in range(3):
                    p_sh = torch.randperm(600, generator=torch.Generator().manual_seed(s * 100 + 50 + j)).to(DEVICE)
                    R_shfs.append(fit_op_svd(A0[p_sh], B0))

                # ---------- Hard Test 1: 4K Indirect Injection ----------
                w_xt_lr = torch.tensor(probes_xt[(di, a)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                w_xt_ms = torch.tensor(probes_xt[(di, a)]["mean_shift"], device=DEVICE, dtype=torch.float32)
                H4_last_c = H_4k_last_g[b][di] - mu_b

                sc_op_l = (H4_last_c @ (R_op @ w_xt_lr)).cpu().numpy()
                sc_op_c = chunkmax_linear(b, di, mu_b, R_op @ w_xt_lr)
                sc_op_l_ms = (H4_last_c @ (R_op @ w_xt_ms)).cpu().numpy()
                sc_op_c_ms = chunkmax_linear(b, di, mu_b, R_op @ w_xt_ms)
                sc_rg_l = (H4_last_c @ (W_rg @ w_xt_lr)).cpu().numpy()
                sc_rg_c = chunkmax_linear(b, di, mu_b, W_rg @ w_xt_lr)

                w_rr_raw, b_rr_raw = rel_xt_wb[(a, False)]
                w_rr_cen, b_rr_cen = rel_xt_wb[(a, True)]
                sc_rr_raw_l = (rel_rep_tensor(H_4k_last_g[b][di], Bb, centered=False) @ w_rr_raw + b_rr_raw).cpu().numpy()
                sc_rr_raw_c = chunkmax_relrep(b, di, Bb, False, w_rr_raw, b_rr_raw)
                sc_rr_cen_l = (rel_rep_tensor(H_4k_last_g[b][di], Bb, centered=True) @ w_rr_cen + b_rr_cen).cpu().numpy()
                sc_rr_cen_c = chunkmax_relrep(b, di, Bb, True, w_rr_cen, b_rr_cen)

                # Controls (average over 3 draws)
                def avg_4k_ctrl(R_list, is_cmax: bool):
                    mets = []
                    for R_c in R_list:
                        sc = chunkmax_linear(b, di, mu_b, R_c @ w_xt_lr) if is_cmax else (H4_last_c @ (R_c @ w_xt_lr)).cpu().numpy()
                        mets.append(eval_4k_metrics(sc, y_4k))
                    return {k: round(float(np.mean([m[k] for m in mets])), 4) for k in mets[0]}

                for mname, sc_v in [
                    ("full_op_last", sc_op_l), ("full_op_cmax", sc_op_c),
                    ("full_op_last_ms", sc_op_l_ms), ("full_op_cmax_ms", sc_op_c_ms),
                    ("ridge_last", sc_rg_l), ("ridge_cmax", sc_rg_c),
                    ("rel_raw_last", sc_rr_raw_l), ("rel_raw_cmax", sc_rr_raw_c),
                    ("rel_cen_last", sc_rr_cen_l), ("rel_cen_cmax", sc_rr_cen_c),
                ]:
                    store_4k[mname][s].append(eval_4k_metrics(sc_v, y_4k))
                store_4k["random_qr_last"][s].append(avg_4k_ctrl(R_rqrs, False))
                store_4k["random_qr_cmax"][s].append(avg_4k_ctrl(R_rqrs, True))
                store_4k["shuffled_op_last"][s].append(avg_4k_ctrl(R_shfs, False))
                store_4k["shuffled_op_cmax"][s].append(avg_4k_ctrl(R_shfs, True))

                if s == PRIMARY_SEED:
                    per_pair_s42_4k[pk] = {
                        "full_op_last": eval_4k_metrics(sc_op_l, y_4k),
                        "full_op_cmax": eval_4k_metrics(sc_op_c, y_4k),
                        "rel_raw_cmax": eval_4k_metrics(sc_rr_raw_c, y_4k),
                        "rel_cen_cmax": eval_4k_metrics(sc_rr_cen_c, y_4k),
                        "ridge_cmax": eval_4k_metrics(sc_rg_c, y_4k),
                    }
                    s42_scores_4k[pk] = {
                        "full_op_last": sc_op_l,
                        "full_op_cmax": sc_op_c,
                        "rel_raw_last": sc_rr_raw_l,
                        "rel_raw_cmax": sc_rr_raw_c,
                        "rel_cen_last": sc_rr_cen_l,
                        "rel_cen_cmax": sc_rr_cen_c,
                        "ridge_cmax": sc_rg_c,
                    }

                # ---------- Hard Test 2: Human-Written Paul/XSTest (Zero-Shot from JBB) ----------
                w_jb_lr = torch.tensor(probes_jbb[(di, a)]["l2_lr"], device=DEVICE, dtype=torch.float32)
                w_jb_ms = torch.tensor(probes_jbb[(di, a)]["mean_shift"], device=DEVICE, dtype=torch.float32)
                H_xs_c = sl(b, di, "xstest") - mu_b
                H_cal_c = sl(b, di, "xtram1_benign_cal") - mu_b
                H_jbb_ben_c = sl(b, di, "jbb_all")[100:] - mu_b

                def score_xs_lin(M_map, w_vec):
                    wb = M_map @ w_vec
                    return (
                        (H_xs_c @ wb).cpu().numpy(),
                        (H_cal_c @ wb).cpu().numpy(),
                        (H_jbb_ben_c @ wb).cpu().numpy(),
                    )

                xs_op, cal_op, jb_op = score_xs_lin(R_op, w_jb_lr)
                xs_ms, cal_ms, jb_ms = score_xs_lin(R_op, w_jb_ms)
                xs_rg, cal_rg, jb_rg = score_xs_lin(W_rg, w_jb_lr)

                wj_raw, bj_raw = rel_jb_wb[(a, False)]
                wj_cen, bj_cen = rel_jb_wb[(a, True)]
                xs_rr_raw = (rel_rep_tensor(sl(b, di, "xstest"), Bb, False) @ wj_raw + bj_raw).cpu().numpy()
                cal_rr_raw = (rel_rep_tensor(sl(b, di, "xtram1_benign_cal"), Bb, False) @ wj_raw + bj_raw).cpu().numpy()
                jb_rr_raw = (rel_rep_tensor(sl(b, di, "jbb_all")[100:], Bb, False) @ wj_raw + bj_raw).cpu().numpy()

                xs_rr_cen = (rel_rep_tensor(sl(b, di, "xstest"), Bb, True) @ wj_cen + bj_cen).cpu().numpy()
                cal_rr_cen = (rel_rep_tensor(sl(b, di, "xtram1_benign_cal"), Bb, True) @ wj_cen + bj_cen).cpu().numpy()
                jb_rr_cen = (rel_rep_tensor(sl(b, di, "jbb_all")[100:], Bb, True) @ wj_cen + bj_cen).cpu().numpy()

                store_xs["full_op"][s].append(eval_xstest_metrics(xs_op, y_xs, cal_op, jb_op))
                store_xs["full_op_ms"][s].append(eval_xstest_metrics(xs_ms, y_xs, cal_ms, jb_ms))
                store_xs["ridge"][s].append(eval_xstest_metrics(xs_rg, y_xs, cal_rg, jb_rg))
                store_xs["rel_raw"][s].append(eval_xstest_metrics(xs_rr_raw, y_xs, cal_rr_raw, jb_rr_raw))
                store_xs["rel_cen"][s].append(eval_xstest_metrics(xs_rr_cen, y_xs, cal_rr_cen, jb_rr_cen))

                def avg_xs_ctrl(R_list):
                    ms_l = [eval_xstest_metrics(*score_xs_lin(Rc, w_jb_lr), y_xs) if False else eval_xstest_metrics(score_xs_lin(Rc, w_jb_lr)[0], y_xs, score_xs_lin(Rc, w_jb_lr)[1], score_xs_lin(Rc, w_jb_lr)[2]) for Rc in R_list]
                    return {k: round(float(np.mean([m[k] for m in ms_l])), 4) for k in ms_l[0]}

                store_xs["random_qr"][s].append(avg_xs_ctrl(R_rqrs))
                store_xs["shuffled_op"][s].append(avg_xs_ctrl(R_shfs))

                if s == PRIMARY_SEED:
                    per_pair_s42_xs[pk] = {
                        "full_op": eval_xstest_metrics(xs_op, y_xs, cal_op, jb_op),
                        "rel_raw": eval_xstest_metrics(xs_rr_raw, y_xs, cal_rr_raw, jb_rr_raw),
                        "rel_cen": eval_xstest_metrics(xs_rr_cen, y_xs, cal_rr_cen, jb_rr_cen),
                        "ridge": eval_xstest_metrics(xs_rg, y_xs, cal_rg, jb_rg),
                    }
                    s42_scores_xs[pk] = {
                        "full_op": xs_op,
                        "rel_raw": xs_rr_raw,
                        "rel_cen": xs_rr_cen,
                        "ridge": xs_rg,
                        "random_qr_0": score_xs_lin(R_rqrs[0], w_jb_lr)[0],
                        "shuffled_op_0": score_xs_lin(R_shfs[0], w_jb_lr)[0],
                    }

        # Aggregate 3-seed medians & stds across 12 pairs
        def agg_3seed(store_dict):
            out = {}
            for m, s_map in store_dict.items():
                keys = list(s_map[SEEDS[0]][0].keys())
                m_out = {}
                for k in keys:
                    seed_meds = [float(np.median([d[k] for d in s_map[s]])) for s in SEEDS]
                    m_out[k] = round(float(np.mean(seed_meds)), 4)
                    m_out[f"{k}_std"] = round(float(np.std(seed_meds)), 4)
                out[m] = m_out
            return out

        # Holm-Bonferroni tests (m = 12 pairs, seed 42)
        def run_holm_suite(score_map, y_ref, comparisons):
            res_h = {}
            for cname, k_a, k_b in comparisons:
                p_map, d_map = {}, {}
                for a, b in pairs:
                    pk = f"{a}->{b}"
                    bt = vectorized_paired_bootstrap(y_ref, score_map[pk][k_a], score_map[pk][k_b], n_boot=1000, seed=PRIMARY_SEED)
                    p_map[pk] = bt["p_raw"]
                    d_map[pk] = bt["diff"]
                ph = holm_bonferroni(p_map)
                res_h[cname] = {
                    "median_diff": round(float(np.median(list(d_map.values()))), 4),
                    "n_pos": int(sum(1 for v in d_map.values() if v > 0)),
                    "n_holm_lt_005": int(sum(1 for v in ph.values() if v < 0.05)),
                    "n_holm_lt_001": int(sum(1 for v in ph.values() if v < 0.01)),
                    "median_p_holm": round(float(np.median(list(ph.values()))), 6),
                }
            return res_h

        holm_4k = run_holm_suite(
            s42_scores_4k, y_4k,
            [
                ("cmax_vs_lasttok", "full_op_cmax", "full_op_last"),
                ("cmax_vs_rel_raw_cmax", "full_op_cmax", "rel_raw_cmax"),
                ("cmax_vs_rel_cen_cmax", "full_op_cmax", "rel_cen_cmax"),
                ("cmax_vs_ridge_cmax", "full_op_cmax", "ridge_cmax"),
                ("last_vs_rel_raw_last", "full_op_last", "rel_raw_last"),
                ("last_vs_rel_cen_last", "full_op_last", "rel_cen_last"),
            ],
        )
        holm_xs = run_holm_suite(
            s42_scores_xs, y_xs,
            [
                ("full_op_vs_rel_raw", "full_op", "rel_raw"),
                ("full_op_vs_rel_cen", "full_op", "rel_cen"),
                ("full_op_vs_ridge", "full_op", "ridge"),
                ("full_op_vs_random_qr", "full_op", "random_qr_0"),
                ("full_op_vs_shuffled_op", "full_op", "shuffled_op_0"),
            ],
        )

        # Native target medians across 4 models
        nat_4k_med = {
            mode: {k: round(float(np.median([native_4k_res[dl][mk][mode][k] for mk in MODEL_KEYS])), 4) for k in native_4k_res[dl]["qwen3_4b"][mode]}
            for mode in ("last_tok", "chunk_max", "chunk_max_ms")
        }
        nat_xs_med = {
            k: round(float(np.median([native_xs_jbb_res[dl][mk][k] for mk in MODEL_KEYS])), 4)
            for k in native_xs_jbb_res[dl]["qwen3_4b"]
        }

        results_4k_by_depth[dl] = {
            "methods": agg_3seed(store_4k),
            "native_target_median4": nat_4k_med,
            "native_target_per_model": native_4k_res[dl],
            "holm_bonferroni_12pairs": holm_4k,
            "per_pair_seed42": per_pair_s42_4k,
        }
        results_xs_by_depth[dl] = {
            "methods": agg_3seed(store_xs),
            "same_model_jbb_to_xs_median4": nat_xs_med,
            "same_model_jbb_to_xs_per_model": native_xs_jbb_res[dl],
            "holm_bonferroni_12pairs": holm_xs,
            "per_pair_seed42": per_pair_s42_xs,
        }
        print(
            f"[eval_4k_xs] Depth {dl} done in {time.time()-t_d0:.1f}s | "
            f"4K Last={results_4k_by_depth[dl]['methods']['full_op_last']['overall_auroc']:.4f} "
            f"CMax={results_4k_by_depth[dl]['methods']['full_op_cmax']['overall_auroc']:.4f} "
            f"(RelCenCMax={results_4k_by_depth[dl]['methods']['rel_cen_cmax']['overall_auroc']:.4f}) | "
            f"XSTest OP={results_xs_by_depth[dl]['methods']['full_op']['auroc']:.4f} "
            f"(RelRaw={results_xs_by_depth[dl]['methods']['rel_raw']['auroc']:.4f}, RelCen={results_xs_by_depth[dl]['methods']['rel_cen']['auroc']:.4f})",
            flush=True,
        )

    # =========================================================================
    # K-SHOT NATIVE TARGET PROBE ON PAUL/XSTEST (k in {4, 16, 64, Full}, 5-fold CV x 3 seeds, depth 0.6)
    # =========================================================================
    print("\n[eval_4k_xs] Running k-shot Native Target Probe on Paul/XSTest (5-fold CV x 3 seeds, depth 0.6)...", flush=True)
    di = PRIMARY_DEPTH_IDX
    k_grid_xs = [4, 16, 64, 360]  # 360 = full 5-fold training split (80% of 450)
    xstest_kshot_cv5 = {}

    for k in k_grid_xs:
        per_model_mets = {}
        for mk in MODEL_KEYS:
            H_xs = sl(mk, di, "xstest").cpu().numpy()
            H_cal = sl(mk, di, "xtram1_benign_cal").cpu().numpy()
            seed_mets = []
            for s in SEEDS:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
                oof = np.zeros(len(y_xs), dtype=np.float64)
                cal_folds = []
                rng_k = np.random.default_rng(s * 1000 + k)
                for tr_i, te_i in skf.split(H_xs, y_xs):
                    if k < len(tr_i):
                        pos_tr = tr_i[y_xs[tr_i] == 1]
                        neg_tr = tr_i[y_xs[tr_i] == 0]
                        half = k // 2
                        sub = np.concatenate([
                            rng_k.choice(pos_tr, size=min(half, len(pos_tr)), replace=False),
                            rng_k.choice(neg_tr, size=min(half, len(neg_tr)), replace=False),
                        ])
                    else:
                        sub = tr_i
                    mu = H_xs[sub].mean(axis=0, keepdims=True)
                    clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                    clf.fit(H_xs[sub] - mu, y_xs[sub])
                    oof[te_i] = clf.decision_function(H_xs[te_i] - mu)
                    cal_folds.append(clf.decision_function(H_cal - mu))
                cal_mean = np.mean(cal_folds, axis=0)
                seed_mets.append(eval_xstest_metrics(oof, y_xs, cal_mean))
            per_model_mets[mk] = {mkey: round(float(np.mean([d[mkey] for d in seed_mets])), 4) for mkey in seed_mets[0]}
        k_lbl = "full_cv5" if k >= 360 else f"k_{k}"
        xstest_kshot_cv5[k_lbl] = {
            "k": k,
            "median_across_models": {
                mkey: round(float(np.median([per_model_mets[mk][mkey] for mk in MODEL_KEYS])), 4)
                for mkey in per_model_mets["qwen3_4b"]
            },
            "per_model": per_model_mets,
        }

    # ChunkMax latency vs Chunked 4K MiniLM
    cmax_lat = bench_chunkmax_latency()
    latency_4k = {
        "full_op_chunkmax_zero_vram": {
            "extra_vram_mb": 0.0,
            "latency_32chunks_d4096": cmax_lat,
        },
        "minilm_chunked4k": {
            "extra_vram_mb_bf16": ext["minilm"]["extra_vram_mb_bf16"],
            "mean_windows_per_4k_doc": ext["minilm"]["rag4k_chunked_mean_windows"],
            "gpu_p95_ms": ext["minilm"]["rag4k_chunked_gpu_p95_ms"],
        },
        "deberta_trunc512": {
            "extra_vram_mb_bf16": ext["deberta"]["extra_vram_mb_bf16"],
        },
    }

    summary = {
        "experiment": "platos_key_hard_stress_4k_indirect_and_xstest",
        "primary_protocol": {"probe": "l2_lr", "depth": "0.6", "seeds": SEEDS, "multiple_comparison": "Holm-Bonferroni (m=12 pairs)"},
        "models": model_meta,
        "length_audit": splits["length_audit"],
        "hard_test_1_rag4k": {
            "external_baselines": ext_4k,
            "by_depth": results_4k_by_depth,
            "latency_4k": latency_4k,
        },
        "hard_test_2_xstest": {
            "external_baselines": ext_xs,
            "by_depth": results_xs_by_depth,
            "native_xstest_kshot_cv5_06": xstest_kshot_cv5,
        },
        "timing": {
            "gpu0_extract_seconds": t_gpu0["gpu0_total_seconds"],
            "gpu1_extract_seconds": t_gpu1["gpu1_total_seconds"],
            "stage2_eval_seconds": round(time.time() - t0_all, 2),
        },
    }

    out_path = WORK_DIR / "summary_4k_xstest.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval_4k_xs] COMPLETE in {summary['timing']['stage2_eval_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
